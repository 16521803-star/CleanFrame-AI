import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from lama_inpainter import FastLamaVideoSession, ensure_lama_model, lama_inpaint_patch
from paths import get_bundle_dir, subprocess_no_window_kwargs
from watermark_profiles import (
    detect_dynamic_bright_logo,
    detect_static_subtitles,
)

BUNDLE_DIR = get_bundle_dir()
TEMPLATE_PATH = BUNDLE_DIR / "assets" / "meta_ai_template.png"
_CACHED_TEMPLATE: Optional[np.ndarray] = None


def _load_meta_template() -> Optional[np.ndarray]:
    global _CACHED_TEMPLATE
    if _CACHED_TEMPLATE is not None:
        return _CACHED_TEMPLATE
    if TEMPLATE_PATH.exists():
        img = cv2.imread(str(TEMPLATE_PATH), cv2.IMREAD_GRAYSCALE)
        if img is not None and img.size > 0:
            _CACHED_TEMPLATE = img
            return _CACHED_TEMPLATE
    return None


@dataclass
class Region:
    x: int
    y: int
    w: int
    h: int
    start_t: Optional[float] = None
    end_t: Optional[float] = None
    template_match: bool = False
    # Exact inner template box (before padding) for pixel-accurate stroke masking
    tmpl_x: Optional[int] = None
    tmpl_y: Optional[int] = None
    tmpl_w: Optional[int] = None
    tmpl_h: Optional[int] = None

    def clamp(self, width: int, height: int, pad_edge: int = 1) -> "Region":
        x = max(pad_edge, min(int(round(self.x)), width - 4))
        y = max(pad_edge, min(int(round(self.y)), height - 4))
        w = max(4, min(int(round(self.w)), width - x - pad_edge))
        h = max(4, min(int(round(self.h)), height - y - pad_edge))
        return Region(
            x=x,
            y=y,
            w=w,
            h=h,
            start_t=self.start_t,
            end_t=self.end_t,
            template_match=self.template_match,
            tmpl_x=self.tmpl_x,
            tmpl_y=self.tmpl_y,
            tmpl_w=self.tmpl_w,
            tmpl_h=self.tmpl_h,
        )

    def is_active(self, t: float) -> bool:
        if self.start_t is not None and t < self.start_t - 1e-3:
            return False
        if self.end_t is not None and t > self.end_t + 1e-3:
            return False
        return True

    def to_dict(self) -> Dict:
        d = {"x": self.x, "y": self.y, "w": self.w, "h": self.h}
        if self.start_t is not None:
            d["start_t"] = round(self.start_t, 2)
        if self.end_t is not None:
            d["end_t"] = round(self.end_t, 2)
        if self.template_match:
            d["template_match"] = True
            if self.tmpl_x is not None:
                d["tmpl_x"] = self.tmpl_x
                d["tmpl_y"] = self.tmpl_y
                d["tmpl_w"] = self.tmpl_w
                d["tmpl_h"] = self.tmpl_h
        return d


def probe_video(video_path: str) -> Dict:
    """Extract video metadata using ffprobe with OpenCV fallback."""
    info = {
        "width": 0,
        "height": 0,
        "fps": 30.0,
        "duration": 0.0,
        "frame_count": 0,
        "has_audio": False,
        "codec": "",
    }

    try:
        cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            video_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, **subprocess_no_window_kwargs())
        data = json.loads(res.stdout)
        streams = data.get("streams", [])
        for s in streams:
            if s.get("codec_type") == "video" and info["width"] == 0:
                info["width"] = int(s.get("width", 0))
                info["height"] = int(s.get("height", 0))
                info["codec"] = s.get("codec_name", "")
                fps_str = s.get("avg_frame_rate") or s.get("r_frame_rate") or "30/1"
                if "/" in fps_str:
                    num, den = fps_str.split("/")
                    if float(den) > 0:
                        info["fps"] = round(float(num) / float(den), 3)
                else:
                    info["fps"] = float(fps_str)
                if s.get("nb_frames") and str(s["nb_frames"]).isdigit():
                    info["frame_count"] = int(s["nb_frames"])
                if s.get("duration"):
                    info["duration"] = float(s["duration"])
            elif s.get("codec_type") == "audio":
                info["has_audio"] = True

        fmt = data.get("format", {})
        if info["duration"] == 0.0 and fmt.get("duration"):
            info["duration"] = float(fmt["duration"])
    except Exception:
        pass

    if info["width"] == 0 or info["frame_count"] == 0:
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            if info["width"] == 0:
                info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if info["fps"] <= 0:
                fps = cap.get(cv2.CAP_PROP_FPS)
                info["fps"] = round(fps, 3) if fps > 0 else 30.0
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fc > 0:
                info["frame_count"] = fc
            if info["duration"] == 0.0 and info["fps"] > 0 and info["frame_count"] > 0:
                info["duration"] = round(info["frame_count"] / info["fps"], 3)
            cap.release()

    if info["frame_count"] == 0 and info["duration"] > 0 and info["fps"] > 0:
        info["frame_count"] = int(round(info["duration"] * info["fps"]))

    info["duration"] = round(info["duration"], 3)
    return info


def get_frame_at_time(video_path: str, time_sec: float = 0.0) -> Optional[np.ndarray]:
    """Read a single BGR frame at the requested timestamp."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_frame = int(round(max(0.0, time_sec) * fps))
        if total > 0:
            target_frame = min(target_frame, max(0, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame = cap.read()
        if not ok and target_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def _white_tophat(frame: np.ndarray, ksize: int = 11) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)


def detect_meta_ai_dynamic(
    video_path: str,
    sensitivity: float = 0.55,
) -> List[Dict]:
    """
    Detect the dynamic/jumping Meta AI watermark ('✿ Meta AI') across the entire video
    using multi-scale template matching on white top-hat maps, returning time-segmented
    bounding boxes [{x, y, w, h, start_t, end_t, confidence, label, template_match, ...}].
    """
    tmpl_base = _load_meta_template()
    if tmpl_base is None:
        return []

    info = probe_video(video_path)
    W, H = info["width"], info["height"]
    fps = info["fps"] or 24.0
    duration = max(0.1, info["duration"])
    total_frames = max(1, info["frame_count"])

    # Expected scale relative to our 720p-short-side canonical template (165x32)
    short_side = min(W, H)
    base_scale = short_side / 720.0
    tophat_k = max(7, int(round(11 * base_scale)) | 1)

    # Step 1: Probe ~6 frames across the video at multiple scales to lock onto exact logo scale
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    scale_factors = [0.75, 0.85, 0.92, 1.0, 1.08, 1.18, 1.32, 1.50]
    probe_indices = np.linspace(
        int(total_frames * 0.05),
        max(0, int(total_frames * 0.92)),
        min(6, total_frames),
        dtype=int,
    )

    best_scale = base_scale
    best_probe_score = 0.0
    th_h0, th_w0 = tmpl_base.shape[:2]

    for idx in probe_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        th = _white_tophat(frame, tophat_k)
        for sf in scale_factors:
            sc = base_scale * sf
            tw = int(round(th_w0 * sc))
            th_h = int(round(th_h0 * sc))
            if tw < 30 or th_h < 10 or tw >= W - 4 or th_h >= H - 4:
                continue
            resized = cv2.resize(tmpl_base, (tw, th_h), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            res = cv2.matchTemplate(th, resized, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            if max_val > best_probe_score:
                best_probe_score = float(max_val)
                best_scale = sc

    # Threshold mapped from sensitivity (0.15..0.90 -> 0.56..0.34)
    sens = max(0.1, min(0.95, float(sensitivity)))
    match_thresh = max(0.32, 0.58 - sens * 0.28)

    if best_probe_score < match_thresh * 0.85:
        cap.release()
        return []

    # Step 2: Scan the video every ~0.25s at the locked scale
    tw = int(round(th_w0 * best_scale))
    th_h = int(round(th_h0 * best_scale))
    tmpl = cv2.resize(tmpl_base, (tw, th_h), interpolation=cv2.INTER_AREA if best_scale < 1 else cv2.INTER_LINEAR)

    step_frames = max(1, int(round(fps * 0.25)))
    hits: List[Tuple[float, int, int, float]] = []  # (t, x, y, score)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    f_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if f_idx % step_frames == 0 or f_idx == total_frames - 1:
            th = _white_tophat(frame, tophat_k)
            res = cv2.matchTemplate(th, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            t = f_idx / fps
            if float(max_val) >= match_thresh:
                hits.append((t, int(max_loc[0]), int(max_loc[1]), float(max_val)))
        f_idx += 1

    cap.release()

    if not hits:
        return []

    # Step 3: Group consecutive hits at the same position (within ±16px) into clean time segments
    pos_tol = max(14, int(round(16 * best_scale)))
    max_gap_t = 0.85  # bridge brief occlusions / fade frames at same position

    raw_segments: List[Dict] = []
    for t, x, y, sc in hits:
        if (
            raw_segments
            and abs(x - raw_segments[-1]["med_x"]) <= pos_tol
            and abs(y - raw_segments[-1]["med_y"]) <= pos_tol
            and (t - raw_segments[-1]["end_t"]) <= max_gap_t
        ):
            seg = raw_segments[-1]
            seg["xs"].append(x)
            seg["ys"].append(y)
            seg["scores"].append(sc)
            seg["end_t"] = t
            seg["med_x"] = int(round(float(np.median(seg["xs"]))))
            seg["med_y"] = int(round(float(np.median(seg["ys"]))))
        else:
            raw_segments.append(
                {
                    "start_t": t,
                    "end_t": t,
                    "xs": [x],
                    "ys": [y],
                    "scores": [sc],
                    "med_x": x,
                    "med_y": y,
                }
            )

    # Filter out single-frame noise blips unless video is very short
    if len(raw_segments) > 1:
        raw_segments = [s for s in raw_segments if len(s["scores"]) >= 2 or max(s["scores"]) >= 0.65]

    if not raw_segments:
        return []

    # Expand segment start/end to cleanly cover fade-in and fade-out transitions (~0.45s)
    pad_t = 0.45
    results: List[Dict] = []
    pad_x = max(6, int(round(6 * best_scale)))
    pad_y = max(5, int(round(5 * best_scale)))

    for i, seg in enumerate(raw_segments):
        st = max(0.0, seg["start_t"] - pad_t)
        et = min(duration, seg["end_t"] + pad_t)
        # If first segment starts near beginning, snap to 0.0
        if i == 0 and st < 0.8:
            st = 0.0
        # If last segment ends near end, snap to duration
        if i == len(raw_segments) - 1 and (duration - et) < 0.8:
            et = duration
        # Avoid overlap with previous segment at different position by splitting midpoint
        if i > 0 and st < results[-1]["end_t"]:
            mid = round((raw_segments[i - 1]["end_t"] + seg["start_t"]) / 2.0, 2)
            results[-1]["end_t"] = mid
            st = mid

        tx, ty = seg["med_x"], seg["med_y"]
        reg = Region(
            x=tx - pad_x,
            y=ty - pad_y,
            w=tw + 2 * pad_x,
            h=th_h + 2 * pad_y,
            start_t=round(st, 2),
            end_t=round(et, 2),
            template_match=True,
            tmpl_x=tx,
            tmpl_y=ty,
            tmpl_w=tw,
            tmpl_h=th_h,
        ).clamp(W, H, pad_edge=2)

        conf = round(min(0.99, float(np.max(seg["scores"]))), 2)
        results.append(
            {
                "x": reg.x,
                "y": reg.y,
                "w": reg.w,
                "h": reg.h,
                "start_t": reg.start_t,
                "end_t": reg.end_t,
                "confidence": conf,
                "label": f"Meta AI ({reg.start_t:.1f}s–{reg.end_t:.1f}s)",
                "template_match": True,
                "tmpl_x": tx,
                "tmpl_y": ty,
                "tmpl_w": tw,
                "tmpl_h": th_h,
            }
        )

    return results


def sample_frames(video_path: str, num_samples: int = 16) -> List[np.ndarray]:
    """Sample evenly spaced frames across the video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    frames = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            idx = 0
            while idx < 300 and len(frames) < num_samples:
                ok, f = cap.read()
                if not ok:
                    break
                if idx % 10 == 0:
                    frames.append(f)
                idx += 1
            return frames

        start = int(total * 0.05) if total > 20 else 0
        end = int(total * 0.95) if total > 20 else max(0, total - 1)
        count = min(num_samples, max(1, end - start + 1))
        indices = np.linspace(start, end, count, dtype=int)
        seen = set()
        for idx in indices:
            if int(idx) in seen:
                continue
            seen.add(int(idx))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, f = cap.read()
            if ok and f is not None:
                frames.append(f)
    finally:
        cap.release()
    return frames


def auto_detect_watermark(
    video_path: str,
    sensitivity: float = 0.55,
    corner_only: bool = True,
    profile: str = "auto",
) -> List[Dict]:
    """
    Multi-platform automatic watermark detector:
    - 'auto': Meta AI dynamic tracker -> static corner logos (Kling/Runway/Veo) -> Sora dynamic bright logo
    - 'meta_ai': Meta AI dynamic jumping template tracker
    - 'sora': Dynamic/jumping semi-transparent white logo tracker
    - 'kling' / 'runway' / 'veo': Static corner logo detector with platform label
    - 'subtitle': Hardcoded lower/upper-third subtitle band detector
    """
    prof = (profile or "auto").lower().strip()

    if prof == "subtitle":
        return detect_static_subtitles(video_path, sensitivity=sensitivity)

    if prof == "sora":
        hits = detect_dynamic_bright_logo(video_path, sensitivity=sensitivity, label_prefix="Sora")
        if hits:
            return hits

    if prof in ("auto", "meta_ai"):
        meta_hits = detect_meta_ai_dynamic(video_path, sensitivity=sensitivity)
        if meta_hits:
            return meta_hits
        if prof == "meta_ai":
            return []

    # Static temporal gradient detector (works great for Kling, Runway, Veo, and generic corner logos)
    frames = sample_frames(video_path, num_samples=16)
    if not frames:
        return []

    h, w = frames[0].shape[:2]
    grads = []
    grays = []
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        grays.append(gray)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grads.append(cv2.magnitude(gx, gy))

    grad_stack = np.stack(grads, axis=0)
    gray_stack = np.stack(grays, axis=0)

    if len(frames) >= 4:
        persistent_grad = np.percentile(grad_stack, 30, axis=0)
        grad_median = np.median(grad_stack, axis=0)
        temporal_diff = np.mean(np.abs(np.diff(gray_stack, axis=0)))
        has_motion = temporal_diff > 2.5
        score_map = 0.65 * persistent_grad + 0.35 * grad_median
    else:
        has_motion = False
        score_map = grad_stack[0]

    cw = int(w * 0.38)
    ch = int(h * 0.25)
    plat_name = {"kling": "Kling AI", "runway": "Runway", "veo": "Google Veo"}.get(prof, "")
    def _lbl(pos: str) -> str:
        return f"{plat_name} ({pos})" if plat_name else pos

    zones = [
        (_lbl("Góc dưới phải"), w - cw, h - ch, w, h, 1.30 if prof in ("kling", "runway", "veo") else 1.25),
        (_lbl("Góc dưới trái"), 0, h - ch, cw, h, 1.10),
        (_lbl("Góc trên phải"), w - cw, 0, w, ch, 1.05),
        (_lbl("Góc trên trái"), 0, 0, cw, ch, 1.15 if prof == "kling" else 1.00),
    ]
    if not corner_only:
        bw = int(w * 0.44)
        bx0 = (w - bw) // 2
        zones.append((_lbl("Giữa dưới"), bx0, h - ch, bx0 + bw, h, 0.95))
        zones.append((_lbl("Giữa trên"), bx0, 0, bx0 + bw, ch, 0.90))

    sens = max(0.1, min(0.95, float(sensitivity)))
    thresh_percentile = 97.5 - sens * 5.5
    global_p75 = float(np.percentile(score_map, 75))
    global_p95 = float(np.percentile(score_map, 95))
    base_thresh = max(18.0, global_p75 * (2.6 - sens * 1.0), global_p95 * (0.95 - sens * 0.35))

    candidates = []
    for label, x0, y0, x1, y1, zone_weight in zones:
        roi_score = score_map[y0:y1, x0:x1]
        roi_gray = np.median(gray_stack[:, y0:y1, x0:x1], axis=0)
        local_thresh = max(base_thresh, float(np.percentile(roi_score, thresh_percentile)))
        if not has_motion:
            local_thresh = max(local_thresh, 45.0)

        binary = (roi_score >= local_thresh).astype(np.uint8) * 255
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

        kx = max(9, int(round(w * 0.022)))
        ky = max(5, int(round(h * 0.012)))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
        merged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)
        kernel_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, kx // 2), max(3, ky // 2)))
        merged = cv2.dilate(merged, kernel_dil, iterations=1)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
        for i in range(1, num_labels):
            bx = int(stats[i, cv2.CC_STAT_LEFT])
            by = int(stats[i, cv2.CC_STAT_TOP])
            bw_box = int(stats[i, cv2.CC_STAT_WIDTH])
            bh_box = int(stats[i, cv2.CC_STAT_HEIGHT])

            if bw_box < max(24, int(w * 0.03)) or bh_box < max(12, int(h * 0.015)):
                continue
            if bw_box > int(w * 0.36) or bh_box > int(h * 0.16):
                continue

            aspect = bw_box / max(1.0, float(bh_box))
            if aspect < 0.7 or aspect > 10.0:
                continue

            box_edges = binary[by : by + bh_box, bx : bx + bw_box]
            edge_ratio = float(np.count_nonzero(box_edges)) / float(bw_box * bh_box)
            if edge_ratio < 0.06:
                continue

            box_scores = roi_score[by : by + bh_box, bx : bx + bw_box]
            mean_strength = float(np.mean(box_scores[box_edges > 0])) if np.any(box_edges > 0) else 0.0
            box_gray = roi_gray[by : by + bh_box, bx : bx + bw_box]
            bright_bonus = 1.15 if float(np.percentile(box_gray, 90)) > 175 else 1.0
            aspect_bonus = 1.2 if 1.6 <= aspect <= 6.0 else 0.9

            gx0, gy0 = x0 + bx, y0 + by
            raw_score = (mean_strength / 80.0) * min(1.5, edge_ratio * 4.5) * zone_weight * bright_bonus * aspect_bonus

            pad_x = max(8, int(round(bw_box * 0.10)))
            pad_y = max(6, int(round(bh_box * 0.18)))
            reg = Region(x=gx0 - pad_x, y=gy0 - pad_y, w=bw_box + 2 * pad_x, h=bh_box + 2 * pad_y).clamp(w, h, pad_edge=2)
            confidence = round(min(0.99, max(0.15, raw_score / 2.2)), 2)
            candidates.append(
                {
                    "x": reg.x,
                    "y": reg.y,
                    "w": reg.w,
                    "h": reg.h,
                    "confidence": confidence,
                    "label": label,
                    "_score": raw_score,
                }
            )

    if not candidates:
        if prof == "auto":
            return detect_dynamic_bright_logo(video_path, sensitivity=sensitivity, label_prefix="Logo động")
        return []

    candidates.sort(key=lambda c: c["_score"], reverse=True)
    top = candidates[0]
    if top["confidence"] < 0.25:
        if prof == "auto":
            return detect_dynamic_bright_logo(video_path, sensitivity=sensitivity, label_prefix="Logo động")
        return []
    return [
        {
            "x": top["x"],
            "y": top["y"],
            "w": top["w"],
            "h": top["h"],
            "confidence": top["confidence"],
            "label": top["label"],
        }
    ]


def build_inpaint_mask(
    frame: np.ndarray,
    regions: List[Region],
    smart_mask: bool = True,
    dilate_px: int = 3,
) -> np.ndarray:
    """
    Build a binary mask (uint8, 0 or 255) for inpainting.
    - If a region has an exact Meta AI template match and smart_mask=True, uses the
      pixel-accurate scaled template stroke mask (eliminates ONLY the white logo strokes!).
    - Otherwise uses local top-hat + edge smart masking or full box.
    """
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    tmpl_base = _load_meta_template()

    for reg in regions:
        r = reg.clamp(w, h, pad_edge=0)

        # Pixel-accurate template mask for Meta AI watermark!
        if smart_mask and reg.template_match and tmpl_base is not None and reg.tmpl_w and reg.tmpl_h:
            tx = max(0, min(int(reg.tmpl_x or r.x), w - 2))
            ty = max(0, min(int(reg.tmpl_y or r.y), h - 2))
            tw = max(4, min(int(reg.tmpl_w), w - tx))
            th = max(4, min(int(reg.tmpl_h), h - ty))
            resized = cv2.resize(tmpl_base, (tw, th), interpolation=cv2.INTER_LINEAR)
            _, sub_mask = cv2.threshold(resized, 24, 255, cv2.THRESH_BINARY)
            d = max(2, int(dilate_px))
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
            sub_mask = cv2.dilate(sub_mask, k_dil, iterations=1)
            mask[ty : ty + th, tx : tx + tw] = np.maximum(mask[ty : ty + th, tx : tx + tw], sub_mask)
            continue

        if not smart_mask:
            mask[r.y : r.y + r.h, r.x : r.x + r.w] = 255
            continue

        roi = frame[r.y : r.y + r.h, r.x : r.x + r.w]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        k_size = max(7, (min(r.w, r.h) // 3) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edges_u8 = np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)

        combined = np.maximum(np.maximum(tophat, blackhat), (edges_u8 * 0.6).astype(np.uint8))
        otsu_val, sub_mask = cv2.threshold(combined, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if otsu_val < 14:
            _, sub_mask = cv2.threshold(combined, 18, 255, cv2.THRESH_BINARY)

        ratio = np.count_nonzero(sub_mask) / max(1, sub_mask.size)
        if ratio < 0.02 or ratio > 0.88:
            sub_mask[:, :] = 255
        else:
            d = max(1, int(dilate_px))
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
            sub_mask = cv2.dilate(sub_mask, k_dil, iterations=1)
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            sub_mask = cv2.morphologyEx(sub_mask, cv2.MORPH_CLOSE, k_close)
            # Fill interior holes of solid shapes (e.g. Gemini 4-point star, circular badges, solid icons)
            # so top-hat never leaves an unmasked hollow center!
            contours, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                filled = np.zeros_like(sub_mask)
                cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
                sub_mask = np.maximum(sub_mask, filled)

        mask[r.y : r.y + r.h, r.x : r.x + r.w] = np.maximum(
            mask[r.y : r.y + r.h, r.x : r.x + r.w], sub_mask
        )

    return mask


def _clean_meta_template_region(
    frame: np.ndarray,
    reg: Region,
    tmpl_base: np.ndarray,
    method: str = "telea",
    radius: int = 4,
) -> np.ndarray:
    """
    High-precision hybrid cleaner for Meta AI's semi-transparent dynamic watermark:
    1. Per-frame micro-alignment (±14px) tracks text slides during fade-in/fade-out.
    2. Reverse Alpha Blending + guided micro-inpaint recovers sharp underlying texture
       under 'Meta AI' letters without smudging hair/clothing lines.
    3. Spinning 8-petal icon uses a generous circular disk + bright-petal detection so
       rotating petals are 100% erased without damaging dark details behind the center.
    """
    H, W = frame.shape[:2]
    tx = max(0, min(int(reg.tmpl_x if reg.tmpl_x is not None else reg.x), W - 4))
    ty = max(0, min(int(reg.tmpl_y if reg.tmpl_y is not None else reg.y), H - 4))
    tw = max(16, min(int(reg.tmpl_w if reg.tmpl_w is not None else reg.w), W - tx))
    th = max(8, min(int(reg.tmpl_h if reg.tmpl_h is not None else reg.h), H - ty))

    tmpl_norm = cv2.resize(tmpl_base, (tw, th), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    icon_w = int(round(tw * 0.24))
    txt_tmpl = tmpl_norm[:, icon_w:]
    txt_h, txt_w = txt_tmpl.shape

    # 1. Per-frame micro-alignment (±14px around expected position) for fade-in/fade-out slides
    search_pad = max(10, int(round(14 * (tw / 165.0))))
    sx0, sy0 = max(0, tx - search_pad), max(0, ty - search_pad)
    sx1, sy1 = min(W, tx + tw + search_pad), min(H, ty + th + search_pad)
    search_roi = frame[sy0:sy1, sx0:sx1]
    gray_s = cv2.cvtColor(search_roi, cv2.COLOR_BGR2GRAY)
    k_th_sz = max(7, int(round(11 * (tw / 165.0))) | 1)
    k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_th_sz, k_th_sz))
    tophat_s = cv2.morphologyEx(gray_s, cv2.MORPH_TOPHAT, k_th).astype(np.float32)

    tx_txt, ty_txt = tx + icon_w, ty
    if tophat_s.shape[0] >= txt_h and tophat_s.shape[1] >= txt_w:
        res = cv2.matchTemplate(tophat_s, txt_tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_v, _, max_loc = cv2.minMaxLoc(res)
        if max_v > 0.20:
            tx_txt = sx0 + int(max_loc[0])
            ty_txt = sy0 + int(max_loc[1])

    pad = max(18, radius * 4)
    bx0 = max(0, min(tx, tx_txt) - pad)
    by0 = max(0, min(ty, ty_txt) - pad)
    bx1 = min(W, max(tx + tw, tx_txt + txt_w) + pad)
    by1 = min(H, max(ty + th, ty_txt + txt_h) + pad)

    patch = frame[by0:by1, bx0:bx1].astype(np.float32)
    ph, pw = patch.shape[:2]

    # 2. Spinning 8-petal flower icon mask (ring/disk around left icon)
    ic_cx = (tx - bx0) + int(round(tw * 0.10))
    ic_cy = (ty - by0) + th // 2
    ic_rad = int(round(th * 0.56)) + max(4, int(round(5 * (tw / 165.0))))
    icon_disk = np.zeros((ph, pw), dtype=np.uint8)
    cv2.circle(icon_disk, (ic_cx, ic_cy), ic_rad, 255, -1)

    # Refine icon mask to bright petals inside the disk when petals are clearly detectable,
    # keeping dark objects (e.g. buttons/eyes) behind the icon center untouched!
    patch_gray = cv2.cvtColor(patch.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    patch_th = cv2.morphologyEx(patch_gray, cv2.MORPH_TOPHAT, k_th)
    petal_bright = ((patch_th > 10) & (icon_disk > 0)).astype(np.uint8) * 255
    k_p = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    petal_mask = cv2.dilate(petal_bright, k_p, iterations=1)
    # Use petal_mask if it covers a reasonable fraction of the disk, else fallback to full ring/disk
    disk_area = max(1, int(np.count_nonzero(icon_disk)))
    petal_ratio = int(np.count_nonzero(petal_mask)) / disk_area
    if 0.12 <= petal_ratio <= 0.95:
        icon_mask = cv2.bitwise_and(petal_mask, cv2.dilate(icon_disk, k_p, iterations=1))
    else:
        icon_mask = icon_disk

    # 3. Aligned text stroke mask
    px_t, py_t = tx_txt - bx0, ty_txt - by0
    txt_mask_raw = (txt_tmpl > 0.10).astype(np.uint8) * 255
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    txt_mask_dil = cv2.dilate(txt_mask_raw, k_dil, iterations=1)

    txt_mask = np.zeros((ph, pw), dtype=np.uint8)
    y_end = min(ph, py_t + txt_h)
    x_end = min(pw, px_t + txt_w)
    if py_t >= 0 and px_t >= 0 and y_end > py_t and x_end > px_t:
        txt_mask[py_t:y_end, px_t:x_end] = txt_mask_dil[: y_end - py_t, : x_end - px_t]

    combined_mask = np.maximum(icon_mask, txt_mask)
    if not np.any(combined_mask):
        return frame

    flag = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    bg_inpaint = cv2.inpaint(patch.astype(np.uint8), combined_mask, max(3, int(radius)), flag).astype(np.float32)

    # 4. Hybrid Reverse-Alpha + Guided Inpaint on text region
    patch_out = patch.copy()
    if py_t >= 0 and px_t >= 0 and y_end > py_t and x_end > px_t:
        roi_I = patch[py_t:y_end, px_t:x_end]
        roi_B = bg_inpaint[py_t:y_end, px_t:x_end]
        T_sub = txt_tmpl[: y_end - py_t, : x_end - px_t][..., None]

        sel = (T_sub > 0.18) & ((255.0 - roi_B) > 20.0)
        if np.any(sel):
            num = np.sum((roi_I[sel] - roi_B[sel]) * (T_sub * (255.0 - roi_B))[sel])
            den = np.sum(((T_sub * (255.0 - roi_B))[sel]) ** 2) + 1e-6
            k_opt = float(np.clip(num / den, 0.0, 0.72))
        else:
            k_opt = 0.0

        m_soft = cv2.GaussianBlur(txt_mask[py_t:y_end, px_t:x_end].astype(np.float32) / 255.0, (5, 5), 0)[..., None]
        if k_opt > 0.06:
            alpha = np.clip(k_opt * T_sub, 0.0, 0.72)
            rev = np.clip((roi_I - alpha * 255.0) / (1.0 - alpha), 0, 255)
            rev_smooth = cv2.bilateralFilter(rev.astype(np.uint8), 5, 35, 35).astype(np.float32)
            cleaned_txt = 0.35 * rev_smooth + 0.65 * roi_B
            patch_out[py_t:y_end, px_t:x_end] = cleaned_txt * m_soft + roi_I * (1.0 - m_soft)
        else:
            patch_out[py_t:y_end, px_t:x_end] = roi_B * m_soft + roi_I * (1.0 - m_soft)

    # 5. Apply feathered inpaint on spinning icon petals
    ic_soft = cv2.GaussianBlur(icon_mask.astype(np.float32) / 255.0, (7, 7), 0)[..., None]
    patch_out = bg_inpaint * ic_soft + patch_out * (1.0 - ic_soft)

    result = frame.copy()
    result[by0:by1, bx0:bx1] = np.clip(patch_out, 0, 255).astype(np.uint8)
    return result


def inpaint_frame(
    frame: np.ndarray,
    regions: List[Region],
    method: str = "telea",
    radius: int = 5,
    smart_mask: bool = True,
) -> np.ndarray:
    """Inpaint active watermark regions on a single BGR frame with soft feathered edges."""
    if not regions:
        return frame.copy()

    h, w = frame.shape[:2]
    result = frame.copy()
    tmpl_base = _load_meta_template()

    # Handle Meta AI template-matched regions with the dedicated hybrid cleaner first
    generic_regions: List[Region] = []
    for reg in regions:
        if smart_mask and reg.template_match and tmpl_base is not None:
            result = _clean_meta_template_region(result, reg, tmpl_base, method=method, radius=radius)
        else:
            generic_regions.append(reg)

    if not generic_regions:
        return result

    mask = build_inpaint_mask(result, generic_regions, smart_mask=smart_mask, dilate_px=3)
    if not np.any(mask):
        return result

    flag = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    r_val = max(2, min(15, int(radius)))

    pad = max(24, r_val * 4)
    for reg in generic_regions:
        r = reg.clamp(w, h, pad_edge=0)
        x0 = max(0, r.x - pad)
        y0 = max(0, r.y - pad)
        x1 = min(w, r.x + r.w + pad)
        y1 = min(h, r.y + r.h + pad)

        sub_img = result[y0:y1, x0:x1]
        sub_mask = mask[y0:y1, x0:x1]
        if not np.any(sub_mask):
            continue

        inpainted = cv2.inpaint(sub_img, sub_mask, r_val, flag)

        alpha = cv2.GaussianBlur(sub_mask.astype(np.float32) / 255.0, (5, 5), 0)
        alpha = np.clip(alpha * 1.15, 0.0, 1.0)[..., None]
        blended = inpainted.astype(np.float32) * alpha + sub_img.astype(np.float32) * (1.0 - alpha)
        result[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)

    return result


def delogo_frame_preview(frame: np.ndarray, regions: List[Region]) -> np.ndarray:
    """Fast bilinear border-interpolation preview approximating FFmpeg delogo."""
    h, w = frame.shape[:2]
    out = frame.copy().astype(np.float32)
    for reg in regions:
        r = reg.clamp(w, h, pad_edge=2)
        top = out[r.y - 1, r.x : r.x + r.w]
        bottom = out[r.y + r.h, r.x : r.x + r.w]
        left = out[r.y : r.y + r.h, r.x - 1]
        right = out[r.y : r.y + r.h, r.x + r.w]

        ys = np.linspace(0.0, 1.0, r.h, dtype=np.float32)[:, None, None]
        xs = np.linspace(0.0, 1.0, r.w, dtype=np.float32)[None, :, None]

        interp_v = (1.0 - ys) * top[None, :, :] + ys * bottom[None, :, :]
        interp_h = (1.0 - xs) * left[:, None, :] + xs * right[:, None, :]

        wy = 1.0 / (np.minimum(ys, 1.0 - ys) + 0.05)
        wx = 1.0 / (np.minimum(xs, 1.0 - xs) + 0.05)
        blended = (interp_v * wy + interp_h * wx) / (wy + wx)
        blended = cv2.GaussianBlur(blended, (5, 5), 0)
        out[r.y : r.y + r.h, r.x : r.x + r.w] = blended

    return np.clip(out, 0, 255).astype(np.uint8)


def compute_crop_rect(width: int, height: int, regions: List[Region]) -> Tuple[int, int, int, int]:
    """Compute the largest clean rectangle that excludes watermark region(s)."""
    if not regions:
        return (0, 0, width & ~1, height & ~1)

    top_cut = 0
    bottom_cut = height
    for reg in regions:
        r = reg.clamp(width, height, pad_edge=0)
        center_y = r.y + r.h / 2.0
        if center_y >= height / 2.0:
            bottom_cut = min(bottom_cut, r.y)
        else:
            top_cut = max(top_cut, r.y + r.h)

    crop_y = max(0, top_cut)
    crop_h = max(64, bottom_cut - crop_y)
    crop_w = width & ~1
    crop_h = crop_h & ~1
    if crop_y + crop_h > height:
        crop_h = (height - crop_y) & ~1
    return (0, crop_y, crop_w, crop_h)


def _build_lama_mask_for_regions(frame: np.ndarray, regions: List[Region], smart_mask: bool = True) -> np.ndarray:
    """
    Build a crisp, generous binary mask specifically for LaMa AI Inpainting.
    For Meta AI template regions, performs per-frame micro-alignment and covers both
    the full spinning 8-petal icon disk and the aligned 'Meta AI' text with clean dilation
    so LaMa leaves ZERO ghosting or white halo!
    """
    H, W = frame.shape[:2]
    mask = np.zeros((H, W), dtype=np.uint8)
    tmpl_base = _load_meta_template()

    generic_regions: List[Region] = []
    for reg in regions:
        if reg.template_match and tmpl_base is not None:
            tx = max(0, min(int(reg.tmpl_x if reg.tmpl_x is not None else reg.x), W - 4))
            ty = max(0, min(int(reg.tmpl_y if reg.tmpl_y is not None else reg.y), H - 4))
            tw = max(16, min(int(reg.tmpl_w if reg.tmpl_w is not None else reg.w), W - tx))
            th = max(8, min(int(reg.tmpl_h if reg.tmpl_h is not None else reg.h), H - ty))

            tmpl_norm = cv2.resize(tmpl_base, (tw, th), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            icon_w = int(round(tw * 0.24))
            txt_tmpl = tmpl_norm[:, icon_w:]
            txt_h, txt_w = txt_tmpl.shape

            # Micro-align text on this frame (±14px)
            search_pad = max(10, int(round(14 * (tw / 165.0))))
            sx0, sy0 = max(0, tx - search_pad), max(0, ty - search_pad)
            sx1, sy1 = min(W, tx + tw + search_pad), min(H, ty + th + search_pad)
            gray_s = cv2.cvtColor(frame[sy0:sy1, sx0:sx1], cv2.COLOR_BGR2GRAY)
            k_sz = max(7, int(round(11 * (tw / 165.0))) | 1)
            tophat_s = cv2.morphologyEx(gray_s, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))).astype(np.float32)

            tx_txt, ty_txt = tx + icon_w, ty
            if tophat_s.shape[0] >= txt_h and tophat_s.shape[1] >= txt_w:
                res = cv2.matchTemplate(tophat_s, txt_tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_v, _, max_loc = cv2.minMaxLoc(res)
                if max_v > 0.18:
                    tx_txt = sx0 + int(max_loc[0])
                    ty_txt = sy0 + int(max_loc[1])

            # Cover spinning 8-petal icon with clean full circle (+6px radius margin)
            ic_cx = tx + int(round(tw * 0.10))
            ic_cy = ty + th // 2
            ic_rad = int(round(th * 0.58)) + max(5, int(round(6 * (tw / 165.0))))
            cv2.circle(mask, (ic_cx, ic_cy), ic_rad, 255, -1)

            # Cover aligned text with slightly dilated strokes (7x7 ellipse) so zero halo remains
            txt_bin = (txt_tmpl > 0.08).astype(np.uint8) * 255
            k_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            txt_bin = cv2.dilate(txt_bin, k_d, iterations=1)
            y_end = min(H, ty_txt + txt_h)
            x_end = min(W, tx_txt + txt_w)
            if ty_txt >= 0 and tx_txt >= 0 and y_end > ty_txt and x_end > tx_txt:
                mask[ty_txt:y_end, tx_txt:x_end] = np.maximum(
                    mask[ty_txt:y_end, tx_txt:x_end], txt_bin[: y_end - ty_txt, : x_end - tx_txt]
                )
        else:
            generic_regions.append(reg)

    if generic_regions:
        # For generic regions with LaMa, a solid slightly-padded box or dilated smart mask works best
        gen_mask = build_inpaint_mask(frame, generic_regions, smart_mask=smart_mask, dilate_px=5)
        mask = np.maximum(mask, gen_mask)

    return mask


def lama_inpaint_frame(frame: np.ndarray, regions: List[Region], smart_mask: bool = True) -> np.ndarray:
    """Inpaint active watermark regions using LaMa ONNX deep learning model."""
    if not regions:
        return frame.copy()
    mask = _build_lama_mask_for_regions(frame, regions, smart_mask=smart_mask)
    if not np.any(mask):
        return frame.copy()
    return lama_inpaint_patch(frame, mask)


def preview_frame(
    video_path: str,
    time_sec: float,
    regions: List[Region],
    mode: str = "inpaint_telea",
    smart_mask: bool = True,
    inpaint_radius: int = 5,
) -> Optional[np.ndarray]:
    """Generate a single processed preview frame at time_sec for instant feedback."""
    frame = get_frame_at_time(video_path, time_sec)
    if frame is None:
        return None
    h, w = frame.shape[:2]
    active = [r for r in regions if r.is_active(time_sec)]
    if not active:
        return frame

    if mode == "crop":
        cx, cy, cw, ch = compute_crop_rect(w, h, active)
        return frame[cy : cy + ch, cx : cx + cw]
    elif mode == "inpaint_lama":
        return lama_inpaint_frame(frame, active, smart_mask=smart_mask)
    elif mode == "inpaint_telea":
        return inpaint_frame(frame, active, method="telea", radius=inpaint_radius, smart_mask=smart_mask)
    elif mode == "inpaint_ns":
        return inpaint_frame(frame, active, method="ns", radius=inpaint_radius, smart_mask=smart_mask)
    else:
        return delogo_frame_preview(frame, active)


def process_video(
    input_path: str,
    output_path: str,
    regions: List[Region],
    mode: str = "inpaint_telea",
    smart_mask: bool = True,
    inpaint_radius: int = 5,
    strip_metadata: bool = True,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> None:
    """Process the full video and save to output_path (supports time-segmented dynamic regions)."""
    info = probe_video(input_path)
    w, h = info["width"], info["height"]
    fps = info["fps"] or 30.0
    total_frames = max(1, info["frame_count"])
    duration = max(0.1, info["duration"])

    if not regions:
        raise ValueError("Chưa chọn vùng watermark nào để xóa.")

    if mode in ("delogo", "crop"):
        if progress_cb:
            progress_cb(5.0, "Đang xử lý video bằng FFmpeg...")

        if mode == "delogo":
            filters = []
            for reg in regions:
                r = reg.clamp(w, h, pad_edge=2)
                flt = f"delogo=x={r.x}:y={r.y}:w={r.w}:h={r.h}:show=0"
                if r.start_t is not None and r.end_t is not None:
                    flt += f":enable='between(t,{r.start_t:.2f},{r.end_t:.2f})'"
                filters.append(flt)
            vf = ",".join(filters)
        else:
            cx, cy, cw, ch = compute_crop_rect(w, h, regions)
            vf = f"crop={cw}:{ch}:{cx}:{cy}"

        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            input_path,
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
        ]
        if strip_metadata:
            cmd += ["-map_metadata", "-1"]
        cmd += ["-progress", "pipe:1", "-nostats", output_path]

        with tempfile.TemporaryFile(mode="w+b") as err_file:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=err_file,
                text=True,
                encoding="utf-8",
                errors="replace",
                **subprocess_no_window_kwargs(),
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if line.startswith("out_time_us="):
                    try:
                        us = int(line.split("=", 1)[1])
                        pct = min(98.0, max(5.0, (us / 1_000_000.0) / duration * 95.0 + 3.0))
                        if progress_cb:
                            progress_cb(round(pct, 1), "Đang xử lý video bằng FFmpeg...")
                    except ValueError:
                        pass
            proc.wait()
            if proc.returncode != 0:
                err_file.seek(0)
                stderr = err_file.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"FFmpeg lỗi: {stderr[-600:]}")
        if progress_cb:
            progress_cb(100.0, "Hoàn tất!")
        return

    # Frame-by-frame Inpainting (Fast Keyframe AI LaMa ONNX or OpenCV Telea/NS)
    use_lama = mode == "inpaint_lama"
    method = "ns" if mode == "inpaint_ns" else "telea"
    lama_session = None
    if use_lama:
        ensure_lama_model(progress_cb=progress_cb)
        lama_session = FastLamaVideoSession(post_warp_thresh=9.5, max_keyframe_gap=24)
        if progress_cb:
            progress_cb(3.0, "Đang khởi tạo AI LaMa Fast (Keyframe + Optical Flow)...")
    elif progress_cb:
        progress_cb(2.0, f"Đang khởi tạo bộ xử lý Smart Inpaint ({method.upper()})...")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Không thể mở file video đầu vào.")

    ffmpeg_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps}",
        "-i",
        "pipe:0",
    ]
    if info["has_audio"]:
        ffmpeg_cmd += ["-i", input_path, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
    else:
        ffmpeg_cmd += ["-map", "0:v:0"]

    ffmpeg_cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    if strip_metadata:
        ffmpeg_cmd += ["-map_metadata", "-1"]
    ffmpeg_cmd += [output_path]

    with tempfile.TemporaryFile(mode="w+b") as err_file:
        proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=err_file,
            **subprocess_no_window_kwargs(),
        )
        assert proc.stdin is not None

        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = frame_idx / fps
                active = [r for r in regions if r.is_active(t)]
                if active:
                    if use_lama and lama_session is not None:
                        mask_u8 = _build_lama_mask_for_regions(frame, active, smart_mask=smart_mask)
                        cleaned = lama_session.process_frame(frame, mask_u8)
                    else:
                        cleaned = inpaint_frame(
                            frame,
                            active,
                            method=method,
                            radius=inpaint_radius,
                            smart_mask=smart_mask,
                        )
                else:
                    cleaned = frame
                proc.stdin.write(cleaned.tobytes())
                frame_idx += 1
                step_log = 3 if use_lama else 5
                if progress_cb and (frame_idx % step_log == 0 or frame_idx == total_frames):
                    pct = min(96.0, 3.0 + (frame_idx / total_frames) * 93.0)
                    if use_lama and lama_session is not None:
                        progress_cb(
                            round(pct, 1),
                            f"AI LaMa Fast: khung {frame_idx}/{total_frames} (AI: {lama_session.keyframes_run}, Flow: {lama_session.frames_warped})",
                        )
                    else:
                        progress_cb(round(pct, 1), f"Đang xóa bằng Smart Inpaint: khung hình {frame_idx}/{total_frames}...")
        finally:
            cap.release()
            try:
                proc.stdin.close()
            except Exception:
                pass

        proc.wait()
        if proc.returncode != 0:
            err_file.seek(0)
            err_text = err_file.read().decode("utf-8", errors="replace")[-600:]
            raise RuntimeError(f"FFmpeg encode lỗi: {err_text}")

    if progress_cb:
        progress_cb(100.0, "Hoàn tất!")
