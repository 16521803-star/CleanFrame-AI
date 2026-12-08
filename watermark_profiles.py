from typing import Dict, List, Tuple

import cv2
import numpy as np

# Supported watermark detection profiles
WATERMARK_PROFILES = [
    {"id": "auto", "name": "✨ Tự động tất cả (Meta AI / Gemini / Sora / Kling / Runway / Veo)"},
    {"id": "meta_ai", "name": "Meta AI (Logo động nhảy vị trí)"},
    {"id": "veo", "name": "Google Gemini / Veo (Ngôi sao ✦ góc dưới phải)"},
    {"id": "sora", "name": "Sora — OpenAI (Logo động / bán trong suốt)"},
    {"id": "kling", "name": "Kling AI (Logo góc dưới phải / trên trái)"},
    {"id": "runway", "name": "Runway (Logo góc dưới phải)"},
    {"id": "subtitle", "name": "Chữ / Phụ đề tĩnh (Hardcoded Subtitles)"},
]


def _clamp_box(x: int, y: int, w: int, h: int, W: int, H: int, pad_edge: int = 2) -> Tuple[int, int, int, int]:
    x = max(pad_edge, min(int(round(x)), W - 8))
    y = max(pad_edge, min(int(round(y)), H - 8))
    w = max(8, min(int(round(w)), W - x - pad_edge))
    h = max(8, min(int(round(h)), H - y - pad_edge))
    return x, y, w, h


def _white_tophat_gray(frame: np.ndarray, ksize: int = 11) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)


def detect_dynamic_bright_logo(
    video_path: str,
    sensitivity: float = 0.55,
    label_prefix: str = "Sora",
) -> List[Dict]:
    """
    Detect dynamic/jumping semi-transparent white logos (e.g. Sora cloud+text watermark)
    that stay at a position for ~1.5-5s and then jump to another corner/edge.
    Works by dividing the video into short temporal windows (1.5s) and finding
    persistent bright top-hat clusters inside each window!
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total > 0 else 0.0
    if W == 0 or H == 0 or total < 4:
        cap.release()
        return []

    k_sz = max(7, int(round(13 * (min(W, H) / 720.0))) | 1)
    sens = max(0.1, min(0.95, float(sensitivity)))

    # Sample ~1 frame every 0.25s
    step = max(1, int(round(fps * 0.25)))
    samples: List[Tuple[float, np.ndarray]] = []
    idx = 0
    while True:
        ok, f = cap.read()
        if not ok or f is None:
            break
        if idx % step == 0:
            samples.append((idx / fps, _white_tophat_gray(f, k_sz).astype(np.float32)))
        idx += 1
    cap.release()

    if len(samples) < 4:
        return []

    # Sliding window of 5 samples (~1.25s) to detect locally persistent bright logos
    win = min(5, len(samples))
    hits: List[Tuple[float, int, int, int, int, float]] = []

    kx = max(11, int(round(W * 0.028)))
    ky = max(5, int(round(H * 0.014)))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))

    # Ignore dead-center 40% where main subjects usually live; watermarks sit in outer margins/thirds
    margin_mask = np.ones((H, W), dtype=np.uint8)
    margin_mask[int(H * 0.28) : int(H * 0.72), int(W * 0.25) : int(W * 0.75)] = 0

    for i in range(0, len(samples) - win + 1, 2):
        t_mid = samples[i + win // 2][0]
        stack = np.stack([s[1] for s in samples[i : i + win]], axis=0)
        pers = np.percentile(stack, 25, axis=0) * margin_mask

        thresh = max(14.0, 34.0 - sens * 20.0, float(np.percentile(pers, 98.5)))
        bw = (pers >= thresh).astype(np.uint8) * 255
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)
        merged = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)

        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
        best = None
        for c in range(1, n_lbl):
            bx, by = int(stats[c, cv2.CC_STAT_LEFT]), int(stats[c, cv2.CC_STAT_TOP])
            bw_b, bh_b = int(stats[c, cv2.CC_STAT_WIDTH]), int(stats[c, cv2.CC_STAT_HEIGHT])
            if bw_b < max(36, int(W * 0.05)) or bh_b < max(14, int(H * 0.015)):
                continue
            if bw_b > int(W * 0.35) or bh_b > int(H * 0.14):
                continue
            asp = bw_b / max(1.0, float(bh_b))
            if asp < 1.2 or asp > 7.5:
                continue
            roi_bw = bw[by : by + bh_b, bx : bx + bw_b]
            density = float(np.count_nonzero(roi_bw)) / max(1, bw_b * bh_b)
            if density < 0.08:
                continue
            strength = float(np.mean(pers[by : by + bh_b, bx : bx + bw_b][roi_bw > 0]))
            score = (strength / 45.0) * min(1.4, density * 5.0)
            if best is None or score > best[-1]:
                best = (t_mid, bx, by, bw_b, bh_b, score)

        if best and best[-1] > (0.55 - sens * 0.25):
            hits.append(best)

    if not hits:
        return []

    # Group nearby hits into time segments
    pos_tol = max(24, int(min(W, H) * 0.05))
    segs: List[Dict] = []
    for t, bx, by, bw_b, bh_b, sc in hits:
        if (
            segs
            and abs(bx - segs[-1]["mx"]) <= pos_tol
            and abs(by - segs[-1]["my"]) <= pos_tol
            and (t - segs[-1]["end_t"]) <= 1.6
        ):
            s = segs[-1]
            s["xs"].append(bx)
            s["ys"].append(by)
            s["ws"].append(bw_b)
            s["hs"].append(bh_b)
            s["scores"].append(sc)
            s["end_t"] = t
            s["mx"] = int(np.median(s["xs"]))
            s["my"] = int(np.median(s["ys"]))
        else:
            segs.append(
                {
                    "start_t": t,
                    "end_t": t,
                    "xs": [bx],
                    "ys": [by],
                    "ws": [bw_b],
                    "hs": [bh_b],
                    "scores": [sc],
                    "mx": bx,
                    "my": by,
                }
            )

    results = []
    for i, s in enumerate(segs):
        st = max(0.0, s["start_t"] - 0.75)
        et = min(duration, s["end_t"] + 0.75)
        if i == 0 and st < 1.0:
            st = 0.0
        if i == len(segs) - 1 and (duration - et) < 1.0:
            et = duration
        if i > 0 and st < results[-1]["end_t"]:
            mid = round((segs[i - 1]["end_t"] + s["start_t"]) / 2.0, 2)
            results[-1]["end_t"] = mid
            st = mid

        mw = int(np.percentile(s["ws"], 80))
        mh = int(np.percentile(s["hs"], 80))
        pad_x, pad_y = max(8, int(mw * 0.12)), max(6, int(mh * 0.22))
        cx, cy, cw, ch = _clamp_box(s["mx"] - pad_x, s["my"] - pad_y, mw + 2 * pad_x, mh + 2 * pad_y, W, H)
        conf = round(min(0.95, max(0.35, float(np.max(s["scores"])) / 1.5)), 2)
        results.append(
            {
                "x": cx,
                "y": cy,
                "w": cw,
                "h": ch,
                "start_t": round(st, 2),
                "end_t": round(et, 2),
                "confidence": conf,
                "label": f"{label_prefix} ({st:.1f}s–{et:.1f}s)",
                "template_match": False,
            }
        )

    return results


def detect_static_subtitles(
    video_path: str,
    sensitivity: float = 0.55,
) -> List[Dict]:
    """
    Detect hardcoded subtitle / caption text bands in the lower-third or upper-third
    of the video by aggregating horizontal high-contrast text strokes across frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if W == 0 or H == 0:
        cap.release()
        return []

    indices = np.linspace(int(total * 0.08), max(0, int(total * 0.92)), min(14, max(1, total)), dtype=int)
    text_maps = []
    k_sz = max(7, int(round(13 * (min(W, H) / 720.0))) | 1)
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        if not ok or f is None:
            continue
        th = _white_tophat_gray(f, k_sz).astype(np.float32)
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edges = cv2.magnitude(gx, gy)
        # Subtitle text has both bright top-hat strokes AND strong edges
        text_maps.append(np.minimum(th * 1.5, edges))
    cap.release()

    if not text_maps:
        return []

    # Subtitles change text over time but stay in the same horizontal band -> use 65th percentile!
    agg = np.percentile(np.stack(text_maps, axis=0), 65, axis=0)
    sens = max(0.1, min(0.95, float(sensitivity)))

    zones = [
        ("Phụ đề / Chữ (Dưới)", int(W * 0.05), int(H * 0.72), int(W * 0.95), int(H * 0.97)),
        ("Chữ tĩnh (Trên)", int(W * 0.05), int(H * 0.03), int(W * 0.95), int(H * 0.24)),
    ]

    results = []
    kx = max(21, int(W * 0.06))
    ky = max(7, int(H * 0.015))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))

    for label, x0, y0, x1, y1 in zones:
        roi = agg[y0:y1, x0:x1]
        thresh = max(24.0, 58.0 - sens * 32.0, float(np.percentile(roi, 92)))
        bw = (roi >= thresh).astype(np.uint8) * 255
        merged = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

        best = None
        for i in range(1, n_lbl):
            bx, by = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            bw_b, bh_b = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            if bw_b < int(W * 0.18) or bh_b < max(16, int(H * 0.02)):
                continue
            if bh_b > int(H * 0.18):
                continue
            area_score = bw_b * bh_b
            if best is None or area_score > best[0]:
                best = (area_score, x0 + bx, y0 + by, bw_b, bh_b)

        if best:
            _, gx, gy, gw, gh = best
            pad_x, pad_y = max(12, int(W * 0.02)), max(8, int(H * 0.01))
            cx, cy, cw, ch = _clamp_box(gx - pad_x, gy - pad_y, gw + 2 * pad_x, gh + 2 * pad_y, W, H)
            results.append(
                {
                    "x": cx,
                    "y": cy,
                    "w": cw,
                    "h": ch,
                    "confidence": 0.78,
                    "label": label,
                    "template_match": False,
                }
            )
            break  # Prefer lower-third subtitles first

    return results


def get_platform_preset_box(profile: str, width: int, height: int) -> Dict:
    """Return a sensible default bounding box preset for a specific AI video platform."""
    is_landscape = width > height
    if profile == "kling":
        bw = int(width * (0.16 if is_landscape else 0.28))
        bh = int(height * (0.075 if is_landscape else 0.05))
        x, y, w, h = _clamp_box(width - bw - int(width * 0.025), height - bh - int(height * 0.025), bw, bh, width, height)
        return {"x": x, "y": y, "w": w, "h": h, "label": "Kling AI (Dưới phải)"}
    elif profile == "runway":
        bw = int(width * (0.15 if is_landscape else 0.25))
        bh = int(height * (0.07 if is_landscape else 0.048))
        x, y, w, h = _clamp_box(width - bw - int(width * 0.025), height - bh - int(height * 0.025), bw, bh, width, height)
        return {"x": x, "y": y, "w": w, "h": h, "label": "Runway (Dưới phải)"}
    elif profile == "veo":
        bw = int(width * (0.11 if is_landscape else 0.18))
        bh = int(height * (0.065 if is_landscape else 0.042))
        x, y, w, h = _clamp_box(width - bw - int(width * 0.025), height - bh - int(height * 0.025), bw, bh, width, height)
        return {"x": x, "y": y, "w": w, "h": h, "label": "Google Veo (Dưới phải)"}
    elif profile == "sora":
        bw = int(width * (0.14 if is_landscape else 0.24))
        bh = int(height * (0.07 if is_landscape else 0.05))
        x, y, w, h = _clamp_box(int(width * 0.03), int(height * 0.04), bw, bh, width, height)
        return {"x": x, "y": y, "w": w, "h": h, "label": "Sora (Mẫu góc)"}
    elif profile == "subtitle":
        bw = int(width * 0.84)
        bh = int(height * 0.10)
        x, y, w, h = _clamp_box(int(width * 0.08), int(height * 0.82), bw, bh, width, height)
        return {"x": x, "y": y, "w": w, "h": h, "label": "Phụ đề tĩnh (Dưới)"}
    else:
        bw = int(width * (0.16 if is_landscape else 0.27))
        bh = int(height * (0.09 if is_landscape else 0.06))
        x, y, w, h = _clamp_box(width - bw - int(width * 0.025), height - bh - int(height * 0.025), bw, bh, width, height)
        return {"x": x, "y": y, "w": w, "h": h, "label": "Meta AI (Góc dưới phải)"}
