import os
import threading
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from paths import find_bundled_model, get_models_dir

MODELS_DIR = get_models_dir()
LAMA_MODEL_PATH = MODELS_DIR / "lama_fp32.onnx"
LAMA_MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"

_SESSION = None
_SESSION_LOCK = threading.Lock()
_DOWNLOAD_STATE = {
    "downloading": False,
    "progress": 0.0,
    "error": None,
}


def _resolve_lama_path() -> Optional[Path]:
    bundled = find_bundled_model("lama_fp32.onnx")
    if bundled is not None:
        return bundled
    if LAMA_MODEL_PATH.exists() and LAMA_MODEL_PATH.stat().st_size > 50_000_000:
        return LAMA_MODEL_PATH
    return None


def is_lama_ready() -> bool:
    return _resolve_lama_path() is not None


def get_lama_status() -> dict:
    resolved = _resolve_lama_path()
    ready = resolved is not None
    size_mb = round(resolved.stat().st_size / (1024 * 1024), 1) if resolved is not None else 0.0
    return {
        "ready": ready,
        "downloading": _DOWNLOAD_STATE["downloading"],
        "progress": _DOWNLOAD_STATE["progress"],
        "error": _DOWNLOAD_STATE["error"],
        "size_mb": size_mb,
        "path": str(resolved or LAMA_MODEL_PATH),
    }


def ensure_lama_model(progress_cb: Optional[Callable[[float, str], None]] = None) -> Path:
    resolved = _resolve_lama_path()
    if resolved is not None:
        return resolved

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = MODELS_DIR / "lama_fp32.onnx.part"

    _DOWNLOAD_STATE["downloading"] = True
    _DOWNLOAD_STATE["progress"] = 0.0
    _DOWNLOAD_STATE["error"] = None

    try:
        if progress_cb:
            progress_cb(1.0, "Đang tải model AI LaMa ONNX (~198MB, chỉ tải 1 lần)...")

        def _reporthook(block_num, block_size, total_size):
            if total_size > 0:
                pct = min(99.0, (block_num * block_size) / total_size * 100.0)
                _DOWNLOAD_STATE["progress"] = round(pct, 1)
                if progress_cb:
                    progress_cb(round(pct * 0.15, 1), f"Đang tải model AI LaMa ({pct:.0f}%)...")

        urllib.request.urlretrieve(LAMA_MODEL_URL, str(tmp_path), reporthook=_reporthook)
        if tmp_path.exists() and tmp_path.stat().st_size > 50_000_000:
            os.replace(tmp_path, LAMA_MODEL_PATH)
            _DOWNLOAD_STATE["progress"] = 100.0
        else:
            raise RuntimeError("File model tải về bị thiếu dung lượng.")
        return LAMA_MODEL_PATH
    except Exception as e:
        _DOWNLOAD_STATE["error"] = str(e)
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Không thể tải model AI LaMa: {e}")
    finally:
        _DOWNLOAD_STATE["downloading"] = False


def _get_session():
    global _SESSION
    if _SESSION is not None:
        return _SESSION
    with _SESSION_LOCK:
        if _SESSION is not None:
            return _SESSION
        model_path = _resolve_lama_path() or ensure_lama_model()
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu_count = os.cpu_count() or 4
        opts.intra_op_num_threads = max(2, min(8, cpu_count))
        opts.inter_op_num_threads = 1
        _SESSION = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        return _SESSION


def lama_inpaint_patch(frame_bgr: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """
    Run LaMa ONNX (512x512) on a smart local crop centered around the mask so native
    video resolution & texture sharpness are preserved while running fast on CPU.
    """
    if not np.any(mask_u8):
        return frame_bgr

    sess = _get_session()
    H, W = frame_bgr.shape[:2]

    ys, xs = np.where(mask_u8 > 0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    mh, mw = y1 - y0, x1 - x0
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2

    need = max(mw, mh)
    crop_sz = int(max(256, min(512, max(need * 2.2, need + 120))))
    if need > 440:
        crop_sz = min(max(W, H), int(need * 1.35))
    half = crop_sz // 2

    rx0, ry0 = cx - half, cy - half
    rx1, ry1 = rx0 + crop_sz, ry0 + crop_sz

    pad_l = max(0, -rx0)
    pad_t = max(0, -ry0)
    pad_r = max(0, rx1 - W)
    pad_b = max(0, ry1 - H)

    sx0, sy0 = max(0, rx0), max(0, ry0)
    sx1, sy1 = min(W, rx1), min(H, ry1)

    crop_img = frame_bgr[sy0:sy1, sx0:sx1]
    crop_msk = mask_u8[sy0:sy1, sx0:sx1]

    if pad_l or pad_t or pad_r or pad_b:
        crop_img = cv2.copyMakeBorder(crop_img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
        crop_msk = cv2.copyMakeBorder(crop_msk, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0)

    ch, cw = crop_img.shape[:2]
    img_512 = cv2.resize(crop_img, (512, 512), interpolation=cv2.INTER_LINEAR)
    msk_512 = cv2.resize(crop_msk, (512, 512), interpolation=cv2.INTER_NEAREST)

    rgb = cv2.cvtColor(img_512, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
    msk_tensor = (msk_512 > 127).astype(np.float32)[None, None, ...]

    in_names = [inp.name for inp in sess.get_inputs()]
    out_names = [out.name for out in sess.get_outputs()]
    feed = {in_names[0]: img_tensor, in_names[1]: msk_tensor}

    pred = sess.run(out_names, feed)[0]
    pred = np.transpose(pred[0], (1, 2, 0))
    if float(pred.max()) <= 1.5:
        pred = pred * 255.0
    pred_bgr_512 = cv2.cvtColor(np.clip(pred, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    pred_crop = cv2.resize(pred_bgr_512, (cw, ch), interpolation=cv2.INTER_LINEAR)
    if pad_l or pad_t or pad_r or pad_b:
        pred_crop = pred_crop[pad_t : ch - pad_b, pad_l : cw - pad_r]

    orig_roi = frame_bgr[sy0:sy1, sx0:sx1].astype(np.float32)
    mask_roi = mask_u8[sy0:sy1, sx0:sx1].astype(np.float32) / 255.0
    alpha = cv2.GaussianBlur(mask_roi, (7, 7), 0)
    alpha = np.clip(alpha * 1.15, 0.0, 1.0)[..., None]

    blended = pred_crop.astype(np.float32) * alpha + orig_roi * (1.0 - alpha)
    out = frame_bgr.copy()
    out[sy0:sy1, sx0:sx1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


class FastLamaVideoSession:
    """
    Ultra-fast AI LaMa video cleaner using Optical-Flow-First + Post-Warp Residual Keyframes:
    - Computes ultra-fast DIS Optical Flow (~1.5ms) FIRST, warps the previous AI LaMa keyframe
      to match camera pan/zoom/character motion, and measures residual error AFTER warping.
    - Only invokes full AI LaMa ONNX when genuinely new content appears (high post-warp residual)
      or once every ~1 second (max_keyframe_gap=24), cutting a 10s 24fps video down to ~10-14 AI calls (~25-40s total on CPU!).
    """

    def __init__(self, post_warp_thresh: float = 9.5, max_keyframe_gap: int = 24):
        self.post_warp_thresh = post_warp_thresh
        self.max_keyframe_gap = max_keyframe_gap
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

        self._prev_roi_box = None  # (x0, y0, x1, y1)
        self._prev_clean_patch = None  # BGR uint8 (from last AI keyframe)
        self._prev_gray_patch = None  # Gray uint8 (from last AI keyframe)
        self._frames_since_key = 0
        self.keyframes_run = 0
        self.frames_warped = 0

    def process_frame(self, frame_bgr: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        if not np.any(mask_u8):
            self._prev_roi_box = None
            return frame_bgr

        H, W = frame_bgr.shape[:2]
        ys, xs = np.where(mask_u8 > 0)
        pad = 44
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(W, int(xs.max()) + 1 + pad)
        y1 = min(H, int(ys.max()) + 1 + pad)

        # Try warping from previous AI keyframe first (only ~1.5ms!)
        if (
            self._prev_roi_box is not None
            and self._prev_clean_patch is not None
            and self._frames_since_key < self.max_keyframe_gap
        ):
            px0, py0, px1, py1 = self._prev_roi_box
            if (
                abs(x0 - px0) <= 22
                and abs(y0 - py0) <= 22
                and abs(x1 - px1) <= 22
                and abs(y1 - py1) <= 22
            ):
                aligned_cur = frame_bgr[py0:py1, px0:px1]
                aligned_mask = mask_u8[py0:py1, px0:px1]
                aligned_gray = cv2.cvtColor(aligned_cur, cv2.COLOR_BGR2GRAY)
                ring = aligned_mask == 0

                if np.any(ring):
                    raw_mad = float(
                        np.mean(np.abs(aligned_gray[ring].astype(np.float32) - self._prev_gray_patch[ring].astype(np.float32)))
                    )
                    if raw_mad < 1.8:
                        warped = self._prev_clean_patch
                        post_mad = raw_mad
                    else:
                        flow = self.dis.calc(aligned_gray, self._prev_gray_patch, None)
                        fh, fw = aligned_gray.shape[:2]
                        grid_x, grid_y = np.meshgrid(np.arange(fw, dtype=np.float32), np.arange(fh, dtype=np.float32))
                        warped = cv2.remap(
                            self._prev_clean_patch,
                            grid_x + flow[..., 0],
                            grid_y + flow[..., 1],
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                        warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
                        post_mad = float(
                            np.mean(np.abs(aligned_gray[ring].astype(np.float32) - warped_gray[ring].astype(np.float32)))
                        )

                    if post_mad < self.post_warp_thresh:
                        self._frames_since_key += 1
                        self.frames_warped += 1

                        # Subtle color/brightness gain match on immediate unmasked border ring
                        k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                        border_ring = (cv2.dilate(aligned_mask, k_ring, iterations=1) > 0) & (aligned_mask == 0)
                        warped_f = warped.astype(np.float32)
                        if np.count_nonzero(border_ring) > 30:
                            diff_mean = np.mean(aligned_cur[border_ring].astype(np.float32) - warped_f[border_ring], axis=0)
                            diff_mean = np.clip(diff_mean, -22.0, 22.0)
                            warped_f = np.clip(warped_f + diff_mean[None, None, :], 0, 255)

                        alpha = cv2.GaussianBlur(aligned_mask.astype(np.float32) / 255.0, (7, 7), 0)
                        alpha = np.clip(alpha * 1.15, 0.0, 1.0)[..., None]
                        blended = warped_f * alpha + aligned_cur.astype(np.float32) * (1.0 - alpha)

                        out = frame_bgr.copy()
                        out[py0:py1, px0:px1] = np.clip(blended, 0, 255).astype(np.uint8)
                        return out

        # Run full AI LaMa ONNX on this keyframe
        cleaned = lama_inpaint_patch(frame_bgr, mask_u8)
        self._prev_roi_box = (x0, y0, x1, y1)
        self._prev_clean_patch = cleaned[y0:y1, x0:x1].copy()
        self._prev_gray_patch = cv2.cvtColor(self._prev_clean_patch, cv2.COLOR_BGR2GRAY)
        self._frames_since_key = 0
        self.keyframes_run += 1
        return cleaned
