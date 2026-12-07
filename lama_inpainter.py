import os
import threading
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
LAMA_MODEL_PATH = MODELS_DIR / "lama_fp32.onnx"
LAMA_MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"

_SESSION = None
_SESSION_LOCK = threading.Lock()
_DOWNLOAD_STATE = {
    "downloading": False,
    "progress": 0.0,
    "error": None,
}


def is_lama_ready() -> bool:
    return LAMA_MODEL_PATH.exists() and LAMA_MODEL_PATH.stat().st_size > 50_000_000


def get_lama_status() -> dict:
    ready = is_lama_ready()
    size_mb = round(LAMA_MODEL_PATH.stat().st_size / (1024 * 1024), 1) if LAMA_MODEL_PATH.exists() else 0.0
    return {
        "ready": ready,
        "downloading": _DOWNLOAD_STATE["downloading"],
        "progress": _DOWNLOAD_STATE["progress"],
        "error": _DOWNLOAD_STATE["error"],
        "size_mb": size_mb,
        "path": str(LAMA_MODEL_PATH),
    }


def ensure_lama_model(progress_cb: Optional[Callable[[float, str], None]] = None) -> Path:
    if is_lama_ready():
        return LAMA_MODEL_PATH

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
        if not is_lama_ready():
            ensure_lama_model()
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu_count = os.cpu_count() or 4
        opts.intra_op_num_threads = max(2, min(8, cpu_count))
        opts.inter_op_num_threads = 1
        _SESSION = ort.InferenceSession(
            str(LAMA_MODEL_PATH),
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

    # Choose square crop with generous context around the watermark (min 256, max 512 unless mask > 440)
    need = max(mw, mh)
    crop_sz = int(max(256, min(512, max(need * 2.2, need + 120))))
    if need > 440:
        crop_sz = min(max(W, H), int(need * 1.35))
    half = crop_sz // 2

    # Compute crop bounds with reflect padding if near image borders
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
    # Resize to fixed 512x512 expected by lama_fp32.onnx
    img_512 = cv2.resize(crop_img, (512, 512), interpolation=cv2.INTER_LINEAR)
    msk_512 = cv2.resize(crop_msk, (512, 512), interpolation=cv2.INTER_NEAREST)

    # BGR -> RGB, [1, 3, 512, 512] float32 in [0, 1]
    rgb = cv2.cvtColor(img_512, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
    msk_tensor = (msk_512 > 127).astype(np.float32)[None, None, ...]

    in_names = [inp.name for inp in sess.get_inputs()]
    out_names = [out.name for out in sess.get_outputs()]
    feed = {in_names[0]: img_tensor, in_names[1]: msk_tensor}

    pred = sess.run(out_names, feed)[0]  # [1, 3, 512, 512]
    pred = np.transpose(pred[0], (1, 2, 0))  # [512, 512, 3] RGB
    if float(pred.max()) <= 1.5:
        pred = pred * 255.0
    pred_bgr_512 = cv2.cvtColor(np.clip(pred, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    # Resize back to original crop size and remove border padding
    pred_crop = cv2.resize(pred_bgr_512, (cw, ch), interpolation=cv2.INTER_LINEAR)
    if pad_l or pad_t or pad_r or pad_b:
        pred_crop = pred_crop[pad_t : ch - pad_b, pad_l : cw - pad_r]

    # Soft feathered blend ONLY over the masked region so outside pixels remain 100% original
    orig_roi = frame_bgr[sy0:sy1, sx0:sx1].astype(np.float32)
    mask_roi = mask_u8[sy0:sy1, sx0:sx1].astype(np.float32) / 255.0
    alpha = cv2.GaussianBlur(mask_roi, (7, 7), 0)
    alpha = np.clip(alpha * 1.15, 0.0, 1.0)[..., None]

    blended = pred_crop.astype(np.float32) * alpha + orig_roi * (1.0 - alpha)
    out = frame_bgr.copy()
    out[sy0:sy1, sx0:sx1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out
