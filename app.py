import io
import os
import shutil
import socket
import subprocess
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote

import cv2
import qrcode
import qrcode.image.svg
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from lama_inpainter import get_lama_status
from paths import configure_ffmpeg_path, get_bundle_dir, get_data_dir
from processor import (
    Region,
    auto_detect_watermark,
    get_frame_at_time,
    preview_frame,
    probe_video,
    process_video,
)
from watermark_profiles import WATERMARK_PROFILES, get_platform_preset_box

configure_ffmpeg_path()

BUNDLE_DIR = get_bundle_dir()
DATA_DIR = get_data_dir()
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
BATCH_OUTPUT_DIR = DATA_DIR / "batch_outputs"
STATIC_DIR = BUNDLE_DIR / "static"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BATCH_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="CleanFrame-AI", version="1.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory registries for uploaded videos, single jobs, batch jobs, and LAN shared folders
VIDEOS: Dict[str, Dict] = {}
JOBS: Dict[str, Dict] = {}
BATCHES: Dict[str, Dict] = {}
SHARED_DIRS: Dict[str, Path] = {}


def _get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


class RegionModel(BaseModel):
    x: int
    y: int
    w: int
    h: int
    start_t: Optional[float] = None
    end_t: Optional[float] = None
    template_match: bool = False
    tmpl_x: Optional[int] = None
    tmpl_y: Optional[int] = None
    tmpl_w: Optional[int] = None
    tmpl_h: Optional[int] = None


def _to_regions(models: List[RegionModel]) -> List[Region]:
    return [
        Region(
            x=r.x,
            y=r.y,
            w=r.w,
            h=r.h,
            start_t=r.start_t,
            end_t=r.end_t,
            template_match=r.template_match,
            tmpl_x=r.tmpl_x,
            tmpl_y=r.tmpl_y,
            tmpl_w=r.tmpl_w,
            tmpl_h=r.tmpl_h,
        )
        for r in models
    ]


class DetectRequest(BaseModel):
    sensitivity: float = Field(default=0.55, ge=0.1, le=0.95)
    corner_only: bool = True
    profile: str = "auto"


class PreviewRequest(BaseModel):
    time_sec: float = 0.0
    regions: List[RegionModel]
    mode: str = "inpaint_telea"
    smart_mask: bool = True
    inpaint_radius: int = Field(default=4, ge=2, le=15)


class ProcessRequest(BaseModel):
    regions: List[RegionModel]
    mode: str = "inpaint_telea"  # inpaint_lama | inpaint_telea | inpaint_ns | delogo | crop
    smart_mask: bool = True
    inpaint_radius: int = Field(default=4, ge=2, le=15)
    strip_metadata: bool = True


def _get_video_entry(video_id: str) -> Dict:
    entry = VIDEOS.get(video_id)
    if not entry or not os.path.exists(entry["path"]):
        raise HTTPException(status_code=404, detail="Không tìm thấy video. Vui lòng tải lên lại.")
    return entry


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>UI chưa sẵn sàng</h1>", status_code=500)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/api/upload")
async def upload_video(
    file: UploadFile = File(...),
    auto_detect: bool = Query(default=True),
):
    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}:
        ext = ".mp4"

    video_id = uuid.uuid4().hex[:12]
    safe_stem = "".join(c for c in Path(file.filename or "video").stem if c.isalnum() or c in ("-", "_", " "))[:50].strip() or "video"
    save_path = UPLOAD_DIR / f"{video_id}{ext}"

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    info = probe_video(str(save_path))
    if info["width"] == 0 or info["height"] == 0:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="File không phải video hợp lệ hoặc không thể đọc được.")

    detected = []
    if auto_detect:
        try:
            detected = auto_detect_watermark(str(save_path), sensitivity=0.55, corner_only=True)
        except Exception:
            detected = []

    VIDEOS[video_id] = {
        "id": video_id,
        "filename": file.filename or f"{safe_stem}{ext}",
        "stem": safe_stem,
        "path": str(save_path),
        "info": info,
        "created_at": time.time(),
    }

    return {
        "video_id": video_id,
        "filename": VIDEOS[video_id]["filename"],
        "info": info,
        "detected": detected,
    }


@app.get("/api/meta")
def get_app_meta():
    return {
        "profiles": WATERMARK_PROFILES,
        "lama": get_lama_status(),
    }


@app.post("/api/detect/{video_id}")
def detect_watermark(video_id: str, req: DetectRequest):
    entry = _get_video_entry(video_id)
    detected = auto_detect_watermark(
        entry["path"],
        sensitivity=req.sensitivity,
        corner_only=req.corner_only,
        profile=req.profile,
    )
    return {"video_id": video_id, "profile": req.profile, "detected": detected}


@app.get("/api/preset/{video_id}")
def get_preset_box(video_id: str, profile: str = Query(default="meta_ai")):
    entry = _get_video_entry(video_id)
    info = entry["info"]
    return get_platform_preset_box(profile, info["width"], info["height"])


@app.get("/api/frame/{video_id}")
def get_frame(video_id: str, t: float = Query(default=0.0, ge=0.0)):
    entry = _get_video_entry(video_id)
    frame = get_frame_at_time(entry["path"], t)
    if frame is None:
        raise HTTPException(status_code=500, detail="Không thể trích xuất khung hình.")
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Lỗi nén ảnh khung hình.")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/api/preview/{video_id}")
def preview_removal(video_id: str, req: PreviewRequest):
    entry = _get_video_entry(video_id)
    regions = _to_regions(req.regions)
    out_frame = preview_frame(
        entry["path"],
        time_sec=req.time_sec,
        regions=regions,
        mode=req.mode,
        smart_mask=req.smart_mask,
        inpaint_radius=req.inpaint_radius,
    )
    if out_frame is None:
        raise HTTPException(status_code=500, detail="Không thể tạo ảnh xem trước.")
    ok, buf = cv2.imencode(".jpg", out_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise HTTPException(status_code=500, detail="Lỗi nén ảnh xem trước.")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/api/process/{video_id}")
def start_process(video_id: str, req: ProcessRequest):
    entry = _get_video_entry(video_id)
    if not req.regions:
        raise HTTPException(status_code=400, detail="Vui lòng chọn ít nhất 1 vùng watermark.")

    job_id = uuid.uuid4().hex[:12]
    out_name = f"{entry['stem']}_clean_{job_id[:6]}.mp4"
    out_path = OUTPUT_DIR / out_name

    JOBS[job_id] = {
        "job_id": job_id,
        "video_id": video_id,
        "status": "queued",
        "progress": 0.0,
        "message": "Đang xếp hàng xử lý...",
        "output_path": str(out_path),
        "output_name": out_name,
        "error": None,
        "started_at": time.time(),
        "elapsed": 0.0,
    }

    regions = _to_regions(req.regions)

    def _worker():
        JOBS[job_id]["status"] = "processing"

        def _on_progress(pct: float, msg: str):
            JOBS[job_id]["progress"] = pct
            JOBS[job_id]["message"] = msg
            JOBS[job_id]["elapsed"] = round(time.time() - JOBS[job_id]["started_at"], 1)

        try:
            process_video(
                input_path=entry["path"],
                output_path=str(out_path),
                regions=regions,
                mode=req.mode,
                smart_mask=req.smart_mask,
                inpaint_radius=req.inpaint_radius,
                strip_metadata=req.strip_metadata,
                progress_cb=_on_progress,
            )
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["progress"] = 100.0
            JOBS[job_id]["message"] = "Hoàn tất!"
            JOBS[job_id]["elapsed"] = round(time.time() - JOBS[job_id]["started_at"], 1)
        except Exception as e:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(e)
            JOBS[job_id]["message"] = f"Lỗi: {e}"
            JOBS[job_id]["elapsed"] = round(time.time() - JOBS[job_id]["started_at"], 1)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    return {"job_id": job_id, "status": "queued"}


@app.get("/api/status/{job_id}")
def get_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "progress": job["progress"],
        "message": job["message"],
        "error": job["error"],
        "elapsed": job["elapsed"],
        "output_name": job["output_name"],
        "download_url": f"/api/download/{job_id}" if job["status"] == "done" else None,
        "stream_url": f"/api/stream/{job_id}" if job["status"] == "done" else None,
    }


@app.get("/api/stream/{job_id}")
def stream_result(job_id: str):
    job = JOBS.get(job_id)
    if not job or job["status"] != "done" or not os.path.exists(job["output_path"]):
        raise HTTPException(status_code=404, detail="Video kết quả chưa sẵn sàng.")
    return FileResponse(job["output_path"], media_type="video/mp4")


@app.get("/api/download/{job_id}")
def download_result(job_id: str):
    job = JOBS.get(job_id)
    if not job or job["status"] != "done" or not os.path.exists(job["output_path"]):
        raise HTTPException(status_code=404, detail="Video kết quả chưa sẵn sàng.")
    return FileResponse(
        job["output_path"],
        media_type="video/mp4",
        filename=job["output_name"],
    )


# ==================== BATCH PROCESSING & LOCAL FOLDER APIs ====================

class BatchStartRequest(BaseModel):
    video_ids: List[str]
    output_dir: str
    mode: str = "inpaint_telea"
    profile: str = "auto"
    sensitivity: float = Field(default=0.55, ge=0.1, le=0.95)
    smart_mask: bool = True
    inpaint_radius: int = Field(default=4, ge=2, le=15)
    strip_metadata: bool = True
    overwrite: bool = False


class OpenFolderRequest(BaseModel):
    path: str


@app.get("/api/default-output-dir")
def get_default_output_dir():
    return {"path": str(BATCH_OUTPUT_DIR)}


@app.get("/api/browse-folders")
def browse_folders(path: str = Query(default="")):
    """List Windows drives, quick user folders, and subdirectories for an in-browser folder picker."""
    import string

    # Quick shortcuts
    home = Path.home()
    shortcuts = []
    for label, p in [
        ("🏠 Desktop", home / "Desktop"),
        ("🎬 Videos", home / "Videos"),
        ("⬇ Downloads", home / "Downloads"),
        ("📄 Documents", home / "Documents"),
        ("📦 Mặc định (batch_outputs)", BATCH_OUTPUT_DIR),
    ]:
        if p.exists():
            shortcuts.append({"label": label, "path": str(p.resolve())})

    # Available drives on Windows
    drives = []
    if os.name == "nt":
        for letter in string.ascii_uppercase:
            dp = Path(f"{letter}:\\")
            if dp.exists():
                drives.append(str(dp))

    raw = path.strip()
    if not raw:
        current = BATCH_OUTPUT_DIR.resolve()
    else:
        current = Path(raw)
        if not current.exists():
            current = current.parent if current.parent.exists() else BATCH_OUTPUT_DIR.resolve()
        else:
            current = current.resolve()

    subdirs = []
    try:
        for entry in sorted(current.iterdir(), key=lambda x: x.name.lower()):
            if entry.is_dir() and not entry.name.startswith("$") and not entry.name.startswith("."):
                try:
                    # Test readability
                    subdirs.append({"name": entry.name, "path": str(entry)})
                except PermissionError:
                    pass
    except PermissionError:
        pass

    parent = str(current.parent) if current.parent != current else ""
    return {
        "current": str(current),
        "parent": parent,
        "drives": drives,
        "shortcuts": shortcuts,
        "folders": subdirs,
    }


class CreateFolderRequest(BaseModel):
    parent: str
    name: str


@app.post("/api/create-folder")
def create_folder(req: CreateFolderRequest):
    name = req.name.strip().replace("/", "").replace("\\", "")
    if not name or name in (".", ".."):
        raise HTTPException(status_code=400, detail="Tên thư mục không hợp lệ.")
    parent = Path(req.parent.strip())
    if not parent.exists() or not parent.is_dir():
        raise HTTPException(status_code=400, detail="Thư mục cha không tồn tại.")
    new_dir = parent / name
    try:
        new_dir.mkdir(parents=True, exist_ok=True)
        return {"ok": True, "path": str(new_dir.resolve())}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Không thể tạo thư mục: {e}")


@app.post("/api/pick-folder")
def pick_folder():
    """Fallback native dialog (kept for compatibility)."""
    return {"path": ""}


@app.post("/api/open-folder")
def open_folder(req: OpenFolderRequest):
    raw = req.path.strip()
    target = Path(raw) if raw else BATCH_OUTPUT_DIR
    try:
        target.mkdir(parents=True, exist_ok=True)
        resolved = str(target.resolve())
        if os.name == "nt":
            import ctypes

            # SW_SHOWNORMAL = 1 forces Explorer to appear visibly even when server runs in background
            rc = ctypes.windll.shell32.ShellExecuteW(None, "explore", resolved, None, None, 1)
            if rc <= 32:
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                si.wShowWindow = 1  # SW_SHOWNORMAL
                subprocess.Popen(
                    ["explorer.exe", resolved],
                    startupinfo=si,
                    creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
                )
        else:
            subprocess.Popen(["xdg-open", resolved])
        return {"ok": True, "path": resolved}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Không mở được thư mục: {e}")


class LanShareRequest(BaseModel):
    path: str = ""
    single_file: Optional[str] = None


@app.post("/api/lan-share")
def create_lan_share(req: LanShareRequest, request: Request):
    """Create a LAN QR share token for a local output folder (or default outputs folder)."""
    raw = req.path.strip()
    target = Path(raw) if raw else OUTPUT_DIR
    try:
        target.mkdir(parents=True, exist_ok=True)
        resolved = target.resolve()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Thư mục không hợp lệ: {e}")

    # Reuse existing token for the same folder if present
    token = None
    for k, v in SHARED_DIRS.items():
        if v == resolved:
            token = k
            break
    if not token:
        token = uuid.uuid4().hex[:8]
        SHARED_DIRS[token] = resolved

    lan_ip = _get_lan_ip()
    port = request.url.port or 8000
    mobile_url = f"http://{lan_ip}:{port}/m/{token}"

    qr = qrcode.QRCode(border=2, box_size=8)
    qr.add_data(mobile_url)
    qr.make(fit=True)
    img = qr.make_image(image_factory=qrcode.image.svg.SvgPathImage)
    buf = io.BytesIO()
    img.save(buf)
    qr_svg = buf.getvalue().decode("utf-8")

    videos = sorted(
        [p for p in resolved.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    return {
        "token": token,
        "lan_ip": lan_ip,
        "url": mobile_url,
        "folder": str(resolved),
        "file_count": len(videos),
        "qr_svg": qr_svg,
    }


@app.get("/m/{token}", response_class=HTMLResponse)
def mobile_gallery(token: str):
    """Mobile-friendly gallery page for S24 Ultra to preview & download cleaned videos over Wi-Fi."""
    folder = SHARED_DIRS.get(token)
    if not folder or not folder.exists():
        return HTMLResponse(
            "<html><body style='background:#0b0f19;color:#fff;font-family:sans-serif;padding:24px;'>"
            "<h2>Link chia sẻ đã hết hạn hoặc không tồn tại.</h2>"
            "<p>Vui lòng bấm lại nút Quét QR trên máy tính.</p></body></html>",
            status_code=404,
        )

    videos = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    items_html = []
    for p in videos:
        mb = p.stat().st_size / (1024 * 1024)
        enc = quote(p.name)
        items_html.append(
            f"""
            <div class="card">
              <div class="meta">
                <div class="name">{p.name}</div>
                <div class="size">{mb:.1f} MB</div>
              </div>
              <video controls playsinline preload="metadata" src="/m/{token}/stream/{enc}"></video>
              <a class="btn" href="/m/{token}/download/{enc}" download>⬇ Tải video về điện thoại</a>
            </div>
            """
        )

    body_list = (
        "".join(items_html)
        if items_html
        else "<div class='empty'>Chưa có video nào trong thư mục này. Hãy xuất video trên PC rồi tải lại trang.</div>"
    )
    zip_btn = (
        f'<a class="btn btn-zip" href="/m/{token}/zip">📦 Tải tất cả {len(videos)} video (.ZIP)</a>'
        if len(videos) > 1
        else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RemoveTagAI — Tải Video về Điện Thoại</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0b0f19; color: #eef2ff; padding: 16px; }}
    .wrap {{ max-width: 600px; margin: 0 auto; }}
    h1 {{ font-size: 1.25rem; margin-bottom: 4px; }}
    .sub {{ font-size: 0.85rem; color: #94a3b8; margin-bottom: 16px; }}
    .top-actions {{ display: flex; gap: 10px; margin-bottom: 16px; flex-wrap: wrap; }}
    .card {{ background: #131a2a; border: 1px solid #26324d; border-radius: 14px; padding: 14px; margin-bottom: 14px; }}
    .meta {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }}
    .name {{ font-weight: 600; font-size: 0.92rem; word-break: break-word; }}
    .size {{ font-size: 0.78rem; color: #93c5fd; white-space: nowrap; }}
    video {{ width: 100%; max-height: 420px; border-radius: 10px; background: #000; margin-bottom: 10px; }}
    .btn {{ display: block; text-align: center; padding: 11px 14px; border-radius: 10px; background: #10b981; color: #052e16; font-weight: 700; text-decoration: none; font-size: 0.92rem; }}
    .btn-zip {{ background: #3b82f6; color: #fff; flex: 1; }}
    .btn-refresh {{ background: #1b2438; color: #eef2ff; border: 1px solid #26324d; padding: 11px 14px; border-radius: 10px; font-weight: 600; text-decoration: none; }}
    .empty {{ text-align: center; padding: 36px 16px; color: #94a3b8; background: #131a2a; border-radius: 14px; border: 1px solid #26324d; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>📱 RemoveTagAI — Kho Video</h1>
    <div class="sub">Tìm thấy {len(videos)} video đã xóa watermark (tải trực tiếp qua Wi-Fi nội bộ)</div>
    <div class="top-actions">
      {zip_btn}
      <a class="btn-refresh" href="javascript:location.reload()">🔄 Làm mới</a>
    </div>
    {body_list}
  </div>
</body>
</html>"""
    return HTMLResponse(html)


def _resolve_shared_file(token: str, filename: str) -> Path:
    folder = SHARED_DIRS.get(token)
    if not folder or not folder.exists():
        raise HTTPException(status_code=404, detail="Phiên chia sẻ không tồn tại.")
    # Prevent path traversal
    safe_name = Path(filename).name
    target = (folder / safe_name).resolve()
    if target.parent != folder.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file.")
    return target


@app.get("/m/{token}/stream/{filename}")
def mobile_stream(token: str, filename: str):
    target = _resolve_shared_file(token, filename)
    return FileResponse(str(target), media_type="video/mp4")


@app.get("/m/{token}/download/{filename}")
def mobile_download(token: str, filename: str):
    target = _resolve_shared_file(token, filename)
    return FileResponse(str(target), media_type="video/mp4", filename=target.name)


@app.get("/m/{token}/zip")
def mobile_download_zip(token: str):
    folder = SHARED_DIRS.get(token)
    if not folder or not folder.exists():
        raise HTTPException(status_code=404, detail="Phiên chia sẻ không tồn tại.")
    videos = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}]
    if not videos:
        raise HTTPException(status_code=404, detail="Thư mục chưa có video nào.")

    # Store ZIP in memory-efficient temporary file and stream it
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in videos:
            zf.write(p, arcname=p.name)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="RemoveTagAI_Videos.zip"'},
    )


@app.post("/api/batch/upload")
async def batch_upload(files: List[UploadFile] = File(...)):
    """Upload multiple videos quickly (probes metadata only; detection runs during batch)."""
    uploaded = []
    errors = []
    for file in files:
        ext = Path(file.filename or "video.mp4").suffix.lower()
        if ext not in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}:
            ext = ".mp4"

        video_id = uuid.uuid4().hex[:12]
        orig_name = file.filename or f"video_{video_id}{ext}"
        safe_stem = "".join(c for c in Path(orig_name).stem if c.isalnum() or c in ("-", "_", " ", "."))[:80].strip() or f"video_{video_id}"
        save_path = UPLOAD_DIR / f"{video_id}{ext}"

        try:
            with open(save_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            info = probe_video(str(save_path))
            if info["width"] == 0 or info["height"] == 0:
                save_path.unlink(missing_ok=True)
                errors.append({"filename": orig_name, "error": "File không phải video hợp lệ."})
                continue

            VIDEOS[video_id] = {
                "id": video_id,
                "filename": orig_name,
                "stem": safe_stem,
                "path": str(save_path),
                "info": info,
                "created_at": time.time(),
            }
            uploaded.append(
                {
                    "video_id": video_id,
                    "filename": orig_name,
                    "info": info,
                }
            )
        except Exception as e:
            save_path.unlink(missing_ok=True)
            errors.append({"filename": orig_name, "error": str(e)})

    return {"uploaded": uploaded, "errors": errors}


@app.post("/api/batch/start")
def batch_start(req: BatchStartRequest):
    if not req.video_ids:
        raise HTTPException(status_code=400, detail="Chưa có video nào trong danh sách.")

    out_dir_str = req.output_dir.strip()
    if not out_dir_str:
        out_dir = BATCH_OUTPUT_DIR
    else:
        out_dir = Path(out_dir_str)

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Không thể tạo thư mục xuất '{out_dir}': {e}")

    items = []
    for vid in req.video_ids:
        entry = VIDEOS.get(vid)
        if not entry or not os.path.exists(entry["path"]):
            continue
        items.append(
            {
                "video_id": vid,
                "filename": entry["filename"],
                "stem": entry["stem"],
                "input_path": entry["path"],
                "status": "queued",  # queued | detecting | processing | done | skipped | error | cancelled
                "progress": 0.0,
                "message": "Đang chờ...",
                "segments_found": 0,
                "output_file": None,
                "error": None,
            }
        )

    if not items:
        raise HTTPException(status_code=400, detail="Không tìm thấy file video hợp lệ nào để xử lý.")

    batch_id = uuid.uuid4().hex[:12]
    BATCHES[batch_id] = {
        "batch_id": batch_id,
        "status": "processing",  # processing | done | cancelled
        "output_dir": str(out_dir.resolve()),
        "total": len(items),
        "completed": 0,
        "succeeded": 0,
        "skipped": 0,
        "failed": 0,
        "cancelled": False,
        "started_at": time.time(),
        "elapsed": 0.0,
        "items": items,
    }

    def _batch_worker():
        b = BATCHES[batch_id]
        for item in b["items"]:
            if b["cancelled"]:
                item["status"] = "cancelled"
                item["message"] = "Đã hủy"
                continue

            item["status"] = "detecting"
            item["progress"] = 5.0
            item["message"] = "Đang tự động quét watermark..."
            b["elapsed"] = round(time.time() - b["started_at"], 1)

            try:
                detected = auto_detect_watermark(
                    item["input_path"],
                    sensitivity=req.sensitivity,
                    corner_only=True,
                    profile=req.profile,
                )
                item["segments_found"] = len(detected)

                if not detected:
                    item["status"] = "skipped"
                    item["progress"] = 100.0
                    item["message"] = "Không tìm thấy watermark — đã bỏ qua"
                    b["skipped"] += 1
                    b["completed"] += 1
                    b["elapsed"] = round(time.time() - b["started_at"], 1)
                    continue

                if b["cancelled"]:
                    item["status"] = "cancelled"
                    item["message"] = "Đã hủy"
                    continue

                regions = [
                    Region(
                        x=d["x"],
                        y=d["y"],
                        w=d["w"],
                        h=d["h"],
                        start_t=d.get("start_t"),
                        end_t=d.get("end_t"),
                        template_match=d.get("template_match", False),
                        tmpl_x=d.get("tmpl_x"),
                        tmpl_y=d.get("tmpl_y"),
                        tmpl_w=d.get("tmpl_w"),
                        tmpl_h=d.get("tmpl_h"),
                    )
                    for d in detected
                ]

                out_file = out_dir / f"{item['stem']}_clean.mp4"
                if not req.overwrite and out_file.exists():
                    counter = 2
                    while (out_dir / f"{item['stem']}_clean_{counter}.mp4").exists():
                        counter += 1
                    out_file = out_dir / f"{item['stem']}_clean_{counter}.mp4"

                item["status"] = "processing"
                item["progress"] = 12.0
                item["message"] = f"Tìm thấy {len(detected)} đoạn — đang xóa..."

                def _on_prog(pct: float, msg: str):
                    item["progress"] = round(10.0 + pct * 0.9, 1)
                    item["message"] = msg
                    b["elapsed"] = round(time.time() - b["started_at"], 1)

                process_video(
                    input_path=item["input_path"],
                    output_path=str(out_file),
                    regions=regions,
                    mode=req.mode,
                    smart_mask=req.smart_mask,
                    inpaint_radius=req.inpaint_radius,
                    strip_metadata=req.strip_metadata,
                    progress_cb=_on_prog,
                )

                item["status"] = "done"
                item["progress"] = 100.0
                item["output_file"] = out_file.name
                item["message"] = f"Đã lưu: {out_file.name}"
                b["succeeded"] += 1
                b["completed"] += 1
                b["elapsed"] = round(time.time() - b["started_at"], 1)

            except Exception as e:
                item["status"] = "error"
                item["error"] = str(e)
                item["message"] = f"Lỗi: {e}"
                b["failed"] += 1
                b["completed"] += 1
                b["elapsed"] = round(time.time() - b["started_at"], 1)

        b["status"] = "cancelled" if b["cancelled"] else "done"
        b["elapsed"] = round(time.time() - b["started_at"], 1)

    threading.Thread(target=_batch_worker, daemon=True).start()
    return {"batch_id": batch_id, "output_dir": str(out_dir.resolve()), "total": len(items)}


@app.get("/api/batch/status/{batch_id}")
def batch_status(batch_id: str):
    b = BATCHES.get(batch_id)
    if not b:
        raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình hàng loạt.")
    return {
        "batch_id": b["batch_id"],
        "status": b["status"],
        "output_dir": b["output_dir"],
        "total": b["total"],
        "completed": b["completed"],
        "succeeded": b["succeeded"],
        "skipped": b["skipped"],
        "failed": b["failed"],
        "elapsed": b["elapsed"],
        "items": [
            {
                "video_id": it["video_id"],
                "filename": it["filename"],
                "status": it["status"],
                "progress": it["progress"],
                "message": it["message"],
                "segments_found": it["segments_found"],
                "output_file": it["output_file"],
                "error": it["error"],
            }
            for it in b["items"]
        ],
    }


@app.post("/api/batch/cancel/{batch_id}")
def batch_cancel(batch_id: str):
    b = BATCHES.get(batch_id)
    if not b:
        raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình hàng loạt.")
    b["cancelled"] = True
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
