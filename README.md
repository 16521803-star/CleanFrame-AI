# CleanFrame-AI

**CleanFrame-AI** is a local, privacy-first AI video cleanup studio for Windows. It automatically detects and removes dynamic/jumping logos, semi-transparent overlays, corner watermarks, and hardcoded subtitles using **LaMa ONNX deep-learning inpainting** accelerated with **Motion-Adaptive Keyframes & DIS Optical Flow**, **OpenCV**, and **FFmpeg** — running 100% offline on CPU with zero cloud upload limits.

---

## Features

- **Native Windows Desktop App & Web Studio**:
  - Runs as a standalone Windows desktop application (`CleanFrame-AI.exe`) powered by Edge WebView2, or in your browser via `start.bat` / `--browser`.
  - Available as a one-click Windows Installer (`CleanFrame-AI-Setup-v1.2.0.exe`) with bundled FFmpeg and offline AI model.
- **Fast AI Inpainting (`LaMa ONNX` + Optical Flow)**:
  - Uses `lama_fp32.onnx` with smart local `512×512` context cropping and **Optical-Flow-First + Post-Warp Residual Keyframing** (`DIS Optical Flow`) for up to **10–20× faster** CPU rendering while keeping crisp background textures (hair, fabric, faces, scenery) with zero ghosting.
- **Multi-Platform Auto-Detection**:
  - **Dynamic / Jumping Overlay Tracker**: Tracks logos that teleport across the frame over time, automatically splitting them into time-segmented regions (`start_t → end_t`) with per-frame micro-alignment.
  - **Static Corner Logos & Badges**: Temporal persistent-gradient detection with contour hole-filling for both thin-stroke and solid-shape watermarks (e.g., 4-point star overlays).
  - **Hardcoded Subtitles**: Automatically locates lower-third / upper-third caption bands.
- **5 Processing Modes**:
  1. **AI LaMa Fast (Ultra Clean)** — Deep-learning reconstruction accelerated with Optical Flow.
  2. **Hybrid Smart Inpaint (Telea)** — Fast reverse-alpha blending + guided micro-inpaint.
  3. **Smart Inpaint (Navier-Stokes)** — Smooth reconstruction for structured backgrounds.
  4. **FFmpeg Delogo** — Ultra-fast border interpolation with per-segment `enable='between(t,...)'`.
  5. **Clean Edge Crop** — Trims the watermark strip for 100% artifact-free output.
- **Interactive Studio UI**:
  - Drag-and-drop video upload, timeline scrubbing, and draggable/resizable bounding boxes.
  - Instant **Before / After** split-slider frame preview before rendering the full video.
  - Optional metadata stripping (`-map_metadata -1`).
- **Batch Processing**:
  - Queue multiple videos at once with automatic per-video detection and export straight to any chosen local folder (with built-in folder browser).
- **LAN QR Mobile Transfer**:
  - Generates a local Wi-Fi QR code so you can scan from your phone, preview exported videos, and download individual `.MP4` files or a combined `.ZIP` directly over LAN.

---

## Quick Start (Windows)

### Option 1: Windows Installer (Recommended — 1-Click Install)
1. Download **`CleanFrame-AI-Setup-v1.2.0.exe`** from the [GitHub Releases](https://github.com/16521803-star/CleanFrame-AI/releases/latest) page (direct download: [CleanFrame-AI-Setup-v1.2.0.exe](https://github.com/16521803-star/CleanFrame-AI/releases/download/v1.2.0/CleanFrame-AI-Setup-v1.2.0.exe)).
2. Run the installer — no Python or FFmpeg setup required. It installs into `%LocalAppData%\Programs\CleanFrame-AI` without requiring admin privileges and creates Desktop & Start Menu shortcuts.
3. Launch **CleanFrame-AI** (or **CleanFrame-AI (Web Browser Mode)** from the Start Menu).

### Option 2: Run from Source
#### Prerequisites
- **Python 3.10+**
- **FFmpeg** available in system `PATH`

#### 1-Click Launch
```bash
git clone https://github.com/16521803-star/CleanFrame-AI.git
cd CleanFrame-AI
```
Double-click **`start.bat`** (creates `.venv`, installs dependencies, starts the server on `http://127.0.0.1:8000`, and opens your browser).

#### Manual Launch
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
# Desktop app window:
.\.venv\Scripts\python.exe desktop_app.py
# Or Web server mode (accessible over LAN):
.\.venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000
```

> **Note:** On the first use of **AI LaMa** mode (if not already bundled in the installer), the app automatically downloads `lama_fp32.onnx` (~198 MB) once and caches it locally for offline use.

---

## Building the Windows `.exe` & Installer

### Prerequisites
- Python 3.10+ virtual environment with `requirements.txt` installed (`pyinstaller`, `pywebview`, `pillow`)
- `ffmpeg.exe` & `ffprobe.exe` in system `PATH` (automatically staged into the bundle)
- [Inno Setup 6](https://jrsoftware.org/isinfo.php) (`ISCC.exe`) for generating the Windows Setup installer (`winget install JRSoftware.InnoSetup`)

### Build Commands
```powershell
# Full offline build (bundles FFmpeg + LaMa ONNX model + creates Setup .exe):
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1

# Lite build (downloads LaMa ONNX model on first run for a smaller installer):
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1 -Lite

# Build standalone folder/exe only (skip Inno Setup installer):
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1 -SkipInstaller
```

Build outputs:
- Standalone app: `dist\CleanFrame-AI\CleanFrame-AI.exe`
- Windows Installer: `dist\installer\CleanFrame-AI-Setup-v1.2.0.exe`

---

## Project Structure

```text
CleanFrame-AI/
├── .github/workflows/
│   └── release.yml         # Automated GitHub Actions build & release on v* tags
├── desktop_app.py          # Native Windows desktop entry point (PyWebView + Uvicorn)
├── app.py                  # FastAPI backend (Studio, Batch, Folder Browser, LAN QR share)
├── processor.py            # Core video pipeline, dynamic tracker, hybrid & FFmpeg filters
├── lama_inpainter.py       # LaMa ONNX CPU engine + DIS Optical Flow keyframe warper
├── watermark_profiles.py   # Multi-platform detection profiles & subtitle detector
├── paths.py                # Resource & writable AppData path resolver (source & frozen exe)
├── assets/                 # App icon (app.ico) & canonical detection templates
├── static/                 # Dark-mode Web Studio frontend (HTML/CSS/JS)
├── CleanFrame-AI.spec      # PyInstaller spec for Windows executable bundle
├── installer.iss           # Inno Setup 6 script for Windows Setup installer
├── build_windows.ps1       # Automated Windows EXE & Installer build script
├── requirements.txt        # Python dependencies
└── start.bat               # Windows one-click web server launcher
```

---

## Tech Stack

- **Backend & Desktop**: Python, FastAPI, Uvicorn, PyWebView (Edge WebView2)
- **Computer Vision & AI**: OpenCV (DIS Optical Flow, Inpainting), NumPy, ONNX Runtime (`LaMa FP32`), FFmpeg
- **Packaging**: PyInstaller, Inno Setup 6
- **Frontend**: Vanilla HTML5 Canvas, CSS3, JavaScript (zero build step)

---

## Disclaimer

This tool is intended for editing and cleaning up your own videos (removing unwanted overlays, timestamps, subtitles, or logos from content you own or have permission to edit). Please respect copyright laws and platform terms of service.
