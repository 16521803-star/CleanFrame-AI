# CleanFrame-AI

**CleanFrame-AI** is a local, privacy-first AI video cleanup studio for Windows. It automatically detects and removes dynamic/jumping logos, semi-transparent overlays, corner watermarks, and hardcoded subtitles using **LaMa ONNX deep-learning inpainting**, **OpenCV**, and **FFmpeg** — running 100% offline on CPU with zero cloud upload limits.

---

## Features

- **AI Inpainting (`LaMa ONNX`)**: Uses the `lama_fp32.onnx` Fourier Convolution model with smart local `512×512` context cropping to reconstruct sharp background textures (hair, fabric, faces, scenery) with zero ghosting or blur.
- **Multi-Platform Auto-Detection**:
  - **Dynamic / Jumping Overlay Tracker**: Tracks logos that teleport across the frame over time, automatically splitting them into time-segmented regions (`start_t → end_t`) with per-frame micro-alignment.
  - **Static Corner Logos**: Temporal persistent-gradient detection for fixed corner overlays.
  - **Hardcoded Subtitles**: Automatically locates lower-third / upper-third caption bands.
- **5 Processing Modes**:
  1. **AI LaMa ONNX (Ultra Clean)** — Studio-grade deep-learning reconstruction.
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

### Prerequisites
- **Python 3.10+**
- **FFmpeg** available in system `PATH`

### Run with 1 Click
1. Clone the repository:
   ```bash
   git clone https://github.com/16521803-star/CleanFrame-AI.git
   cd CleanFrame-AI
   ```
2. Double-click **`start.bat`** (automatically creates `.venv`, installs dependencies, starts the server on `http://127.0.0.1:8000`, and opens your browser).

### Manual Setup
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000
```

> **Note:** On the first use of **AI LaMa ONNX** mode, the app automatically downloads `lama_fp32.onnx` (~198 MB) into the `models/` directory once and caches it locally for offline use.

---

## Project Structure

```text
CleanFrame-AI/
├── app.py                  # FastAPI backend (Studio, Batch, Folder Browser, LAN QR share)
├── processor.py            # Core video pipeline, dynamic tracker, hybrid & FFmpeg filters
├── lama_inpainter.py       # LaMa ONNX CPU inference engine with local crop-and-stitch
├── watermark_profiles.py   # Multi-platform detection profiles & subtitle detector
├── assets/                 # Canonical detection templates
├── static/                 # Dark-mode Web Studio frontend (HTML/CSS/JS)
├── requirements.txt        # Python dependencies
└── start.bat               # Windows one-click launcher
```

---

## Tech Stack

- **Backend**: Python, FastAPI, Uvicorn
- **Computer Vision & AI**: OpenCV, NumPy, ONNX Runtime (`LaMa FP32`), FFmpeg
- **Frontend**: Vanilla HTML5 Canvas, CSS3, JavaScript (zero build step)

---

## Disclaimer

This tool is intended for editing and cleaning up your own videos (removing unwanted overlays, timestamps, subtitles, or logos from content you own or have permission to edit). Please respect copyright laws and platform terms of service.
