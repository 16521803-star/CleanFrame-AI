# -*- mode: python ; coding: utf-8 -*-
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "static"), "static"),
    (str(ROOT / "assets"), "assets"),
]

# Bundle FFmpeg binaries staged in vendor/bin if present
vendor_bin = ROOT / "vendor" / "bin"
if (vendor_bin / "ffmpeg.exe").exists():
    datas.append((str(vendor_bin / "ffmpeg.exe"), "bin"))
if (vendor_bin / "ffprobe.exe").exists():
    datas.append((str(vendor_bin / "ffprobe.exe"), "bin"))

# Bundle LaMa ONNX model if present and BUNDLE_LAMA != "0"
lama_model = ROOT / "models" / "lama_fp32.onnx"
if os.environ.get("BUNDLE_LAMA", "1") != "0" and lama_model.exists():
    datas.append((str(lama_model), "models"))

binaries = []
binaries += collect_dynamic_libs("onnxruntime")
binaries += collect_dynamic_libs("cv2")
datas += collect_data_files("webview")

hiddenimports = [
    "app",
    "processor",
    "lama_inpainter",
    "watermark_profiles",
    "paths",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "multipart",
    "python_multipart",
    "qrcode.image.svg",
    "clr",
]
hiddenimports += collect_submodules("webview")

a = Analysis(
    [str(ROOT / "desktop_app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "scipy", "pandas"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="CleanFrame-AI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ROOT / "assets" / "app.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="CleanFrame-AI",
)
