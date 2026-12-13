import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_dir() -> Path:
    """Return the directory containing read-only bundled assets/static files."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent


def get_app_root_dir() -> Path:
    """Return the directory where the executable or script lives."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_data_dir() -> Path:
    """Return a writable directory for uploads, outputs, and user data."""
    if is_frozen():
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        return base / "CleanFrame-AI" / "data"
    return Path(__file__).resolve().parent / "data"


def get_models_dir() -> Path:
    """Return a writable directory for downloaded AI models."""
    if is_frozen():
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        return base / "CleanFrame-AI" / "models"
    return Path(__file__).resolve().parent / "models"


def find_bundled_model(filename: str) -> Path | None:
    """Check if an AI model was bundled inside the installed app folder."""
    for base in (get_bundle_dir(), get_app_root_dir()):
        candidate = base / "models" / filename
        if candidate.exists() and candidate.stat().st_size > 50_000_000:
            return candidate
    return None


def configure_ffmpeg_path() -> None:
    """Prepend bundled ffmpeg/ffprobe bin folder to PATH if present."""
    candidates = [
        get_bundle_dir() / "bin",
        get_app_root_dir() / "bin",
    ]
    current_path = os.environ.get("PATH", "")
    for c in candidates:
        if (c / "ffmpeg.exe").exists():
            c_str = str(c)
            if c_str not in current_path:
                os.environ["PATH"] = c_str + os.pathsep + current_path
            break


def subprocess_no_window_kwargs() -> dict:
    """Prevent console windows from flashing when spawning ffmpeg/ffprobe in GUI mode."""
    if os.name == "nt":
        return {"creationflags": 0x08000000}  # subprocess.CREATE_NO_WINDOW
    return {}
