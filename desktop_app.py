import argparse
import multiprocessing
import socket
import threading
import time
import urllib.request
import webbrowser

import uvicorn

from paths import configure_ffmpeg_path


def _find_available_port(preferred: int = 8000) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_server(url: str, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.2)
    return False


def main() -> None:
    multiprocessing.freeze_support()
    configure_ffmpeg_path()

    parser = argparse.ArgumentParser(description="CleanFrame-AI Desktop")
    parser.add_argument("--browser", action="store_true", help="Open in default web browser instead of desktop window")
    parser.add_argument("--port", type=int, default=0, help="Preferred HTTP port")
    args, _ = parser.parse_known_args()

    port = args.port if args.port > 0 else _find_available_port(8000)

    # Import app after configuring ffmpeg path
    from app import app as fastapi_app

    # log_config=None avoids uvicorn crash when sys.stdout/stderr is None in GUI mode (--noconsole)
    config = uvicorn.Config(
        fastapi_app,
        host="0.0.0.0",
        port=port,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    base_url = f"http://127.0.0.1:{port}"
    _wait_for_server(f"{base_url}/api/meta", timeout=15.0)

    if args.browser:
        webbrowser.open(base_url)
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            server.should_exit = True
        return

    try:
        import webview

        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
        webview.create_window(
            title="CleanFrame-AI — AI Video Watermark & Subtitle Remover",
            url=base_url,
            width=1380,
            height=880,
            min_size=(960, 660),
        )
        webview.start()
    except Exception:
        # Fallback to system browser if WebView2 runtime is missing
        webbrowser.open(base_url)
        while server_thread.is_alive():
            time.sleep(0.5)
    finally:
        server.should_exit = True


if __name__ == "__main__":
    main()
