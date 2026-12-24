"""One-command launcher for HalfSecond Studio (FastAPI + 3D WebGL2 interface)."""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

# Ensure parent package imports cleanly whether invoked from root or subfolder.
STUDIO_DIR = Path(__file__).resolve().parent.parent
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch HalfSecond Studio 3D web interface.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--open", action="store_true", help="Open browser tab automatically")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")
    args = parser.parse_args()

    import uvicorn

    url = f"http://{args.host}:{args.port}"
    print("============================================================")
    print("  HalfSecond Studio · Applied ML 3D Acoustic Research Lab")
    print(f"  Serving at: {url}")
    print("  Evidence mode: SIMULATED SCORES ONLY (starter snapshot)")
    print("============================================================")

    if args.open:
        def _launch() -> None:
            time.sleep(0.8)
            webbrowser.open(url)
        threading.Thread(target=_launch, daemon=True).start()

    uvicorn.run(
        "backend.api_server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
