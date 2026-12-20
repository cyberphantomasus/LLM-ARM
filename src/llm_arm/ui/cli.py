"""``llm-arm-ui``: a local web page for driving the simulated arm and browsing benchmark results.

Starts the simulation, serves the page on 127.0.0.1 and opens it in the browser. Ctrl+C stops
it; a run in progress is cancelled and the arm's current motion finishes at once.
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import webbrowser
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from llm_arm.ui.app import create_app
from llm_arm.ui.session import CAMERAS, SimSession

DEFAULT_PORT = 8642


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-arm-ui",
        description="Open a web page to drive the simulated robot arm with an Ollama model "
        "and to browse benchmark results.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"port on 127.0.0.1 (default: {DEFAULT_PORT}; 0 picks a free one)",
    )
    parser.add_argument("--host", help="Ollama URL (default: $OLLAMA_HOST or localhost:11434)")
    parser.add_argument(
        "--results", default="results", help="benchmark results folder (default: results)"
    )
    parser.add_argument("--camera", default="angled", choices=CAMERAS, help="camera shown first")
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser")
    args = parser.parse_args(argv)

    try:
        sock = _bind(args.port)
    except OSError as error:
        print(
            f"llm-arm-ui: Port {args.port} is in use or not available ({error.strerror or error})."
            " Pass another --port, or --port 0 for any free one.",
            file=sys.stderr,
        )
        return 1
    session = SimSession(host=args.host, camera=args.camera)
    try:
        try:
            session.start()
        except RuntimeError as error:
            print(
                f"llm-arm-ui: {error}\nThe live view needs OpenGL. Without a display, set "
                "MUJOCO_GL=egl (with a GPU) or MUJOCO_GL=osmesa (software rendering).",
                file=sys.stderr,
            )
            return 1
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        print(f"llm-arm-ui: benchmark results from {Path(args.results).resolve()}")
        print(f"llm-arm-ui: open {url} in your browser (Ctrl+C stops it).", flush=True)
        if not args.no_browser:
            threading.Timer(0.5, webbrowser.open, args=(url,)).start()
        app = create_app(session, results_dir=args.results, ollama_host=args.host)
        # A short graceful shutdown: the event and camera streams never end by themselves.
        config = uvicorn.Config(
            app, log_level="warning", access_log=False, timeout_graceful_shutdown=1
        )
        uvicorn.Server(config).run(sockets=[sock])
    finally:
        session.close()
        sock.close()
    return 0


def _bind(port: int) -> socket.socket:
    """A socket bound to 127.0.0.1:``port``, so a busy port is reported before anything starts."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if sys.platform != "win32":  # on Windows SO_REUSEADDR would let two servers share a port
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        sock.close()
        raise
    return sock
