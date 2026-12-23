"""``llm-arm-ui``: a local web page for driving the simulated arm and browsing benchmark results.

Starts the simulation, serves the page on 127.0.0.1 and opens it in the browser. Ctrl+C stops
it; a run in progress is cancelled and the arm's current motion finishes at once.
"""

from __future__ import annotations

import argparse
import contextlib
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
        sock = _listen(args.port)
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
        # The page's streams end as soon as shutdown starts (see _Server); anything else
        # still open after a second is cut.
        config = uvicorn.Config(
            app, log_level="warning", access_log=False, timeout_graceful_shutdown=1
        )
        # uvicorn raises Ctrl+C again once it has shut down.
        with contextlib.suppress(KeyboardInterrupt):
            _Server(config, session).run(sockets=[sock])
    finally:
        session.close()
        sock.close()
    return 0


class _Server(uvicorn.Server):
    """uvicorn's server, which ends the page's event and camera streams when it shuts down:
    they never end by themselves, and uvicorn waits for open responses to finish.

    This happens on the event loop, not in the Ctrl+C handler (handle_exit), which can run
    while this thread holds a lock that shutting the session down takes.
    """

    def __init__(self, config: uvicorn.Config, session: SimSession) -> None:
        super().__init__(config)
        self.session = session

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        self.session.shutdown()
        await super().shutdown(sockets)


def _listen(port: int) -> socket.socket:
    """A socket listening on 127.0.0.1:``port``: a busy port is reported before anything starts,
    and the address works as soon as it is printed (a connection waits for the server)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if sys.platform != "win32":  # on Windows SO_REUSEADDR would let two servers share a port
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
        sock.listen()
    except OSError:
        sock.close()
        raise
    return sock
