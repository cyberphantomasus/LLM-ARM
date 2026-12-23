import io
import re
import signal
import socket
import subprocess
import sys
import threading
import time

import httpx
import pytest
import uvicorn
from PIL import Image

from llm_arm.ui import cli
from llm_arm.ui.session import SimSession


def test_ui_cli_reports_a_busy_port(capsys):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        assert cli.main(["--port", str(port), "--no-browser"]) == 1
    err = capsys.readouterr().err
    assert f"Port {port} is in use" in err and "--port 0" in err


def test_ui_cli_explains_a_simulation_failure(monkeypatch, capsys):
    class Broken:
        def __init__(self, **kwargs):
            pass

        def start(self):
            raise RuntimeError("cannot start the simulation: no OpenGL here")

        def close(self):
            pass

    monkeypatch.setattr(cli, "SimSession", Broken)
    assert cli.main(["--port", "0", "--no-browser"]) == 1
    err = capsys.readouterr().err
    assert "no OpenGL here" in err and "MUJOCO_GL" in err


def test_ui_cli_accepts_connections_once_it_prints_its_address(monkeypatch, capsys):
    # Linux and macOS refuse a connection to a port that nobody listens on yet. Windows keeps
    # trying for about two seconds, so there the tests below pass without this.
    class Idle:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def close(self):
            pass

    printed = []

    def connect_before_serving(self, sockets):
        printed.append(capsys.readouterr().out)
        socket.create_connection(sockets[0].getsockname(), timeout=1).close()

    monkeypatch.setattr(cli, "SimSession", Idle)
    monkeypatch.setattr(cli._Server, "run", connect_before_serving)
    assert cli.main(["--port", "0", "--no-browser"]) == 0
    assert "open http://127.0.0.1:" in printed[0]


@pytest.mark.slow
def test_ui_cli_serves_the_page(rendering, tmp_path):
    command = [sys.executable, "-m", "llm_arm.ui", "--port", "0", "--no-browser"]
    process = subprocess.Popen(
        [*command, "--results", str(tmp_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        url = None
        for line in process.stdout:  # ends early if the process dies
            if match := re.search(r"http://127\.0\.0\.1:\d+/", line):
                url = match.group()
                break
        assert url, process.stderr.read() if process.poll() is not None else "no URL printed"
        page = httpx.get(url, timeout=30)
        assert page.status_code == 200 and "/static/app.js" in page.text
        frame = httpx.get(url + "api/frame.jpg", timeout=30)
        assert Image.open(io.BytesIO(frame.content)).size == (800, 600)
        assert httpx.get(url + "api/results", timeout=30).json()["dir"] == str(tmp_path.resolve())
    finally:
        process.terminate()
        process.wait(30)


def test_ctrl_c_handler_never_waits_for_a_lock():
    # uvicorn calls handle_exit from the signal handler, which runs between any two steps of
    # the main thread, possibly while that thread holds a feed's lock: waiting for a lock
    # there could hang the server for good. Here another thread holds them, for a while.
    session = SimSession()
    server = cli._Server(uvicorn.Config(app=lambda scope, receive, send: None), session)
    held, release = threading.Event(), threading.Event()

    def hold_the_locks():
        with session.events._lock, session.frames._lock:
            held.set()
            release.wait(5)

    holder = threading.Thread(target=hold_the_locks)
    holder.start()
    assert held.wait(5)
    began = time.monotonic()
    try:
        server.handle_exit(signal.SIGINT, None)
        elapsed = time.monotonic() - began
    finally:
        release.set()
        holder.join()
    assert server.should_exit
    assert elapsed < 1


@pytest.mark.slow
def test_ui_cli_stops_cleanly_on_ctrl_c(rendering, tmp_path):
    # With a page open: its event and camera streams never end by themselves.
    script = (
        "import signal, sys, threading\n"
        "from llm_arm.ui.cli import main\n"
        "def ctrl_c():\n"
        "    sys.stdin.readline()\n"
        "    signal.raise_signal(signal.SIGINT)\n"
        "threading.Thread(target=ctrl_c, daemon=True).start()\n"
        f"sys.exit(main(['--port', '0', '--no-browser', '--results', {str(tmp_path)!r}]))\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        url = None
        for line in process.stdout:
            if match := re.search(r"http://127\.0\.0\.1:\d+/", line):
                url = match.group()
                break
        assert url, process.stderr.read() if process.poll() is not None else "no URL printed"
        with (
            httpx.Client(timeout=30) as http,
            http.stream("GET", url + "api/events") as events,
            http.stream("GET", url + "api/stream.mjpg") as camera,
        ):
            # Keep both readers: a reader that is dropped closes its connection.
            lines, chunks = events.iter_lines(), camera.iter_bytes()
            next(lines)
            next(chunks)
            began = time.monotonic()
            process.stdin.write("stop\n")
            process.stdin.flush()
            _, errors = process.communicate(timeout=30)  # reads its output while waiting
            elapsed = time.monotonic() - began
            # Both streams ended properly rather than being cut off: httpx raises if cut.
            for _ in lines:
                pass
            received = b"".join(chunks)
    finally:
        if process.poll() is None:
            process.kill()
    assert process.returncode == 0, errors
    assert "Traceback" not in errors and "ERROR" not in errors, errors
    assert elapsed < 5
    assert received.endswith(b"\r\n--frame--\r\n")
