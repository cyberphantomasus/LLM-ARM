import io
import re
import socket
import subprocess
import sys

import httpx
import pytest
from PIL import Image

from llm_arm.ui import cli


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
