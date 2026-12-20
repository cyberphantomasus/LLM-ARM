import io
import json
import re
import shutil
import socket
import subprocess
import threading
import time
from types import SimpleNamespace

import httpx
import ollama
import pytest
import uvicorn
from fakes import ScriptedChat
from PIL import Image
from starlette.testclient import TestClient
from ui_support import LOOK, Hang, wait_event

from llm_arm.benchmark.runner import EpisodeResult, _write_results
from llm_arm.ui import app as app_module
from llm_arm.ui.app import STATIC_DIR, create_app


def client(session, base_url="http://127.0.0.1", **kwargs):
    return TestClient(create_app(session, **kwargs), base_url=base_url)


@pytest.fixture
def session(make_session):
    return make_session()


def _episode(task, tier, success, video=None):
    return EpisodeResult(
        task=task, tier=tier, model="qwen2.5:3b", instruction=f"Do {task}.", success=success,
        reason="red_cube is in the bin" if success else "blue_cube is on the table",
        stop_reason="final_answer", turns=3, final_message="Done.", tool_calls=[], messages=[],
        wall_time_s=14.7, sim_time_s=15.8, video=video,
    )  # fmt: skip


@pytest.fixture
def results_dir(tmp_path):
    out = tmp_path / "results"
    (out / "qwen2.5_3b").mkdir(parents=True)
    _write_results(
        out,
        [
            _episode("bin_red", "easy", True, "qwen2.5_3b/bin_red.mp4"),
            _episode("tower", "hard", False),
        ],
    )
    (out / "qwen2.5_3b" / "bin_red.mp4").write_bytes(bytes(range(256)) * 4)
    transcript = {"instruction": "Put the red cube in the bin.", "tool_calls": []}
    (out / "qwen2.5_3b" / "bin_red.json").write_text(json.dumps(transcript), encoding="utf-8")
    return out


# ---------------------------------------------------------------------- page and controls


def test_page_and_assets_are_served(session):
    http = client(session)
    page = http.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert page.headers["cache-control"] == "no-cache"
    assert '<script src="/static/app.js"' in page.text and "/static/style.css" in page.text
    script = http.get("/static/app.js")
    assert script.status_code == 200 and "javascript" in script.headers["content-type"]
    assert http.get("/static/style.css").headers["content-type"].startswith("text/css")


def test_page_has_every_element_the_script_uses():
    page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([\w-]+)"', page))
    used = set(re.findall(r'\bbyId\("([\w-]+)"\)', script))
    assert used, "the script looks up no elements"
    assert used <= ids, f"missing from index.html: {sorted(used - ids)}"


def test_page_script_shows_text_only():
    # Model replies and tool results are untrusted text: nothing may parse them as HTML.
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    for sink in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "Function(",
    ):
        assert sink not in script, sink


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_app_js_parses():
    check = subprocess.run(
        ["node", "--check", str(STATIC_DIR / "app.js")], capture_output=True, text=True
    )
    assert check.returncode == 0, check.stderr


def test_state_lists_the_cameras(session):
    assert client(session).get("/api/state").json() == {
        **session.state(), "cameras": ["angled", "front", "top"],
    }  # fmt: skip


def test_run_endpoint_validates_and_starts(make_session):
    session = make_session(ScriptedChat(LOOK))
    http = client(session)
    good = {"instruction": "Look.", "model": "fake"}
    for body in ({"model": "fake"}, {**good, "instruction": "  "}, {**good, "model": ""},
                 {**good, "instruction": "x" * 2001}, ["Look."]):  # fmt: skip
        response = http.post("/api/run", json=body)
        assert response.status_code == 400 and response.json()["error"], body
    assert http.post("/api/run", data=good).status_code == 415  # a form, as another site could send
    bad_json = http.post("/api/run", content="{", headers={"content-type": "application/json"})
    assert bad_json.status_code == 400
    response = http.post("/api/run", json=good)
    assert response.status_code == 202 and response.json() == {"run": 1}
    assert wait_event(session, "run_finished", run=1)[-1]["stop_reason"] == "final_answer"
    assert http.get("/api/state").json()["status"] == "idle"


def test_busy_run_and_reset_get_409(make_session):
    session = make_session(Hang())
    http = client(session)
    assert http.post("/api/run", json={"instruction": "Wait.", "model": "fake"}).status_code == 202
    wait_event(session, "model_request", run=1)
    busy = http.post("/api/run", json={"instruction": "Again.", "model": "fake"})
    assert busy.status_code == 409 and "busy" in busy.json()["error"]
    assert http.post("/api/reset", json={}).status_code == 409
    stop = http.post("/api/stop", json={})
    assert stop.status_code == 202 and stop.json() == {"stopping": True}
    wait_event(session, "run_finished", run=1)
    assert http.post("/api/stop", json={}).json() == {"stopping": False}
    assert http.post("/api/reset", json={}).status_code == 200
    assert http.post("/api/stop").status_code == 415


def test_camera_endpoint(session):
    http = client(session)
    response = http.post("/api/camera", json={"camera": "front"})
    assert response.status_code == 200 and response.json()["camera"] == "front"
    bad = http.post("/api/camera", json={"camera": "selfie"})
    assert bad.status_code == 400 and "angled" in bad.json()["error"]
    assert session.state()["camera"] == "front"


def test_frame_is_a_jpeg(session):
    response = client(session).get("/api/frame.jpg")
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["cache-control"] == "no-store"
    assert Image.open(io.BytesIO(response.content)).size == (320, 240)


def test_untrusted_host_is_rejected(session):
    # A page on another site that rebinds its domain to 127.0.0.1 still sends its own Host.
    assert client(session, base_url="http://attacker.example").get("/").status_code == 400
    assert client(session, base_url="http://localhost:8642").get("/").status_code == 200


# ---------------------------------------------------------------------- models


class FakeOllama:
    def __init__(self, host=None):
        pass

    def list(self):
        names = ("nomic-embed-text:latest", "qwen2.5:3b", "llama3.1:8b")
        return SimpleNamespace(models=[SimpleNamespace(model=name) for name in names])

    def show(self, model):
        tools = "embed" not in model
        return SimpleNamespace(capabilities=["completion", "tools"] if tools else ["embedding"])


def test_models_lists_tool_capable_first(session, monkeypatch):
    monkeypatch.setattr(ollama, "Client", FakeOllama)
    data = client(session).get("/api/models").json()
    assert data["error"] is None
    assert [(m["name"], m["tools"]) for m in data["models"]] == [
        ("llama3.1:8b", True), ("qwen2.5:3b", True), ("nomic-embed-text:latest", False),
    ]  # fmt: skip
    assert data["models"][0]["problem"] is None
    assert "does not support tool calling" in data["models"][2]["problem"]


def test_models_reports_unreachable_ollama(session):
    data = client(session, ollama_host="http://127.0.0.1:9").get("/api/models").json()
    assert data["models"] == [] and "cannot reach Ollama" in data["error"]


# ---------------------------------------------------------------------- results


def test_results_lists_episodes_with_file_urls(session, results_dir):
    http = client(session, results_dir=results_dir)
    data = http.get("/api/results").json()
    assert data["error"] is None and data["dir"] == str(results_dir.resolve())
    assert data["updated"] and data["models"]["qwen2.5:3b"]["solved"] == 1
    bin_red, tower = data["episodes"]
    assert (bin_red["task"], bin_red["success"], tower["task"]) == ("bin_red", True, "tower")
    assert bin_red["video_url"] == "/files/qwen2.5_3b/bin_red.mp4"
    assert bin_red["transcript_url"] == "/files/qwen2.5_3b/bin_red.json"
    assert tower["video_url"] is None and tower["transcript_url"] is None
    video = http.get(bin_red["video_url"], headers={"Range": "bytes=0-9"})
    assert video.status_code == 206 and video.content == bytes(range(10))
    assert video.headers["content-type"] == "video/mp4"
    transcript = http.get(bin_red["transcript_url"]).json()
    assert transcript["instruction"] == "Put the red cube in the bin."


def test_results_handles_missing_and_corrupt_files(session, tmp_path):
    missing = client(session, results_dir=tmp_path / "nothing").get("/api/results").json()
    assert missing["episodes"] == [] and missing["error"] is None
    assert missing["dir"] == str((tmp_path / "nothing").resolve())
    for name, text in (("corrupt", "{not json"), ("odd", '{"episodes": 3}')):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "results.json").write_text(text, encoding="utf-8")
        data = client(session, results_dir=folder).get("/api/results").json()
        assert data["episodes"] == [] and "results.json" in data["error"], name


def test_files_cannot_escape_the_results_dir(session, results_dir):
    (results_dir.parent / "secret.txt").write_text("secret", encoding="utf-8")
    summary = json.loads((results_dir / "results.json").read_text(encoding="utf-8"))
    summary["episodes"][1]["video"] = "../secret.txt"
    (results_dir / "results.json").write_text(json.dumps(summary), encoding="utf-8")
    http = client(session, results_dir=results_dir)
    assert http.get("/api/results").json()["episodes"][1]["video_url"] is None
    for path in ("/files/%2e%2e/secret.txt", "/files/..%2fsecret.txt", "/files/..%5csecret.txt"):
        assert http.get(path).status_code == 404, path


# ---------------------------------------------------------------------- streams (real server)


@pytest.fixture
def serve():
    servers = []

    def start(app):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        servers.append((server, thread))
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        return f"http://127.0.0.1:{sock.getsockname()[1]}"

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join(10)


def sse_events(response):
    """(id, data) for each server-sent event in a streaming response."""
    event_id, data = None, []
    for line in response.iter_lines():
        if line.startswith("id: "):
            event_id = line[4:]
        elif line.startswith("data: "):
            data.append(line[6:])
        elif not line and data:
            yield event_id, json.loads("\n".join(data))
            event_id, data = None, []


def test_events_stream_replays_and_follows(make_session, serve):
    session = make_session(ScriptedChat(LOOK))
    base = serve(create_app(session))
    with httpx.Client(base_url=base, timeout=30) as http:
        with http.stream("GET", "/api/events") as response:
            assert response.headers["content-type"].startswith("text/event-stream")
            events = sse_events(response)
            hello_id, hello = next(events)
            assert hello_id is None and hello["type"] == "hello"
            assert hello["state"]["status"] == "idle"
            run = http.post("/api/run", json={"instruction": "Look.", "model": "fake"})
            assert run.status_code == 202
            seen = []
            for event_id, event in events:
                seen.append((event_id, event))
                if event["type"] == "run_finished":
                    break
        token = hello["session"]
        assert all(event_id.startswith(f"{token}:") for event_id, _ in seen)
        types = [event["type"] for _, event in seen]
        assert types[0] == "state" and "run_started" in types and types[-1] == "run_finished"
        index = types.index("run_started")
        # A reconnect (EventSource sends Last-Event-ID) picks up right after that event...
        with http.stream("GET", "/api/events", headers={"Last-Event-ID": seen[index][0]}) as r:
            events = sse_events(r)
            next(events)
            assert next(events) == seen[index + 1]
        # A page that closed its stream (a hidden tab) resumes with the id in the URL.
        query = {"last_event_id": seen[index][0]}
        with http.stream("GET", "/api/events", params=query) as r:
            events = sse_events(r)
            next(events)
            assert next(events) == seen[index + 1]
        # ...but an id from an earlier server (another token) replays everything kept.
        with http.stream("GET", "/api/events", headers={"Last-Event-ID": "0ld:5"}) as r:
            events = sse_events(r)
            next(events)
            assert next(events) == seen[0]


class MultipartReader:
    """Reads the JPEG parts of an MJPEG stream as the bytes come in.

    A part counts as received only once the next part's headers are in too: Chrome shows a
    part when the next one starts, not when its closing boundary arrives.
    """

    HEAD = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"

    def __init__(self, chunks):
        self.chunks = chunks
        self.buffer = b""
        while len(self.buffer) < len(self.HEAD):
            self.buffer += next(self.chunks)
        assert self.buffer.startswith(self.HEAD)  # the first part opens at once
        self.buffer = self.buffer[len(self.HEAD) :]

    def next_part(self):
        while (end := self.buffer.find(b"\r\n" + self.HEAD)) < 0:
            self.buffer += next(self.chunks)
        part, self.buffer = self.buffer[:end], self.buffer[end + 2 + len(self.HEAD) :]
        return part


def test_mjpeg_shows_each_frame_without_waiting_for_the_next(session, serve, monkeypatch):
    monkeypatch.setattr(app_module, "FRAME_RESEND_S", 60)  # no idle re-send to rescue it
    base = serve(create_app(session))
    with httpx.stream("GET", f"{base}/api/stream.mjpg", timeout=5) as response:
        assert response.headers["content-type"] == "multipart/x-mixed-replace; boundary=frame"
        parts = MultipartReader(response.iter_bytes())
        one = parts.next_part()
        session.set_camera("top")  # a new frame arrives
        two = parts.next_part()
    assert Image.open(io.BytesIO(one)).size == Image.open(io.BytesIO(two)).size == (320, 240)
    assert one != two


def test_streams_end_when_the_session_shuts_down(session, serve):
    base = serve(create_app(session))
    with (
        httpx.Client(base_url=base, timeout=10) as http,
        http.stream("GET", "/api/events") as events,
        http.stream("GET", "/api/stream.mjpg") as camera,
    ):
        lines, chunks = events.iter_lines(), camera.iter_bytes()
        next(lines)
        received = next(chunks)
        session.shutdown()  # what the server does first when it shuts down
        began = time.monotonic()
        for _ in lines:  # ends when the server ends the stream
            pass
        received += b"".join(chunks)
        assert time.monotonic() - began < 3
    # The last part holds a whole frame and the stream closes properly, so a browser keeps
    # showing the last picture instead of a broken image.
    assert received.endswith(b"\r\n--frame--\r\n")
    last = received[: -len(b"\r\n--frame--\r\n")].rsplit(MultipartReader.HEAD, 1)[1]
    assert Image.open(io.BytesIO(last)).size == (320, 240)
