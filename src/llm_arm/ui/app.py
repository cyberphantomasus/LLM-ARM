"""The web app: the page, a small JSON API, live event and camera streams, benchmark results.

It only listens on 127.0.0.1. Two more checks keep other web sites out: the Host header must
name this machine (against DNS rebinding), and every POST must carry a JSON body, which a
cross-site form cannot send without the browser asking first.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import secrets
from pathlib import Path
from typing import Any
from urllib.parse import quote

import anyio.to_thread
import ollama
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from llm_arm.benchmark.runner import check_model, model_dir
from llm_arm.ui.session import CAMERAS, SessionBusy, SimSession

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]
MAX_INSTRUCTION = 2000  # characters
PING_S = 15.0  # an idle event stream sends a comment this often
FRAME_RESEND_S = 10.0  # an idle camera stream re-sends its last frame this often
BOUNDARY = b"frame"


def create_app(
    session: SimSession,
    *,
    results_dir: str | Path = "results",
    ollama_host: str | None = None,
) -> Starlette:
    """The app for ``session``, showing benchmark results from ``results_dir``."""
    results = Path(results_dir).resolve()
    token = secrets.token_hex(4)  # tells event ids from an earlier server apart
    # Windows' registry can map these wrongly, and browsers are strict about scripts.
    for media_type, suffix in (
        ("text/javascript", ".js"),
        ("text/css", ".css"),
        ("video/mp4", ".mp4"),
    ):
        mimetypes.add_type(media_type, suffix)

    async def page(request: Request) -> Response:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    async def state(request: Request) -> Response:
        return JSONResponse({**session.state(), "cameras": list(CAMERAS)})

    async def models(request: Request) -> Response:
        return JSONResponse(await anyio.to_thread.run_sync(list_models, ollama_host))

    async def run(request: Request) -> Response:
        body = await _json_body(request)
        instruction, model = body.get("instruction"), body.get("model")
        if not isinstance(instruction, str) or not instruction.strip():
            return _error(400, "Type an instruction for the robot.")
        if len(instruction) > MAX_INSTRUCTION:
            return _error(400, f"Keep the instruction under {MAX_INSTRUCTION} characters.")
        if not isinstance(model, str) or not model.strip():
            return _error(400, "Choose a model.")
        try:
            number = session.run(instruction.strip(), model.strip())
        except SessionBusy as error:
            return _error(409, str(error))
        return JSONResponse({"run": number}, status_code=202)

    async def stop(request: Request) -> Response:
        await _json_body(request)
        return JSONResponse({"stopping": session.stop()}, status_code=202)

    async def reset(request: Request) -> Response:
        await _json_body(request)
        try:
            done = session.reset()
        except SessionBusy as error:
            return _error(409, str(error))
        await asyncio.wrap_future(done)
        return JSONResponse(session.state())

    async def camera(request: Request) -> Response:
        body = await _json_body(request)
        try:
            session.set_camera(body.get("camera"))
        except ValueError as error:
            return _error(400, str(error))
        return JSONResponse(session.state())

    async def events(request: Request) -> Response:
        return StreamingResponse(
            # EventSource sends the header when it reconnects by itself; a page that
            # reopens the stream (a tab shown again) can only put the id in the URL.
            _event_stream(
                session,
                token,
                request.headers.get("last-event-id") or request.query_params.get("last_event_id"),
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    async def frame(request: Request) -> Response:
        latest = session.frames.latest()
        if latest is None:
            return _error(503, "There is no camera image yet.")
        return Response(latest[1], media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    async def stream(request: Request) -> Response:
        return StreamingResponse(
            _camera_stream(session),
            media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY.decode()}",
            headers={"Cache-Control": "no-store"},
        )

    async def results_api(request: Request) -> Response:
        return JSONResponse(await anyio.to_thread.run_sync(read_results, results))

    routes = [
        Route("/", page),
        Route("/api/state", state),
        Route("/api/models", models),
        Route("/api/run", run, methods=["POST"]),
        Route("/api/stop", stop, methods=["POST"]),
        Route("/api/reset", reset, methods=["POST"]),
        Route("/api/camera", camera, methods=["POST"]),
        Route("/api/events", events),
        Route("/api/frame.jpg", frame),
        Route("/api/stream.mjpg", stream),
        Route("/api/results", results_api),
        Mount("/static", StaticFiles(directory=STATIC_DIR), name="static"),
        Mount("/files", StaticFiles(directory=results, check_dir=False), name="files"),
    ]
    return Starlette(
        routes=routes,
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)],
        exception_handlers={HTTPException: _http_error},
    )


# ---------------------------------------------------------------------- streams


async def _event_stream(session: SimSession, token: str, last_event_id: str | None):
    """Server-sent events: ``hello``, then every kept event after ``Last-Event-ID``, then live.

    Event ids are ``<token>:<number>``. An id with another token comes from an earlier server
    (the page outlived a restart), so everything kept is replayed.
    """
    seq = 0
    if last_event_id:
        prefix, _, number = last_event_id.rpartition(":")
        if prefix == token and number.isdigit():
            seq = int(number)
    yield "retry: 2000\n\n"
    yield _sse({"type": "hello", "session": token, "state": session.state()})
    while True:
        for number, event in session.events.since(seq):
            seq = number
            yield _sse(event, f"{token}:{number}")
        if session.events.closed:
            return  # the server is stopping: the page will try to reconnect
        if not await session.events.wait(seq, PING_S) and not session.events.closed:
            yield ": ping\n\n"


def _sse(data: dict[str, Any], event_id: str | None = None) -> str:
    head = f"id: {event_id}\n" if event_id else ""
    return f"{head}data: {json.dumps(data, separators=(',', ':'))}\n\n"


async def _camera_stream(session: SimSession):
    """MJPEG: each frame as one part of a multipart response.

    Chrome shows a part only once the next part has started, so the boundary and the next
    part's headers go out straight after each frame. The parts carry no Content-Length,
    which would have to be known before the frame is: the boundary ends each part.
    """
    head = b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\n\r\n"
    yield head
    seq = 0
    while True:
        latest = session.frames.latest()
        if session.frames.closed:
            # The server is stopping. Fill the open part with the last frame and close the
            # stream, so that the page keeps that picture rather than a broken image.
            yield (latest[1] if latest else b"") + b"\r\n--" + BOUNDARY + b"--\r\n"
            return
        if latest is not None:
            seq, jpeg = latest
            yield jpeg + b"\r\n" + head
        await session.frames.wait(seq, FRAME_RESEND_S)  # a new frame, or time to re-send


# ---------------------------------------------------------------------- data


def list_models(host: str | None) -> dict[str, Any]:
    """The models Ollama has, those that can call tools first; or why Ollama can't be asked."""
    try:
        listed = ollama.Client(host=host).list()
    except Exception as error:  # connection refused, timeout, bad host
        return {"models": [], "error": f"cannot reach Ollama: {error}"}
    models = []
    for entry in listed.models:
        if not entry.model:
            continue
        problem = check_model(entry.model, host)
        models.append({"name": entry.model, "tools": problem is None, "problem": problem})
    models.sort(key=lambda m: (not m["tools"], m["name"]))
    return {"models": models, "error": None}


def read_results(folder: Path) -> dict[str, Any]:
    """``results.json`` from ``folder``, with a URL for each episode's video and transcript."""
    out: dict[str, Any] = {
        "dir": str(folder), "updated": None, "models": {}, "episodes": [], "error": None,
    }  # fmt: skip
    path = folder / "results.json"
    if not path.is_file():
        return out
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        episodes, models = data["episodes"], data.get("models", {})
        if not isinstance(episodes, list) or not isinstance(models, dict):
            raise TypeError("expected a list of episodes and a table of models")
    except (OSError, ValueError, KeyError, TypeError) as error:
        out["error"] = f"Cannot read {path}: {error}"
        return out
    out["updated"], out["models"] = data.get("updated"), models
    for episode in episodes:
        if not isinstance(episode, dict):
            continue
        transcript = None
        if isinstance(episode.get("model"), str) and isinstance(episode.get("task"), str):
            transcript = model_dir(folder, episode["model"]) / f"{episode['task']}.json"
        out["episodes"].append(
            {
                **episode,
                "video_url": _file_url(folder, episode.get("video")),
                "transcript_url": _file_url(folder, transcript),
            }
        )
    return out


def _file_url(folder: Path, path: str | Path | None) -> str | None:
    """The ``/files/...`` URL of an existing file inside ``folder``, else None."""
    if not path or not isinstance(path, str | Path):
        return None
    full = (folder / path).resolve()
    if not full.is_file() or not full.is_relative_to(folder):
        return None
    return "/files/" + quote(full.relative_to(folder).as_posix())


# ---------------------------------------------------------------------- requests


async def _json_body(request: Request) -> dict[str, Any]:
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(415, "Send the request body as JSON.")
    try:
        body = await request.json()
    except ValueError as error:
        raise HTTPException(400, "The request body is not valid JSON.") from error
    if not isinstance(body, dict):
        raise HTTPException(400, "The request body must be a JSON object.")
    return body


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


async def _http_error(request: Request, error: Exception) -> Response:
    assert isinstance(error, HTTPException)
    return _error(error.status_code, str(error.detail))
