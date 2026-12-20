# llm-arm web interface: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `llm-arm-ui` serves a local page where an Ollama model drives the arm live, and
benchmark results can be browsed with their videos.

**Architecture:**
- A `SimSession` thread owns `ArmEnv`, a `mujoco.Renderer`, the in-process MCP server and
  the `OllamaAgent`.
- A `LiveView` step callback renders JPEGs and paces the physics to the wall clock.
- `Feed` objects hand events and frames from that thread to a Starlette app on uvicorn,
  which streams them as server-sent events and MJPEG.

**Tech Stack:** Starlette 1.11, uvicorn 0.58, Pillow 13 (all already installed), and
plain HTML/CSS/JS.

**Spec:** `docs/ui-design.md`

## Global Constraints

- New runtime dependencies are declared but not downloaded (already installed):
  `starlette>=0.48`, `uvicorn>=0.31.1`, `pillow>=10`. The dev extra gains `httpx>=0.27`.
- All MuJoCo rendering happens on the `SimSession` thread.
- The server binds `127.0.0.1` only. `TrustedHostMiddleware(allowed_hosts=["127.0.0.1", "localhost"])`.
  POST bodies must be `application/json`.
- No JavaScript build, no CDN. Model and tool text is shown with `textContent` only.
- Existing agent events (`tool_call`, `assistant`) keep their fields. `llm-arm-agent` output
  is unchanged.
- Package `llm_arm.ui`. Console script `llm-arm-ui = "llm_arm.ui.cli:main"`. Default port 8642.
- Commits go on branch `web-ui`, one per task, each ending with the `Co-Authored-By` trailer.

## Review Focus

1. **A browser reload or second tab mid-run** shows the run so far and keeps following it.
   Task 5's SSE test reconnects with `Last-Event-ID`.
2. **Ctrl+C while the model thinks or the arm moves** exits within seconds. Task 4 has
   `test_close_during_a_run_is_quick`.
3. **Ollama stopped, or a model without tool calling,** is reported on the page, not silent.
   Task 5 tests `/api/models` with an unreachable host and a non-tool model.
4. **A missing, empty or corrupt results folder** gives an empty state or a message, never a
   500. Task 5's results tests cover all three.
5. **Paths that try to leave the results folder** (`%2e%2e`) get a 404. Task 5 has
   `test_files_cannot_escape_the_results_dir`.

---

### Task 1: Agent progress events

**Files:** Modify `src/llm_arm/agent/agent.py`, `src/llm_arm/agent/cli.py`. Test: `tests/test_agent.py`.

**Interfaces (produces):** `OllamaAgent` emits `{"type": "model_request", "turn"}` before each
chat call. It emits `{"type": "tool_start", "turn", "name", "arguments"}` before each call it
handles, including unknown tools and bad arguments, so every `tool_call` follows a matching
`tool_start`.

- [ ] Change `test_events_are_reported` to expect the types
  `["model_request", "tool_start", "tool_call", "model_request", "assistant"]`, and assert that
  `tool_start` has the same name and arguments as its `tool_call`.
- [ ] Add `test_cli_prints_only_calls_and_answers`: `cli._print_event` prints nothing for
  `model_request` and `tool_start`. Run both; expect FAIL.
- [ ] Emit the events, and print only `tool_call` and `assistant` in the CLI. Then run
  `pytest tests/test_agent.py` (including the slow stdio CLI test); expect PASS. Commit.

### Task 2: Feed

**Files:** Create `src/llm_arm/ui/__init__.py`, `src/llm_arm/ui/feed.py`. Test: `tests/test_ui_feed.py`.

**Interfaces (produces):**

```python
class Feed:  # publish from any thread, read from asyncio tasks on any loop
    def __init__(self, maxlen: int) -> None
    def publish(self, item: Any) -> int            # its number: 1, 2, ...
    def since(self, seq: int) -> list[tuple[int, Any]]   # kept items numbered above seq
    def latest(self) -> tuple[int, Any] | None
    async def wait(self, after: int, timeout: float) -> bool  # False on timeout
```

The check of the newest number and the registration of a waiter happen under the same lock as
`publish`, so no wake-up is lost. Waiters are woken with `loop.call_soon_threadsafe`.

- [ ] Write the tests:
  - `test_items_are_numbered_and_bounded`: `maxlen=3`, 5 items, then `since(0)` holds items 3–5
    and `latest()` is `(5, "e")`.
  - `test_wait_wakes_on_publish_from_another_thread`: returns True in under 1 s.
  - `test_wait_returns_at_once_when_newer_exists`.
  - `test_wait_times_out`.
- [ ] Run them and expect FAIL. Implement, run them and expect PASS. Commit.

### Task 3: LiveView and JPEG encoding

**Files:** Create `src/llm_arm/ui/live.py`. Test: `tests/test_ui_live.py` (needs no OpenGL).

**Interfaces (produces):**

```python
def encode_jpeg(pixels: np.ndarray, quality: int = 85) -> bytes
class LiveView:  # registers itself as a step callback of env
    def __init__(self, env, capture: Callable[[], None], *, fps: int = 25,
                 clock=time.perf_counter, sleep=time.sleep) -> None
    realtime: bool                 # False: never sleep (shutdown, tests)
    def resync(self) -> None       # after env.reset(): a frame is due now
    def close(self) -> None        # removes the callback
```

Pacing follows `server.mcp_server._attach_viewer`. Each frame is due at simulated time plus an
offset. If it is early, the view sleeps. If it is more than 0.1 s late, the offset resets, so
there is no burst after the model has been thinking.

- [ ] Write the tests:
  - `test_frames_follow_simulated_time`: fake clock, `fps=10`, 1 s of steps. Expect 10 ± 1
    captures and 1.0 ± 0.1 s slept.
  - `test_no_catch_up_burst_after_idle`: the clock jumps 5 s between two half-seconds of steps.
    The first frame after the gap does not sleep, and the second half sleeps about 0.5 s.
  - `test_realtime_off_never_sleeps`.
  - `test_resync_after_reset`: captures resume right after `env.reset()`.
  - `test_encode_jpeg`: returns a JPEG of the array's size.
- [ ] Run them and expect FAIL. Implement, run them and expect PASS. Commit.

### Task 4: SimSession

**Files:** Create `src/llm_arm/ui/session.py`. Test: `tests/test_ui_session.py` (`rendering` fixture).

**Interfaces:**
- **Consumes:** `Feed`, `LiveView`, `encode_jpeg`, `create_server`, `RobotSkills`, `OllamaAgent`.
- **Produces:**

  ```python
  CAMERAS = ("angled", "front", "top")
  class SessionBusy(Exception)
  class SimSession:
      def __init__(self, *, host=None, chat_client_factory=None, camera="angled",
                   width=800, height=600, fps=25, realtime=True, max_turns=30) -> None
      events: Feed   # dicts with "type"; maxlen 2000
      frames: Feed   # JPEG bytes; maxlen 1
      def start(self, timeout: float = 60) -> None   # raises RuntimeError(cause), e.g. no OpenGL
      def close(self, timeout: float = 10) -> None
      def state(self) -> dict   # status idle|running|stopping, run, model, instruction, camera
      def run(self, instruction: str, model: str) -> int   # raises SessionBusy
      def stop(self) -> bool
      def reset(self) -> concurrent.futures.Future   # raises SessionBusy while running
      def set_camera(self, name: str) -> None        # ValueError for unknown names
  ```

**Events published:**
- `state`, whenever the state changes;
- `run_started` (`run`, `model`, `instruction`);
- the agent's events, each with `run` added;
- `run_finished` (`run`, `stop_reason` ∈ final_answer|max_turns|model_error|stopped|error,
  `final_message`, `turns`, `tool_calls`, `tool_errors`, `seconds`);
- `scene_reset`.

**How the thread works:**
- Commands reach the thread's loop with `call_soon_threadsafe`, in FIFO order.
- A run is an `asyncio.Task`, and its done-callback is the only place a run finishes. That
  covers a cancel before it ever started.

- [ ] Write the tests:
  - `test_start_publishes_a_frame` (800×600 JPEG).
  - `test_run_streams_events_and_moves_the_cube`: a scripted red-to-bin. The events come in
    order, and the place result says "in the bin".
  - `test_second_run_is_refused_while_busy`: a chat that never answers. A second run raises
    `SessionBusy`; `stop()` leads to `run_finished` with stopped; the next run is accepted.
  - `test_stop_while_idle_returns_false`.
  - `test_reset_restores_the_layout`: a `get_scene` run after the reset shows red_cube at
    (0.42, −0.08) on the table.
  - `test_reset_while_running_is_refused`.
  - `test_camera_switch_renders_a_new_frame`, including that an unknown camera raises
    ValueError.
  - `test_model_error_is_reported`.
  - `test_close_during_a_run_is_quick`: with `realtime=True` and a chat that never answers,
    `close()` returns in under 5 s.
- [ ] Run them and expect FAIL. Implement, run them and expect PASS. Commit.

### Task 5: Web app

**Files:** Create `src/llm_arm/ui/app.py` and `src/llm_arm/ui/static/index.html` (a stub, filled
in by Task 7). Test: `tests/test_ui_app.py`.

**Interfaces (produces):**
- `create_app(session, *, results_dir="results", ollama_host=None) -> Starlette`
- `list_models(host) -> {"models": [{"name", "tools", "problem"}], "error"}`, with tool-capable
  models first.

**Routes:**
- `GET /` (the page, no-cache), plus `/static`.
- `GET /api/state` (the state plus `cameras`).
- `GET /api/models`, run in a worker thread.
- `POST /api/run {instruction, model}`: 202 `{run}`; 400 for an empty instruction, a missing
  model or more than 2000 characters; 409 when busy; 415 when the body is not JSON.
- `POST /api/stop`: 202.
- `POST /api/reset`: 200, or 409 when busy.
- `POST /api/camera {camera}`: 200, or 400.
- `GET /api/events`: server-sent events.
  - The first event is `hello` with a per-server `session` token and the state.
  - Then the server replays everything after `Last-Event-ID`. Ids look like `<token>:<seq>`;
    a foreign token replays all.
  - Then live events, with a `: ping` every 15 s.
- `GET /api/frame.jpg`.
- `GET /api/stream.mjpg`: `multipart/x-mixed-replace`, with a boundary written after each frame
  and the latest frame re-sent every 10 s when idle.
- `GET /api/results`: `{dir, updated, models, episodes (+ video_url, transcript_url or null),
  error}`.
- `/files`: `StaticFiles(results_dir, check_dir=False)`.

- [ ] Write the tests:
  - **With TestClient** (`base_url="http://127.0.0.1"`):
    - `test_page_and_assets_are_served`;
    - `test_run_endpoint_validates_and_starts`;
    - `test_busy_run_and_reset_get_409`;
    - `test_camera_endpoint`;
    - `test_frame_is_a_jpeg`;
    - `test_models_lists_tool_capable_first` and `test_models_reports_unreachable_ollama`;
    - `test_results_lists_episodes_with_file_urls` (including a Range request that gets 206);
    - `test_results_handles_missing_and_corrupt_files`;
    - `test_files_cannot_escape_the_results_dir`;
    - `test_untrusted_host_is_rejected`.
  - **With uvicorn in a thread on a free port:**
    - `test_events_stream_replays_and_follows`;
    - `test_mjpeg_stream_sends_jpeg_parts`.
- [ ] Run them and expect FAIL. Implement, run them and expect PASS. Commit.

### Task 6: `llm-arm-ui` command

**Files:**
- Create `src/llm_arm/ui/cli.py` and `src/llm_arm/ui/__main__.py`.
- Modify `pyproject.toml` (the dependencies, the script, httpx in dev) and `README.md` (a
  "Web interface" section).
- Test: `tests/test_ui_cli.py`.

**Interfaces (produces):** `main(argv=None) -> int`, with these flags:
- `--port` (default 8642; 0 means any free port);
- `--host` (the Ollama URL, as in the other commands);
- `--results` (default `results`);
- `--camera`;
- `--no-browser`.

**What `main` does, in order:**
1. Binds the socket first. If the port is in use, it prints a message and returns 1.
2. Starts the session. If that fails, it prints the cause with a `MUJOCO_GL` hint and
   returns 1.
3. Prints the URL and opens the browser.
4. Serves with `timeout_graceful_shutdown=1` and no access log.
5. Closes the session.

- [ ] Write the tests:
  - `test_ui_cli_reports_a_busy_port`;
  - `test_ui_cli_serves_the_page` (slow): a subprocess with `--port 0 --no-browser` reads the
    printed URL, then `/` and `/api/frame.jpg`.
- [ ] Run them and expect FAIL.
- [ ] Implement, then `pip install -e ".[dev]"` (for the new script). Run the tests and expect
  PASS. Commit.

### Task 7: The page

**Files:** Create `src/llm_arm/ui/static/app.js` and `style.css`; fill in `index.html`. Test:
`tests/test_ui_app.py::test_app_js_parses` (`node --check`, skipped without node).

**What the page has:**
- **Live tab:**
  - the camera view, with the angled, front and top switch and Reset;
  - the model picker with a refresh button;
  - the instruction box with example chips, plus Run and Stop;
  - the activity log, one card per run, with a thinking spinner, the tool rows as they start
    and finish, the answer and a summary;
  - a status pill.
- **Results tab:** the summary table, the episode list, and a detail pane with the video,
  instruction, verdict and tool calls.

- [ ] Run the test and expect FAIL until `app.js` exists. Write the page, then run
  `pytest tests/test_ui_app.py` and expect PASS. Commit.

### Task 8: Browser check

Run `llm-arm-ui` and open it in a browser, then check:
- a qwen2.5:3b run;
- Stop while thinking and while moving;
- Reset, and the camera switch;
- a reload mid-run, and a second tab;
- the results tab with the real `results/` folder, and video seeking.

Fix what fails, with a test where one can catch it.
