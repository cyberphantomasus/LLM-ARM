# llm-arm web interface: design

## Intent

A local web page for driving and watching the arm without the terminal or the MuJoCo
viewer. You pick an Ollama model, type an instruction, watch a live camera view and
follow each tool call as it happens. A second tab shows benchmark results and plays
the episode videos.

## Goals

- `llm-arm-ui` starts the page on `http://127.0.0.1:8642` and opens the browser.
- **Live tab:**
  - a model picker listing the Ollama models that can call tools;
  - an instruction box with a few examples, plus Run and Stop;
  - Reset scene, and a camera switch (angled, front, top);
  - a live view, about 25 frames a second, in real time;
  - an activity log that shows when the model is thinking, each tool call as it starts and when its result comes back, the final answer, and a summary (why it stopped, turns, tool errors, time).
- **Results tab:**
  - a per-model table by tier, as `llm-arm-bench` prints;
  - the episodes, each with its verdict and the check's reason;
  - selecting an episode plays its MP4 and shows its transcript.
- Several tabs can watch one session, and a reload in the middle of a run catches up.

## Non-goals

Access from other machines, starting benchmark runs from the page, editing the scene,
recording live runs to MP4.

## Anti-goals

- A JavaScript build step, or assets loaded from the internet.
- New downloads: Starlette, uvicorn and Pillow are already installed with mcp and imageio.
- Changing what `llm-arm-agent` or `llm-arm-bench` print or record.
- OpenGL calls from more than one thread.

## Constraints (verified 2026-12-20)

- MuJoCo's OpenGL context is bound to the thread that creates it.
- The MCP tools are `async` and step the physics on the event loop that hosts the
  server. So the thread that hosts the in-process server and the agent is the one that
  steps the physics, and it must also render.
- Starlette 1.11 and uvicorn 0.58 (ASGI spec 2.3): a streaming response is cancelled
  when the browser disconnects.
- The scene's offscreen buffer is 1280×720, so the live view can be 800×600 (4:3,
  framed like the videos).
- Model replies and tool results are untrusted text.

## Approaches considered

1. **Chosen: everything in one process.** A simulation thread owns `ArmEnv`, a
   `mujoco.Renderer`, the in-process MCP server and the agent. A Starlette app on
   uvicorn streams frames as MJPEG and events as server-sent events. One command, and
   no frames copied between processes.
2. **The agent in a subprocess**, as `llm-arm-agent` runs it. Frames would need their
   own channel between processes.
3. **Gradio or Streamlit:** large new dependencies, and their page models fight a
   continuous stream.

**Frames:** an MJPEG `<img>` needs no script. Polling for JPEGs or a WebSocket with a
canvas would need more code. **Events:** server-sent events reconnect by themselves
and resume from `Last-Event-ID`, so a WebSocket brings nothing here.

## Decisions (builder's calls)

- **Runs and the scene:**
  - Each instruction is a fresh agent run on the current scene. The scene carries over until Reset.
  - One run at a time; a second Run gets HTTP 409 with a message.
- **Stop:** cancels at the agent's next `await`. That is at once while the model is
  thinking, and after the current motion while the arm moves, so no motion is left half
  done.
- **Agent events:** the agent gains two events, `model_request` (before each model
  call) and `tool_start` (before each tool call). The existing events keep their shape,
  and the CLI ignores the new ones.
- **Security:**
  - The server binds 127.0.0.1 only, on default port 8642.
  - It checks the Host header (DNS rebinding).
  - A POST must carry a JSON body, which a cross-site form cannot send.
  - Model text is shown with `textContent`, never as HTML.
- **Results:** read from `--results` (default `results`). Files are served read-only
  from that folder and nowhere else.
- **Live view:** JPEGs at 25 frames per simulated second, paced to the wall clock the
  way `--viewer` is. Waiting for the model costs no frames, and there is no fast
  catch-up afterwards.
- **Shutdown:** Ctrl+C cancels the run and stops the real-time pacing, so the current
  motion finishes at once and the server exits within seconds.

## Left to the builder

The look and layout, the exact event fields, and the wording of errors.
