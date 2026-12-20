// The llm-arm page: drive the simulated arm with an Ollama model, and browse benchmark results.
//
// Model replies and tool results are untrusted text. They only ever reach the page as text
// nodes (el() and textContent): nothing in this file parses data as HTML.
"use strict";

const BLANK = "data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==";
const TIERS = ["easy", "medium", "hard"];
const MODEL_KEY = "llm-arm.model";
const CLIP = 240; // characters of a tool result shown before "more"

// How a run ended: the badge on its card and the start of its summary line.
const OUTCOMES = {
  final_answer: { kind: "done", badge: "done", text: "Finished" },
  max_turns: { kind: "warn", badge: "turn limit", text: "Stopped at the turn limit" },
  stopped: { kind: "warn", badge: "stopped", text: "Stopped" },
  model_error: { kind: "failed", badge: "model error", text: "The model call failed" },
  error: { kind: "failed", badge: "failed", text: "The run failed" },
};
// The same, said of a benchmark episode.
const EPISODE_ENDINGS = {
  final_answer: "ended with an answer",
  max_turns: "hit the turn limit",
  model_error: "model error",
};

const byId = (id) => document.getElementById(id);

const ui = {
  connection: "connecting", // connecting | live | reconnecting
  state: { status: "idle", run: 0, model: null, instruction: null, camera: "angled" },
  session: null, // the server's token: a new one means the server restarted
  lastSeq: 0, // the number of the last event shown
  lastEventId: "",
  source: null, // the EventSource
  tab: "live",
  cameraOn: false,
  busy: false, // a run or reset request is on its way
  results: null, // /api/results, once loaded
  selected: null, // the key of the episode shown
};
const runs = new Map(); // "<session>:<run>" -> the run's card

// ---------------------------------------------------------------------------- helpers

/** A new element. Props become properties ("aria-*" and "data-*" ones attributes);
 *  children are nodes or strings, and strings become text nodes. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null) continue;
    if (key.includes("-")) node.setAttribute(key, String(value));
    else node[key] = value;
  }
  for (const child of children.flat()) {
    if (child !== undefined && child !== null && child !== false && child !== "") node.append(child);
  }
  return node;
}

function plural(count, word) {
  return typeof count === "number" ? `${count} ${word}${count === 1 ? "" : "s"}` : "";
}

function formatSeconds(seconds, whole = false) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) return "";
  if (seconds < 60) return whole || seconds >= 10 ? `${Math.round(seconds)} s` : `${seconds.toFixed(1)} s`;
  const total = Math.round(seconds);
  return `${Math.floor(total / 60)} min ${total % 60} s`;
}

function formatDate(iso) {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? String(iso) : date.toLocaleString();
}

function capitalize(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function clip(text) {
  return text.length > CLIP ? `${text.slice(0, CLIP - 1)}…` : text;
}

/** A tool call as code: move_to(x=0.45, y=-0.32). */
function formatCall(name, args) {
  let inside = "";
  if (args && typeof args === "object" && !Array.isArray(args)) {
    inside = Object.entries(args)
      .map(([key, value]) => `${key}=${JSON.stringify(value)}`)
      .join(", ");
  } else if (args !== undefined && args !== null) {
    inside = JSON.stringify(args); // arguments that were not an object
  }
  return `${name}(${inside})`;
}

function where(object) {
  if (object.in_bin) return "in the bin";
  if (object.on === "table" || object.on === "floor") return `on the ${object.on}`;
  if (object.on === "gripper") return "in the gripper";
  if (!object.on) return "in the air";
  return `on ${object.on}`;
}

/** One line about a tool result, and the whole result when there is more to see. */
function describeResult(result, isError) {
  const text = String(result ?? "");
  if (isError) {
    const short = text.replace(/^Error executing tool \w+: /, "");
    return { summary: clip(short), detail: short.length > CLIP ? short : null };
  }
  let data = null;
  try {
    data = JSON.parse(text);
  } catch {
    // plain text
  }
  if (data && typeof data === "object" && !Array.isArray(data)) {
    const detail = JSON.stringify(data, null, 2);
    if (typeof data.message === "string") return { summary: data.message, detail };
    if (Array.isArray(data.objects)) {
      // get_scene: where each cube is
      const parts = data.objects.map((object) => `${object.name} ${where(object)}`);
      const held = data.gripper && data.gripper.holding;
      parts.push(held ? `holding ${held}` : "holding nothing");
      return { summary: parts.join(" · "), detail };
    }
    return { summary: clip(text), detail };
  }
  return { summary: clip(text) || "(no result)", detail: text.length > CLIP ? text : null };
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Cannot reach the llm-arm server. Is it still running?");
  }
  let data = null;
  try {
    data = await response.json();
  } catch {
    // not JSON
  }
  if (!response.ok) throw new Error((data && data.error) || `The server answered ${response.status}.`);
  return data;
}

function getJSON(path) {
  return request(path, { cache: "no-store" });
}

function postJSON(path, body = {}) {
  return request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

function showError(message) {
  const box = byId("form-error");
  box.textContent = message || "";
  box.hidden = !message;
}

// ---------------------------------------------------------------------------- status

/** The status pill, the buttons and the camera switch, from the session's state. */
function render() {
  const { status, model, camera } = ui.state;
  const live = ui.connection === "live";
  let kind = "idle";
  let text = "Ready";
  if (!live) {
    kind = ui.connection === "connecting" ? "connecting" : "offline";
    text = ui.connection === "connecting" ? "Connecting…" : "Reconnecting…";
  } else if (status === "running") {
    kind = "running";
    text = `Running · ${model}`;
  } else if (status === "stopping") {
    kind = "stopping";
    text = "Stopping…";
  }
  const pill = byId("status");
  pill.dataset.kind = kind;
  pill.textContent = text;
  document.title = kind === "running" ? "Running · llm-arm" : "llm-arm";

  const idle = live && status === "idle" && !ui.busy;
  byId("run").disabled = !idle;
  byId("reset").disabled = !idle;
  byId("stop").disabled = !(live && status === "running");
  byId("stop").textContent = status === "stopping" ? "Stopping…" : "Stop";
  for (const radio of document.querySelectorAll('input[name="camera"]')) {
    radio.checked = radio.value === camera;
    radio.disabled = !live;
  }
}

// ---------------------------------------------------------------------------- events

function connectEvents() {
  if (ui.source) ui.source.close();
  const url = ui.lastEventId
    ? `/api/events?last_event_id=${encodeURIComponent(ui.lastEventId)}`
    : "/api/events";
  const source = new EventSource(url);
  ui.source = source;
  source.onmessage = (message) => {
    let event;
    try {
      event = JSON.parse(message.data);
    } catch {
      return;
    }
    if (event.type !== "hello" && !isNew(message.lastEventId)) return;
    const log = byId("log");
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 48;
    handle(event);
    if (atBottom) log.scrollTop = log.scrollHeight; // follow the run, unless scrolled up
  };
  source.onerror = () => {
    if (ui.source !== source) return;
    ui.connection = "reconnecting";
    render();
    if (source.readyState === EventSource.CLOSED) {
      // The browser gave up (the server answered with an error): try again ourselves.
      setTimeout(() => {
        if (ui.source === source && !document.hidden) connectEvents();
      }, 3000);
    }
  };
}

/** Whether an event id ("<session>:<number>") is newer than the last one shown. */
function isNew(id) {
  const [session, seq] = String(id).split(":");
  const number = Number(seq);
  if (session === ui.session && number <= ui.lastSeq) return false;
  ui.lastSeq = number;
  ui.lastEventId = id;
  return true;
}

function handle(event) {
  switch (event.type) {
    case "hello":
      return hello(event);
    case "state":
      ui.state = event;
      return render();
    case "run_started":
      return runStarted(event);
    case "model_request":
      return modelRequest(event);
    case "tool_start":
      return toolStart(event);
    case "tool_call":
      return toolCall(event);
    case "assistant":
      return assistant(event);
    case "run_finished":
      return runFinished(event);
    case "scene_reset":
      return note("Scene reset: the cubes are back where they started.");
    default:
      return undefined;
  }
}

/** The first event of every connection: who the server is and what it is doing. */
function hello(event) {
  if (ui.session !== null && ui.session !== event.session) {
    for (const run of runs.values()) {
      if (run.finished) continue;
      settle(run, NaN, () => "interrupted");
      end(run, "failed", "interrupted", "No result: the server stopped.");
    }
    note("The server restarted.");
    ui.lastSeq = 0;
  }
  ui.session = event.session;
  ui.connection = "live";
  ui.state = event.state;
  render();
  if (cameraWanted()) setCamera(true); // the stream ended with the connection, or never began
}

function note(text) {
  byId("log").append(el("li", { className: "log-note" }, text));
}

// ---------------------------------------------------------------------------- runs

/** The card of a run, made the first time the run is mentioned. */
function card(number) {
  const key = `${ui.session}:${number}`;
  let run = runs.get(key);
  if (!run) {
    const model = el("span", { className: "run-model" });
    const badge = el("span", { className: "badge", "data-kind": "running" }, "running");
    const instruction = el("p", { className: "instruction", hidden: true });
    const steps = el("ol", { className: "steps" });
    const node = el(
      "li",
      { className: "run" },
      el("div", { className: "run-head" }, el("span", { className: "run-title" }, `Run ${number}`), model, badge),
      instruction,
      steps,
    );
    run = { node, model, badge, instruction, steps, thinking: null, pending: null, finished: false };
    runs.set(key, run);
    byId("log").append(node);
  }
  return run;
}

function runStarted(event) {
  const run = card(event.run);
  run.model.textContent = event.model;
  run.instruction.textContent = event.instruction;
  run.instruction.hidden = false;
}

function modelRequest(event) {
  const run = card(event.run);
  settle(run, event.time);
  const elapsed = el("span", { className: "elapsed" });
  const node = el(
    "li",
    { className: "step thinking" },
    el("span", { className: "spinner", "aria-hidden": "true" }),
    `Turn ${event.turn} · thinking `,
    elapsed,
  );
  run.thinking = { node, elapsed, turn: event.turn, since: event.time };
  run.steps.append(node);
  tick();
}

/** Turns the run's "thinking" line, if it has one, into how long the model took. */
function settle(run, time, ending = (took) => `model replied in ${took}`) {
  if (!run.thinking) return;
  const { node, turn, since } = run.thinking;
  run.thinking = null;
  node.className = "step thought";
  node.replaceChildren(`Turn ${turn} · ${ending(formatSeconds(time - since))}`);
}

/** Every second: how long each model that is thinking has been at it. */
function tick() {
  const now = Date.now() / 1000;
  for (const run of runs.values()) {
    if (run.thinking) run.thinking.elapsed.textContent = formatSeconds(Math.max(0, now - run.thinking.since), true);
  }
}

function toolRow(name, args) {
  const result = el("div", { className: "result" });
  const node = el(
    "li",
    { className: "step tool" },
    el(
      "div",
      { className: "call-line" },
      el("span", { className: "icon", "aria-hidden": "true" }),
      el("code", { className: "call" }, formatCall(name, args)),
    ),
    result,
  );
  return { node, result };
}

function showResult(row, result, isError) {
  row.node.classList.remove("pending");
  row.node.classList.add(isError ? "error" : "ok");
  const { summary, detail } = describeResult(result, isError);
  row.result.replaceChildren(
    detail ? el("details", {}, el("summary", {}, summary), el("pre", {}, detail)) : summary,
  );
}

function toolStart(event) {
  const run = card(event.run);
  settle(run, event.time);
  const row = toolRow(event.name, event.arguments);
  row.node.classList.add("pending");
  run.pending = row;
  run.steps.append(row.node);
}

function toolCall(event) {
  const run = card(event.run);
  settle(run, event.time);
  let row = run.pending;
  run.pending = null;
  if (!row) {
    row = toolRow(event.name, event.arguments); // its start is no longer kept
    run.steps.append(row.node);
  }
  showResult(row, event.result, event.is_error);
}

function assistant(event) {
  const run = card(event.run);
  settle(run, event.time);
  run.steps.append(
    event.content
      ? el("li", { className: "step answer" }, event.content)
      : el("li", { className: "step thought" }, "The model ended without an answer."),
  );
}

function runFinished(event) {
  const run = card(event.run);
  const reason = event.stop_reason;
  const outcome = OUTCOMES[reason] || { kind: "failed", badge: String(reason), text: String(reason) };
  if (reason === "stopped") settle(run, event.time, (took) => `stopped while the model was thinking, after ${took}`);
  else if (reason === "model_error") settle(run, event.time, (took) => `the model call failed after ${took}`);
  else settle(run, event.time);
  end(run, outcome.kind, outcome.badge, reason === "stopped" ? "Stopped before the result came back." : undefined);
  if ((reason === "model_error" || reason === "error") && event.final_message) {
    run.steps.append(el("li", { className: "step failure" }, event.final_message));
  }
  const parts = [
    outcome.text,
    plural(event.turns, "turn"),
    plural(event.tool_calls, "tool call"),
    plural(event.tool_errors, "tool error"),
    formatSeconds(event.seconds),
  ];
  run.steps.append(el("li", { className: "step run-summary" }, parts.filter(Boolean).join(" · ")));
}

/** Marks a run finished: its badge, and a tool call still waiting for its result. */
function end(run, kind, badge, pendingText = "No result: the run ended first.") {
  run.finished = true;
  run.badge.dataset.kind = kind;
  run.badge.textContent = badge;
  if (run.pending) {
    run.pending.node.classList.replace("pending", "stopped");
    run.pending.result.textContent = pendingText;
    run.pending = null;
  }
}

// ---------------------------------------------------------------------------- controls

async function runInstruction(event) {
  event.preventDefault();
  if (byId("run").disabled) return;
  const instruction = byId("instruction").value.trim();
  const model = byId("model").value;
  if (!model) {
    showError("Choose a model that can call tools.");
    return;
  }
  if (!instruction) {
    byId("instruction").focus();
    showError("Type an instruction for the robot.");
    return;
  }
  ui.busy = true;
  render();
  try {
    const started = await postJSON("/api/run", { instruction, model });
    showError("");
    if (ui.state.status === "idle" && started.run > ui.state.run) {
      // Until the server's own update arrives, so Run can't be pressed twice.
      ui.state = { ...ui.state, status: "running", run: started.run, model, instruction };
    }
  } catch (error) {
    showError(error.message);
  } finally {
    ui.busy = false;
    render();
  }
}

async function stopRun() {
  byId("stop").disabled = true;
  try {
    await postJSON("/api/stop");
  } catch (error) {
    showError(error.message);
    render();
  }
}

async function resetScene() {
  ui.busy = true;
  render();
  byId("reset").textContent = "Resetting…";
  try {
    await postJSON("/api/reset");
    showError("");
  } catch (error) {
    showError(error.message);
  } finally {
    ui.busy = false;
    byId("reset").textContent = "Reset scene";
    render();
  }
}

async function switchCamera(radio) {
  if (!radio.checked) return;
  try {
    await postJSON("/api/camera", { camera: radio.value });
  } catch (error) {
    showError(error.message);
    render(); // put the switch back
  }
}

function cameraWanted() {
  return !document.hidden && ui.tab === "live";
}

function setCamera(on) {
  // A new URL each time: the same one could be served from the image cache, frozen.
  byId("camera").src = on ? `/api/stream.mjpg?t=${Date.now()}` : BLANK;
  ui.cameraOn = on;
}

function remembered() {
  try {
    return localStorage.getItem(MODEL_KEY);
  } catch {
    return null;
  }
}

async function loadModels() {
  const select = byId("model");
  const hint = byId("model-hint");
  const button = byId("refresh-models");
  button.disabled = true;
  let data;
  try {
    data = await getJSON("/api/models");
  } catch (error) {
    data = { models: [], error: error.message };
  } finally {
    button.disabled = false;
  }
  const models = Array.isArray(data.models) ? data.models : [];
  const wanted = select.value || remembered();
  const usable = models.filter((model) => model.tools);
  const others = models.filter((model) => !model.tools);
  const options = usable.map((model) => el("option", { value: model.name }, model.name));
  if (!usable.length) {
    options.push(
      el("option", { value: "", disabled: true }, data.error ? "Ollama is not reachable" : "No model can call tools"),
    );
  }
  if (others.length) {
    options.push(
      el(
        "optgroup",
        { label: "Cannot call tools" },
        others.map((model) => el("option", { value: model.name, disabled: true, title: model.problem }, model.name)),
      ),
    );
  }
  select.replaceChildren(...options);
  if (usable.some((model) => model.name === wanted)) select.value = wanted;
  else select.value = usable.length ? usable[0].name : "";

  if (data.error) {
    const problem = capitalize(data.error);
    hint.textContent = `${/[.!?]$/.test(problem) ? problem : `${problem}.`} Start Ollama, then press ↻.`;
  }
  else if (!usable.length) {
    hint.textContent = "None of your Ollama models can call tools. Pull one, for example ollama pull qwen2.5:3b, then press ↻.";
  }
  hint.hidden = !(data.error || !usable.length);
}

// ---------------------------------------------------------------------------- results

async function loadResults() {
  const button = byId("refresh-results");
  button.disabled = true;
  try {
    ui.results = await getJSON("/api/results");
    renderResults();
  } catch (error) {
    const box = byId("results-error");
    box.textContent = error.message;
    box.hidden = false;
  } finally {
    button.disabled = false;
  }
}

function renderResults() {
  const data = ui.results;
  const episodes = Array.isArray(data.episodes) ? data.episodes : [];
  byId("results-source").textContent =
    `Results in ${data.dir}` + (data.updated ? `, updated ${formatDate(data.updated)}` : "");
  const error = byId("results-error");
  error.textContent = data.error || "";
  error.hidden = !data.error;
  byId("results-empty").hidden = episodes.length > 0 || Boolean(data.error);
  byId("results-content").hidden = episodes.length === 0;
  renderSummary(data.models && typeof data.models === "object" ? data.models : {});

  const filter = byId("episode-model");
  const current = filter.value;
  const names = [...new Set(episodes.map((episode) => String(episode.model)))].sort();
  filter.replaceChildren(el("option", { value: "" }, "All models"), names.map((name) => el("option", { value: name }, name)));
  filter.value = names.includes(current) ? current : "";
  renderEpisodes();
}

function renderSummary(models) {
  const rows = Object.entries(models).map(([name, entry]) => {
    const tiers = entry.by_tier || {};
    const fill = el("span");
    fill.style.width = `${entry.total ? (100 * entry.solved) / entry.total : 0}%`;
    const row = el(
      "tr",
      { title: `Show the episodes of ${name}` },
      el("th", { scope: "row" }, name),
      TIERS.map((tier) =>
        el("td", { className: "num" }, tiers[tier] ? `${tiers[tier].solved}/${tiers[tier].total}` : "–"),
      ),
      el("td", { className: "num" }, `${entry.solved}/${entry.total}`, el("span", { className: "bar", "aria-hidden": "true" }, fill)),
      el("td", { className: "num" }, String(entry.tool_errors)),
    );
    row.addEventListener("click", () => {
      byId("episode-model").value = name;
      renderEpisodes();
    });
    return row;
  });
  byId("summary-body").replaceChildren(...rows);
}

function episodeKey(episode) {
  return `${episode.model}\n${episode.task}`;
}

function tierRank(episode) {
  const rank = TIERS.indexOf(episode.tier);
  return rank < 0 ? TIERS.length : rank;
}

function renderEpisodes() {
  const model = byId("episode-model").value;
  const all = ui.results && Array.isArray(ui.results.episodes) ? ui.results.episodes : [];
  const episodes = all
    .filter((episode) => !model || String(episode.model) === model)
    .sort((a, b) => String(a.model).localeCompare(String(b.model)) || tierRank(a) - tierRank(b));
  const solved = episodes.filter((episode) => episode.success === true).length;
  byId("episode-count").textContent = `${solved} of ${plural(episodes.length, "episode")} solved`;
  byId("episode-list").replaceChildren(...episodes.map(episodeItem));
}

function episodeItem(episode) {
  const solved = episode.success === true;
  const button = el(
    "button",
    {
      type: "button",
      className: `episode-item ${solved ? "ok" : "fail"}`,
      "aria-pressed": String(ui.selected === episodeKey(episode)),
    },
    el("span", { className: "verdict", "aria-hidden": "true" }, solved ? "✓" : "✗"),
    el(
      "span",
      { className: "episode-main" },
      el(
        "span",
        { className: "episode-title" },
        el("span", { className: "sr-only" }, solved ? "Solved:" : "Failed:"),
        el("strong", {}, String(episode.task)),
        el("span", { className: "tag" }, String(episode.tier)),
        el("span", { className: "episode-model" }, String(episode.model)),
      ),
      el("span", { className: "episode-reason", title: episode.reason }, episode.reason),
    ),
    el(
      "span",
      { className: "episode-stats" },
      [plural(episode.turns, "turn"), formatSeconds(episode.wall_time_s)].filter(Boolean).join(" · "),
    ),
  );
  button.addEventListener("click", () => selectEpisode(episode, button));
  return el("li", {}, button);
}

async function selectEpisode(episode, button) {
  const key = episodeKey(episode);
  ui.selected = key;
  for (const other of document.querySelectorAll(".episode-item")) {
    other.setAttribute("aria-pressed", String(other === button));
  }
  const box = renderEpisode(episode);
  if (!episode.transcript_url) return;
  try {
    const transcript = await getJSON(episode.transcript_url);
    if (ui.selected === key) renderTranscript(box, transcript);
  } catch (error) {
    if (ui.selected === key) {
      box.replaceChildren(el("p", { className: "error" }, `Cannot read the transcript: ${error.message}`));
    }
  }
}

/** The episode's verdict and video; returns the box its transcript goes in. */
function renderEpisode(episode) {
  const solved = episode.success === true;
  const facts = [
    episode.tier ? `${episode.tier} task` : "",
    plural(episode.turns, "turn"),
    plural(episode.tool_calls, "tool call"),
    plural(episode.tool_errors, "tool error"),
    typeof episode.wall_time_s === "number"
      ? `${formatSeconds(episode.wall_time_s)} (${formatSeconds(episode.sim_time_s)} simulated)`
      : "",
    EPISODE_ENDINGS[episode.stop_reason] || episode.stop_reason,
  ];
  const media = episode.video_url
    ? el("video", {
        className: "video",
        muted: true,
        autoplay: true,
        playsInline: true,
        controls: true,
        preload: "auto",
        src: episode.video_url,
      })
    : el("p", { className: "video-missing" }, "No video was recorded for this episode.");
  const transcript = el(
    "div",
    { className: "transcript" },
    el("p", { className: "hint" }, episode.transcript_url ? "Loading the transcript…" : "No transcript was saved for this episode."),
  );
  byId("episode").replaceChildren(
    el(
      "div",
      { className: "episode-head" },
      el("h2", {}, String(episode.task), el("span", { className: "episode-model" }, String(episode.model))),
      el("span", { className: "badge", "data-kind": solved ? "done" : "failed" }, solved ? "solved" : "failed"),
    ),
    el("p", { className: "check" }, el("strong", {}, "Check: "), episode.reason),
    el("p", { className: "hint" }, facts.filter(Boolean).join(" · ")),
    media,
    transcript,
  );
  return transcript;
}

function renderTranscript(box, transcript) {
  const calls = Array.isArray(transcript.tool_calls) ? transcript.tool_calls : [];
  const steps = el("ol", { className: "steps" });
  for (const call of calls) {
    const row = toolRow(call.name, call.arguments);
    showResult(row, call.result, call.is_error);
    steps.append(row.node);
  }
  box.replaceChildren(
    el("h3", {}, "Instruction"),
    el("p", { className: "instruction" }, String(transcript.instruction ?? "")),
    el("h3", {}, `Tool calls (${calls.length})`),
    calls.length ? steps : el("p", { className: "hint" }, "The model called no tools."),
    el("h3", {}, "Final answer"),
    transcript.final_message
      ? el("p", { className: "answer" }, String(transcript.final_message))
      : el("p", { className: "hint" }, "The model gave no final answer."),
  );
}

// ---------------------------------------------------------------------------- page

function showTab(name) {
  ui.tab = name;
  for (const [tab, button, panel] of [
    ["live", "tab-live", "live"],
    ["results", "tab-results", "results"],
  ]) {
    byId(button).setAttribute("aria-selected", String(tab === name));
    byId(panel).hidden = tab !== name;
  }
  history.replaceState(null, "", name === "results" ? "#results" : location.pathname);
  if (name === "results" && ui.results === null) loadResults();
  if (!cameraWanted()) setCamera(false);
  else if (!ui.cameraOn && ui.connection === "live") setCamera(true);
}

function visibilityChanged() {
  if (document.hidden) {
    // Browsers open at most six connections to a server, and a visible tab holds two
    // (events and camera): hidden tabs let theirs go, and catch up when shown again.
    if (ui.source) ui.source.close();
    ui.source = null;
    setCamera(false);
  } else {
    connectEvents();
  }
}

function start() {
  byId("tab-live").addEventListener("click", () => showTab("live"));
  byId("tab-results").addEventListener("click", () => showTab("results"));
  byId("refresh-models").addEventListener("click", loadModels);
  byId("refresh-results").addEventListener("click", loadResults);
  byId("episode-model").addEventListener("change", renderEpisodes);
  byId("model").addEventListener("change", () => {
    try {
      localStorage.setItem(MODEL_KEY, byId("model").value);
    } catch {
      // storage is off: the choice lasts until the page is reloaded
    }
  });
  const instruction = byId("instruction");
  instruction.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      byId("run-form").requestSubmit();
    }
  });
  for (const chip of document.querySelectorAll(".chip")) {
    chip.addEventListener("click", () => {
      instruction.value = chip.textContent;
      instruction.focus();
    });
  }
  byId("run-form").addEventListener("submit", runInstruction);
  byId("stop").addEventListener("click", stopRun);
  byId("reset").addEventListener("click", resetScene);
  for (const radio of document.querySelectorAll('input[name="camera"]')) {
    radio.addEventListener("change", () => switchCamera(radio));
  }
  document.addEventListener("visibilitychange", visibilityChanged);

  showTab(location.hash === "#results" ? "results" : "live");
  render();
  loadModels();
  if (!document.hidden) connectEvents();
  setInterval(tick, 1000);
}

start();
