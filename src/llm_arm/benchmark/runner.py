"""Run benchmark episodes: one model, one task, a fresh simulation each time.

``llm-arm-bench --model qwen2.5:3b`` runs all 20 tasks and writes, under ``--out``:

- ``<model>/<task>.mp4``: the recording (unless ``--no-video``),
- ``<model>/<task>.json``: the transcript and the check's verdict,
- ``results.json``: one line per episode and a per-model summary. Runs into the same folder
  add up: a model run again replaces only its own episodes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import anyio
import ollama
from mcp import Client

from llm_arm.agent.agent import ChatClient, OllamaAgent, ToolCallRecord
from llm_arm.benchmark.oracle import ORACLE, OracleChatClient
from llm_arm.benchmark.tasks import TASKS, Task, get_task
from llm_arm.server.mcp_server import create_server
from llm_arm.server.skills import RobotSkills
from llm_arm.sim.env import CUBE_NAMES, ArmEnv

TIERS = ("easy", "medium", "hard")
SETTLE_S = 1.0  # physics after the last reply, so a dropped cube lands before the check


@dataclass
class EpisodeResult:
    task: str
    tier: str
    model: str
    instruction: str
    success: bool
    reason: str
    stop_reason: str
    turns: int
    final_message: str
    tool_calls: list[ToolCallRecord]
    messages: list[dict[str, Any]] = field(repr=False)
    wall_time_s: float
    sim_time_s: float
    video: str | None = None

    @property
    def tool_errors(self) -> int:
        return sum(call.is_error for call in self.tool_calls)

    def summary(self) -> dict[str, Any]:
        """The episode as a line of ``results.json``."""
        return {
            "model": self.model,
            "task": self.task,
            "tier": self.tier,
            "success": self.success,
            "reason": self.reason,
            "stop_reason": self.stop_reason,
            "turns": self.turns,
            "tool_calls": len(self.tool_calls),
            "tool_errors": self.tool_errors,
            "wall_time_s": round(self.wall_time_s, 2),
            "sim_time_s": round(self.sim_time_s, 2),
            "video": self.video,
        }

    def transcript(self) -> dict[str, Any]:
        """Everything about the episode, for ``<model>/<task>.json``."""
        return {
            **self.summary(),
            "instruction": self.instruction,
            "final_message": self.final_message,
            "tool_calls": [asdict(call) for call in self.tool_calls],
            "messages": self.messages,
        }


async def run_episode(
    task: Task,
    *,
    model: str,
    chat_client: ChatClient | None = None,
    host: str | None = None,
    video_path: str | Path | None = None,
    camera: str = "angled",
    width: int = 640,
    height: int = 480,
    max_turns: int | None = None,
) -> EpisodeResult:
    """Run ``task`` once with ``model`` (``"oracle"`` plays the scripted solution)."""
    env = ArmEnv()
    env.reset(task.initial)
    initial = {name: env.object_state(name).pos.copy() for name in CUBE_NAMES}
    if chat_client is None and model == ORACLE:
        chat_client = OracleChatClient(task)
    recorder = None
    if video_path is not None:
        from llm_arm.sim.recorder import VideoRecorder  # noqa: PLC0415 - needs OpenGL

        Path(video_path).parent.mkdir(parents=True, exist_ok=True)
        recorder = VideoRecorder(env, video_path, camera=camera, width=width, height=height)
    start, sim_start = time.perf_counter(), env.time
    try:
        async with Client(create_server(RobotSkills(env))) as client:
            agent = OllamaAgent(
                client,
                model=model,
                chat_client=chat_client,
                host=host,
                max_turns=max_turns or task.max_turns,
            )
            result = await agent.run(task.instruction)
        env.step(round(SETTLE_S / env.model.opt.timestep))
        verdict = task.check(env, initial)
    finally:
        if recorder is not None:
            recorder.close()
    return EpisodeResult(
        task=task.id,
        tier=task.tier,
        model=model,
        instruction=task.instruction,
        success=verdict.success,
        reason=verdict.reason,
        stop_reason=result.stop_reason,
        turns=result.turns,
        final_message=result.final_message,
        tool_calls=result.tool_calls,
        messages=result.messages,
        wall_time_s=time.perf_counter() - start,
        sim_time_s=env.time - sim_start,
        video=None if video_path is None else str(video_path),
    )


def model_dir(out_dir: Path, model: str) -> Path:
    """Folder for a model's files: ``qwen2.5:3b`` becomes ``qwen2.5_3b``."""
    return Path(out_dir) / re.sub(r"[^A-Za-z0-9._-]", "_", model)


def check_model(model: str, host: str | None = None) -> str | None:
    """None if Ollama can serve ``model`` with tool calling, else why not."""
    try:
        info = ollama.Client(host=host).show(model)
    except ollama.ResponseError as error:
        return f"Ollama cannot serve {model!r}: {error.error}"
    except Exception as error:  # connection refused, timeout, bad host
        return f"cannot reach Ollama: {error}"
    capabilities = getattr(info, "capabilities", None)  # None from older Ollama servers
    if capabilities is not None and "tools" not in capabilities:
        return f"{model!r} does not support tool calling (it offers: {', '.join(capabilities)})"
    return None


def progress_line(episode: EpisodeResult) -> str:
    """One line per episode: verdict, effort, the check's reason, and why it stopped early."""
    verdict = "PASS" if episode.success else "FAIL"
    turns = f"{episode.turns} turn{'s' if episode.turns != 1 else ''}"
    line = (
        f"{episode.model}  {episode.task:<20} {episode.tier:<6} {verdict}  {turns}, "
        f"{episode.tool_errors} tool errors, {episode.wall_time_s:.1f} s: {episode.reason}"
    )
    if episode.stop_reason == "model_error":
        line += f" (model error: {episode.final_message.removeprefix('Model error: ')})"
    elif episode.stop_reason == "max_turns":
        line += f" (no final answer within {episode.turns} turns)"
    return line


def _totals(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for episode in episodes:
        entry = models.setdefault(
            episode["model"], {"solved": 0, "total": 0, "tool_errors": 0, "by_tier": {}}
        )
        tier = entry["by_tier"].setdefault(episode["tier"], {"solved": 0, "total": 0})
        for counts in (entry, tier):
            counts["solved"] += int(episode["success"])
            counts["total"] += 1
        entry["tool_errors"] += episode["tool_errors"]
    return models


def _write_results(out_dir: Path, results: list[EpisodeResult]) -> dict[str, Any]:
    path = out_dir / "results.json"
    episodes: list[dict[str, Any]] = []
    if path.exists():
        try:
            episodes = list(json.loads(path.read_text(encoding="utf-8"))["episodes"])
        except (OSError, ValueError, KeyError, TypeError):
            episodes = []
    rerun = {(r.model, r.task) for r in results}
    episodes = [e for e in episodes if (e.get("model"), e.get("task")) not in rerun]
    episodes += [r.summary() for r in results]
    summary = {
        "updated": datetime.now().isoformat(timespec="seconds"),
        "models": _totals(episodes),
        "episodes": episodes,
    }
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def format_table(models: dict[str, Any]) -> str:
    rows = [("model", *TIERS, "total", "tool errors")]
    for model, entry in models.items():
        tiers = entry["by_tier"]
        cells = [f"{tiers[t]['solved']}/{tiers[t]['total']}" if t in tiers else "-" for t in TIERS]
        rows.append(
            (model, *cells, f"{entry['solved']}/{entry['total']}", str(entry["tool_errors"]))
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(
            cell.ljust(w) if i == 0 else cell.rjust(w)
            for i, (cell, w) in enumerate(zip(row, widths, strict=True))
        )
        for row in rows
    )


def _print_now(line: str) -> None:
    print(line, flush=True)  # progress shows even when stdout is a file or a pipe


def run_benchmark(
    models: Sequence[str],
    tasks: Sequence[Task],
    out_dir: str | Path,
    *,
    record: bool = True,
    host: str | None = None,
    camera: str = "angled",
    width: int = 640,
    height: int = 480,
    log: Callable[[str], None] = _print_now,
) -> list[EpisodeResult]:
    """Run every task with every model; writes videos, transcripts and ``results.json``.

    A model Ollama cannot serve is skipped with a message (no episodes are recorded for it).
    ``log`` gets one line per episode; by default they are printed as they happen.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[EpisodeResult] = []

    async def run_all() -> None:
        for model in models:
            if model != ORACLE and (problem := check_model(model, host)) is not None:
                log(f"Skipping {model}: {problem}")
                continue
            folder = model_dir(out_dir, model)
            folder.mkdir(parents=True, exist_ok=True)
            for task in tasks:
                video = folder / f"{task.id}.mp4" if record else None
                episode = await run_episode(
                    task,
                    model=model,
                    host=host,
                    video_path=video,
                    camera=camera,
                    width=width,
                    height=height,
                )
                if video is not None:
                    episode.video = video.relative_to(out_dir).as_posix()
                (folder / f"{task.id}.json").write_text(
                    json.dumps(episode.transcript(), indent=2), encoding="utf-8"
                )
                results.append(episode)
                _write_results(out_dir, results)
                log(progress_line(episode))

    anyio.run(run_all)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-arm-bench",
        description="Run the 20 robot-arm tasks with one or more Ollama models.",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="an Ollama model with tool calling, or 'oracle' for the scripted solutions "
        "(repeatable)",
    )
    parser.add_argument("--tasks", nargs="+", metavar="ID", help="task ids (default: all 20)")
    parser.add_argument("--list", action="store_true", help="list the tasks and exit")
    parser.add_argument("--no-video", action="store_true", help="don't record MP4s")
    parser.add_argument("--out", default="results", help="output folder (default: results)")
    parser.add_argument("--host", help="Ollama URL (default: $OLLAMA_HOST or localhost:11434)")
    parser.add_argument("--camera", default="angled", help="camera to record: angled, front, top")
    args = parser.parse_args(argv)

    if args.list:
        for task in TASKS:
            print(f"{task.id:<20} {task.tier:<6} {task.instruction}")
        return 0
    if not args.model:
        parser.error("give at least one --model")
    try:
        tasks = [get_task(task_id) for task_id in args.tasks] if args.tasks else TASKS
    except KeyError as error:
        parser.error(error.args[0])

    results = run_benchmark(
        args.model, tasks, args.out, record=not args.no_video, host=args.host, camera=args.camera
    )
    summary = (
        json.loads((Path(args.out) / "results.json").read_text(encoding="utf-8"))
        if results
        else None
    )
    if summary:
        print()
        print(format_table(summary["models"]))
        print(f"\nResults in {Path(args.out).resolve()}")
    ran = {r.model for r in results}
    return 0 if all(model in ran for model in args.model) else 1


if __name__ == "__main__":
    sys.exit(main())
