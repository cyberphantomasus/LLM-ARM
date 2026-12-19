import json
from types import SimpleNamespace

import imageio.v2 as imageio
import pytest
from fakes import ScriptedChat

from llm_arm.benchmark import runner
from llm_arm.benchmark.checks import CheckResult, near_xy, on_table, stacked
from llm_arm.benchmark.runner import run_benchmark, run_episode
from llm_arm.benchmark.tasks import TASKS, get_task
from llm_arm.sim.env import CUBE_NAMES, ArmEnv, CubePose

TASK_IDS = [task.id for task in TASKS]


def _start(task):
    env = ArmEnv()
    env.reset(task.initial)
    return env, {name: env.object_state(name).pos.copy() for name in CUBE_NAMES}


def test_twenty_unique_tasks():
    assert len(TASKS) == 20 and len(set(TASK_IDS)) == 20
    tiers = [task.tier for task in TASKS]
    assert (tiers.count("easy"), tiers.count("medium"), tiers.count("hard")) == (8, 7, 5)
    assert all(task.instruction.endswith(".") for task in TASKS)
    assert get_task("bin_red").tier == "easy"
    with pytest.raises(KeyError, match="no_such_task"):
        get_task("no_such_task")


def test_checks_on_a_known_scene():
    env = ArmEnv()
    env.reset({"red_cube": CubePose(0.5, 0.0), "blue_cube": CubePose(0.5, 0.0, z=0.061)})
    assert on_table(env, "red_cube").success and not on_table(env, "blue_cube").success
    assert stacked(env, "blue_cube", "red_cube").success
    assert not stacked(env, "red_cube", "blue_cube").success
    assert near_xy(env, "red_cube", (0.52, 0.0)).success
    result = near_xy(env, "red_cube", (0.6, 0.0))
    assert isinstance(result, CheckResult) and not result.success and "red_cube" in result.reason


@pytest.mark.parametrize("task", TASKS, ids=TASK_IDS)
def test_not_solved_at_start(task):
    env, initial = _start(task)
    result = task.check(env, initial)
    assert not result.success, result.reason
    assert result.reason


@pytest.mark.slow
@pytest.mark.anyio
@pytest.mark.parametrize("task", TASKS, ids=TASK_IDS)
async def test_oracle_solves(task):
    result = await run_episode(task, model="oracle")
    assert result.success, (
        f"{result.reason} | calls: {[(c.name, c.result) for c in result.tool_calls]}"
    )
    assert result.stop_reason == "final_answer"
    assert result.tool_errors == 0


@pytest.mark.slow
def test_benchmark_writes_results_and_video(tmp_path, rendering):
    results = run_benchmark(["oracle"], [get_task("bin_red")], tmp_path, width=320, height=240)
    assert len(results) == 1 and results[0].success
    video = tmp_path / "oracle" / "bin_red.mp4"
    frames = imageio.mimread(video, memtest=False)
    assert len(frames) > 60 and frames[0].shape == (240, 320, 3)
    transcript = json.loads((tmp_path / "oracle" / "bin_red.json").read_text(encoding="utf-8"))
    assert transcript["success"] is True and transcript["tool_calls"][0]["name"] == "get_scene"
    assert transcript["messages"][1]["content"] == get_task("bin_red").instruction
    summary = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert summary["episodes"][0]["task"] == "bin_red"
    assert summary["models"]["oracle"]["solved"] == 1
    assert summary["episodes"][0]["video"].endswith("bin_red.mp4")


def test_model_names_become_safe_folder_names(tmp_path):
    assert runner.model_dir(tmp_path, "qwen2.5:3b").name == "qwen2.5_3b"
    assert runner.model_dir(tmp_path, "hf.co/org/model:Q4").name == "hf.co_org_model_Q4"


@pytest.mark.slow
def test_cli(tmp_path, capsys):
    code = runner.main(
        [
            "--model",
            "oracle",
            "--tasks",
            "bin_red",
            "place_xy",
            "--no-video",
            "--out",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "bin_red" in out and "place_xy" in out and "2/2" in out
    summary = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert [e["task"] for e in summary["episodes"]] == ["bin_red", "place_xy"]
    assert all(e["video"] is None for e in summary["episodes"])
    assert not list(tmp_path.rglob("*.mp4"))


BIN = {"x": 0.45, "y": -0.32}


def _move(name, x, y, **extra):
    return [("pick", {"object_name": name}), ("place", {"x": x, "y": y, **extra})]


WRONG_ANSWERS = {
    # task: (a plausible wrong solution, what the verdict must mention)
    "conditional": ([_move("blue_cube", **BIN)], "red_cube is on the table, not in the bin"),
    "closest_to_bin": ([_move("blue_cube", **BIN)], "red_cube is on the table"),
    "farthest_from_robot": ([_move("blue_cube", **BIN)], "red_cube is on the table"),
    "bin_red": (
        [_move("red_cube", 0.45, -0.36, yaw=90), _move("green_cube", 0.45, -0.28, yaw=90)],
        "green_cube should have stayed put",
    ),
    "hold_above": ([_move("blue_cube", 0.52, 0.06)], "blue_cube is on green_cube"),
    "row": (
        [
            _move("green_cube", 0.62, 0.0),
            _move("red_cube", 0.62, -0.14),
            _move("blue_cube", 0.62, 0.14),
        ],
        "y gaps red->green, green->blue",
    ),
}


@pytest.mark.slow
@pytest.mark.anyio
@pytest.mark.parametrize("task_id", WRONG_ANSWERS)
async def test_wrong_answers_fail(task_id):
    steps, expected = WRONG_ANSWERS[task_id]
    chat = ScriptedChat([*steps, "Done."])
    result = await run_episode(get_task(task_id), model="fake", chat_client=chat)
    assert result.tool_errors == 0, [c.result for c in result.tool_calls if c.is_error]
    assert not result.success
    assert expected in result.reason


@pytest.mark.slow
def test_results_accumulate_across_runs(tmp_path):
    for task_id in ("bin_red", "place_xy", "bin_red"):
        run_benchmark(["oracle"], [get_task(task_id)], tmp_path, record=False, log=lambda _: None)
    summary = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert [e["task"] for e in summary["episodes"]] == ["place_xy", "bin_red"]
    assert summary["models"]["oracle"] == {
        "solved": 2, "total": 2, "tool_errors": 0, "by_tier": {"easy": {"solved": 2, "total": 2}},
    }  # fmt: skip


def test_unreachable_ollama_skips_the_model(tmp_path, capsys):
    args = ["--model", "some-model", "--host", "http://127.0.0.1:9", "--tasks", "bin_red"]
    code = runner.main([*args, "--no-video", "--out", str(tmp_path)])
    assert code == 1
    assert "Skipping some-model: cannot reach Ollama" in capsys.readouterr().out
    assert not (tmp_path / "results.json").exists()


def test_list_and_unknown_task(capsys):
    assert runner.main(["--list"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 20 and lines[0].startswith("bin_red")
    with pytest.raises(SystemExit) as exit_info:
        runner.main(["--model", "oracle", "--tasks", "no_such_task"])
    assert exit_info.value.code == 2
    assert "no_such_task" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("capabilities", "problem"),
    [
        (["completion"], "does not support tool calling"),
        (["completion", "tools"], None),
        (None, None),  # older Ollama servers don't report capabilities
    ],
)
def test_check_model_needs_tool_calling(monkeypatch, capabilities, problem):
    class FakeClient:
        def __init__(self, host=None):
            pass

        def show(self, model):
            return SimpleNamespace(capabilities=capabilities)

    monkeypatch.setattr(runner.ollama, "Client", FakeClient)
    result = runner.check_model("some-model")
    if problem is None:
        assert result is None
    else:
        assert problem in result and "some-model" in result


def test_progress_line_shows_a_model_error(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "check_model", lambda model, host=None: None)
    lines = []
    results = run_benchmark(
        ["some-model"], [get_task("bin_red")], tmp_path, record=False,
        host="http://127.0.0.1:9", log=lines.append,
    )  # fmt: skip
    assert results[0].stop_reason == "model_error"
    assert "FAIL" in lines[0] and "model error:" in lines[0]
