"""The 20 benchmark tasks.

Each task has a starting layout, an instruction, a check of the final state and an oracle:
a scripted solution that reads the scene as the model would see it (from ``get_scene``) and
yields the tool calls that solve the task. The oracles prove every task is solvable with the
six tools; ``llm-arm-bench --model oracle`` plays them.

Layouts keep cubes at least 10 cm apart and clear of the bin walls, so open fingers fit
around any cube. Gripper yaw 0 closes the fingers along y, yaw 90 along x.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from llm_arm.benchmark.checks import (
    CheckResult,
    Positions,
    all_of,
    held,
    in_bin,
    near_xy,
    on_table,
    out_of_bin,
    stacked,
    stayed,
)
from llm_arm.sim.env import ArmEnv, CubePose

ToolCall = tuple[str, dict[str, Any]]
Oracle = Callable[[dict], Generator[ToolCall, str, None]]
Check = Callable[[ArmEnv, Positions], CheckResult]
Tier = Literal["easy", "medium", "hard"]

RED, GREEN, BLUE = "red_cube", "green_cube", "blue_cube"


@dataclass(frozen=True)
class Task:
    id: str
    tier: Tier
    instruction: str
    initial: Mapping[str, CubePose]
    check: Check = field(repr=False)
    oracle: Oracle = field(repr=False)
    max_turns: int = 25


# ---------------------------------------------------------------- oracle helpers


def _pos(scene: dict, name: str) -> tuple[float, float, float]:
    return tuple(next(o["position"] for o in scene["objects"] if o["name"] == name))


def _bin(scene: dict) -> tuple[float, float]:
    x, y, _ = scene["bin"]["center"]
    return x, y


def _move(
    name: str, x: float, y: float, yaw: float | None = None
) -> Generator[ToolCall, str, None]:
    """Pick ``name`` up and put it down at (x, y)."""
    yield "pick", {"object_name": name}
    args: dict[str, Any] = {"x": round(x, 3), "y": round(y, 3)}
    if yaw is not None:
        args["yaw"] = yaw
    yield "place", args


def _to_bin(name: str, dx: float = 0.0, dy: float = 0.0) -> Oracle:
    def oracle(scene: dict) -> Generator[ToolCall, str, None]:
        x, y = _bin(scene)
        yield from _move(name, x + dx, y + dy)

    return oracle


def _others_stayed(env: ArmEnv, initial: Positions, *names: str) -> list[CheckResult]:
    return [stayed(env, name, initial) for name in names]


DEFAULT = {RED: CubePose(0.42, -0.08), GREEN: CubePose(0.52, 0.06), BLUE: CubePose(0.40, 0.20)}


# ---------------------------------------------------------------- easy


def _check_bin_one(target: str, *others: str) -> Check:
    return lambda env, initial: all_of(in_bin(env, target), *_others_stayed(env, initial, *others))


def _check_place_xy(env: ArmEnv, initial: Positions) -> CheckResult:
    return all_of(
        near_xy(env, GREEN, (0.62, 0.18), tol=0.02),
        on_table(env, GREEN),
        *_others_stayed(env, initial, RED, BLUE),
    )


def _oracle_place_xy(scene: dict) -> Generator[ToolCall, str, None]:
    yield from _move(GREEN, 0.62, 0.18)


def _check_shift_left(env: ArmEnv, initial: Positions) -> CheckResult:
    x, y, _ = initial[RED]
    return all_of(
        near_xy(env, RED, (x, y + 0.10)),
        on_table(env, RED),
        *_others_stayed(env, initial, GREEN, BLUE),
    )


def _oracle_shift_left(scene: dict) -> Generator[ToolCall, str, None]:
    x, y, _ = _pos(scene, RED)
    yield from _move(RED, x, y + 0.10)


def _check_stack_blue_on_red(env: ArmEnv, initial: Positions) -> CheckResult:
    return all_of(stacked(env, BLUE, RED), on_table(env, RED), stayed(env, GREEN, initial))


def _oracle_stack_blue_on_red(scene: dict) -> Generator[ToolCall, str, None]:
    x, y, _ = _pos(scene, RED)
    yield from _move(BLUE, x, y)


def _check_out_of_bin(env: ArmEnv, initial: Positions) -> CheckResult:
    return all_of(on_table(env, GREEN), *_others_stayed(env, initial, RED, BLUE))


def _oracle_out_of_bin(scene: dict) -> Generator[ToolCall, str, None]:
    yield from _move(GREEN, 0.60, -0.10)


def _check_hold_above(env: ArmEnv, initial: Positions) -> CheckResult:
    blue, green = env.object_state(BLUE).pos, env.object_state(GREEN).pos
    offset = math.hypot(*(blue[:2] - green[:2]))
    height = float(blue[2] - green[2])
    over = CheckResult(
        offset <= 0.03 and 0.08 <= height <= 0.20,
        f"blue_cube is {height * 100:.0f} cm above green_cube and {offset * 100:.1f} cm off to "
        "the side (needs 8-20 cm above, within 3 cm)",
    )
    return all_of(held(env, BLUE), over, stayed(env, GREEN, initial))


def _oracle_hold_above(scene: dict) -> Generator[ToolCall, str, None]:
    x, y, z = _pos(scene, GREEN)
    yield "pick", {"object_name": BLUE}
    yield "move_to", {"x": x, "y": y, "z": round(z + 0.12, 3)}


EASY = [
    Task(
        "bin_red",
        "easy",
        "Put the red cube in the bin.",
        DEFAULT,
        _check_bin_one(RED, GREEN, BLUE),
        _to_bin(RED),
    ),
    Task(
        "bin_green",
        "easy",
        "Put the green cube in the bin.",
        {RED: CubePose(0.38, 0.12), GREEN: CubePose(0.60, -0.05), BLUE: CubePose(0.50, 0.25)},
        _check_bin_one(GREEN, RED, BLUE),
        _to_bin(GREEN),
    ),
    Task(
        "bin_blue",
        "easy",
        "Put the blue cube in the bin.",
        {
            RED: CubePose(0.40, 0.05),
            GREEN: CubePose(0.55, 0.20),
            BLUE: CubePose(0.58, -0.08, yaw=math.radians(35)),
        },
        _check_bin_one(BLUE, RED, GREEN),
        _to_bin(BLUE),
    ),
    Task(
        "place_xy",
        "easy",
        "Move the green cube to x = 0.62 m, y = 0.18 m on the table.",
        DEFAULT,
        _check_place_xy,
        _oracle_place_xy,
    ),
    Task(
        "shift_left",
        "easy",
        "Move the red cube 10 cm to the robot's left.",
        {RED: CubePose(0.50, -0.05), GREEN: CubePose(0.62, 0.15), BLUE: CubePose(0.38, 0.22)},
        _check_shift_left,
        _oracle_shift_left,
    ),
    Task(
        "stack_blue_on_red",
        "easy",
        "Stack the blue cube on top of the red cube.",
        DEFAULT,
        _check_stack_blue_on_red,
        _oracle_stack_blue_on_red,
    ),
    Task(
        "out_of_bin",
        "easy",
        "Take the green cube out of the bin and put it on the table.",
        {
            RED: CubePose(0.42, -0.02),
            GREEN: CubePose(0.45, -0.32, z=0.031),
            BLUE: CubePose(0.40, 0.20),
        },
        _check_out_of_bin,
        _oracle_out_of_bin,
    ),
    Task(
        "hold_above",
        "easy",
        "Pick up the blue cube and hold it about 10 cm directly above the green cube.",
        DEFAULT,
        _check_hold_above,
        _oracle_hold_above,
    ),
]


# ---------------------------------------------------------------- medium


def _check_bin_two(env: ArmEnv, initial: Positions) -> CheckResult:
    return all_of(in_bin(env, RED), in_bin(env, GREEN), stayed(env, BLUE, initial))


def _oracle_bin_two(scene: dict) -> Generator[ToolCall, str, None]:
    x, y = _bin(scene)
    # Side by side along y, fingers closing along x so they miss the cube already there.
    yield from _move(RED, x, y - 0.04, yaw=90)
    yield from _move(GREEN, x, y + 0.04, yaw=90)


def _check_conditional(env: ArmEnv, initial: Positions) -> CheckResult:
    # The blue cube starts to the robot's right of the red cube (smaller y): red goes in the bin.
    return all_of(in_bin(env, RED), *_others_stayed(env, initial, BLUE, GREEN))


def _oracle_conditional(scene: dict) -> Generator[ToolCall, str, None]:
    blue_left = _pos(scene, BLUE)[1] > _pos(scene, RED)[1]
    yield from _to_bin(BLUE if blue_left else RED)(scene)


def _check_replace(env: ArmEnv, initial: Positions) -> CheckResult:
    return all_of(
        in_bin(env, RED),
        near_xy(env, GREEN, initial[RED][:2]),
        on_table(env, GREEN),
        stayed(env, BLUE, initial),
    )


def _oracle_replace(scene: dict) -> Generator[ToolCall, str, None]:
    x, y, _ = _pos(scene, RED)
    yield from _to_bin(RED)(scene)
    yield from _move(GREEN, x, y)


def _check_unstack(env: ArmEnv, initial: Positions) -> CheckResult:
    return all_of(in_bin(env, RED), out_of_bin(env, BLUE), stayed(env, GREEN, initial))


def _oracle_unstack(scene: dict) -> Generator[ToolCall, str, None]:
    yield from _move(BLUE, 0.62, 0.10)  # pick refuses a cube with another on top
    yield from _to_bin(RED)(scene)


def _check_max_reach(env: ArmEnv, initial: Positions) -> CheckResult:
    x, y, _ = env.object_state(BLUE).pos
    far = CheckResult(
        x >= 0.70 and abs(y) <= 0.03,
        f"blue_cube is at x = {x:.3f} m, y = {y:.3f} m (needs x >= 0.70 m and |y| <= 0.03 m)",
    )
    return all_of(far, on_table(env, BLUE), *_others_stayed(env, initial, RED, GREEN))


def _oracle_max_reach(scene: dict) -> Generator[ToolCall, str, None]:
    limits = scene["workspace"]
    x = min(limits["x_m"][1], limits["max_reach_m"]) - 0.005
    yield from _move(BLUE, x, 0.0)


MEDIUM = [
    Task(
        "bin_two",
        "medium",
        "Put the red cube and the green cube in the bin.",
        {RED: CubePose(0.40, -0.05), GREEN: CubePose(0.55, 0.10), BLUE: CubePose(0.42, 0.22)},
        _check_bin_two,
        _oracle_bin_two,
    ),
    Task(
        "closest_to_bin",
        "medium",
        "Put the cube that is closest to the bin into the bin.",
        # Distances to the bin centre: red 0.22 m, blue 0.28 m, green 0.42 m. Blue has the
        # smallest y, so "closest" has to be measured, not guessed from one coordinate.
        {RED: CubePose(0.36, -0.12), GREEN: CubePose(0.50, 0.10), BLUE: CubePose(0.68, -0.16)},
        _check_bin_one(RED, GREEN, BLUE),
        _to_bin(RED),
    ),
    Task(
        "farthest_from_robot",
        "medium",
        "Put the cube that is farthest from the robot's base into the bin.",
        # Distances from the base: red 0.64 m, blue 0.58 m, green 0.36 m; blue has the largest x.
        {RED: CubePose(0.48, 0.42), GREEN: CubePose(0.35, -0.08), BLUE: CubePose(0.58, 0.02)},
        _check_bin_one(RED, GREEN, BLUE),
        _to_bin(RED),
    ),
    Task(
        "conditional",
        "medium",
        "If the blue cube is further to the robot's left than the red cube, put the blue cube "
        "in the bin. Otherwise put the red cube in the bin.",
        {RED: CubePose(0.45, 0.15), GREEN: CubePose(0.38, -0.12), BLUE: CubePose(0.58, -0.05)},
        _check_conditional,
        _oracle_conditional,
    ),
    Task(
        "replace",
        "medium",
        "Put the red cube in the bin, then put the green cube where the red cube was.",
        {RED: CubePose(0.50, 0.00), GREEN: CubePose(0.40, 0.22), BLUE: CubePose(0.62, 0.18)},
        _check_replace,
        _oracle_replace,
    ),
    Task(
        "unstack",
        "medium",
        "Put the red cube in the bin.",
        {
            RED: CubePose(0.50, 0.05),
            BLUE: CubePose(0.50, 0.05, z=0.061),
            GREEN: CubePose(0.40, 0.25),
        },
        _check_unstack,
        _oracle_unstack,
    ),
    Task(
        "max_reach",
        "medium",
        "Put the blue cube down as far in front of the robot as the arm can reach, on the line "
        "y = 0.",
        {RED: CubePose(0.40, -0.10), GREEN: CubePose(0.50, 0.15), BLUE: CubePose(0.38, 0.05)},
        _check_max_reach,
        _oracle_max_reach,
    ),
]


# ---------------------------------------------------------------- hard


def _check_clear_table(env: ArmEnv, initial: Positions) -> CheckResult:
    return all_of(in_bin(env, RED), in_bin(env, GREEN), in_bin(env, BLUE))


def _oracle_clear_table(scene: dict) -> Generator[ToolCall, str, None]:
    x, y = _bin(scene)
    for name, dy in ((RED, -0.05), (GREEN, 0.05), (BLUE, 0.0)):
        yield from _move(name, x, y + dy, yaw=90)


def _check_tower(env: ArmEnv, initial: Positions) -> CheckResult:
    return all_of(on_table(env, GREEN), stacked(env, RED, GREEN), stacked(env, BLUE, RED))


def _oracle_tower(scene: dict) -> Generator[ToolCall, str, None]:
    x, y, _ = _pos(scene, GREEN)
    yield from _move(RED, x, y)
    yield from _move(BLUE, x, y)


ROW_X, ROW_SPACING = 0.62, 0.10


def _check_row(env: ArmEnv, initial: Positions) -> CheckResult:
    names = (RED, GREEN, BLUE)
    pos = {name: env.object_state(name).pos for name in names}
    gaps = [pos[GREEN][1] - pos[RED][1], pos[BLUE][1] - pos[GREEN][1]]
    in_line = CheckResult(
        all(abs(pos[name][0] - ROW_X) <= 0.03 for name in names),
        "cubes at x = " + ", ".join(f"{pos[name][0]:.3f}" for name in names) + " m",
    )
    spaced = CheckResult(
        all(abs(gap - ROW_SPACING) <= 0.03 for gap in gaps),
        "y gaps red->green, green->blue: " + ", ".join(f"{gap * 100:.1f} cm" for gap in gaps),
    )
    return all_of(*(on_table(env, name) for name in names), in_line, spaced)


def _oracle_row(scene: dict) -> Generator[ToolCall, str, None]:
    for name, y in ((GREEN, 0.0), (RED, -ROW_SPACING), (BLUE, ROW_SPACING)):
        yield from _move(name, ROW_X, y)


def _check_sort(env: ArmEnv, initial: Positions) -> CheckResult:
    def side(name: str, left: bool) -> CheckResult:
        y = float(env.object_state(name).pos[1])
        ok = y > 0.05 if left else y < -0.05
        return CheckResult(
            ok, f"{name} is at y = {y:.3f} m (needs {'> 0.05' if left else '< -0.05'})"
        )

    return all_of(
        side(RED, True),
        side(GREEN, False),
        side(BLUE, False),
        *(on_table(env, name) for name in (RED, GREEN, BLUE)),
    )


def _oracle_sort(scene: dict) -> Generator[ToolCall, str, None]:
    yield from _move(GREEN, 0.62, -0.12)
    yield from _move(BLUE, 0.30, -0.12)
    yield from _move(RED, 0.55, 0.15)


def _check_swap(env: ArmEnv, initial: Positions) -> CheckResult:
    return all_of(
        near_xy(env, RED, initial[BLUE][:2]),
        near_xy(env, BLUE, initial[RED][:2]),
        on_table(env, RED),
        on_table(env, BLUE),
        stayed(env, GREEN, initial),
    )


def _oracle_swap(scene: dict) -> Generator[ToolCall, str, None]:
    red, blue = _pos(scene, RED), _pos(scene, BLUE)
    yield from _move(RED, 0.62, -0.10)  # out of the way first
    yield from _move(BLUE, red[0], red[1])
    yield from _move(RED, blue[0], blue[1])


HARD = [
    Task(
        "clear_table",
        "hard",
        "Put all three cubes in the bin.",
        DEFAULT,
        _check_clear_table,
        _oracle_clear_table,
    ),
    Task(
        "tower",
        "hard",
        "Build a tower: the green cube at the bottom, the red cube in the middle and the blue "
        "cube on top.",
        {GREEN: CubePose(0.50, 0.00), RED: CubePose(0.40, 0.20), BLUE: CubePose(0.62, 0.15)},
        _check_tower,
        _oracle_tower,
    ),
    Task(
        "row",
        "hard",
        "Line the three cubes up in a straight row at x = 0.62 m: red, green and blue from the "
        "robot's right to its left, with their centres 10 cm apart.",
        {RED: CubePose(0.40, 0.18), GREEN: CubePose(0.38, -0.08), BLUE: CubePose(0.50, 0.05)},
        _check_row,
        _oracle_row,
    ),
    Task(
        "sort_left_right",
        "hard",
        "Sort the cubes: the red cube must end up on the robot's left side of the table "
        "(y > 0.05 m) and the green and blue cubes on its right side (y < -0.05 m). Keep all "
        "three on the table, out of the bin.",
        {RED: CubePose(0.45, -0.12), GREEN: CubePose(0.40, 0.15), BLUE: CubePose(0.58, 0.04)},
        _check_sort,
        _oracle_sort,
    ),
    Task(
        "swap",
        "hard",
        "Swap the positions of the red cube and the blue cube.",
        {RED: CubePose(0.42, -0.06), GREEN: CubePose(0.40, 0.22), BLUE: CubePose(0.58, 0.12)},
        _check_swap,
        _oracle_swap,
    ),
]

TASKS: list[Task] = [*EASY, *MEDIUM, *HARD]
_BY_ID = {task.id: task for task in TASKS}


def get_task(task_id: str) -> Task:
    try:
        return _BY_ID[task_id]
    except KeyError:
        raise KeyError(f"no task {task_id!r}; tasks: {', '.join(_BY_ID)}") from None
