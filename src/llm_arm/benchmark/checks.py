"""Success checks: each looks at the simulation and says whether a condition holds, and why.

``initial`` arguments map cube names to their centres when the episode started.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from llm_arm.sim.env import CUBE_HALF, ArmEnv

Positions = Mapping[str, np.ndarray]


@dataclass(frozen=True)
class CheckResult:
    success: bool
    reason: str


def all_of(*results: CheckResult) -> CheckResult:
    """Passes when every result passes; the reason lists the failures, or everything if none."""
    failed = [r for r in results if not r.success]
    shown = failed or list(results)
    return CheckResult(not failed, "; ".join(r.reason for r in shown))


def where(env: ArmEnv, name: str) -> str:
    """Where a cube is, in words: "in the bin", "on the table", "on red_cube", "in the gripper"."""
    on = env.resting_on(name)
    if on == "gripper":
        return "in the gripper"
    if env.in_bin(name):
        return "in the bin"
    if on in ("table", "floor"):
        return f"on the {on}"
    if on is None:
        return "not resting on anything"
    return f"on {on}"


def _distance_xy(env: ArmEnv, name: str, xy: Sequence[float]) -> float:
    pos = env.object_state(name).pos
    return math.hypot(pos[0] - xy[0], pos[1] - xy[1])


def in_bin(env: ArmEnv, name: str) -> CheckResult:
    ok = env.in_bin(name)
    return CheckResult(ok, f"{name} is {where(env, name)}" + ("" if ok else ", not in the bin"))


def out_of_bin(env: ArmEnv, name: str) -> CheckResult:
    """Resting on the table or on another cube, outside the bin and not held."""
    ok = not env.in_bin(name) and env.resting_on(name) not in ("gripper", "floor", None)
    return CheckResult(ok, f"{name} is {where(env, name)}")


def on_table(env: ArmEnv, name: str) -> CheckResult:
    ok = env.resting_on(name) == "table"
    return CheckResult(ok, f"{name} is {where(env, name)}" + ("" if ok else ", not on the table"))


def held(env: ArmEnv, name: str) -> CheckResult:
    ok = env.held_object() == name
    return CheckResult(ok, f"{name} is {where(env, name)}")


def near_xy(env: ArmEnv, name: str, xy: Sequence[float], tol: float = 0.03) -> CheckResult:
    d = _distance_xy(env, name, xy)
    ok = d <= tol
    reason = f"{name} is {d * 100:.1f} cm from ({xy[0]:.2f}, {xy[1]:.2f})"
    return CheckResult(ok, reason + ("" if ok else f", more than {tol * 100:.0f} cm"))


def stacked(env: ArmEnv, top: str, bottom: str) -> CheckResult:
    """``top`` rests on ``bottom`` and its centre is within half a cube of the centre below."""
    if env.resting_on(top) != bottom:
        return CheckResult(False, f"{top} is {where(env, top)}, not on {bottom}")
    offset = _distance_xy(env, top, env.object_state(bottom).pos)
    if offset > CUBE_HALF:
        return CheckResult(False, f"{top} is on {bottom} but {offset * 100:.1f} cm off centre")
    return CheckResult(True, f"{top} is on {bottom}")


def moved(env: ArmEnv, name: str, initial: Positions, tol: float = 0.02) -> CheckResult:
    """The cube's centre is more than ``tol`` from where it started."""
    d = float(np.linalg.norm(env.object_state(name).pos - initial[name]))
    if d > tol:
        return CheckResult(True, f"{name} moved {d * 100:.1f} cm")
    return CheckResult(False, f"{name} did not move")


def stayed(env: ArmEnv, name: str, initial: Positions, tol: float = 0.02) -> CheckResult:
    """The cube is still where it started (within ``tol``) and not held."""
    d = float(np.linalg.norm(env.object_state(name).pos - initial[name]))
    if d > tol or env.resting_on(name) == "gripper":
        return CheckResult(
            False, f"{name} should have stayed put but moved {d * 100:.1f} cm ({where(env, name)})"
        )
    return CheckResult(True, f"{name} stayed put")
