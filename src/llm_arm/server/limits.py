"""Where the gripper may go (the workspace) and the joints' ranges, as readable refusals."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from llm_arm.sim.env import ARM_JOINTS

# With the gripper pointing down, the wrist (where the axes of joints 5 and 6 cross) is
# 0.2104 m above the fingertip centre and 0.088 m to its side; the shoulder is 0.333 m up.
WRIST_ABOVE_TCP = 0.107 + 0.1034
WRIST_SIDE_OFFSET = 0.088
SHOULDER_Z = 0.333
_EPS = 1e-9


def fmt(value: float) -> str:
    """A length or angle with up to 3 decimals and no trailing zeros: 0.25, 0.015, -0.45."""
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


@dataclass(frozen=True)
class Workspace:
    """A box, cut by how far the arm reaches horizontally at each height. The region is convex."""

    x: tuple[float, float] = (0.25, 0.75)
    y: tuple[float, float] = (-0.45, 0.45)
    z: tuple[float, float] = (0.015, 0.55)
    max_radius: float = 0.75  # horizontal distance from the base's z axis (m)
    arm_reach: float = 0.70  # shoulder to wrist, 2 cm short of the Panda's full stretch (m)

    def max_radius_at(self, z: float) -> float:
        """How far from the base's z axis a downward-pointing gripper may go at height z."""
        rise = z - (SHOULDER_Z - WRIST_ABOVE_TCP)  # wrist height above the shoulder
        if abs(rise) >= self.arm_reach:
            return 0.0
        return min(self.max_radius, WRIST_SIDE_OFFSET + math.sqrt(self.arm_reach**2 - rise**2))

    def taper_start(self) -> float:
        """The height above which the reach shrinks below ``max_radius``."""
        flat = self.max_radius - WRIST_SIDE_OFFSET
        return SHOULDER_Z - WRIST_ABOVE_TCP + math.sqrt(max(self.arm_reach**2 - flat**2, 0.0))

    def violations(self, point: Sequence[float]) -> list[str]:
        """One sentence per bound the point breaks; empty if it is inside."""
        x, y, z = (float(v) for v in point)
        messages = []
        for axis, value, (low, high) in (("x", x, self.x), ("y", y, self.y), ("z", z, self.z)):
            if value < low - _EPS:
                messages.append(
                    f"{axis} = {fmt(value)} m is below the workspace minimum {axis} = {fmt(low)} m"
                )
            elif value > high + _EPS:
                messages.append(
                    f"{axis} = {fmt(value)} m is above the workspace maximum {axis} = {fmt(high)} m"
                )
        radius = math.hypot(x, y)
        height = min(max(z, self.z[0]), self.z[1])
        reach = self.max_radius_at(height)
        if radius > reach + _EPS:
            messages.append(
                f"the point is {radius:.2f} m from the robot base horizontally, beyond the arm's "
                f"reach of {reach:.2f} m at z = {fmt(height)} m"
            )
        return messages

    def contains(self, point: Sequence[float]) -> bool:
        return not self.violations(point)

    def as_dict(self) -> dict:
        start, top = self.taper_start(), self.z[1]
        middle = (start + top) / 2
        return {
            "x_m": list(self.x),
            "y_m": list(self.y),
            "z_m": list(self.z),
            "max_reach_m": self.max_radius,
            "reach_note": (
                "Reach is the horizontal distance from the robot base (x = 0, y = 0). It is "
                f"{self.max_radius:.2f} m up to z = {start:.2f} m, then shrinks: "
                f"{self.max_radius_at(middle):.2f} m at z = {middle:.2f} m, "
                f"{self.max_radius_at(top):.2f} m at z = {top:.2f} m."
            ),
        }


def joint_violations(
    q: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    names: Sequence[str] = ARM_JOINTS,
) -> list[str]:
    """One sentence per joint outside its range."""
    messages = []
    for name, value, low, high in zip(names, np.asarray(q), lower, upper, strict=True):
        if value < low - _EPS or value > high + _EPS:
            messages.append(
                f"{name} would have to be at {value:.2f} rad, outside its range "
                f"[{low:.2f}, {high:.2f}] rad"
            )
    return messages
