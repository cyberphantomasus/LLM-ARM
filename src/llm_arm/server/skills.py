"""Pick-and-place skills: plan every motion, check it against the limits, then run it.

A skill plans all of its arm motion before the robot moves. A plan that leaves the
workspace, needs a joint outside its range or cannot be reached raises `SkillError`
and leaves the simulation exactly as it was. Problems that only show up while
moving (a grasp that closes on nothing, a cube that slips) also raise `SkillError`,
saying where things ended up.

Lengths are metres and angles radians here; the MCP server converts degrees.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from llm_arm.kinematics.ik import IKSolver
from llm_arm.kinematics.rotations import top_down_quat, wrap_angle
from llm_arm.server.limits import Workspace, fmt, joint_violations
from llm_arm.sim.env import (
    ARM_JOINTS,
    CUBE_COLORS,
    CUBE_HALF,
    CUBE_NAMES,
    GRIPPER_OPEN_WIDTH,
    ArmEnv,
)
from llm_arm.sim.motion import actuate_gripper, execute_path, path_duration

STEP_M = 0.005  # waypoint spacing along a straight line (m)
STEP_YAW = math.radians(2.0)  # waypoint spacing while turning (rad)
MAX_JOINT_JUMP = 0.2  # largest joint change allowed between neighbouring waypoints (rad)
RELEASE_GAP = 0.005  # height of a held cube above its support when it is let go (m)
MAX_PICK_TILT = math.radians(20.0)
MISS_NOTE = 0.005  # report a move that ends further than this from its target (m)
_DROP_TIME = 0.5  # s for a dropped cube to land
_NOT_ROBOT = np.array([1, 1, 0, 0, 1, 1], dtype=np.uint8)  # Menagerie puts robot geoms in 2, 3

FRAME = (
    "Metres, in the robot base frame: x forward from the base, y to the robot's left, z up; "
    "the table top is z = 0. The gripper always points straight down and its position is the "
    "centre between the fingertips. Yaw is in degrees about the vertical axis: 0 means the "
    "fingers close along y, 90 along x; yaw and yaw + 180 are the same grasp."
)

Waypoint = tuple[np.ndarray, float]  # fingertip-centre position, gripper yaw


class SkillError(Exception):
    """The robot refused a request or could not finish it; the message says why."""


@dataclass(frozen=True)
class _Segment:
    qs: np.ndarray  # joint waypoints, the first row is where the segment starts
    length: float  # length of the straight line in Cartesian space (m)


def _point(p: Iterable[float]) -> str:
    return "(" + ", ".join(fmt(float(v)) for v in p) + ")"


def _rounded(values: Iterable[float], digits: int = 3) -> list[float]:
    return [round(float(v), digits) for v in values]


def _where(obj: dict) -> str:
    """Where a cube is, for messages: "in the bin at (...)", "on red_cube at (...)"."""
    on = obj["on"]
    if obj["in_bin"]:
        place = "in the bin"
    elif on in ("table", "floor"):
        place = f"on the {on}"
    elif on is None:
        place = "not resting on anything"
    else:
        place = f"on {on}"
    return f"{place} at {_point(obj['position'])}"


def _closest_first(yaws: Iterable[float], current: float) -> list[float]:
    unique: list[float] = []
    for yaw in (wrap_angle(y) for y in yaws):
        if all(abs(wrap_angle(yaw - u)) > 1e-6 for u in unique):
            unique.append(yaw)
    return sorted(unique, key=lambda yaw: abs(wrap_angle(yaw - current)))


class RobotSkills:
    """The six things the MCP server can ask of the arm, with every motion validated first."""

    def __init__(
        self,
        env: ArmEnv,
        ik: IKSolver | None = None,
        workspace: Workspace | None = None,
        safe_height: float = 0.20,
    ) -> None:
        self.env = env
        self.ik = ik if ik is not None else IKSolver(env.model)
        self.workspace = workspace if workspace is not None else Workspace()
        self.safe_height = safe_height

    # ------------------------------------------------------------------ queries

    def scene(self) -> dict:
        info = self.env.bin_info()
        return {
            "frame": FRAME,
            "gripper": self._gripper(),
            "objects": [self._object(name) for name in CUBE_NAMES],
            "bin": {
                "center": _rounded(info["center"]),
                "inner_size_m": round(2 * info["inner_half"], 3),
                "wall_height_m": round(info["wall_top"] - float(info["center"][2]), 3),
            },
            "workspace": self.workspace.as_dict(),
            "safe_height_m": self.safe_height,
        }

    def _gripper(self) -> dict:
        position, _ = self.env.tcp_pose()
        yaw = (self.env.tcp_yaw() + math.pi / 2) % math.pi - math.pi / 2  # [-90, 90) deg
        return {
            "position": _rounded(position),
            "yaw_deg": round(math.degrees(yaw), 1),
            "opening_m": round(self.env.gripper_width(), 3),
            "holding": self.env.held_object(),
        }

    def _object(self, name: str) -> dict:
        state = self.env.object_state(name)
        return {
            "name": name,
            "color": CUBE_COLORS[name],
            "position": _rounded(state.pos),
            "yaw_deg": round(math.degrees(state.yaw), 1),
            "size_m": 2 * CUBE_HALF,
            "on": self.env.resting_on(name),
            "in_bin": self.env.in_bin(name),
        }

    def _result(self, message: str, **extra: object) -> dict:
        return {"message": message, **extra, "gripper": self._gripper()}

    # ------------------------------------------------------------------ skills

    def move_to(self, x: float, y: float, z: float, yaw: float | None = None) -> dict:
        """Straight-line move of the fingertip centre to (x, y, z); ``yaw`` None keeps the yaw."""
        target = np.array([x, y, z], dtype=float)
        self._check_workspace(target, "the target")
        current = self.env.tcp_yaw()
        wanted = current if yaw is None else yaw
        yaws = _closest_first([wanted, wanted + math.pi], current)
        (segment,) = self._plan(yaws, lambda g: [(target, g)])
        self._run(segment)
        reached, _ = self.env.tcp_pose()
        return self._result(f"Moved the gripper to {_point(reached)}.{self._miss(target)}")

    def pick(self, object_name: str) -> dict:
        """Grasp a cube from above and lift it to the safe height."""
        name = object_name
        if name not in CUBE_NAMES:
            raise SkillError(f"Unknown object {name!r}. The objects are {', '.join(CUBE_NAMES)}.")
        held = self.env.held_object()
        if held is not None:
            raise SkillError(
                f"Refused: already holding {held}; place it or open the gripper first. "
                "Nothing moved."
            )
        on_top = [other for other in CUBE_NAMES if self.env.resting_on(other) == name]
        if on_top:
            raise SkillError(
                f"Refused: {on_top[0]} is on top of {name}; move {on_top[0]} first. Nothing moved."
            )
        cube = self.env.object_state(name)
        if cube.tilt > MAX_PICK_TILT:
            raise SkillError(
                f"Refused: {name} is tipped over ({math.degrees(cube.tilt):.0f} deg) and cannot "
                "be gripped from above. Nothing moved."
            )
        grasp = cube.pos.copy()
        self._check_workspace(grasp, f"{name} at")
        above = np.array([grasp[0], grasp[1], self.safe_height])
        start, _ = self.env.tcp_pose()
        rise = np.array([start[0], start[1], self.safe_height])
        current = self.env.tcp_yaw()
        # Fingers across two opposite faces: any multiple of 90 deg from the cube's yaw.
        yaws = _closest_first((cube.yaw + k * math.pi / 2 for k in range(4)), current)
        up, over, down, lift = self._plan(
            yaws, lambda g: [(rise, current), (above, g), (grasp, g), (above, g)]
        )
        actuate_gripper(self.env, GRIPPER_OPEN_WIDTH)
        for segment in (up, over, down):
            self._run(segment)
        width = actuate_gripper(self.env, 0.0)
        if self.env.held_object() != name:
            actuate_gripper(self.env, GRIPPER_OPEN_WIDTH)
            self._run(lift)
            raise SkillError(
                f"The grasp failed: the fingers closed to {width * 1000:.0f} mm without holding "
                f"{name}. The gripper is open again at the safe height; {name} is at "
                f"{_point(self.env.object_state(name).pos)}."
            )
        self._run(lift)
        if self.env.held_object() != name:
            self._wait(_DROP_TIME)
            fallen = self._object(name)
            raise SkillError(
                f"{name} slipped out of the gripper while lifting; it is now {_where(fallen)}."
            )
        return self._result(f"Picked up {name}; it is held at the safe height.")

    def place(self, x: float, y: float, yaw: float | None = None) -> dict:
        """Lower the held cube onto whatever is below (x, y) and let go."""
        held = self.env.held_object()
        if held is None:
            raise SkillError(
                "Refused: not holding anything; pick an object up first. Nothing moved."
            )
        above = np.array([x, y, self.safe_height], dtype=float)
        self._check_workspace(above, "the place position")
        start, _ = self.env.tcp_pose()
        current = self.env.tcp_yaw()
        cube = self.env.object_state(held)
        below_tcp = (
            cube.pos[2] - start[2]
        )  # where the cube's centre sits relative to the fingertips
        turned = cube.yaw - current  # the cube's yaw relative to the gripper
        rise = np.array([start[0], start[1], self.safe_height])
        if yaw is None:  # a cube looks the same every 90 deg, so any of these will do
            yaws = _closest_first((current + k * math.pi / 2 for k in range(4)), current)
        else:
            yaws = _closest_first([yaw, yaw + math.pi], current)

        def waypoints(g: float) -> list[Waypoint]:
            support = self._support_height(x, y, turned + g, held)
            release = np.array([x, y, support + RELEASE_GAP + CUBE_HALF - below_tcp])
            self._check_workspace(release, "the release point")
            return [(rise, current), (above, g), (release, g), (above, g)]

        up, over, down, retreat = self._plan(yaws, waypoints)
        for segment in (up, over, down):
            self._run(segment)
        actuate_gripper(self.env, GRIPPER_OPEN_WIDTH)
        self._run(retreat)
        placed = self._object(held)
        return self._result(
            f"Placed {held}; it is {_where(placed)}.",
            object=placed,
        )

    def open_gripper(self) -> dict:
        held = self.env.held_object()
        actuate_gripper(self.env, GRIPPER_OPEN_WIDTH)
        if held is None:
            return self._result("Opened the gripper.", released=None)
        self._wait(_DROP_TIME)
        dropped = self._object(held)
        return self._result(
            f"Opened the gripper and let go of {held}; it is {_where(dropped)}.",
            released=held,
            object=dropped,
        )

    def close_gripper(self) -> dict:
        actuate_gripper(self.env, 0.0)
        held = self.env.held_object()
        if held is None:
            return self._result("Closed the gripper; there is nothing between the fingers.")
        return self._result(f"Closed the gripper; it is holding {held}.")

    # ------------------------------------------------------------------ planning

    def _check_workspace(self, point: np.ndarray, what: str) -> None:
        problems = self.workspace.violations(point)
        if problems:
            raise SkillError(
                f"Refused: {what} {_point(point)} is outside the workspace: "
                f"{'; '.join(problems)}. Nothing moved."
            )

    def _plan(
        self, yaws: Sequence[float], waypoints_for: Callable[[float], list[Waypoint]]
    ) -> list[_Segment]:
        """Plan the waypoints for each candidate yaw in turn; the first that works wins."""
        first_error: SkillError | None = None
        for yaw in yaws:
            try:
                return self._plan_path(waypoints_for(yaw))
            except SkillError as error:
                first_error = first_error or error
        assert first_error is not None
        raise first_error

    def _plan_path(self, waypoints: list[Waypoint]) -> list[_Segment]:
        q = self.env.arm_qpos()
        position, _ = self.env.tcp_pose()
        yaw = self.env.tcp_yaw()
        segments = []
        for target, target_yaw in waypoints:
            segment = self._plan_line(q, position, yaw, np.asarray(target, float), target_yaw)
            segments.append(segment)
            q, position, yaw = segment.qs[-1], target, target_yaw
        return segments

    def _plan_line(
        self, q0: np.ndarray, p0: np.ndarray, yaw0: float, p1: np.ndarray, yaw1: float
    ) -> _Segment:
        length = float(np.linalg.norm(p1 - p0))
        turn = wrap_angle(yaw1 - yaw0)
        n = max(math.ceil(length / STEP_M), math.ceil(abs(turn) / STEP_YAW))
        qs = [np.asarray(q0, dtype=float)]
        for i in range(1, n + 1):
            point = p0 + (p1 - p0) * (i / n)
            quat = top_down_quat(yaw0 + turn * (i / n))
            result = self.ik.solve(point, quat, qs[-1])
            if not result.success:
                why = self._unreachable(point, quat, qs[-1], result.pos_error)
                raise SkillError(f"Refused: {why}. Nothing moved.")
            jump = np.abs(result.q - qs[-1])
            if jump.max() > MAX_JOINT_JUMP:
                j = int(jump.argmax())
                raise SkillError(
                    f"Refused: near {_point(point)} the arm would have to swing {ARM_JOINTS[j]} "
                    f"by {jump[j]:.2f} rad between waypoints 5 mm apart (too close to a "
                    "singular pose). Nothing moved."
                )
            qs.append(result.q)
        return _Segment(np.array(qs), length)

    def _unreachable(
        self, point: np.ndarray, quat: np.ndarray, seed: np.ndarray, gap: float
    ) -> str:
        free = self.ik.solve(point, quat, seed, enforce_limits=False)
        if free.success:
            problems = joint_violations(free.q, self.ik.lower, self.ik.upper)
            if problems:
                return f"reaching {_point(point)} needs {'; '.join(problems)}"
        return (
            f"the arm cannot reach {_point(point)} with the gripper pointing down "
            f"(it gets within {gap * 1000:.0f} mm)"
        )

    def _support_height(self, x: float, y: float, cube_yaw: float, held: str) -> float:
        """Top of whatever lies under the cube's footprint at (x, y), robot and cube ignored."""
        model, data = self.env.model, self.env.data
        inset = CUBE_HALF - 0.002
        c, s = math.cos(cube_yaw), math.sin(cube_yaw)
        top, origin_z = -math.inf, 1.0
        geom = np.zeros(1, dtype=np.int32)
        for u, v in (
            (0.0, 0.0),
            (inset, inset),
            (inset, -inset),
            (-inset, inset),
            (-inset, -inset),
        ):
            origin = np.array([x + c * u - s * v, y + s * u + c * v, origin_z])
            distance = mujoco.mj_ray(
                model, data, origin, np.array([0.0, 0.0, -1.0]), _NOT_ROBOT, 1,
                self.env.cube_body_ids[held], geom,
            )  # fmt: skip
            if geom[0] >= 0:
                top = max(top, origin_z - distance)
        if top == -math.inf:
            raise SkillError(
                f"Refused: there is nothing under {_point((x, y))} to put it on. Nothing moved."
            )
        return top

    # ------------------------------------------------------------------ execution

    def _run(self, segment: _Segment) -> None:
        if len(segment.qs) > 1:
            execute_path(self.env, segment.qs, path_duration(segment.qs, segment.length))

    def _wait(self, seconds: float) -> None:
        self.env.step(round(seconds / self.env.model.opt.timestep))

    def _miss(self, target: np.ndarray) -> str:
        reached, _ = self.env.tcp_pose()
        miss = float(np.linalg.norm(reached - target))
        if miss < MISS_NOTE:
            return ""
        return f" It stopped {miss * 1000:.0f} mm from the target: something is in the way."
