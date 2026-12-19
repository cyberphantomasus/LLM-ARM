"""The tabletop simulation: model loading, stepping and state queries.

`ArmEnv` owns one MuJoCo model and its data. It knows the names of the Panda's
joints and actuators, the three cubes and the bin, and it compensates gravity on
the arm joints: the real Panda does that in firmware, so its joint position
controller tracks targets without sagging.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
SCENE_XML = ASSETS_DIR / "scene.xml"

ARM_JOINTS: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINTS: tuple[str, ...] = ("finger_joint1", "finger_joint2")
ARM_ACTUATORS: tuple[str, ...] = tuple(f"actuator{i}" for i in range(1, 8))
GRIPPER_ACTUATOR = "actuator8"

CUBE_NAMES: tuple[str, ...] = ("red_cube", "green_cube", "blue_cube")
CUBE_COLORS: dict[str, str] = {"red_cube": "red", "green_cube": "green", "blue_cube": "blue"}
CUBE_HALF = 0.02  # half edge length (m)

#: Menagerie's "home" keyframe: gripper pointing down, fingers closing along x.
HOME_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
#: Franka Hand: distance from the flange (MuJoCo's ``hand`` body) to the fingertip centre.
TCP_OFFSET = 0.1034
GRIPPER_OPEN_WIDTH = 0.08
# Menagerie maps the gripper actuator's 0..255 control range onto 0..0.04 m per finger.
_GRIPPER_CTRL_MAX = 255.0

StepCallback = Callable[["ArmEnv"], None]


@dataclass(frozen=True)
class CubePose:
    """Where to put a cube on reset. ``z=None`` rests it on the table; ``yaw`` is in radians."""

    x: float
    y: float
    z: float | None = None
    yaw: float = 0.0


@dataclass(frozen=True)
class ObjectState:
    name: str
    pos: np.ndarray  # centre in the world frame (m)
    quat: np.ndarray  # orientation, wxyz
    yaw: float  # about world z, wrapped to [-pi/4, pi/4) since a cube is 90-degree symmetric
    tilt: float  # angle between world z and the cube axis nearest to it (0 = flat on a face)


class ArmEnv:
    """The Panda, the table, three cubes and a bin, plus the bookkeeping to query them."""

    def __init__(
        self, xml_path: str | Path = SCENE_XML, *, gravity_compensation: bool = True
    ) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.gravity_compensation = gravity_compensation
        m = self.model

        arm_joint_ids = [m.joint(name).id for name in ARM_JOINTS]
        self.arm_qpos_adr = m.jnt_qposadr[arm_joint_ids].copy()
        self.arm_dof_adr = m.jnt_dofadr[arm_joint_ids].copy()
        self.arm_actuator_ids = np.array([m.actuator(name).id for name in ARM_ACTUATORS])
        self.gripper_actuator_id = m.actuator(GRIPPER_ACTUATOR).id
        self.finger_qpos_adr = m.jnt_qposadr[[m.joint(n).id for n in FINGER_JOINTS]].copy()
        self.hand_body_id = m.body("hand").id
        self.finger_body_ids = (m.body("left_finger").id, m.body("right_finger").id)
        root = m.body_rootid[m.body("link0").id]
        self.robot_body_ids = frozenset(int(b) for b in np.flatnonzero(m.body_rootid == root))

        self.cube_body_ids = {name: m.body(name).id for name in CUBE_NAMES}
        self.cube_geom_ids = {name: m.geom(name).id for name in CUBE_NAMES}
        self._cube_by_body = {body: name for name, body in self.cube_body_ids.items()}
        self._cube_by_geom = {geom: name for name, geom in self.cube_geom_ids.items()}
        self._cube_qpos_adr = {n: int(m.jnt_qposadr[m.joint(n).id]) for n in CUBE_NAMES}
        self._cube_dof_adr = {n: int(m.jnt_dofadr[m.joint(n).id]) for n in CUBE_NAMES}

        self.table_geom_id = m.geom("table_top").id
        self.floor_geom_id = m.geom("floor").id
        self.bin_body_id = m.body("bin").id
        self.bin_geom_ids = frozenset(
            int(g) for g in np.flatnonzero(m.geom_bodyid == self.bin_body_id)
        )
        self._home_key_id = m.key("home").id
        self._callbacks: list[StepCallback] = []
        self.reset()

    # ------------------------------------------------------------------ lifecycle

    def reset(self, cubes: Mapping[str, CubePose] | None = None, *, settle: float = 0.3) -> None:
        """Arm to home with the gripper open; cubes to their defaults unless given in ``cubes``.

        ``settle`` seconds of physics run afterwards (without step callbacks) so contacts rest.
        """
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key_id)
        for name, pose in (cubes or {}).items():
            self._set_cube_pose(name, pose)
        mujoco.mj_forward(self.model, self.data)
        if settle > 0:
            self.step(round(settle / self.model.opt.timestep), callbacks=False)

    def _set_cube_pose(self, name: str, pose: CubePose) -> None:
        if name not in self._cube_qpos_adr:
            raise KeyError(f"unknown cube {name!r}; expected one of {CUBE_NAMES}")
        adr, dof = self._cube_qpos_adr[name], self._cube_dof_adr[name]
        z = CUBE_HALF if pose.z is None else pose.z
        self.data.qpos[adr : adr + 3] = (pose.x, pose.y, z)
        self.data.qpos[adr + 3 : adr + 7] = (
            math.cos(pose.yaw / 2),
            0.0,
            0.0,
            math.sin(pose.yaw / 2),
        )
        self.data.qvel[dof : dof + 6] = 0.0

    def step(self, n: int = 1, *, callbacks: bool = True) -> None:
        """Advance the physics ``n`` steps, calling the step callbacks after each one."""
        m, d = self.model, self.data
        for _ in range(n):
            if self.gravity_compensation:
                # qfrc_bias (gravity + Coriolis) from the previous step: one step stale, 2 ms.
                d.qfrc_applied[self.arm_dof_adr] = d.qfrc_bias[self.arm_dof_adr]
            mujoco.mj_step(m, d)
            if callbacks:
                for callback in tuple(self._callbacks):
                    callback(self)

    def add_step_callback(self, callback: StepCallback) -> None:
        self._callbacks.append(callback)

    def remove_step_callback(self, callback: StepCallback) -> None:
        self._callbacks.remove(callback)

    @property
    def time(self) -> float:
        return float(self.data.time)

    # ------------------------------------------------------------------ robot

    def arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_adr].copy()

    def arm_ctrl(self) -> np.ndarray:
        return self.data.ctrl[self.arm_actuator_ids].copy()

    def set_arm_ctrl(self, q: np.ndarray) -> None:
        """Set the seven joint position targets (radians)."""
        self.data.ctrl[self.arm_actuator_ids] = q

    def set_gripper(self, width: float) -> None:
        """Command the finger opening (m), 0 = closed, 0.08 = fully open."""
        fraction = min(max(width / GRIPPER_OPEN_WIDTH, 0.0), 1.0)
        self.data.ctrl[self.gripper_actuator_id] = fraction * _GRIPPER_CTRL_MAX

    def gripper_command(self) -> float:
        """The commanded opening (m)."""
        return (
            float(self.data.ctrl[self.gripper_actuator_id]) / _GRIPPER_CTRL_MAX * GRIPPER_OPEN_WIDTH
        )

    def gripper_width(self) -> float:
        """The actual distance between the fingers (m)."""
        return float(self.data.qpos[self.finger_qpos_adr].sum())

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Fingertip centre position and gripper rotation matrix in the world frame."""
        mat = self.data.xmat[self.hand_body_id].reshape(3, 3).copy()
        pos = self.data.xpos[self.hand_body_id] + mat[:, 2] * TCP_OFFSET
        return pos, mat

    def tcp_yaw(self) -> float:
        """Gripper yaw about world z (radians); 0 = fingers close along world y."""
        _, mat = self.tcp_pose()
        return math.atan2(mat[1, 0], mat[0, 0])

    # ------------------------------------------------------------------ objects

    def object_state(self, name: str) -> ObjectState:
        if name not in self.cube_body_ids:
            raise KeyError(f"unknown object {name!r}; expected one of {CUBE_NAMES}")
        body = self.cube_body_ids[name]
        mat = self.data.xmat[body].reshape(3, 3)
        vertical = np.abs(mat[2, :])  # world-z component of each cube axis
        tilt = math.acos(min(1.0, float(vertical.max())))
        k = int(np.argmin(vertical))  # the most horizontal cube axis gives the heading
        yaw = math.atan2(mat[1, k], mat[0, k])
        yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        return ObjectState(
            name, self.data.xpos[body].copy(), self.data.xquat[body].copy(), yaw, tilt
        )

    def objects(self) -> dict[str, ObjectState]:
        return {name: self.object_state(name) for name in CUBE_NAMES}

    def _contact_geom_pairs(self) -> Iterator[tuple[int, int]]:
        geoms = self.data.contact.geom
        for i in range(self.data.ncon):
            yield int(geoms[i, 0]), int(geoms[i, 1])

    def held_object(self) -> str | None:
        """The cube both fingers are touching, if any."""
        touching: dict[str, set[int]] = {name: set() for name in CUBE_NAMES}
        body_of = self.model.geom_bodyid
        for g1, g2 in self._contact_geom_pairs():
            b1, b2 = int(body_of[g1]), int(body_of[g2])
            for finger, other in ((b1, b2), (b2, b1)):
                if finger in self.finger_body_ids and other in self._cube_by_body:
                    touching[self._cube_by_body[other]].add(finger)
        for name, fingers in touching.items():
            if len(fingers) == 2:
                return name
        return None

    def resting_on(self, name: str) -> str | None:
        """What supports a cube: "gripper", another cube's name, "bin", "table", "floor" or None."""
        if self.held_object() == name:
            return "gripper"
        geom = self.cube_geom_ids[name]
        z = self.data.xpos[self.cube_body_ids[name]][2]
        found: set[str] = set()
        for g1, g2 in self._contact_geom_pairs():
            if geom not in (g1, g2):
                continue
            other = g2 if g1 == geom else g1
            if other in self._cube_by_geom:
                below = self._cube_by_geom[other]
                if self.data.xpos[self.cube_body_ids[below]][2] < z - CUBE_HALF:
                    found.add(below)
            elif other in self.bin_geom_ids:
                found.add("bin")
            elif other == self.table_geom_id:
                found.add("table")
            elif other == self.floor_geom_id:
                found.add("floor")
        for candidate in (*CUBE_NAMES, "bin", "table", "floor"):
            if candidate in found:
                return candidate
        return None

    def bin_info(self) -> dict:
        """Bin centre (world), inner half-width, inner floor height and wall-top height (m)."""
        m = self.model
        center = self.data.xpos[self.bin_body_id].copy()
        floor, wall = m.geom("bin_floor"), m.geom("bin_wall_xp")
        return {
            "center": center,
            "inner_half": float(wall.pos[0] - wall.size[0]),
            "floor_z": float(center[2] + floor.pos[2] + floor.size[2]),
            "wall_top": float(center[2] + wall.pos[2] + wall.size[2]),
        }

    def in_bin(self, name: str) -> bool:
        """True if the cube's centre lies over the bin's inner floor and it isn't being carried."""
        info = self.bin_info()
        x, y, z = self.data.xpos[self.cube_body_ids[name]]
        cx, cy, _ = info["center"]
        inside = abs(x - cx) < info["inner_half"] and abs(y - cy) < info["inner_half"]
        low_enough = z < info["wall_top"] + 4 * CUBE_HALF
        return bool(inside and low_enough and self.held_object() != name)
