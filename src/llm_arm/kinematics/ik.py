"""Damped-least-squares inverse kinematics on MuJoCo's Jacobian.

Each iteration solves ``dq = J^T (J J^T + lambda^2 I)^-1 e`` for the TCP error
``e`` (position, plus orientation as a rotation vector), adds a small pull
towards a rest posture in the Jacobian's null space (the Panda has one redundant
joint, and without the pull the elbow drifts from solve to solve), and clips the
result to the joint limits. Joints sitting on a limit and pushing outward are
frozen for that iteration so the other joints take up the motion.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from llm_arm.kinematics.rotations import mat_to_quat, orientation_error
from llm_arm.sim.env import ARM_JOINTS, HOME_QPOS, TCP_OFFSET

_MAX_POS_STEP = 0.05  # m of position error used per iteration
_MAX_ROT_STEP = 0.5  # rad of orientation error used per iteration
_MAX_JOINT_STEP = 0.3  # rad per iteration


@dataclass(frozen=True)
class IKResult:
    q: np.ndarray  # joint angles (rad), within limits when solved with enforce_limits
    success: bool
    pos_error: float  # m
    rot_error: float  # rad
    iterations: int


def _clip_norm(v: np.ndarray, limit: float) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v * (limit / norm) if norm > limit else v


class IKSolver:
    """Inverse kinematics for a point on one body (by default the Panda's fingertip centre)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        body: str = "hand",
        tcp_offset: Sequence[float] = (0.0, 0.0, TCP_OFFSET),
        joints: Sequence[str] = ARM_JOINTS,
        damping: float = 1e-2,
    ) -> None:
        self.model = model
        self.data = mujoco.MjData(model)  # scratch: solving never touches a running simulation
        self.body_id = model.body(body).id
        self.tcp_offset = np.asarray(tcp_offset, dtype=float)
        joint_ids = [model.joint(name).id for name in joints]
        self.qpos_adr = model.jnt_qposadr[joint_ids].copy()
        self.dof_adr = model.jnt_dofadr[joint_ids].copy()
        self.lower, self.upper = model.jnt_range[joint_ids].T.copy()
        self.damping = damping
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def _set(self, q: np.ndarray) -> None:
        self.data.qpos[self.qpos_adr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)  # mj_jac needs cdof and subtree_com

    def _tcp(self) -> tuple[np.ndarray, np.ndarray]:
        mat = self.data.xmat[self.body_id].reshape(3, 3).copy()
        return self.data.xpos[self.body_id] + mat @ self.tcp_offset, mat

    def _jacobian_at(self, point: np.ndarray) -> np.ndarray:
        mujoco.mj_jac(self.model, self.data, self._jacp, self._jacr, point, self.body_id)
        return np.vstack([self._jacp[:, self.dof_adr], self._jacr[:, self.dof_adr]])

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TCP position and rotation matrix for joint angles ``q``, computed by MuJoCo."""
        self._set(q)
        return self._tcp()

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """6 x n Jacobian of the TCP (rows: linear velocity, then angular velocity)."""
        self._set(q)
        return self._jacobian_at(self._tcp()[0])

    def solve(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        *,
        enforce_limits: bool = True,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
        max_iters: int = 300,
        rest: np.ndarray | None = HOME_QPOS,
        rest_gain: float = 0.05,
    ) -> IKResult:
        """Joint angles that put the TCP at ``target_pos`` (and ``target_quat``, if given)."""
        target_pos = np.asarray(target_pos, dtype=float)
        q = np.array(HOME_QPOS if q_init is None else q_init, dtype=float)
        if enforce_limits:
            q = np.clip(q, self.lower, self.upper)
        pos_err = rot_err = float("inf")
        for iteration in range(max_iters + 1):
            self._set(q)
            pos, mat = self._tcp()
            e_pos = target_pos - pos
            e_rot = (
                orientation_error(target_quat, mat_to_quat(mat))
                if target_quat is not None
                else np.zeros(3)
            )
            pos_err, rot_err = float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))
            if pos_err < pos_tol and rot_err < rot_tol:
                return IKResult(q, True, pos_err, rot_err, iteration)
            if iteration == max_iters:
                break
            jac = self._jacobian_at(pos)
            if target_quat is None:
                jac, error = jac[:3], _clip_norm(e_pos, _MAX_POS_STEP)
            else:
                error = np.concatenate(
                    [_clip_norm(e_pos, _MAX_POS_STEP), _clip_norm(e_rot, _MAX_ROT_STEP)]
                )
            q = q + self._step(jac, error, q, rest, rest_gain, enforce_limits)
            if enforce_limits:
                q = np.clip(q, self.lower, self.upper)
        return IKResult(q, False, pos_err, rot_err, max_iters)

    def _step(
        self,
        jac: np.ndarray,
        error: np.ndarray,
        q: np.ndarray,
        rest: np.ndarray | None,
        rest_gain: float,
        enforce_limits: bool,
    ) -> np.ndarray:
        n = jac.shape[1]
        free = np.ones(n, dtype=bool)
        damping = self.damping**2 * np.eye(jac.shape[0])
        dq = np.zeros(n)
        for _ in range(n):
            jf = jac * free  # frozen joints contribute nothing
            pinv = jf.T @ np.linalg.inv(jf @ jf.T + damping)
            dq = pinv @ error
            if rest is not None and rest_gain > 0:
                # Exact null space from the SVD. The damped pseudo-inverse would leak part of
                # the posture pull into the TCP and stall convergence a fraction of a mm short.
                _, sv, vt = np.linalg.svd(jf)
                null = vt[int(np.sum(sv > 1e-9)) :]
                dq += null.T @ (null @ (rest_gain * (rest - q) * free))
            dq[~free] = 0.0
            if not enforce_limits:
                break
            pushing = free & (
                ((q <= self.lower + 1e-9) & (dq < 0)) | ((q >= self.upper - 1e-9) & (dq > 0))
            )
            if not pushing.any():
                break
            free &= ~pushing
        biggest = np.max(np.abs(dq))
        return dq * (_MAX_JOINT_STEP / biggest) if biggest > _MAX_JOINT_STEP else dq
