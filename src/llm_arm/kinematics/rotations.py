"""Rotation helpers. Quaternions are (w, x, y, z), as in MuJoCo."""

from __future__ import annotations

import math

import mujoco
import numpy as np


def top_down_quat(yaw: float) -> np.ndarray:
    """Gripper pointing straight down, turned ``yaw`` radians about world z.

    At yaw = 0 the hand's x axis is world x, so the fingers (which slide along the
    hand's y axis) close along world y.
    """
    return np.array([0.0, math.cos(yaw / 2), math.sin(yaw / 2), 0.0])


def quat_to_mat(quat: np.ndarray) -> np.ndarray:
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=float))
    return mat.reshape(3, 3)


def mat_to_quat(mat: np.ndarray) -> np.ndarray:
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.asarray(mat, dtype=float).reshape(9))
    return quat


def orientation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """World-frame rotation vector (axis * angle) that turns ``current`` into ``target``."""
    inverse = np.empty(4)
    mujoco.mju_negQuat(inverse, np.asarray(current, dtype=float))
    error = np.empty(4)
    mujoco.mju_mulQuat(error, np.asarray(target, dtype=float), inverse)
    if error[0] < 0:  # take the short way round
        error = -error
    velocity = np.empty(3)
    mujoco.mju_quat2Vel(velocity, error, 1.0)
    return velocity


def yaw_of(mat: np.ndarray) -> float:
    """Heading of a top-down gripper: the angle of its x axis about world z."""
    return math.atan2(mat[1, 0], mat[0, 0])


def wrap_angle(angle: float) -> float:
    """Wrap to [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi
