"""Running planned joint paths on the simulated arm, and driving the gripper.

The Panda's position servos have a damping term that resists any velocity, so a
servo chasing a moving target lags behind it by kv/kp seconds. `execute_path`
adds that lead to each target, which turns the servo into a PD controller on
position and velocity and keeps the gripper on its planned straight line.
"""

from __future__ import annotations

import numpy as np

from llm_arm.sim.env import ArmEnv

# Peak speed of a minimum-jerk move relative to its average speed.
_MIN_JERK_PEAK = 1.875
_STILL_SPEED = 0.001  # m/s: the fingers count as stopped below this
_STILL_TIME = 0.05  # s
_MIN_GRIP_TIME = 0.1  # s before the fingers can count as stopped


def min_jerk(s: float) -> float:
    """Minimum-jerk time scaling from 0 to 1, with zero speed and acceleration at both ends."""
    s = min(max(s, 0.0), 1.0)
    return s**3 * (10.0 - 15.0 * s + 6.0 * s * s)


def path_duration(
    qs: np.ndarray,
    cart_len: float,
    v_cart: float = 0.3,
    qd_max: float = 1.0,
    t_min: float = 0.4,
) -> float:
    """Time for a min-jerk run along joint waypoints that are evenly spaced along the path.

    Long enough that the gripper never exceeds ``v_cart`` m/s and no joint ``qd_max`` rad/s.
    """
    qs = np.asarray(qs, dtype=float)
    segments = len(qs) - 1
    # Fastest joint rate per unit of path parameter (the path runs from 0 to 1).
    joint_rate = float(np.abs(np.diff(qs, axis=0)).max()) * segments if segments > 0 else 0.0
    return max(t_min, _MIN_JERK_PEAK * cart_len / v_cart, _MIN_JERK_PEAK * joint_rate / qd_max)


def _interpolate(qs: np.ndarray, s: float) -> np.ndarray:
    u = s * (len(qs) - 1)
    i = min(int(u), len(qs) - 2)
    return qs[i] + (u - i) * (qs[i + 1] - qs[i])


def execute_path(env: ArmEnv, qs: np.ndarray, duration: float, settle: float = 0.2) -> None:
    """Drive the arm through joint waypoints ``qs`` (N x 7) in ``duration`` s, then settle."""
    qs = np.asarray(qs, dtype=float)
    dt = env.model.opt.timestep
    if len(qs) >= 2:
        bias = env.model.actuator_biasprm[env.arm_actuator_ids]
        lead = bias[:, 2] / bias[:, 1]  # kv / kp, per joint
        steps = max(1, round(duration / dt))
        previous = qs[0]
        for k in range(1, steps + 1):
            target = _interpolate(qs, min_jerk(k / steps))
            env.set_arm_ctrl(target + lead * (target - previous) / dt)
            env.step()
            previous = target
    env.set_arm_ctrl(qs[-1])
    env.step(max(0, round(settle / dt)))


def actuate_gripper(env: ArmEnv, width: float, timeout: float = 1.0) -> float:
    """Command the finger opening (m) and step until the fingers stop or ``timeout`` s pass.

    Returns the opening reached: less than commanded when something is between the fingers.
    """
    env.set_gripper(width)
    dt = env.model.opt.timestep
    still_steps, min_steps = round(_STILL_TIME / dt), round(_MIN_GRIP_TIME / dt)
    still, last = 0, env.gripper_width()
    for k in range(max(1, round(timeout / dt))):
        env.step()
        current = env.gripper_width()
        still = still + 1 if abs(current - last) < _STILL_SPEED * dt else 0
        last = current
        if k >= min_steps and still >= still_steps:
            break
    return env.gripper_width()
