import itertools
import math

import mujoco
import numpy as np
import pytest

from llm_arm.kinematics.ik import IKSolver
from llm_arm.kinematics.rotations import (
    mat_to_quat,
    orientation_error,
    quat_to_mat,
    top_down_quat,
    yaw_of,
)
from llm_arm.server.limits import Workspace
from llm_arm.sim.env import HOME_QPOS, SCENE_XML, ArmEnv


@pytest.fixture(scope="module")
def ik():
    return IKSolver(mujoco.MjModel.from_xml_path(str(SCENE_XML)))


def _random_configs(ik, n, seed, margin=0.05):
    rng = np.random.default_rng(seed)
    return [rng.uniform(ik.lower + margin, ik.upper - margin) for _ in range(n)]


def test_top_down_quat_axes():
    r0 = quat_to_mat(top_down_quat(0.0))
    np.testing.assert_allclose(r0[:, 2], [0, 0, -1], atol=1e-12)  # approach axis points down
    np.testing.assert_allclose(r0[:, 1], [0, -1, 0], atol=1e-12)  # fingers close along world y
    r90 = quat_to_mat(top_down_quat(math.pi / 2))
    np.testing.assert_allclose(r90[:, 1], [1, 0, 0], atol=1e-12)
    assert yaw_of(r90) == pytest.approx(math.pi / 2)


def test_orientation_error_known_rotation():
    q = top_down_quat(0.0)
    assert np.linalg.norm(orientation_error(q, q)) < 1e-12
    np.testing.assert_allclose(orientation_error(top_down_quat(0.3), q), [0, 0, 0.3], atol=1e-9)
    assert np.linalg.norm(orientation_error(-q, q)) < 1e-12  # q and -q are the same rotation


def test_fk_matches_env_tcp(ik):
    env = ArmEnv()
    mujoco.mj_forward(env.model, env.data)
    pos, mat = ik.fk(env.arm_qpos())
    env_pos, env_mat = env.tcp_pose()
    np.testing.assert_allclose(pos, env_pos, atol=1e-9)
    np.testing.assert_allclose(mat, env_mat, atol=1e-9)


def test_jacobian_matches_finite_differences(ik):
    eps = 1e-6
    for q in _random_configs(ik, 5, seed=0):
        jac = ik.jacobian(q)
        assert jac.shape == (6, 7)
        p0, r0 = ik.fk(q)
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = eps
            p1, r1 = ik.fk(q + dq)
            np.testing.assert_allclose((p1 - p0) / eps, jac[:3, j], atol=1e-5)
            dr = r1 @ r0.T  # ~ I + skew(w) * eps
            w = np.array([dr[2, 1] - dr[1, 2], dr[0, 2] - dr[2, 0], dr[1, 0] - dr[0, 1]]) / (
                2 * eps
            )
            np.testing.assert_allclose(w, jac[3:, j], atol=1e-5)


def test_ik_reaches_fk_targets(ik):
    # The solver is local, so each solve starts near the configuration that produced the
    # target. Reaching the tabletop from HOME is test_ik_workspace_grid_reachable's job.
    rng = np.random.default_rng(1)
    converged = 0
    for _ in range(40):
        q = rng.uniform(ik.lower, ik.upper)
        seed = np.clip(q + rng.uniform(-0.3, 0.3, 7), ik.lower, ik.upper)
        pos, mat = ik.fk(q)
        result = ik.solve(pos, mat_to_quat(mat), q_init=seed)
        assert np.all(result.q >= ik.lower) and np.all(result.q <= ik.upper)
        if result.success:
            converged += 1
            assert result.pos_error < 1e-4 and result.rot_error < 1e-3
            reached_pos, reached_mat = ik.fk(result.q)
            assert np.linalg.norm(reached_pos - pos) < 1e-4
            assert (
                np.linalg.norm(orientation_error(mat_to_quat(reached_mat), mat_to_quat(mat))) < 1e-3
            )
    assert converged >= 38


WORKSPACE = Workspace()
# A grid over the workspace box, plus points on its curved reach limit at several heights.
WORKSPACE_GRID = [
    p
    for p in itertools.product((0.25, 0.5, 0.75), (-0.45, 0.0, 0.45), (0.015, 0.2, 0.45, 0.55))
    if WORKSPACE.contains(p)
] + [
    (r * math.cos(a), r * math.sin(a), z)
    for z in (0.015, 0.2, 0.35, 0.45, 0.55)
    for r in [WORKSPACE.max_radius_at(z)]
    for a in (math.radians(-30), 0.0, math.radians(30))
]


@pytest.mark.parametrize("yaw_deg", [-45, 0, 45, 90])
def test_ik_workspace_grid_reachable(ik, yaw_deg):
    assert all(WORKSPACE.contains(p) for p in WORKSPACE_GRID)
    unreachable = []
    for point in WORKSPACE_GRID:
        # The hand is symmetric: yaw and yaw + 180 deg are the same grasp.
        if not any(
            ik.solve(
                np.array(point), top_down_quat(math.radians(yaw_deg + flip)), HOME_QPOS
            ).success
            for flip in (0, 180)
        ):
            unreachable.append(point)
    assert unreachable == []


def test_ik_respects_joint_limits():
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    # Keep the elbow bent past -2.0 rad: too folded to put the gripper where HOME has it.
    model.jnt_range[model.joint("joint4").id] = (-3.0718, -2.0)
    narrow = IKSolver(model)
    pos, mat = narrow.fk(HOME_QPOS)
    seed = HOME_QPOS + 0.2
    limited = narrow.solve(pos, mat_to_quat(mat), q_init=seed)
    assert not limited.success
    assert np.all(limited.q >= narrow.lower) and np.all(limited.q <= narrow.upper)
    free = narrow.solve(pos, mat_to_quat(mat), q_init=seed, enforce_limits=False)
    assert free.success
    assert free.q[3] > narrow.upper[3]


def test_ik_unreachable_reports_failure(ik):
    result = ik.solve(np.array([2.0, 0.0, 0.5]), top_down_quat(0.0), q_init=HOME_QPOS)
    assert not result.success
    assert result.pos_error > 0.5


def test_ik_position_only(ik):
    result = ik.solve(np.array([0.45, -0.2, 0.3]), None, q_init=HOME_QPOS)
    assert result.success
    assert result.rot_error == 0.0


def test_ik_does_not_touch_env_state():
    env = ArmEnv()
    solver = IKSolver(env.model)
    qpos = env.data.qpos.copy()
    solver.solve(np.array([0.5, 0.2, 0.1]), top_down_quat(0.0), q_init=env.arm_qpos())
    np.testing.assert_array_equal(env.data.qpos, qpos)
