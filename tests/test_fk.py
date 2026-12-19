"""Tests for ``forward_kinematics()`` against MuJoCo.

``forward_kinematics()`` is yours to write. Until it stops raising
``NotImplementedError`` these tests skip (except the D-H table check). Once it
returns, every D-H frame is compared with the matching MuJoCo body, all relative
to the robot base (body ``link0``):

    D-H frame i (i = 1..7)  <->  body ``link{i}``
    flange                  <->  body ``link7`` moved 0.107 m along its own z axis

MuJoCo's ``hand`` body is the flange rotated -45 degrees about z, so it is not
used here. Run just these tests with ``pytest tests/test_fk.py -v``.
"""

import math

import mujoco
import numpy as np
import pytest

from llm_arm.kinematics.fk import FLANGE, FRANKA_DH, forward_kinematics
from llm_arm.sim.env import ARM_JOINTS, HOME_QPOS, SCENE_XML

_MODEL = mujoco.MjModel.from_xml_path(str(SCENE_XML))
_JOINT_IDS = [_MODEL.joint(name).id for name in ARM_JOINTS]
_QPOS_ADR = _MODEL.jnt_qposadr[_JOINT_IDS]
_LOWER, _UPPER = _MODEL.jnt_range[_JOINT_IDS].T

_READY = np.array([0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4])
_rng = np.random.default_rng(42)
CONFIGS = {"zero": np.zeros(7), "home": HOME_QPOS, "ready": _READY}
CONFIGS |= {f"random{i:02d}": _rng.uniform(_LOWER, _UPPER) for i in range(20)}
FRAME_LABELS = [f"frame {i} (link{i})" for i in range(1, 8)] + ["flange"]


def _pose(data, body):
    pose = np.eye(4)
    pose[:3, :3] = data.xmat[_MODEL.body(body).id].reshape(3, 3)
    pose[:3, 3] = data.xpos[_MODEL.body(body).id]
    return pose


def mujoco_frames(q):
    """The 8 reference frames (link1..link7, flange) as 4x4 poses in the link0 frame."""
    data = mujoco.MjData(_MODEL)
    data.qpos[_QPOS_ADR] = q
    mujoco.mj_kinematics(_MODEL, data)
    base_inv = np.linalg.inv(_pose(data, "link0"))
    frames = [base_inv @ _pose(data, f"link{i}") for i in range(1, 8)]
    to_flange = np.eye(4)
    to_flange[2, 3] = 0.107
    frames.append(frames[-1] @ to_flange)
    return np.array(frames)


def _fk(q, **kwargs):
    try:
        return np.asarray(forward_kinematics(q, **kwargs), dtype=float)
    except NotImplementedError:
        pytest.skip("forward_kinematics() is not implemented yet: src/llm_arm/kinematics/fk.py")


def test_dh_table_matches_franka():
    half_pi = math.pi / 2
    expected = [
        (0.0, 0.333, 0.0),
        (0.0, 0.0, -half_pi),
        (0.0, 0.316, half_pi),
        (0.0825, 0.0, half_pi),
        (-0.0825, 0.384, -half_pi),
        (0.0, 0.0, half_pi),
        (0.088, 0.0, half_pi),
    ]
    assert [(row.a, row.d, row.alpha) for row in FRANKA_DH] == expected
    assert (FLANGE.a, FLANGE.d, FLANGE.alpha) == (0.0, 0.107, 0.0)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_flange_matches_mujoco(name):
    q = CONFIGS[name]
    pose = _fk(q)
    assert pose.shape == (4, 4)
    expected = mujoco_frames(q)[-1]
    np.testing.assert_allclose(pose[:3, 3], expected[:3, 3], atol=1e-6, err_msg="flange position")
    np.testing.assert_allclose(pose[:3, :3], expected[:3, :3], atol=1e-6, err_msg="flange rotation")
    np.testing.assert_allclose(pose[3], [0, 0, 0, 1], atol=1e-12, err_msg="bottom row")


@pytest.mark.parametrize("name", list(CONFIGS))
def test_all_frames_match_mujoco(name):
    q = CONFIGS[name]
    poses = _fk(q, return_all=True)
    assert poses.shape == (8, 4, 4)
    expected = mujoco_frames(q)
    for pose, reference, label in zip(poses, expected, FRAME_LABELS, strict=True):
        np.testing.assert_allclose(pose, reference, atol=1e-6, err_msg=label)


def test_zero_configuration_flange():
    # With every joint at zero the flange sits 8.8 cm forward, pointing down.
    pose = _fk(np.zeros(7))
    np.testing.assert_allclose(pose[:3, 3], [0.088, 0.0, 0.926], atol=1e-6)
    np.testing.assert_allclose(pose[:3, 2], [0.0, 0.0, -1.0], atol=1e-6)
