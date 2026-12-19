import json
import math

import numpy as np
import pytest

from llm_arm.server.skills import RobotSkills, SkillError
from llm_arm.sim.env import CUBE_NAMES, ArmEnv, CubePose


def _yaw_gap_deg(a, b):
    """Angle between two gripper yaws (radians) in degrees; yaw and yaw + 180 deg are the same."""
    d = (a - b + math.pi / 2) % math.pi - math.pi / 2
    return abs(math.degrees(d))


@pytest.fixture
def skills(env):
    return RobotSkills(env)


def test_move_to_reaches_target(env, skills):
    result = skills.move_to(0.45, 0.15, 0.25, yaw=math.radians(30))
    pos, _ = env.tcp_pose()
    assert np.linalg.norm(pos - [0.45, 0.15, 0.25]) < 0.003
    assert _yaw_gap_deg(env.tcp_yaw(), math.radians(30)) < 2
    assert result["gripper"]["position"] == pytest.approx([0.45, 0.15, 0.25], abs=0.003)


def test_move_keeps_yaw_when_not_given(env, skills):
    yaw = env.tcp_yaw()
    skills.move_to(0.4, -0.2, 0.1)
    assert _yaw_gap_deg(env.tcp_yaw(), yaw) < 2


def test_move_outside_workspace_is_refused_without_moving(env, skills):
    qpos, t = env.data.qpos.copy(), env.time
    with pytest.raises(SkillError, match=r"x = 0\.9 m") as refusal:
        skills.move_to(0.9, 0.0, 0.2)
    assert "0.75" in str(refusal.value) and "Nothing moved" in str(refusal.value)
    np.testing.assert_allclose(env.data.qpos, qpos, atol=1e-9)
    assert env.time == t


def test_move_beyond_joint_limit_is_refused():
    env = ArmEnv()
    # An elbow that cannot fold past -2.0 rad keeps the wrist 0.52 m from the shoulder,
    # too far to bring the gripper down next to the base. (Narrowing joint1 alone is not
    # enough: the arm's redundant joints swing it round anyway.)
    env.model.jnt_range[env.model.joint("joint4").id] = (-2.0, -0.0698)
    skills = RobotSkills(env)
    qpos = env.data.qpos.copy()
    with pytest.raises(SkillError, match="joint4") as refusal:
        skills.move_to(0.25, 0.0, 0.1)
    assert "Nothing moved" in str(refusal.value)
    np.testing.assert_allclose(env.data.qpos, qpos, atol=1e-9)


@pytest.mark.parametrize("name", CUBE_NAMES)
def test_pick_each_cube(name):
    env = ArmEnv()
    result = RobotSkills(env).pick(name)
    assert env.held_object() == name
    assert env.object_state(name).pos[2] == pytest.approx(0.20, abs=0.01)
    assert result["gripper"]["holding"] == name


def test_pick_rotated_cube():
    env = ArmEnv()
    env.reset({"red_cube": CubePose(0.45, -0.05, yaw=math.radians(35))})
    RobotSkills(env).pick("red_cube")
    assert env.held_object() == "red_cube"
    # Fingers close across two opposite faces: gripper yaw = cube yaw (mod 90 deg).
    cube_yaw = env.object_state("red_cube").yaw
    gap = (env.tcp_yaw() - cube_yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
    assert abs(math.degrees(gap)) < 5


def test_pick_refuses_a_cube_outside_the_workspace_without_moving():
    env = ArmEnv()
    env.reset({"green_cube": CubePose(0.15, 0.3)})
    qpos = env.data.qpos.copy()
    with pytest.raises(SkillError, match="x = 0.15"):
        RobotSkills(env).pick("green_cube")
    np.testing.assert_allclose(env.data.qpos, qpos, atol=1e-9)


def test_pick_a_cube_under_another_is_refused():
    env = ArmEnv()
    env.reset({"red_cube": CubePose(0.45, 0.0), "blue_cube": CubePose(0.45, 0.0, z=0.06)})
    qpos = env.data.qpos.copy()
    with pytest.raises(SkillError, match="blue_cube is on top of red_cube"):
        RobotSkills(env).pick("red_cube")
    np.testing.assert_allclose(env.data.qpos, qpos, atol=1e-9)


def test_pick_unknown_object_is_refused(skills):
    with pytest.raises(SkillError, match="purple_cube") as refusal:
        skills.pick("purple_cube")
    assert all(name in str(refusal.value) for name in CUBE_NAMES)


def test_pick_while_holding_is_refused(env, skills):
    skills.pick("red_cube")
    with pytest.raises(SkillError, match="already holding red_cube"):
        skills.pick("green_cube")


def test_place_in_bin(env, skills):
    skills.pick("red_cube")
    center = env.bin_info()["center"]
    result = skills.place(center[0], center[1])
    assert env.held_object() is None
    assert env.in_bin("red_cube") and env.resting_on("red_cube") == "bin"
    assert result["object"]["on"] == "bin" and result["object"]["in_bin"] is True
    assert "it is in the bin" in result["message"]


def test_stack_blue_on_red(env, skills):
    skills.pick("blue_cube")
    red = env.object_state("red_cube").pos
    result = skills.place(red[0], red[1])
    blue, red = env.object_state("blue_cube").pos, env.object_state("red_cube").pos
    assert blue[2] == pytest.approx(red[2] + 0.04, abs=0.005)
    assert np.linalg.norm(blue[:2] - red[:2]) < 0.01
    assert env.resting_on("blue_cube") == "red_cube"
    assert result["object"]["on"] == "red_cube"
    assert "it is on red_cube" in result["message"]


def test_place_on_a_cube_in_the_bin_stacks(env, skills):
    center = env.bin_info()["center"]
    skills.pick("red_cube")
    skills.place(center[0], center[1])
    skills.pick("green_cube")
    skills.place(center[0], center[1])
    green, red = env.object_state("green_cube").pos, env.object_state("red_cube").pos
    assert green[2] == pytest.approx(red[2] + 0.04, abs=0.005)
    assert env.resting_on("green_cube") == "red_cube"


def test_place_with_yaw_turns_the_cube(env, skills):
    skills.pick("green_cube")
    skills.place(0.55, 0.2, yaw=math.radians(30))
    cube = env.object_state("green_cube")
    assert cube.pos[:2] == pytest.approx([0.55, 0.2], abs=0.01)
    gap = (cube.yaw - math.radians(30) + math.pi / 4) % (math.pi / 2) - math.pi / 4
    assert abs(math.degrees(gap)) < 5


def test_place_without_holding_is_refused(env, skills):
    qpos = env.data.qpos.copy()
    with pytest.raises(SkillError, match="not holding"):
        skills.place(0.5, 0.0)
    np.testing.assert_allclose(env.data.qpos, qpos, atol=1e-9)


def test_move_while_holding_keeps_the_cube(env, skills):
    skills.pick("blue_cube")
    skills.move_to(0.5, 0.0, 0.3)
    assert env.held_object() == "blue_cube"
    assert env.object_state("blue_cube").pos == pytest.approx([0.5, 0.0, 0.3], abs=0.01)


def test_open_and_close_gripper(env, skills):
    assert skills.close_gripper()["gripper"]["opening_m"] < 0.002
    assert skills.open_gripper()["gripper"]["opening_m"] > 0.079


def test_open_gripper_drops_the_cube(env, skills):
    skills.pick("red_cube")
    result = skills.open_gripper()
    assert result["released"] == "red_cube"
    assert env.held_object() is None


def test_scene_reports_state(env, skills):
    scene = skills.scene()
    assert json.loads(json.dumps(scene)) == scene
    assert set(scene) == {"frame", "gripper", "objects", "bin", "workspace", "safe_height_m"}
    assert scene["gripper"]["holding"] is None
    assert scene["gripper"]["position"] == pytest.approx([0.5545, 0.0, 0.5211], abs=0.002)
    assert [o["name"] for o in scene["objects"]] == list(CUBE_NAMES)
    red = scene["objects"][0]
    assert red["color"] == "red" and red["on"] == "table" and red["in_bin"] is False
    assert red["position"] == pytest.approx([0.42, -0.08, 0.02], abs=0.002)
    assert red["size_m"] == 0.04
    assert scene["bin"]["center"] == pytest.approx([0.45, -0.32, 0.0], abs=1e-6)
    assert scene["bin"]["inner_size_m"] == pytest.approx(0.16)
    assert scene["safe_height_m"] == 0.2
