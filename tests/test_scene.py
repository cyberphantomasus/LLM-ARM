import imageio.v2 as imageio
import mujoco
import numpy as np
import pytest

from llm_arm.sim.env import (
    CUBE_HALF,
    CUBE_NAMES,
    HOME_QPOS,
    SCENE_XML,
    ArmEnv,
    CubePose,
)

MENAGERIE_COMMIT = "fb36886b3023db08c198264e1e9956ab202c3e3b"


def test_scene_loads_standalone():
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    assert model.nq == 9 + 7 * len(CUBE_NAMES)  # 7 arm + 2 finger joints, one free joint per cube
    assert model.nu == 8
    bodies = {model.body(i).name for i in range(model.nbody)}
    expected = {f"link{i}" for i in range(8)} | {"hand", "left_finger", "right_finger"}
    expected |= {"table", "bin", *CUBE_NAMES}
    assert expected <= bodies
    cameras = {model.camera(i).name for i in range(model.ncam)}
    assert {"angled", "front", "top"} <= cameras


def test_home_pose(env):
    assert np.max(np.abs(env.arm_qpos() - HOME_QPOS)) < 2e-3
    pos, mat = env.tcp_pose()
    assert mat[:, 2] @ np.array([0.0, 0.0, 1.0]) < -0.999  # gripper points straight down
    np.testing.assert_allclose(pos, [0.5545, 0.0, 0.5211], atol=2e-3)
    assert env.tcp_yaw() == pytest.approx(np.pi / 2, abs=1e-2)  # fingers close along x at home
    assert env.gripper_width() == pytest.approx(0.08, abs=1e-3)
    assert env.held_object() is None


def test_cubes_rest_on_table(env):
    before = {name: env.object_state(name).pos.copy() for name in CUBE_NAMES}
    env.step(500)  # 1 s
    for name in CUBE_NAMES:
        after = env.object_state(name).pos
        assert after[2] == pytest.approx(CUBE_HALF, abs=1e-3)
        assert np.linalg.norm(after[:2] - before[name][:2]) < 1e-3
        assert env.resting_on(name) == "table"
        assert not env.in_bin(name)


def test_arm_holds_home_with_gravity_compensation(env):
    env.step(1000)  # 2 s
    assert np.max(np.abs(env.arm_qpos() - HOME_QPOS)) < 5e-4


def test_arm_sags_without_gravity_compensation():
    env = ArmEnv(gravity_compensation=False)
    env.step(1000)
    assert np.max(np.abs(env.arm_qpos() - HOME_QPOS)) > 1e-3


def test_gripper_opens_and_closes(env):
    env.set_gripper(0.0)
    env.step(500)
    assert env.gripper_width() < 0.002
    env.set_gripper(0.08)
    env.step(500)
    assert env.gripper_width() > 0.079


def test_reset_places_cubes(env):
    env.reset(
        cubes={
            "red_cube": CubePose(0.5, 0.1, yaw=np.radians(30)),
            "green_cube": CubePose(0.5, 0.1, z=0.06),
            "blue_cube": CubePose(0.4, -0.2),
        }
    )
    red = env.object_state("red_cube")
    np.testing.assert_allclose(red.pos, [0.5, 0.1, CUBE_HALF], atol=1e-3)
    assert red.yaw == pytest.approx(np.radians(30), abs=1e-2)
    assert red.tilt < np.radians(1)
    green = env.object_state("green_cube")
    assert green.pos[2] == pytest.approx(0.06, abs=1.5e-3)
    assert env.resting_on("green_cube") == "red_cube"
    assert env.resting_on("red_cube") == "table"
    np.testing.assert_allclose(env.object_state("blue_cube").pos[:2], [0.4, -0.2], atol=1e-3)


def test_reset_restores_defaults(env):
    default = {name: env.object_state(name).pos.copy() for name in CUBE_NAMES}
    env.reset(cubes={"red_cube": CubePose(0.6, 0.3)})
    env.reset()
    for name in CUBE_NAMES:
        np.testing.assert_allclose(env.object_state(name).pos, default[name], atol=1e-3)


def test_cube_in_bin(env):
    info = env.bin_info()
    assert info["inner_half"] == pytest.approx(0.08)
    center = info["center"]
    env.reset(cubes={"red_cube": CubePose(center[0], center[1], z=info["floor_z"] + CUBE_HALF)})
    assert env.in_bin("red_cube")
    assert env.resting_on("red_cube") == "bin"
    assert not env.in_bin("green_cube")


def test_recorder_writes_mp4(env, rendering, tmp_path):
    from llm_arm.sim.recorder import VideoRecorder

    path = tmp_path / "clip.mp4"
    with VideoRecorder(env, path, width=320, height=240, fps=30) as recorder:
        env.step(250)  # 0.5 s of simulated time
    assert 15 <= recorder.frames_written <= 17
    frames = imageio.mimread(path)
    assert len(frames) == recorder.frames_written
    assert frames[0].shape == (240, 320, 3)
    assert frames[0].std() > 5  # not a blank image


def test_vendored_menagerie_is_pinned():
    vendored = SCENE_XML.parent / "franka_emika_panda"
    assert MENAGERIE_COMMIT in (vendored / "SOURCE.md").read_text(encoding="utf-8")
    assert "Apache License" in (vendored / "LICENSE").read_text(encoding="utf-8")


def test_vendored_meshes_keep_upstream_line_endings():
    # Menagerie ships its OBJ meshes with LF endings; a CRLF checkout would change their bytes.
    meshes = sorted((SCENE_XML.parent / "franka_emika_panda" / "assets").glob("*.obj"))
    assert meshes
    with_crlf = [p.name for p in meshes if b"\r\n" in p.read_bytes()]
    assert with_crlf == []
