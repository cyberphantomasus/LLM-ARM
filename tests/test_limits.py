import json

import numpy as np
import pytest

from llm_arm.server.limits import Workspace, joint_violations

WS = Workspace()


def test_defaults_match_the_design():
    assert (WS.x, WS.y, WS.z) == ((0.25, 0.75), (-0.45, 0.45), (0.015, 0.55))
    assert (WS.max_radius, WS.arm_reach) == (0.75, 0.70)


@pytest.mark.parametrize(
    "point",
    [
        (0.5, 0.0, 0.1),
        (0.25, -0.45, 0.015),  # a corner of the box
        (0.45, -0.32, 0.2),  # above the bin
        (0.5545, 0.0, 0.5211),  # where HOME puts the gripper
        (0.75, 0.0, 0.2),  # the reach limit straight ahead
    ],
)
def test_points_inside(point):
    assert WS.violations(point) == []
    assert WS.contains(point)


@pytest.mark.parametrize(
    ("point", "axis", "bound"),
    [
        ((0.20, 0.0, 0.1), "x", "0.25"),
        ((0.80, 0.0, 0.1), "x", "0.75"),
        ((0.5, -0.50, 0.1), "y", "-0.45"),
        ((0.5, 0.50, 0.1), "y", "0.45"),
        ((0.5, 0.0, 0.0), "z", "0.015"),
        ((0.5, 0.0, 0.60), "z", "0.55"),
    ],
)
def test_each_bound_is_named(point, axis, bound):
    messages = WS.violations(point)
    assert not WS.contains(point)
    assert any(m.startswith(f"{axis} = ") and bound in m for m in messages), messages


def test_reach_limit_at_table_height():
    messages = WS.violations((0.70, 0.30, 0.1))  # 0.76 m out, inside the box
    assert len(messages) == 1
    assert "0.76" in messages[0] and "0.75" in messages[0]


def test_reach_shrinks_above_035():
    assert WS.max_radius_at(0.1) == pytest.approx(0.75)
    assert WS.max_radius_at(0.35) == pytest.approx(0.75, abs=1e-3)
    assert WS.max_radius_at(0.45) == pytest.approx(0.706, abs=1e-3)
    assert WS.max_radius_at(0.55) == pytest.approx(0.642, abs=1e-3)
    assert WS.contains((0.65, 0.0, 0.5))
    messages = WS.violations((0.70, 0.0, 0.5))
    assert len(messages) == 1 and "0.68" in messages[0] and "z = 0.5" in messages[0]


def test_workspace_is_convex():
    rng = np.random.default_rng(0)
    points = [
        p for p in rng.uniform((0.2, -0.5, 0.0), (0.8, 0.5, 0.6), (6000, 3)) if WS.contains(p)
    ]
    assert len(points) > 1000
    for a, b in zip(points[::2], points[1::2], strict=False):
        for t in (0.25, 0.5, 0.75):
            assert WS.contains(a + t * (b - a))


def test_as_dict_is_json():
    d = WS.as_dict()
    assert json.loads(json.dumps(d)) == d
    assert d["x_m"] == [0.25, 0.75] and d["z_m"] == [0.015, 0.55]
    assert d["max_reach_m"] == 0.75
    assert "0.64" in d["reach_note"]


def test_joint_violations_name_the_joint():
    lower, upper = np.full(7, -1.0), np.full(7, 1.0)
    q = np.zeros(7)
    q[0], q[3] = 1.2, -1.5
    messages = joint_violations(q, lower, upper)
    assert len(messages) == 2
    assert "joint1" in messages[0] and "1.2" in messages[0] and "1.0" in messages[0]
    assert "joint4" in messages[1] and "-1.5" in messages[1]
    assert joint_violations(np.zeros(7), lower, upper) == []
