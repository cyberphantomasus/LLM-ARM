"""Forward kinematics of the Franka Panda from its Denavit-Hartenberg parameters.

Franka publishes the Panda's parameters in Craig's convention (the "modified"
D-H convention). Row i holds ``a_{i-1}``, ``d_i`` and ``alpha_{i-1}``, and the
transform from frame i-1 to frame i is

    T_{i-1,i} = RotX(alpha_{i-1}) @ TransX(a_{i-1}) @ RotZ(theta_i) @ TransZ(d_i)

with ``theta_i = q_i`` for the seven joints. The flange is a fixed frame on top
of frame 7 (``theta = 0``). Chain the eight transforms to get the flange pose in
the base frame.

How this lines up with the MuJoCo model (``tests/test_fk.py`` relies on it):

* D-H frames 1..7 coincide with the Menagerie bodies ``link1`` .. ``link7``.
* The flange is ``link7`` moved 0.107 m along its z axis.
* MuJoCo's ``hand`` body is the flange rotated -45 degrees about z, and the
  fingertip centre (the TCP that the IK uses) is 0.1034 m further along z.

Source: Franka Control Interface documentation, "Robot and interface specifications".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class DHRow:
    a: float  # a_{i-1}, metres
    d: float  # d_i, metres
    alpha: float  # alpha_{i-1}, radians


FRANKA_DH: tuple[DHRow, ...] = (
    DHRow(a=0.0, d=0.333, alpha=0.0),  # joint 1
    DHRow(a=0.0, d=0.0, alpha=-math.pi / 2),  # joint 2
    DHRow(a=0.0, d=0.316, alpha=math.pi / 2),  # joint 3
    DHRow(a=0.0825, d=0.0, alpha=math.pi / 2),  # joint 4
    DHRow(a=-0.0825, d=0.384, alpha=-math.pi / 2),  # joint 5
    DHRow(a=0.0, d=0.0, alpha=math.pi / 2),  # joint 6
    DHRow(a=0.088, d=0.0, alpha=math.pi / 2),  # joint 7
)
FLANGE = DHRow(a=0.0, d=0.107, alpha=0.0)  # fixed: theta = 0


def forward_kinematics(q: ArrayLike, *, return_all: bool = False) -> np.ndarray:
    """Pose of the flange in the robot base frame.

    Args:
        q: The seven joint angles, in radians.
        return_all: Also return the intermediate frames.

    Returns:
        A 4x4 homogeneous transform base -> flange. With ``return_all=True``,
        an (8, 4, 4) array: base -> frame 1, ..., base -> frame 7, base -> flange.
    """
    raise NotImplementedError(
        "forward_kinematics() is a stub for you to write; see this module's docstring. "
        "tests/test_fk.py checks it against MuJoCo once it returns."
    )
