"""Robot description shared by the motion library, FK, MDP, and mjlab simulator."""

from __future__ import annotations

import importlib
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from mjlab.entity import EntityCfg

from .dr import DomainRandCfg

# (root position (T,3), root quaternion wxyz (T,4), joint positions (T,J) in joint_names order, fps)
MotionArrays = tuple[np.ndarray, np.ndarray, np.ndarray, float]


@dataclass(frozen=True)
class SensingCfg:
    """Uniform observation-noise half-widths (SuperMimic Table A.1)."""

    noise_joint_pos: float = 0.01
    noise_joint_vel: float = 0.5
    noise_ang_vel: float = 0.2
    noise_gravity: float = 0.05
    noise_ref_ori: float = 0.05


@dataclass(frozen=True)
class RobotSpec:
    name: str
    mjcf_path: str
    joint_names: tuple[str, ...]
    tracked_bodies: tuple[str, ...]
    default_joint_pos: dict[str, float]
    action_scale: dict[str, float]
    com_body: str
    com_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    robot_cfg: Callable[[], EntityCfg]
    motion_dir: str
    motion_glob: str
    load_motion: Callable[[str], MotionArrays]
    dr: DomainRandCfg = field(default_factory=DomainRandCfg)
    sensing: SensingCfg = field(default_factory=SensingCfg)
    njmax: int = 500
    nconmax: int = 128
    foot_bodies: tuple[str, ...] = () # 如 ("left_ankle_roll_link", "right_ankle_roll_link")
    wrist_bodies: tuple[str, ...] = ()  # ordered (left_wrist, right_wrist) 即 (left_elbow, right_elbow)
    mirror_lr: tuple[str, str] = ("left_", "right_") # 左右对称命名的互换标记，如 ("L_", "R_")
    mirror_sign: tuple[float, ...] | None = None 

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def default_joint_pos_list(self) -> list[float]:
        out = []
        for name in self.joint_names:
            val = 0.0
            for pat, v in self.default_joint_pos.items():
                if re.fullmatch(pat, name):
                    val = v
            out.append(val)
        return out

    def action_scale_list(self) -> list[float]:
        return [self.action_scale[n] for n in self.joint_names]


def get_robot(name: str) -> RobotSpec:
    """Load ``assets.<name>.<name>_constants.SPEC`` from the repository's ``assets/`` directory."""
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    return importlib.import_module(f"assets.{name}.{name}_constants").SPEC
