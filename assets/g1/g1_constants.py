"""Self-contained Unitree G1 (29 DoF) robot spec using local XML, meshes, and LAFAN1 data under assets/."""

from __future__ import annotations

import re
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import ElectricActuator, reflected_inertia_from_two_stage_planetary
from mjlab.utils.spec_config import CollisionCfg
from dynamimic.dr import DomainRandCfg
from dynamimic.motion import make_pkl_loader
from dynamimic.robot import RobotSpec

G1_DIR = Path(__file__).resolve().parent
ASSETS_DIR = G1_DIR.parent
G1_XML = G1_DIR / "xmls" / "g1.xml"
MOTION_DIR = ASSETS_DIR / "motions" / "lafan1_g1"
assert G1_XML.exists(), f"Missing G1 MJCF: {G1_XML}"


def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(G1_XML))


# ------------------------------------------------------------------ Motor & actuator specs
ROTOR_INERTIAS_5020 = (0.139e-4, 0.017e-4, 0.169e-4)
GEARS_5020 = (1, 1 + (46 / 18), 1 + (56 / 16))
ARMATURE_5020 = reflected_inertia_from_two_stage_planetary(ROTOR_INERTIAS_5020, GEARS_5020)

ROTOR_INERTIAS_7520_14 = (0.489e-4, 0.098e-4, 0.533e-4)
GEARS_7520_14 = (1, 4.5, 1 + (48 / 22))
ARMATURE_7520_14 = reflected_inertia_from_two_stage_planetary(ROTOR_INERTIAS_7520_14, GEARS_7520_14)

ROTOR_INERTIAS_7520_22 = (0.489e-4, 0.109e-4, 0.738e-4)
GEARS_7520_22 = (1, 4.5, 5)
ARMATURE_7520_22 = reflected_inertia_from_two_stage_planetary(ROTOR_INERTIAS_7520_22, GEARS_7520_22)

ROTOR_INERTIAS_4010 = (0.068e-4, 0.0, 0.0)
GEARS_4010 = (1, 5, 5)
ARMATURE_4010 = reflected_inertia_from_two_stage_planetary(ROTOR_INERTIAS_4010, GEARS_4010)

ACTUATOR_5020 = ElectricActuator(reflected_inertia=ARMATURE_5020, velocity_limit=37.0, effort_limit=25.0)
ACTUATOR_7520_14 = ElectricActuator(reflected_inertia=ARMATURE_7520_14, velocity_limit=32.0, effort_limit=88.0)
ACTUATOR_7520_22 = ElectricActuator(reflected_inertia=ARMATURE_7520_22, velocity_limit=20.0, effort_limit=139.0)
ACTUATOR_4010 = ElectricActuator(reflected_inertia=ARMATURE_4010, velocity_limit=22.0, effort_limit=5.0)

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10 Hz
DAMPING_RATIO = 2.0

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ**2

DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ

G1_ACTUATOR_5020 = BuiltinPositionActuatorCfg(
    target_names_expr=(
        ".*_elbow_joint",
        ".*_shoulder_pitch_joint",
        ".*_shoulder_roll_joint",
        ".*_shoulder_yaw_joint",
        ".*_wrist_roll_joint",
    ),
    stiffness=STIFFNESS_5020,
    damping=DAMPING_5020,
    effort_limit=ACTUATOR_5020.effort_limit,
    armature=ACTUATOR_5020.reflected_inertia,
)
G1_ACTUATOR_7520_14 = BuiltinPositionActuatorCfg(
    target_names_expr=(".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"),
    stiffness=STIFFNESS_7520_14,
    damping=DAMPING_7520_14,
    effort_limit=ACTUATOR_7520_14.effort_limit,
    armature=ACTUATOR_7520_14.reflected_inertia,
)
G1_ACTUATOR_7520_22 = BuiltinPositionActuatorCfg(
    target_names_expr=(".*_hip_roll_joint", ".*_knee_joint"),
    stiffness=STIFFNESS_7520_22,
    damping=DAMPING_7520_22,
    effort_limit=ACTUATOR_7520_22.effort_limit,
    armature=ACTUATOR_7520_22.reflected_inertia,
)
G1_ACTUATOR_4010 = BuiltinPositionActuatorCfg(
    target_names_expr=(".*_wrist_pitch_joint", ".*_wrist_yaw_joint"),
    stiffness=STIFFNESS_4010,
    damping=DAMPING_4010,
    effort_limit=ACTUATOR_4010.effort_limit,
    armature=ACTUATOR_4010.reflected_inertia,
)
G1_ACTUATOR_WAIST = BuiltinPositionActuatorCfg(
    target_names_expr=("waist_pitch_joint", "waist_roll_joint"),
    stiffness=STIFFNESS_5020 * 2,
    damping=DAMPING_5020 * 2,
    effort_limit=ACTUATOR_5020.effort_limit * 2,
    armature=ACTUATOR_5020.reflected_inertia * 2,
)
G1_ACTUATOR_ANKLE = BuiltinPositionActuatorCfg(
    target_names_expr=(".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
    stiffness=STIFFNESS_5020 * 2,
    damping=DAMPING_5020 * 2,
    effort_limit=ACTUATOR_5020.effort_limit * 2,
    armature=ACTUATOR_5020.reflected_inertia * 2,
)

# ------------------------------------------------------------------ Initial pose & collisions
KNEES_BENT_KEYFRAME = EntityCfg.InitialStateCfg(
    pos=(0, 0, 0.76),
    joint_pos={
        ".*_hip_pitch_joint": -0.312,
        ".*_knee_joint": 0.669,
        ".*_ankle_pitch_joint": -0.363,
        ".*_elbow_joint": 0.6,
        "left_shoulder_roll_joint": 0.2,
        "left_shoulder_pitch_joint": 0.2,
        "right_shoulder_roll_joint": -0.2,
        "right_shoulder_pitch_joint": 0.2,
    },
    joint_vel={".*": 0.0},
)

FULL_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    contype=1,
    conaffinity=1,
    condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
    priority={r"^(left|right)_foot[1-7]_collision$": 1, ".*": 0},
    friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

G1_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        G1_ACTUATOR_5020,
        G1_ACTUATOR_7520_14,
        G1_ACTUATOR_7520_22,
        G1_ACTUATOR_4010,
        G1_ACTUATOR_WAIST,
        G1_ACTUATOR_ANKLE,
    ),
    soft_joint_pos_limit_factor=0.9,
)


def get_g1_robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=KNEES_BENT_KEYFRAME,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=G1_ARTICULATION,
    )


G1_ACTION_SCALE_PATTERNS: dict[str, float] = {}
for _a in G1_ARTICULATION.actuators:
    assert isinstance(_a, BuiltinPositionActuatorCfg) and _a.effort_limit is not None
    for _pat in _a.target_names_expr:
        G1_ACTION_SCALE_PATTERNS[_pat] = 0.25 * _a.effort_limit / _a.stiffness

# ------------------------------------------------------------------ Joint/body order & motion loader
G1_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

TRACKED_BODIES = (
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
)


def _resolve_action_scale(joint_names: tuple[str, ...]) -> dict[str, float]:
    out = {}
    for name in joint_names:
        val = None
        for pat, v in G1_ACTION_SCALE_PATTERNS.items():
            if re.fullmatch(pat, name):
                val = float(v)
        if val is None:
            raise KeyError(f"No action scale matching joint {name}")
        out[name] = val
    return out


SPEC = RobotSpec(
    name="g1",
    mjcf_path=str(G1_XML),
    joint_names=G1_JOINT_NAMES,
    tracked_bodies=TRACKED_BODIES,
    default_joint_pos={k: float(v) for k, v in KNEES_BENT_KEYFRAME.joint_pos.items()},
    action_scale=_resolve_action_scale(G1_JOINT_NAMES),
    com_body="torso_link",
    com_range=((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)),
    robot_cfg=get_g1_robot_cfg,
    motion_dir=str(MOTION_DIR),
    motion_glob="*.pkl",
    load_motion=make_pkl_loader(G1_JOINT_NAMES),
    foot_bodies=("left_ankle_roll_link", "right_ankle_roll_link"),
    wrist_bodies=("left_wrist_yaw_link", "right_wrist_yaw_link"),
    mirror_lr=("left_", "right_"),
    dr=DomainRandCfg(
        friction_range=(0.3, 1.2),
        com_mass_range=(0.85, 1.15),
        link_mass_range=(0.85, 1.15),
        pd_gain_scale=((".*", (0.85, 1.15), (0.85, 1.15)),),
        armature_range=(0.85, 1.15),
        damping_range=(0.85, 1.15),
        push_interval_s=(3.0, 6.0),
        push_velocity=(0.5, 0.5, 0.1, 0.2, 0.2, 0.2),
        wrist_payload=2.0,
        payload_p0=0.25,
        act_lag=(1, 4),
    ),
)
