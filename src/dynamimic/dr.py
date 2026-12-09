"""Domain randomization and simulator context vector ``xi`` (seen by world model and critic, hidden from policy)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.managers.event_manager import RecomputeLevel

if TYPE_CHECKING:
    from .robot import RobotSpec


@dataclass(frozen=True)
class DomainRandCfg:
    friction_range: tuple[float, float] = (0.3, 1.2)
    joint_offset: dict[str, float] = field(default_factory=lambda: {".*": 0.01})
    wrist_payload: float = 0.0
    payload_p0: float = 0.25
    reset_pos: tuple[float, float, float] = (0.05, 0.05, 0.01)
    reset_rot: tuple[float, float, float] = (0.1, 0.1, 0.2)
    reset_lin_vel: tuple[float, float, float] = (0.5, 0.5, 0.2)
    reset_ang_vel: tuple[float, float, float] = (0.52, 0.52, 0.78)
    reset_joint_pos: float = 0.1
    reset_joint_vel: float = 0.0


def _match(patterns: dict[str, float], names, default: float = 0.0) -> list[float]:
    out = []
    for n in names:
        val = default
        for pat, v in patterns.items():
            if re.fullmatch(pat, n):
                val = v
        out.append(val)
    return out


class XiLayout:
    """Slices of ``xi`` and its affine normalization (center, half-range)."""

    def __init__(self, robot: RobotSpec, device: str):
        c = robot.dr
        J = robot.num_joints
        self.slices: dict[str, slice] = {}
        centers, scales = [], []

        def add(name: str, center: list[float], scale: list[float]):
            n = sum(sl.stop - sl.start for sl in self.slices.values())
            self.slices[name] = slice(n, n + len(center))
            centers.extend(center), scales.extend(scale)

        lo, hi = c.friction_range
        add("friction", [(lo + hi) / 2], [(hi - lo) / 2])
        add("joint_offset", [0.0] * J, [max(h, 1e-6) for h in _match(c.joint_offset, robot.joint_names)])
        add("com", [0.0] * 3, [0.05] * 3)
        if c.wrist_payload > 0:
            add("payload", [c.wrist_payload / 2] * 2, [c.wrist_payload / 2] * 2)

        self.dim = len(centers)
        self.center = torch.tensor(centers, device=device)
        self.scale = torch.tensor(scales, device=device)

    def normalize(self, xi: torch.Tensor) -> torch.Tensor:
        return (xi - self.center) / self.scale


class DomainRandomizer:
    """Applies per-env startup DR (friction, CoM, wrist payload) and per-episode joint encoder offsets."""

    def __init__(self, robot: RobotSpec, layout: XiLayout, env, eval_mode: bool):
        self.cfg, self.spec, self.layout, self.env = robot.dr, robot, layout, env
        self.eval_mode = eval_mode
        sim, ent, dev = env.sim, env.robot, env.device
        self.J = robot.num_joints
        self.com_body_id = ent.indexing.body_ids[ent.find_bodies(robot.com_body)[0][0]]
        self.joint_offset_half = torch.tensor(_match(self.cfg.joint_offset, robot.joint_names), device=dev)
        self.friction_geoms = ent.indexing.geom_ids
        self.ground_geoms = torch.nonzero(torch.as_tensor(sim.mj_model.geom_bodyid == 0, device=dev)).flatten()

        fields = {"geom_friction"}
        if not eval_mode:
            fields.add("body_ipos")
        if self.cfg.wrist_payload > 0:
            wn = [n for n in robot.tracked_bodies if "_wrist_" in n]
            wn = [next(n for n in wn if n.startswith(s)) for s in ("left", "right")]
            self.wrist_body_ids = ent.indexing.body_ids[[ent.body_names.index(n) for n in wn]]
            fields.add("body_mass")
        sim.expand_model_fields(tuple(sorted(fields)))

    def startup(self, xi: torch.Tensor) -> None:
        c, sim, N, dev = self.cfg, self.env.sim, self.env.num_envs, self.env.device
        xi[:, self.layout.slices["friction"]] = (
            1.0 if self.eval_mode else torch.empty(N, 1, device=dev).uniform_(*c.friction_range)
        )
        sim.model.geom_friction[:, self.ground_geoms, 0] = c.friction_range[0] if not self.eval_mode else 1.0
        sim.model.geom_friction[:, self.friction_geoms, 0] = xi[:, self.layout.slices["friction"]]
        if not self.eval_mode:
            com = torch.stack([torch.empty(N, device=dev).uniform_(lo, hi) for lo, hi in self.spec.com_range], -1)
            xi[:, self.layout.slices["com"]] = com
            sim.model.body_ipos[:, self.com_body_id] = sim.get_default_field("body_ipos")[self.com_body_id] + com
        if "payload" in self.layout.slices:
            kg = torch.zeros(N, 2, device=dev)
            if not self.eval_mode:
                kg = torch.rand(N, 2, device=dev) * c.wrist_payload * (torch.rand(N, 1, device=dev) >= c.payload_p0)
            xi[:, self.layout.slices["payload"]] = kg
            b = self.wrist_body_ids
            sim.model.body_mass[:, b] = sim.get_default_field("body_mass")[b] + kg
            sim.recompute_constants(RecomputeLevel.set_const)

    def reset(self, xi: torch.Tensor, env_ids: torch.Tensor) -> None:
        if self.eval_mode:
            return
        sl = self.layout.slices["joint_offset"]
        xi[env_ids, sl] = (2 * torch.rand(len(env_ids), self.J, device=xi.device) - 1) * self.joint_offset_half

    def reset_masked(self, xi: torch.Tensor, mask: torch.Tensor) -> None:
        if self.eval_mode:
            return
        sl = self.layout.slices["joint_offset"]
        new = (2 * torch.rand(xi.shape[0], self.J, device=xi.device) - 1) * self.joint_offset_half
        xi[:, sl] = torch.where(mask.unsqueeze(-1), new, xi[:, sl])
