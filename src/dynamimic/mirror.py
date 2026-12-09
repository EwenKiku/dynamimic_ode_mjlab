"""Left-right (sagittal-plane) mirror of states, actions, and sim context for world-model data augmentation."""

from __future__ import annotations

import torch

from .robot import RobotSpec

_FLIP_TYPES = ("roll", "yaw")


class Mirror:
    def __init__(
        self,
        robot: RobotSpec,
        xi_slices: dict[str, slice],
        device: str,
        support_names: list[str] | None = None,
    ):
        names = list(robot.joint_names)
        perm, sign = [], []
        for n in names:
            partner = n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
            perm.append(names.index(partner))
            sign.append(-1.0 if any(f"_{t}_" in n for t in _FLIP_TYPES) else 1.0)
        self.perm = torch.tensor(perm, device=device)
        self.sign = torch.tensor(robot.mirror_sign or sign, device=device)
        self.M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=device))
        self.xi_slices = xi_slices
        unknown = set(xi_slices) - {"friction", "joint_offset", "com", "payload"}
        assert not unknown, f"mirror of sim-context entries {unknown} not defined"
        self.support_perm: torch.Tensor | None = None
        if support_names is not None:
            sperm = []
            for n in support_names:
                partner = n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
                sperm.append(support_names.index(partner))
            self.support_perm = torch.tensor(sperm, device=device)
        # Reflection M = diag(1, -1, 1): polar force -> (+, -, +), axial moment -> (-, +, -)
        self.wrench_sign = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], device=device)

    def wrenches(self, W: torch.Tensor) -> torch.Tensor:
        assert self.support_perm is not None
        return W[..., self.support_perm, :] * self.wrench_sign

    def joints(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.sign

    def state(self, S):
        p, R, v, w, q, qd = S
        M = self.M
        return (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))

    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        out = xi.clone()
        sl = self.xi_slices["joint_offset"]
        out[..., sl] = self.joints(xi[..., sl])
        c = self.xi_slices["com"]
        out[..., c.start + 1] = -xi[..., c.start + 1]
        if "payload" in self.xi_slices:
            out[..., self.xi_slices["payload"]] = xi[..., self.xi_slices["payload"]].flip(-1)
        return out
