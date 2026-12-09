"""SHAC actor objective over an imagined horizon."""

from __future__ import annotations

import torch


def actor_objective(r: torch.Tensor, d: torch.Tensor, v_boot: torch.Tensor, gamma: float, loop_cumprod: bool = True):
    """SHAC objective J = sum_{t<H} gamma^t c_t r_t + gamma^H c_H V(S_H), c_t = prod_{k<t} (1 - d_k).

    ``loop_cumprod=True`` avoids torch.cumprod's host-side zero check during backward so the
    entire policy update can be captured inside a CUDA graph.
    """
    H, _ = r.shape
    if loop_cumprod:
        acc, cs = torch.ones_like(d[0]), []
        for t in range(H):
            acc = acc * (1 - d[t])
            cs.append(acc)
        alive = torch.stack(cs)
    else:
        alive = torch.cumprod(1 - d, 0)
    c_t = torch.cat((torch.ones(1, r.shape[1], device=r.device), alive[:-1]), 0)
    disc = gamma ** torch.arange(H, device=r.device, dtype=torch.float32).unsqueeze(-1)
    c_H = alive[-1]
    J = (disc * c_t * r).sum(0) + (gamma**H) * c_H * v_boot
    return J, c_t, c_H
