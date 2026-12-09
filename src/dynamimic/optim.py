"""Optimizers: capturable MuonAdam (Muon on weight matrices + Adam on vectors) and FlatAdam (fast critic Adam)."""

from __future__ import annotations

import torch
import torch.nn as nn


def _linears(m: nn.Module) -> list[nn.Linear]:
    return [x for x in m.modules() if isinstance(x, nn.Linear)]


class FlatAdam:
    """Capturable Adam operating on one flat parameter buffer and one flat gradient buffer."""

    def __init__(self, params, lr: float, betas=(0.9, 0.999), eps: float = 1e-8):
        params = [p for p in params if p.requires_grad]
        dev = params[0].device
        n = sum(p.numel() for p in params)
        self.flat = torch.empty(n, device=dev)
        self.gflat = torch.zeros(n, device=dev)
        o = 0
        for p in params:
            k = p.numel()
            self.flat[o : o + k].copy_(p.detach().flatten())
            p.data = self.flat[o : o + k].view_as(p)
            p.grad = self.gflat[o : o + k].view_as(p)
            o += k
        self.m, self.v = torch.zeros_like(self.flat), torch.zeros_like(self.flat)
        self.n_step = torch.zeros((), device=dev)
        self.betas, self.eps = betas, eps
        self.param_groups = [{"params": params, "lr": torch.tensor(float(lr), device=dev)}]

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.gflat.zero_()

    @torch.no_grad()
    def step(self, ok: torch.Tensor | None = None) -> None:
        b1, b2 = self.betas
        if ok is None:
            self.n_step.add_(1)
            self.m.lerp_(self.gflat, 1 - b1)
            self.v.mul_(b2).addcmul_(self.gflat, self.gflat, value=1 - b2)
        else:
            self.n_step.add_(ok.float())
            self.m.copy_(torch.where(ok, self.m.lerp(self.gflat, 1 - b1), self.m))
            self.v.copy_(torch.where(ok, self.v * b2 + (1 - b2) * self.gflat * self.gflat, self.v))
        bc1 = 1 - torch.pow(b1, self.n_step.clamp(min=1))
        bc2 = 1 - torch.pow(b2, self.n_step.clamp(min=1))
        denom = (self.v.sqrt() / bc2.sqrt()).add_(self.eps)
        d = self.m / denom * (self.param_groups[0]["lr"] / bc1)
        self.flat.sub_(d if ok is None else torch.where(ok, d, 0.0))

    def state_dict(self) -> dict:
        return {"flat_adam": True, "m": self.m, "v": self.v, "step": self.n_step}

    def load_state_dict(self, sd: dict) -> None:
        assert sd.get("flat_adam"), "optimizer state is not FlatAdam"
        self.m.copy_(sd["m"]), self.v.copy_(sd["v"]), self.n_step.copy_(sd["step"])


class MuonAdam:
    """Capturable Muon (on Linear weight matrices) + Adam (on remaining parameters), with GPU-gated skipping."""

    def __init__(
        self,
        model: nn.Module,
        mlps: list[nn.Module],
        lr: float,
        betas=(0.9, 0.95),
        io: bool = False,
        flat_adam: bool = False,
        weight_decay: float = 0.1,
    ):
        hidden = {id(l.weight) for m in mlps for l in (_linears(m) if io else _linears(m)[1:-1])}
        muon = [p for p in model.parameters() if id(p) in hidden]
        adam = [p for p in model.parameters() if id(p) not in hidden and p.requires_grad]
        dev = muon[0].device
        self.muon = torch.optim.Muon(
            muon,
            lr=torch.tensor(float(lr), device=dev),
            weight_decay=weight_decay,
            adjust_lr_fn="match_rms_adamw",
        )
        if flat_adam:
            self.adam: FlatAdam | torch.optim.Adam = FlatAdam(adam, lr, betas=betas)
        else:
            self.adam = torch.optim.Adam(
                adam, lr=torch.tensor(float(lr), device=dev), betas=betas, fused=True, capturable=True
            )

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adam.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _muon_step_tensor_lr(self, ok: torch.Tensor | None = None) -> None:
        from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

        for g in self.muon.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.muon.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                buf = st["momentum_buffer"]
                if ok is None:
                    buf.lerp_(p.grad, 1 - g["momentum"])
                else:
                    buf.copy_(torch.where(ok, buf.lerp(p.grad, 1 - g["momentum"]), buf))
                update = p.grad.lerp(buf, g["momentum"]) if g["nesterov"] else buf
                update = _zeropower_via_newtonschulz(update, g["ns_coefficients"], g["ns_steps"], g["eps"])
                ratio = _adjust_lr(1.0, g["adjust_lr_fn"], p.shape)
                d = update.to(p.dtype) * (g["lr"] * -ratio)
                if g["weight_decay"] != 0.0:
                    shrink = 1 - g["lr"] * g["weight_decay"]
                    p.mul_(shrink if ok is None else torch.where(ok, shrink, 1.0))
                p.add_(d if ok is None else torch.where(ok, d, 0.0))

    @torch.no_grad()
    def step(self, ok: torch.Tensor | None = None) -> None:
        self._muon_step_tensor_lr(ok)
        if isinstance(self.adam, FlatAdam):
            self.adam.step(ok=ok)
            return
        if ok is not None:
            self.adam.found_inf = (~ok).float()
            try:
                self.adam.step()
            finally:
                self.adam.found_inf = None
        else:
            self.adam.step()

    def state_dict(self) -> dict:
        return {"muon": self.muon.state_dict(), "adam": self.adam.state_dict()}

    def load_state_dict(self, sd: dict) -> None:
        lrs = [g["lr"] for g in self.param_groups]
        self.muon.load_state_dict(sd["muon"])
        self.adam.load_state_dict(sd["adam"])
        for g, lr in zip(self.param_groups, lrs):
            lr.fill_(float(g["lr"]))
            g["lr"] = lr
