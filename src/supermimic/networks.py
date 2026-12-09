"""Semi-implicit WorldModel, joint-interface Policy (ODE action dynamics or ref_skip), and Critic."""

from __future__ import annotations

import torch
import torch.nn as nn

from .mdp import inv_dim, invariant_features
from .motion import GOAL_Q_OFFSET
from .rotations import mm3, mv3, so3_exp, so3_log, yaw_mat

# bf16 autocast for MLP matmuls only (state integration, FK, and rewards stay fp32)
AMP_DTYPE: torch.dtype | None = None


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated without gradients and frozen after ``max_count``."""

    no_sync: bool = False

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        if not RunningNorm.no_sync and self.count >= self.max_count:
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        mean = self.mean + delta * n / tot
        var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        if RunningNorm.no_sync:
            live = self.count < self.max_count
            self.mean.copy_(torch.where(live, mean, self.mean))
            self.var.copy_(torch.where(live, var, self.var))
            self.count.copy_(torch.where(live, tot, self.count))
        else:
            self.mean.copy_(mean)
            self.var.copy_(var)
            self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps**2)


class WorldModel(nn.Module):
    """Structured semi-implicit dynamics model predicting velocity increments + position corrections."""

    # Semi-implicit drift weight for 4 physics substeps: (n + 1) / (2 n) = 5 / 8 = 0.625
    DRIFT_W = 0.625

    def __init__(
        self,
        num_j: int,
        xi_dim: int,
        use_prev_action: bool = True,
        hidden: tuple[int, ...] = (1024, 1024, 1024),
        dt: float = 0.02,
    ):
        super().__init__()
        self.num_j = num_j
        self.use_prev_action = use_prev_action
        self.dt = dt
        self.in_dim = inv_dim(num_j) + num_j * (2 if use_prev_action else 1) + xi_dim
        self.out_dim = 3 + 3 + 3 + 3 + num_j + num_j
        self.net = mlp(self.in_dim, list(hidden), self.out_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)
        self.inc_norm = RunningNorm(self.out_dim, eps=1e-4)

    def inputs(self, S, a, a_prev, xi_n) -> torch.Tensor:
        if self.use_prev_action:
            return torch.cat((invariant_features(S), a, a_prev, xi_n), -1)
        return torch.cat((invariant_features(S), a, xi_n), -1)

    def _drift(self, S, v1, w1, qd1):
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        a, b = self.dt * (1 - self.DRIFT_W), self.dt * self.DRIFT_W
        return (
            mv3(H.transpose(-1, -2), a * v + b * v1),
            mv3(R.transpose(-1, -2), a * w + b * w1),
            a * qd + b * qd1,
        )

    @staticmethod
    def increments(S, S1) -> torch.Tensor:
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                mv3(H.transpose(-1, -2), p1 - p),
                so3_log(mm3(Rt, R1)),
                mv3(Rt, v1 - v),
                mv3(Rt, w1 - w),
                q1 - q,
                qd1 - qd,
            ),
            -1,
        )

    def targets(self, S, S1) -> torch.Tensor:
        inc = self.increments(S, S1)
        J = self.num_j
        dp, dth, dv, dw, dq, dqd = inc.split((3, 3, 3, 3, J, J), -1)
        gp, gth, gq = self._drift(S, S1[2], S1[3], S1[5])
        return torch.cat((dp - gp, dth - gth, dv, dw, dq - gq, dqd), -1)

    def step(self, S, a, a_prev, xi_n):
        y = run_mlp(self.net, self.in_norm(self.inputs(S, a, a_prev, xi_n)))
        return self.integrate(S, y * self.out_norm.std() + self.out_norm.mean)

    def integrate(self, S, d):
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, self.num_j, self.num_j), -1)
        v1 = v + mv3(R, dv)
        w1 = w + mv3(R, dw)
        qd1 = qd + dqd
        gp, gth, gq = self._drift(S, v1, w1, qd1)
        p1 = p + mv3(H, dp + gp)
        R1 = mm3(R, so3_exp(dth + gth))
        return (p1, R1, v1, w1, q + dq + gq, qd1)

    @staticmethod
    def state_error(S_hat, S) -> torch.Tensor:
        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                mv3(H.transpose(-1, -2), ph - p),
                so3_log(mm3(Rt, Rh)),
                mv3(Rt, vh - v),
                mv3(Rt, wh - w),
                qh - q,
                qdh - qd,
            ),
            -1,
        )


class _MHA(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, y, causal: bool = False):
        B, n, d = x.shape
        sp = lambda t: t.view(B, -1, self.h, d // self.h).transpose(1, 2)  # noqa: E731
        out = nn.functional.scaled_dot_product_attention(sp(self.q(x)), sp(self.k(y)), sp(self.v(y)), is_causal=causal)
        return self.o(out.transpose(1, 2).reshape(B, n, d))


def _sinusoid(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(0, d, 2, dtype=torch.float32)
    ang = pos / 10000 ** (i / d)
    return torch.stack((ang.sin(), ang.cos()), -1).flatten(1)


class XAttnEncoder(nn.Module):
    """Dynamics-conditioned cross-attention encoder: causal history Transformer querying K goal frames."""

    def __init__(self, obs_dim: int, frame_dim: int, K: int, hist: int, d: int = 128, heads: int = 4):
        super().__init__()
        self.K = K
        self.obs_in = mlp(obs_dim, [d], d, act=nn.SiLU)
        self.register_buffer("pos_h", _sinusoid(hist, d))
        self.ln_h1, self.sa = nn.LayerNorm(d), _MHA(d, heads)
        self.ln_h2, self.ff_h = nn.LayerNorm(d), mlp(d, [2 * d], d, act=nn.SiLU)
        self.q_mlp = mlp(d, [d], d, act=nn.SiLU)
        self.cmd = mlp(frame_dim, [d], d, act=nn.SiLU)
        self.register_buffer("pos_c", _sinusoid(K, d))
        self.ln_q, self.xa = nn.LayerNorm(d), _MHA(d, heads)
        self.ln_s, self.ff = nn.LayerNorm(d), mlp(d, [2 * d], d, act=nn.SiLU)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, o_n: torch.Tensor, g_n: torch.Tensor) -> torch.Tensor:
        x = self.obs_in(o_n) + self.pos_h
        x = x + self.sa(self.ln_h1(x), self.ln_h1(x), causal=True)
        x = x + self.ff_h(self.ln_h2(x))
        q = self.q_mlp(x[:, -1:])
        Z = self.cmd(g_n.unflatten(-1, (self.K, -1))) + self.pos_c
        s = q + self.xa(self.ln_q(q), Z)
        s = s + self.ff(self.ln_s(s))
        return self.ln_out(s).squeeze(1)


class Policy(nn.Module):
    """Deterministic joint-interface tracking policy.

    action_head == "ode" (ODE Policy, Eq. 11 & Appendix B.7):
        dv = clamp(dec(z, o_{t-H+1:t}), -ode_delta_bound, ode_delta_bound)
        a_t = clamp(a_{t-1} + dv, act_lo, act_hi)
    action_head == "ref_skip" (baseline):
        a_t = (q_ref(f+1) - q0) / alpha + dec(z, o_{t-H+1:t})
    """

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        act_dim: int,
        default_q: list[float],
        action_scale: list[float],
        hist: int = 10,
        z_dim: int = 32,
        enc_hidden: tuple[int, ...] = (2048, 1024, 512, 256),
        dec_hidden: tuple[int, ...] = (2048, 1024, 512, 256),
        ref_enc: str = "mlp",
        goal_frames: int = 10,
        xattn_dim: int = 128,
        xattn_heads: int = 4,
        action_head: str = "ode",
        ode_delta_bound: float = 1.62,
        act_lo: torch.Tensor | list[float] | None = None,
        act_hi: torch.Tensor | list[float] | None = None,
    ):
        super().__init__()
        assert action_head in ("ode", "ref_skip"), f"Unknown action_head: {action_head}"
        self.hist = hist
        self.action_head = action_head
        self.ode_delta_bound = float(ode_delta_bound)
        self.register_buffer("ref_q0", torch.tensor(default_q, dtype=torch.float32))
        self.register_buffer("ref_alpha", torch.tensor(action_scale, dtype=torch.float32))
        if action_head == "ode":
            lo = torch.full((act_dim,), -20.0, dtype=torch.float32) if act_lo is None else torch.as_tensor(act_lo, dtype=torch.float32).clone()
            hi = torch.full((act_dim,), 20.0, dtype=torch.float32) if act_hi is None else torch.as_tensor(act_hi, dtype=torch.float32).clone()
            self.register_buffer("act_lo", lo)
            self.register_buffer("act_hi", hi)
        self.xattn = ref_enc == "xattn"
        if self.xattn:
            z_dim = xattn_dim
            self.enc: nn.Module = XAttnEncoder(obs_dim, goal_dim // goal_frames, goal_frames, hist, xattn_dim, xattn_heads)
        else:
            self.enc = mlp(goal_dim, list(enc_hidden), z_dim)
        self.dec = mlp(z_dim + obs_dim * hist, list(dec_hidden), act_dim)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

    def encode(self, goal: torch.Tensor) -> torch.Tensor:
        """MLP reference latent z in [-1, 1]^z_dim (independent of robot state)."""
        return torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))

    def forward(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        z: torch.Tensor | None = None,
        a_prev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        o_n = self.obs_norm(obs_hist)
        if self.xattn:
            z = run_mlp(lambda x: self.enc(x, self.goal_norm(goal)), o_n)
        elif z is None:
            z = self.encode(goal)
        out = run_mlp(self.dec, torch.cat((z, o_n.flatten(-2)), -1))
        if self.action_head == "ode":
            if a_prev is None:
                J = out.shape[-1]
                # obs layout: [q - default_q - dq0 (J), qd (J), w_b (3), g_b (3), a_prev (J), rel (6)]
                a_prev = obs_hist[..., -1, 2 * J + 6 : 3 * J + 6]
            if self.ode_delta_bound > 0:
                out = torch.clamp(out, -self.ode_delta_bound, self.ode_delta_bound)
            return torch.maximum(torch.minimum(a_prev + out, self.act_hi), self.act_lo)
        q_ref = goal[..., GOAL_Q_OFFSET : GOAL_Q_OFFSET + out.shape[-1]]
        return out + (q_ref - self.ref_q0) / self.ref_alpha


class Critic(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = mlp(in_dim, [256, 128], 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, self.norm(x)).squeeze(-1)
