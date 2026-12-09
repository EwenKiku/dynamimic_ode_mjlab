"""DynaMimic training & evaluation runner.

Physics-informed differentiable world model (contact wrench prediction + Lagrangian
forward dynamics), ODE Policy action-dynamics head (or legacy ref_skip), 32-step SHAC
BPTT + SIL + EMA, MuonAdam + FlatAdam, value-gradient consistency (v_gcons), and full
CUDA graphs.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import mujoco
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from . import networks, rotations
from .buffer import ReplayBuffer
from .dr import XiLayout
from .dynamics import RigidBodyDynamics, discover_support_bodies
from .env import TrackingSim, make_sim
from .kinematics import Kinematics
from .mdp import MAX_STEP_REWARD, MDP, RewardCfg, flatten_state, inv_dim, obs_dim, unflatten_state
from .mirror import Mirror
from .motion import CONTROL_DT, MotionLib
from .networks import Critic, DynaMimicWorldModel, Policy, WorldModel
from .objective import actor_objective
from .optim import FlatAdam, MuonAdam
from .robot import RobotSpec, get_robot

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class TrainCfg:
    robot: str = "g1"
    motion_dir: str | None = None
    log_dir: str = os.path.join(REPO_ROOT, "logs", "run")
    seed: int = 0
    resume: str | None = None
    init: str | None = None
    iterations: int = 12000
    ckpt_every: int = 2000
    log_every: int = 50

    # Simulator, replay, and imagination
    num_envs: int = 4096
    buffer_steps: int = 1000
    utd: float = 0.4
    warmup_steps: int = 64
    horizon: int = 32
    goal_frames: int = 10
    hist: int = 10
    gamma: float = 0.99
    lam: float = 0.95
    action_noise: float = 0.0
    act_lag: str = "1,4"
    amp: str = "bf16"

    # Reward, DR, and resets
    std_scale: float = 0.35
    wrist_kernel: float = 0.5
    wrist_std_mult: float = 0.5
    wrist_payload: float = 2.0
    payload_p0: float = 0.25
    contact_reward: float = 0.25
    fail_reset: float = 0.3
    div_k: int = 24
    div_tau: float = 0.0

    # World model
    wm_type: str = "dynamimic"  # "dynamimic" (physics-informed) or "supermimic" (implicit residual)
    wm_wrench_weight: float = 1.0  # weight on L_wrench (DynaMimic Eq. 6-7)
    wm_res_weight: float = 1e-3  # weight on L_res (DynaMimic Eq. 6)
    wm_hidden: str = "1024,1024,1024"
    wm_mirror: float = 0.5
    wm_window: int = 8
    wm_batches: int = 5
    wm_batch: int = 2048

    # Policy (joint interface; ODE action dynamics by default, or legacy ref_skip)
    action_head: str = "ode"
    ode_delta_bound: float = 1.62
    ode_action_margin: float = 4.0
    ref_enc: str = "mlp"
    xattn_dim: int = 128
    xattn_heads: int = 4
    enc_hidden: str = "2048,1024,512,256"
    dec_hidden: str = "2048,1024,512,256"
    pi_batch: int = 2048
    muon_wd: float = 0.1
    pi_muon_io: bool = True
    pi_beta1: float = 0.9
    pi_clip_value: float = 0.1
    pi_ema: float = 0.995
    sil: float = 1.0
    sil_wmax: float = 5.0

    # Critic + Value-Gradient Consistency
    critic_epochs: int = 5
    critic_minibatches: int = 4
    v_gcons: float = 0.5
    v_gcons_n: int = 4096
    v_gcons_epochs: int = 1

    # Long-run stability guards
    v_clip: float = 10.0
    v_clip_raw: bool = True
    wm_guard: float = 5.0
    v_guard: float = 5.0

    # Learning rate schedule (WSD: short warmup -> flat stable lr -> final cooldown cosine decay)
    lr: float = 4e-4
    lr_decay_iters: int = 0  # 0 = auto-match `iterations`
    lr_stable_frac: float = 0.7  # keep base lr flat for first 70% of decay horizon, then cosine-decay
    lr_min_ratio: float = 0.05
    pi_warmup: int = 50
    pi_lr_mult: float = 4.0
    lr_decay_ret: float = 0.75
    lr_decay_len: int = 300
    lr_decay_by: int = 1400

    def __post_init__(self) -> None:
        assert not (self.resume and self.init), "Specify at most one of resume or init"
        assert self.wm_type in ("dynamimic", "supermimic"), f"Unknown wm_type: {self.wm_type}"
        assert self.action_head in ("ode", "ref_skip"), f"Unknown action_head: {self.action_head}"
        assert self.ode_delta_bound >= 0, "ode_delta_bound must be >= 0"
        assert self.ode_action_margin >= 0, "ode_action_margin must be >= 0"
        assert 0.0 <= self.lr_stable_frac < 1.0, "lr_stable_frac must be in [0, 1)"
        assert 0.0 < self.lr_min_ratio <= 1.0, "lr_min_ratio must be in (0, 1]"
        assert self.pi_warmup >= 0, "pi_warmup must be >= 0"
        assert self.v_gcons > 0, "Value-gradient consistency (v_gcons) must be > 0"
        assert not self.lr_decay_by or self.lr_decay_ret > 0, "lr_decay_by requires lr_decay_ret > 0"
        self.v_clip_raw = self.v_clip_raw and self.v_clip > 0


def _widths(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(","))


def _rot_vee(M: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) -> (..., 3): axial vector of M - M^T (tangent to SO(3))."""
    return torch.stack((M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]), -1)


def _save_atomic(obj: dict, path: str) -> None:
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def _ode_action_bounds(kin: Kinematics, robot: RobotSpec, margin: float, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-joint action limits: [(q_lo - q0) / alpha - margin, (q_hi - q0) / alpha + margin] clamped to [-20, 20]."""
    q0 = torch.tensor(robot.default_joint_pos_list(), dtype=torch.float32, device=device)
    alpha = torch.tensor(robot.action_scale_list(), dtype=torch.float32, device=device)
    act_lo = ((kin.q_lo - q0) / alpha - margin).clamp(min=-20.0)
    act_hi = ((kin.q_hi - q0) / alpha + margin).clamp(max=20.0)
    return act_lo, act_hi


def build_policy_from_ckpt(ck: dict, robot: RobotSpec, device: str) -> tuple[Policy, int, int]:
    """Rebuild and load a joint-interface Policy (ODE or legacy ref_skip) from a checkpoint dict."""
    a = ck["args"]
    K, Hh = a["goal_frames"], a["hist"]
    J = robot.num_joints
    networks.AMP_DTYPE = torch.bfloat16 if a.get("amp", "none") == "bf16" else None
    action_head = a.get("action_head", "ref_skip")
    pi = Policy(
        obs_dim(J),
        K * (15 + 2 * J),
        J,
        default_q=robot.default_joint_pos_list(),
        action_scale=robot.action_scale_list(),
        hist=Hh,
        enc_hidden=_widths(a.get("enc_hidden", "2048,1024,512,256")),
        dec_hidden=_widths(a.get("dec_hidden", "2048,1024,512,256")),
        ref_enc=a.get("ref_enc", "mlp"),
        goal_frames=K,
        xattn_dim=a.get("xattn_dim", 128),
        xattn_heads=a.get("xattn_heads", 4),
        action_head=action_head,
        ode_delta_bound=a.get("ode_delta_bound", 1.62),
    ).to(device)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    return pi, K, Hh


class Graphed:
    """Warm up ``fn`` on a side stream, capture into a CUDA graph, and replay thereafter."""

    def __init__(self, fn, ready, warmup: int = 3, pool=None):
        self.fn, self.ready, self.warmup, self.pool = fn, ready, warmup, pool
        self.calls, self.graph, self.out = 0, None, None

    def __call__(self):
        if self.graph is None and not self.ready():
            return self.fn()
        self.calls += 1
        if self.calls <= self.warmup:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                out = self.fn()
            torch.cuda.current_stream().wait_stream(side)
            return out
        if self.graph is None:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            t0 = time.time()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, pool=self.pool, stream=torch.cuda.Stream()):
                self.out = self.fn()
            torch.cuda.synchronize()
            print(
                f"cuda_graph: captured {self.fn.__name__} in {time.time() - t0:.1f} s, "
                f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved",
                flush=True,
            )
        self.graph.replay()
        return tuple(x.clone() for x in self.out)


class DynaMimicRunner:
    """Self-contained runner for training and evaluating DynaMimic whole-body motion tracking."""

    def __init__(self, cfg: TrainCfg, device: str = "cuda:0"):
        self.cfg = cfg
        self.dev = device

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(cfg.seed)
        networks.AMP_DTYPE = torch.bfloat16 if cfg.amp == "bf16" else None
        networks.RunningNorm.no_sync = True
        rotations.ELEMENTWISE = True

        os.makedirs(cfg.log_dir, exist_ok=True)
        with open(os.path.join(cfg.log_dir, "args.json"), "w") as fp:
            json.dump(asdict(cfg), fp, indent=2)

        self.K, self.Hh, self.HZ = cfg.goal_frames, cfg.hist, cfg.horizon
        self.act_lag = _widths(cfg.act_lag)

        robot = get_robot(cfg.robot)
        if cfg.wrist_payload > 0:
            robot = dataclasses.replace(
                robot,
                dr=dataclasses.replace(robot.dr, wrist_payload=cfg.wrist_payload, payload_p0=cfg.payload_p0),
            )
        self.robot = robot
        self.J = robot.num_joints
        self.kin = Kinematics(robot, device)
        self.motion = MotionLib.from_dir(cfg.motion_dir or robot.motion_dir, robot, self.kin, device)
        self.layout = XiLayout(robot, device)

        _rc, _s = RewardCfg(), cfg.std_scale
        self.mdp = MDP(
            self.kin,
            self.motion,
            torch.tensor(robot.default_joint_pos_list(), device=device),
            self.layout.dim,
            robot.sensing,
            RewardCfg(
                body_pos_std=_rc.body_pos_std * _s,
                body_ori_std=_rc.body_ori_std * _s,
                root_pos_std=_rc.root_pos_std * _s,
                root_ori_std=_rc.root_ori_std * _s,
                w_wrist=cfg.wrist_kernel,
                wrist_std=_rc.body_pos_std * _s * cfg.wrist_std_mult,
            ),
        )
        foot_names = ("left_ankle_roll_link", "right_ankle_roll_link")
        feet = [robot.tracked_bodies.index(b) for b in foot_names] if all(b in robot.tracked_bodies for b in foot_names) else []
        self.mdp.feet = feet
        assert cfg.contact_reward == 0 or feet, "contact_reward requires left/right_ankle_roll_link in tracked_bodies"
        if feet:
            self.motion.set_ref_contact(feet)

        goal_dim = self.motion.goal_dim(self.K)
        critic_in = inv_dim(self.J) + self.mdp.critic_extra + goal_dim

        self.is_dynamimic = cfg.wm_type == "dynamimic"
        support_bodies: list[str] | None = None
        if self.is_dynamimic:
            support_bodies, _ = discover_support_bodies(
                mujoco.MjModel.from_xml_path(robot.mjcf_path), self.kin.body_names
            )

        self.env = TrackingSim(
            make_sim(robot),
            cfg.num_envs,
            robot,
            self.motion,
            self.mdp,
            device,
            gamma=cfg.gamma,
            fail_reset=cfg.fail_reset,
            div_k=cfg.div_k,
            div_tau=cfg.div_tau,
            support_bodies=support_bodies,
            wrench_moment_scale=DynaMimicWorldModel.WRENCH_MOMENT_SCALE,
        )
        self.env.set_act_lag(*self.act_lag)

        if self.is_dynamimic:
            self.dyn: RigidBodyDynamics | None = RigidBodyDynamics(
                robot, self.env.sim.mj_model, device, self.layout.slices, support_bodies=support_bodies
            )
            self.wm: nn.Module = DynaMimicWorldModel(
                self.dyn,
                self.layout.dim,
                use_prev_action=self.act_lag[1] > 0,
                hidden=_widths(cfg.wm_hidden),
                dt=CONTROL_DT,
            ).to(device)
        else:
            self.dyn = None
            self.wm = WorldModel(
                self.J, self.layout.dim, use_prev_action=self.act_lag[1] > 0, hidden=_widths(cfg.wm_hidden), dt=CONTROL_DT
            ).to(device)
        act_lo, act_hi = _ode_action_bounds(self.kin, robot, cfg.ode_action_margin, device) if cfg.action_head == "ode" else (None, None)
        self.pi = Policy(
            self.mdp.obs_dim,
            goal_dim,
            self.J,
            default_q=robot.default_joint_pos_list(),
            action_scale=robot.action_scale_list(),
            hist=self.Hh,
            enc_hidden=_widths(cfg.enc_hidden),
            dec_hidden=_widths(cfg.dec_hidden),
            ref_enc=cfg.ref_enc,
            goal_frames=self.K,
            xattn_dim=cfg.xattn_dim,
            xattn_heads=cfg.xattn_heads,
            action_head=cfg.action_head,
            ode_delta_bound=cfg.ode_delta_bound,
            act_lo=act_lo,
            act_hi=act_hi,
        ).to(device)
        self.critic = Critic(critic_in).to(device)

        self.opt_wm = MuonAdam(self.wm, [self.wm.net], lr=cfg.lr, betas=(0.9, 0.999), flat_adam=True, weight_decay=cfg.muon_wd)
        self.opt_pi = MuonAdam(
            self.pi, [self.pi.enc, self.pi.dec], lr=cfg.lr, betas=(cfg.pi_beta1, 0.95), io=cfg.pi_muon_io, weight_decay=cfg.muon_wd
        )
        self.opt_v = FlatAdam(self.critic.parameters(), cfg.lr)
        self.pi_avg = (
            torch.optim.swa_utils.AveragedModel(
                self.pi, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg.pi_ema), use_buffers=True
            )
            if cfg.pi_ema > 0
            else None
        )

        self.nonfinite = torch.zeros((), dtype=torch.long, device=device)
        self.sil_diag = torch.zeros(2, device=device)
        self.gc_diag = torch.zeros(2, device=device)
        self.wm_diag = torch.zeros(3, device=device)  # [l_state, l_wrench, l_res] for DynaMimic
        self.wm_ema, self.wm_skip = torch.zeros((), device=device), torch.zeros((), device=device)
        self.v_ema, self.v_skip = torch.zeros((), device=device), torch.zeros((), device=device)
        self.v_sat = torch.zeros((), device=device)
        self.alpha = torch.tensor(robot.action_scale_list(), device=device)
        self.err_floor = torch.cat(
            (
                torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                torch.full((self.J,), 3e-3), torch.full((self.J,), 5e-2),
            )
        ).to(device)

        self.start_it, self.wall_offset, self.sim_steps = 0, 0.0, 0
        self.decay_at: int | None = None
        init_bins = None

        if cfg.resume:
            ck = torch.load(cfg.resume, map_location=device, weights_only=False)
            assert "opt_pi" in ck, f"resume {cfg.resume}: missing optimizer state (use last.pt)"
            self.wm.load_state_dict(ck["wm"])
            self.pi.load_state_dict(ck.get("pi_live", ck["pi"]))
            self.critic.load_state_dict(ck["critic"])
            self.opt_wm.load_state_dict(ck["opt_wm"])
            self.opt_pi.load_state_dict(ck["opt_pi"])
            self.opt_v.load_state_dict(ck["opt_v"])
            self.start_it, self.wall_offset, self.sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
            if self.pi_avg is not None and ck.get("pi_avg") is not None:
                self.pi_avg.load_state_dict(ck["pi_avg"])
            ctrl = ck.get("ctrl")
            if ctrl is not None:
                self.decay_at = ctrl.get("decay_at")
                init_bins = {k: v.to(device) for k, v in ctrl["env_bins"].items()}
            del ck
        elif cfg.init:
            ck = torch.load(cfg.init, map_location=device, weights_only=False)
            self.wm.load_state_dict(ck["wm"])
            self.pi.load_state_dict(ck.get("pi_live", ck["pi"]))
            self.critic.load_state_dict(ck["critic"])
            if self.pi_avg is not None:
                self.pi_avg.module.load_state_dict(ck["pi"])
                self.pi_avg.n_averaged.fill_(1)
            print(f"init: loaded weights from {cfg.init} (it {ck['iteration']})", flush=True)
            del ck

        self.mirror = Mirror(robot, self.layout.slices, device, support_names=support_bodies) if cfg.wm_mirror > 0 else None

        # Compile hot MDP / rollout kernels
        self.mdp.reward = torch.compile(self.mdp.reward)
        self.mdp.termination = torch.compile(self.mdp.termination)
        self.mdp.obs = torch.compile(self.mdp.obs)
        self.motion.goal = torch.compile(self.motion.goal)

        if self.is_dynamimic:
            # RigidBodyDynamics & support_kinematics run in fused Warp CUDA kernels (no torch.compile needed);
            # CUDA Graph capture eliminates Python overhead cleanly.
            self.wm_rollout = self._wm_rollout
            self.imag_step = self._imag_step
            self.wm_norm_data_c = self._wm_norm_data
        else:
            self.wm_rollout = torch.compile(self._wm_rollout)
            self.imag_step = torch.compile(self._imag_step)
            self.wm_norm_data_c = torch.compile(self._wm_norm_data)
        self.wm_err = torch.compile(self._wm_err_dynamimic if self.is_dynamimic else self._wm_err)
        self.reward_term = torch.compile(self._reward_term)
        self.critic_input_c = torch.compile(self._critic_input)
        self.gae_targets_c = torch.compile(self._gae_targets)
        self.critic_loss_c = torch.compile(self._critic_loss)

        if init_bins is not None:
            self.env.bin_G.copy_(init_bins["bin_G"])
            self.env.bin_fail.copy_(init_bins["bin_fail"])
            self.env.bin_w_avg.copy_(init_bins["bin_w_avg"])

        self.buffer = ReplayBuffer(
            cfg.buffer_steps, cfg.num_envs, device, self.J, self.layout.dim,
            num_support=len(support_bodies) if support_bodies else 0,
        )
        self.obs_hist = torch.zeros(cfg.num_envs, self.Hh, self.mdp.obs_dim, device=device)
        self._cg: dict = {"calls": 0}

    # ---------------- Compiled sub-kernels ----------------
    def _wm_rollout(self, s, a, a_prev, xi):
        S = unflatten_state(s[:, 0])
        preds = []
        if self.is_dynamimic:
            ws, taus = [], []
            for j in range(self.cfg.wm_window):
                xj = xi[:, j]
                S, Wj, tj = self.wm.step_with_forces(S, a[:, j], a_prev[:, j], xj, self.layout.normalize(xj))
                preds.append(S), ws.append(Wj), taus.append(tj)
            S_seq = tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))
            return S_seq, torch.stack(ws, 1), torch.stack(taus, 1)
        for j in range(self.cfg.wm_window):
            S = self.wm.step(S, a[:, j], a_prev[:, j], self.layout.normalize(xi[:, j]))
            preds.append(S)
        return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))

    def _wm_err(self, S_hat, s1, mask):
        std = torch.maximum(self.wm.inc_norm.std(), self.err_floor)
        e = ((self.wm.state_error(S_hat, unflatten_state(s1)) / std) ** 2).mean(-1)
        return (e * mask).sum() / s1.shape[0], e[:, -1]

    def _wm_err_dynamimic(self, S_hat, W_hat, tau_res, s1, w_star, mask):
        std = torch.maximum(self.wm.inc_norm.std(), self.err_floor)
        e_state = ((self.wm.state_error(S_hat, unflatten_state(s1)) / std) ** 2).mean(-1)
        denom = mask.sum().clamp(min=1)
        l_state = (e_state * mask).sum() / denom
        l_wrench = (self.wm.wrench_loss(W_hat, w_star) * mask).sum() / denom
        l_res = (self.wm.residual_loss(tau_res) * mask).sum() / denom
        loss = l_state + self.cfg.wm_wrench_weight * l_wrench + self.cfg.wm_res_weight * l_res
        return loss, e_state[:, -1], l_state.detach(), l_wrench.detach(), l_res.detach()

    def _imag_step(self, S, o_hist, a_prev, f, xi, xi_n, g, z):
        a = self.pi(o_hist, g, z, a_prev=a_prev)
        S1 = self.wm.step(S, a, a_prev, xi_n, xi=xi)
        f1 = f + 1
        o1 = self.mdp.add_noise(self.mdp.obs(S1, a, xi, f1))
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
        return S1, a, o_hist, f1

    def _imag_goals(self, f):
        fs = (f.unsqueeze(0) + torch.arange(self.HZ + 1, device=f.device).unsqueeze(1)).flatten()
        G = self.motion.goal(fs, self.K).view(self.HZ + 1, f.shape[0], -1)
        if self.cfg.ref_enc != "mlp":
            return G, [None] * self.HZ
        return G, self.pi.encode(G[: self.HZ].flatten(0, 1)).view(self.HZ, f.shape[0], -1)

    def _reward_term(self, S, f, a, a_prev):
        return self.mdp.reward(S, f, a, a_prev, w_contact=self.cfg.contact_reward), self.mdp.soft_termination(S, f)

    def _gae_targets(self, V_seq, rews, dones):
        R = V_seq[-1]
        targets = []
        for t in range(self.HZ - 1, -1, -1):
            R = rews[t] + self.cfg.gamma * (1 - dones[t]) * ((1 - self.cfg.lam) * V_seq[t + 1] + self.cfg.lam * R)
            targets.append(R)
        return torch.stack(targets[::-1])

    def _clip_v(self, v):
        return v.clamp(-self.cfg.v_clip, self.cfg.v_clip) if self.cfg.v_clip > 0 else v

    def _V(self, X):
        return self._clip_v(self.critic(X))

    def _critic_loss(self, X, Y):
        if self.cfg.v_clip_raw:
            return ((self.critic(X) - Y) ** 2).mean()
        return ((self._V(X) - Y) ** 2).mean()

    def _wm_norm_data(self, S0, S1, a, a_prev, xi):
        wm_in = self.wm.inputs(S0, a, a_prev, self.layout.normalize(xi))
        wm_inc = WorldModel.increments(S0, S1)
        if self.is_dynamimic:
            return wm_in, wm_inc
        return wm_in, self.wm.targets(S0, S1), wm_inc

    def _critic_input(self, S, f, xi_n, g):
        return torch.cat((self.mdp.critic_features(S, f, xi_n), g), -1)

    def _lr_at(self, it: int) -> float:
        decay_iters = self.cfg.lr_decay_iters if self.cfg.lr_decay_iters > 0 else self.cfg.iterations
        floor = self.cfg.lr_min_ratio
        stable_end = int(decay_iters * self.cfg.lr_stable_frac)
        if it <= stable_end:
            return self.cfg.lr
        if it >= decay_iters:
            return self.cfg.lr * floor
        prog = (it - stable_end) / max(decay_iters - stable_end, 1)
        return self.cfg.lr * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def _pi_mult_at(self, it: int) -> float:
        cfg = self.cfg
        if cfg.pi_warmup > 0 and it < cfg.pi_warmup:
            return 0.1 + (cfg.pi_lr_mult - 0.1) * (it / cfg.pi_warmup)
        if self.decay_at is not None:
            return cfg.pi_lr_mult + (1.0 - cfg.pi_lr_mult) * min(1.0, (it - self.decay_at) / max(cfg.lr_decay_len, 1))
        return cfg.pi_lr_mult

    @staticmethod
    def _set_requires_grad(m: nn.Module, flag: bool) -> None:
        for p in m.parameters():
            p.requires_grad_(flag)

    def _mirror_windows(self, w: dict, n: int) -> dict:
        out = dict(w)
        ms = lambda x: flatten_state(self.mirror.state(unflatten_state(x)))  # noqa: E731
        pairs = [("s", ms), ("s1", ms), ("a", self.mirror.joints), ("a_prev", self.mirror.joints), ("xi", self.mirror.xi)]
        if "w" in w:
            pairs.append(("w", self.mirror.wrenches))
        for k, fn in pairs:
            out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
        return out

    # ---------------- World model update ----------------
    def wm_update(self):
        cfg = self.cfg
        w = self.buffer.sample_windows(cfg.wm_batch, cfg.wm_window)
        if self.mirror is not None:
            w = self._mirror_windows(w, int(cfg.wm_batch * cfg.wm_mirror))
        if self.is_dynamimic:
            S_hat, W_hat, tau_res = self.wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
            loss, e_last, l_state, l_wrench, l_res = self.wm_err(S_hat, W_hat, tau_res, w["s1"], w["w"], w["mask"])
            self.wm_diag[0].copy_(l_state)
            self.wm_diag[1].copy_(l_wrench)
            self.wm_diag[2].copy_(l_res)
        else:
            S_hat = self.wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
            loss, e_last = self.wm_err(S_hat, w["s1"], w["mask"])
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
        if cfg.wm_guard > 0:
            l = loss.detach()
            ok = torch.isfinite(l) & torch.isfinite(gn) & ((self.wm_ema <= 0) | (l < cfg.wm_guard * self.wm_ema))
            self.wm_skip.add_((~ok).float())
            self.wm_ema.copy_(torch.where(ok, torch.where(self.wm_ema > 0, 0.99 * self.wm_ema + 0.01 * l, l), self.wm_ema))
            for p in self.wm.parameters():
                if p.grad is not None:
                    p.grad.copy_(torch.where(ok, p.grad, 0.0))
            self.opt_wm.step(ok=ok)
        else:
            self.opt_wm.step()
        m = w["mask"][:, -1]
        wm_l_out = loss.detach() if self.is_dynamimic else loss.detach() / cfg.wm_window
        return wm_l_out, (e_last.detach() * m).sum() / m.sum().clamp(min=1)

    # ---------------- Value-Gradient Consistency ----------------
    @staticmethod
    def _gc_coords(g, R, scale):
        parts = (g[0], _rot_vee(R.transpose(-1, -2) @ g[1]), *g[2:])
        return torch.cat([p.flatten(1) for p in parts], -1) * scale

    def _gc_scale(self, S_c, B):
        xs = [x.view(self.HZ + 1, B, *x.shape[1:]) for x in S_c]
        d = (
            xs[0][1:] - xs[0][:-1],
            0.5 * _rot_vee(xs[1][:-1].transpose(-1, -2) @ xs[1][1:]),
            *(x[1:] - x[:-1] for x in xs[2:]),
        )
        return torch.cat([v.flatten(2) for v in d], -1).flatten(0, 1).std(0).clamp(min=1e-6)

    def _value_grad_targets(self, Ss, r, d, c_t, v_boot, S_all, f_all, A_flat, Ap_flat):
        H, B = r.shape
        n = (H - 1) * B
        with torch.no_grad():
            G, Gs = v_boot.detach().float(), []
            for t in range(H - 1, 0, -1):
                G = r[t].detach() + self.cfg.gamma * (1 - d[t].detach()) * G
                Gs.append(G)
            Gk = torch.stack(Gs[::-1])
            ct = c_t.detach()
            disc = self.cfg.gamma ** torch.arange(H, device=self.dev, dtype=torch.float32).unsqueeze(-1)
            w_r = (disc * ct)[:-1].flatten()
            w_d = (self.cfg.gamma * disc * ct)[:-1].flatten() * Gk.flatten()
            ck = (disc * ct)[1:]
        S_leaf = tuple(x[:n].detach().requires_grad_() for x in S_all)
        rl, dl = self.reward_term(S_leaf, f_all[:n], A_flat[:n].detach(), Ap_flat[:n].detach())
        loc = torch.autograd.grad((w_r * rl - w_d * dl).sum(), S_leaf, allow_unused=True)
        out = []
        for i in range(6):
            cs = torch.stack([Ss[k][i].grad if Ss[k][i].grad is not None else torch.zeros_like(Ss[k][i]) for k in range(H - 1)])
            cs = -B * cs.flatten(0, 1) - (loc[i] if loc[i] is not None else 0)
            out.append(cs / ck.flatten().clamp(min=1e-3).view(-1, *[1] * (cs.dim() - 1)))
        return tuple(out), (ct[1:] > 0.5).float().flatten()

    def _gcons_loss(self, S, f, xi_n, g, T, m, scale):
        S = tuple(x.detach().requires_grad_() for x in S)
        X = self.critic_input_c(S, f, xi_n, g)
        Xl = X.detach().requires_grad_()
        u = torch.autograd.grad(self.critic(Xl).sum(), Xl, create_graph=True)[0]
        gS = torch.autograd.grad(X, S, grad_outputs=u.detach(), allow_unused=True)
        gS = tuple((x if x is not None else torch.zeros_like(s)).detach().requires_grad_() for x, s in zip(gS, S))
        R = S[1].detach()
        zt = self._gc_coords(T, R, scale)
        diff = self._gc_coords(gS, R, scale) - zt
        msum = m.sum().clamp(min=1)
        den = ((m * (zt**2).sum(-1)).sum() / msum).clamp(min=1e-12)
        err = (m * (diff**2).sum(-1)).sum() / msum / den
        e = torch.autograd.grad(err, gS)
        with torch.no_grad():
            eps = 0.05 / self._gc_coords(e, R, 1 / scale).norm(dim=-1).clamp(min=1e-12)
            shift = lambda sg: tuple(x + sg * eps.view(-1, *[1] * (x.dim() - 1)) * ex for x, ex in zip(S, e))  # noqa: E731
            Je = (self.critic_input_c(shift(1), f, xi_n, g) - self.critic_input_c(shift(-1), f, xi_n, g)) / (2 * eps.unsqueeze(-1))
            zg = diff + zt
            cos = (m * (zg * zt).sum(-1) / (zg.norm(dim=-1) * zt.norm(dim=-1)).clamp(min=1e-12)).sum() / msum
        return (u * Je).sum(), err.detach(), cos

    @torch.no_grad()
    def _real_returns(self, s, xi_n):
        w, ok = self.buffer.forward_from(s["age"], s["env"], self.HZ, ("s1", "a", "a_prev", "f", "done"))
        B = ok.shape[0]
        S1 = unflatten_state(w["s1"].flatten(0, 1))
        r, _ = self.reward_term(S1, (w["f"] + 1).flatten(), w["a"].flatten(0, 1), w["a_prev"].flatten(0, 1))
        alive = torch.cumprod(1 - w["done"].float(), 0)
        c_t = torch.cat((torch.ones(1, B, device=self.dev), alive[:-1]), 0)
        disc = self.cfg.gamma ** torch.arange(self.HZ, device=self.dev, dtype=torch.float32).unsqueeze(-1)
        f_end = w["f"][-1] + 1
        X_end = self.critic_input_c(unflatten_state(w["s1"][-1]), f_end, xi_n, self.motion.goal(f_end, self.K))
        G = (disc * c_t * r.view(self.HZ, B)).sum(0) + self.cfg.gamma**self.HZ * alive[-1] * self._V(X_end)
        return G, ok.float(), w["a"][0]

    def _sample_valid_starts(self, B: int):
        s, h = self.buffer.sample_starts(2 * B, self.Hh)
        f = s["f"]
        ok = f + self.HZ <= self.motion.clip_end[self.motion.clip_id[f]]
        order = torch.sort((~ok).to(torch.uint8), stable=True).indices
        j = torch.arange(B, device=f.device)
        nv = ok.sum().clamp(min=1)
        idx = order[torch.where(j < nv, j, j % nv)]
        return {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}

    @torch.no_grad()
    def _ema_update(self) -> None:
        avg = list(self.pi_avg.module.parameters()) + list(self.pi_avg.module.buffers())
        live = [t.detach() for t in list(self.pi.parameters()) + list(self.pi.buffers())]
        torch._foreach_lerp_(avg, live, 1 - self.cfg.pi_ema)

    def _gated_step(self, gn: torch.Tensor) -> None:
        finite = torch.isfinite(gn)
        self.nonfinite.add_((~finite).long())
        for p in self.pi.parameters():
            if p.grad is not None:
                p.grad.copy_(torch.where(finite, p.grad, 0.0))
        self.opt_pi.step(ok=finite)

    # ---------------- Policy + Critic update ----------------
    def policy_update(self):
        cfg = self.cfg
        s, h = self._sample_valid_starts(cfg.pi_batch)
        S0 = S = unflatten_state(s["s"])
        xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
        xi_n = self.layout.normalize(xi)
        with torch.no_grad():
            o_hist = self.mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
        o_hist = self.mdp.add_noise(o_hist)

        self._set_requires_grad(self.wm, False)
        self._set_requires_grad(self.critic, False)
        B = cfg.pi_batch
        G_all, Z_all = self._imag_goals(f)
        g0, g_end = G_all[0], G_all[self.HZ]

        Ss, As, Aps, Fs = [], [], [], []
        for t in range(self.HZ):
            Aps.append(a_prev)
            S, a_prev, o_hist, f = self.imag_step(S, o_hist, a_prev, f, xi, xi_n, G_all[t], Z_all[t])
            Ss.append(S), As.append(a_prev), Fs.append(f)

        flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731
        S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
        f_all = flat(Fs)
        A_flat, Ap_flat = flat(As), flat(Aps)
        r, d = self.reward_term(S_all, f_all, A_flat, Ap_flat)
        r, d = r.view(self.HZ, B), d.view(self.HZ, B)
        v_boot = self._V(self.critic_input_c(S, f, xi_n, g_end))
        J_ret, c_t, c_H = actor_objective(r, d, v_boot, cfg.gamma, loop_cumprod=True)
        r_sum = (c_t * r).detach().sum(0)
        rews, dones = r.detach(), d.detach()

        loss = -J_ret.mean()
        if cfg.sil > 0:
            G_rec, rec_ok, a_rec = self._real_returns(s, xi_n)
            with torch.no_grad():
                A = (G_rec - self._V(self.critic_input_c(S0, s["f"], xi_n, g0))) * rec_ok
                self.sil_diag[0].copy_((A > 0).float().sum() / rec_ok.sum().clamp(min=1))
                wgt = torch.clamp(A / (A.abs().mean() + 1e-6), 0, cfg.sil_wmax)
            l_sil = (wgt * (((As[0] - a_rec) * self.alpha) ** 2).mean(-1)).mean()
            loss = loss + cfg.sil * l_sil
            self.sil_diag[1].copy_(l_sil.detach())

        for St in Ss[:-1]:
            for x in St:
                x.retain_grad()

        self.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        gc_T, gc_m = self._value_grad_targets(Ss, r, d, c_t, v_boot, S_all, f_all, A_flat, Ap_flat)

        gn = nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
        if cfg.pi_clip_value > 0:
            nn.utils.clip_grad_value_(self.pi.parameters(), cfg.pi_clip_value)
        self._gated_step(gn)
        if self.pi_avg is not None:
            if int(self.pi_avg.n_averaged) > 0:
                self._ema_update()
            else:
                self.pi_avg.update_parameters(self.pi)

        self._set_requires_grad(self.wm, True)
        self._set_requires_grad(self.critic, True)

        # Critic fit (GAE + value-gradient consistency)
        with torch.no_grad():
            Ss_det = [tuple(x.detach() for x in St) for St in Ss]
            S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i] for St in Ss_det])), 0).flatten(0, 1) for i in range(6))
            f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
            g_c = G_all.flatten(0, 1)
            xi_c = xi_n.unsqueeze(0).expand(self.HZ + 1, -1, -1).flatten(0, 1)
            X = self.critic_input_c(S_c, f_c, xi_c, g_c).view(self.HZ + 1, B, -1)
        self.critic.norm.update(X)
        with torch.no_grad():
            if cfg.v_clip > 0:
                v_raw = self.critic(X)
                self.v_sat.mul_(0.98).add_(0.02 * (v_raw.abs() > cfg.v_clip).float().mean())
            targets = self._clip_v(self.gae_targets_c(v_raw, rews, dones)) if cfg.v_clip_raw else self.gae_targets_c(self._V(X), rews, dones)

        Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
        n = Xf.shape[0]
        mb = n // cfg.critic_minibatches
        gc_scale = self._gc_scale(S_c, B)
        gc_S = tuple(x[B : self.HZ * B] for x in S_c)
        gc_f, gc_xi, gc_g = f_c[B : self.HZ * B], xi_c[B : self.HZ * B], g_c[B : self.HZ * B]

        v_loss = torch.zeros((), device=self.dev)
        for ep in range(cfg.critic_epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(cfg.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                v_loss = self.critic_loss_c(Xf[idx], Yf[idx])
                v_tot = v_loss
                if ep < cfg.v_gcons_epochs:
                    gi = torch.randint(0, gc_m.shape[0], (min(cfg.v_gcons_n, gc_m.shape[0]),), device=self.dev)
                    sur, gc_err, gc_cos = self._gcons_loss(
                        tuple(x[gi] for x in gc_S), gc_f[gi], gc_xi[gi], gc_g[gi],
                        tuple(x[gi] for x in gc_T), gc_m[gi], gc_scale,
                    )
                    v_tot = v_tot + cfg.v_gcons * sur
                    self.gc_diag[0].copy_(gc_err)
                    self.gc_diag[1].copy_(gc_cos)
                self.opt_v.zero_grad(set_to_none=True)
                v_tot.backward()
                vgn = nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                if cfg.v_guard > 0:
                    l = v_loss.detach()
                    ok = torch.isfinite(l) & torch.isfinite(vgn) & ((self.v_ema <= 0) | (l < cfg.v_guard * self.v_ema))
                    self.v_skip.add_((~ok).float())
                    self.v_ema.copy_(torch.where(ok, torch.where(self.v_ema > 0, 0.99 * self.v_ema + 0.01 * l, l), self.v_ema))
                    self.opt_v.gflat.copy_(torch.where(ok, self.opt_v.gflat, 0.0))
                    self.opt_v.step(ok=ok)
                else:
                    self.opt_v.step()

        return loss.detach(), v_loss.detach(), (r_sum / self.HZ / 0.1).mean(), gn.detach(), c_H.mean().detach()

    # ---------------- Graphed simulator collection ----------------
    @torch.no_grad()
    def _collect_core(self):
        env, cg = self.env, self._cg
        o = env.observe()
        fresh = env.ep_step == 0
        oh = cg["obs_hist"]
        oh_new = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(oh), torch.cat((oh[:, 1:], o.unsqueeze(1)), 1))
        g = self.motion.goal(env.f, self.K)
        self.pi.obs_norm.update(o)
        self.pi.goal_norm.update(g)
        a_prev_clean = torch.where(fresh[:, None], 0.0, cg["a_clean"])
        a_clean = self.pi(oh_new, g, a_prev=a_prev_clean)
        cg["a_clean"].copy_(a_clean)
        a = a_clean + self.cfg.action_noise * torch.randn_like(a_clean) if self.cfg.action_noise > 0 else a_clean
        a = torch.clamp(a, -20, 20)
        out = env.step_core(a)
        self.buffer.add_device(out)
        S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
        if self.is_dynamimic:
            wm_in, wm_inc = self.wm_norm_data_c(S0, S1, out["a"], out["a_prev"], out["xi"])
            self.wm.in_norm.update(wm_in)
            self.wm.inc_norm.update(wm_inc)
        else:
            wm_in, wm_out, wm_inc = self.wm_norm_data_c(S0, S1, out["a"], out["a_prev"], out["xi"])
            self.wm.in_norm.update(wm_in)
            self.wm.out_norm.update(wm_out)
            self.wm.inc_norm.update(wm_inc)
        oh.copy_(oh_new)
        cg["f"].copy_(env.f), cg["ep_step"].copy_(env.ep_step), cg["a_prev"].copy_(env.a_prev)
        env.f, env.ep_step, env.a_prev = cg["f"], cg["ep_step"], cg["a_prev"]

        r_mean = out["r"].mean() / 0.1
        out = env.step_tail_masked(out)
        n = out["n_done"]
        nan = torch.full((), float("nan"), device=self.dev)
        return {
            "r_mean": r_mean,
            "ep_len": torch.where(n > 0, out["ep_len_sum"] / n.clamp(min=1), nan),
            "ep_ret": torch.where(n > 0, out["ep_ret_norm_sum"] / n.clamp(min=1), nan),
            "term_sum": out["term"].float().sum(),
            "done_sum": n,
        }

    @torch.no_grad()
    def _collect_graphed_step(self):
        import warp as wp
        from mjlab.sim.sim_data import TorchArray

        cg, env = self._cg, self.env
        if cg["calls"] == 0:
            cg.update(
                obs_hist=self.obs_hist.clone(),
                f=env.f.clone(),
                ep_step=env.ep_step.clone(),
                a_prev=env.a_prev.clone(),
                a_clean=torch.zeros_like(env.a_prev),
            )
            env.f, env.ep_step, env.a_prev = cg["f"], cg["ep_step"], cg["a_prev"]
        cg["calls"] += 1
        if cg["calls"] <= 3:
            out = self._collect_core()
        elif "graph" not in cg:
            torch.cuda.synchronize()
            t0 = time.time()
            cg["graph"] = torch.cuda.CUDAGraph()
            setitem, env.sim.use_cuda_graph = TorchArray.__setitem__, False
            TorchArray.__setitem__ = lambda s_, idx, value: s_._tensor.__setitem__(idx, value)
            try:
                with torch.cuda.graph(cg["graph"], capture_error_mode="thread_local"):
                    ws = wp.stream_from_torch(torch.cuda.current_stream())
                    with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                        wp.capture_begin(stream=ws, external=True)
                        try:
                            cg["out"] = self._collect_core()
                        finally:
                            cg["wp_graph"] = wp.capture_end(stream=ws)
            finally:
                TorchArray.__setitem__, env.sim.use_cuda_graph = setitem, True
            torch.cuda.synchronize()
            print(f"cuda_graph: captured collection step in {time.time() - t0:.1f} s", flush=True)
            cg["graph"].replay()
            out = cg["out"]
        else:
            cg["graph"].replay()
            out = cg["out"]
        self.buffer.advance_host()
        self.obs_hist = cg["obs_hist"]
        return out

    @torch.no_grad()
    def _collect(self, n_steps: int, stats: dict) -> None:
        for _ in range(n_steps):
            core = self._collect_graphed_step()
            self.sim_steps += self.cfg.num_envs
            stats["r"].append(core["r_mean"].clone())
            for k_s, k_c in (("ep_len", "ep_len"), ("ep_ret", "ep_ret"), ("term", "term_sum"), ("done", "done_sum")):
                stats[k_s].append(core[k_c].clone())

    # ---------------- Public training entry ----------------
    def train(self) -> None:
        cfg = self.cfg
        graph_pool = torch.cuda.graph_pool_handle()
        wm_update_g = Graphed(self.wm_update, lambda: True, pool=graph_pool)
        policy_update_g = Graphed(
            self.policy_update,
            lambda: int(self.pi_avg.n_averaged if self.pi_avg is not None else 1) > 0,
            pool=graph_pool,
        )

        stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
        self._collect(cfg.warmup_steps, stats)

        log_path = os.path.join(cfg.log_dir, "train_log.csv")
        log_f = open(log_path, "a")
        if self.start_it == 0:
            log_f.write(
                "iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gradnorm,imag_survival,"
                "sim_rew,ep_len,ep_ret_norm,term_frac,it_per_s,lr,pi_lr,pi_mult,nonfinite,wm_skip,v_skip,v_sat\n"
            )
            log_f.flush()

        ckpt_pool, ckpt_pending = ThreadPoolExecutor(max_workers=1), []

        def ckpt_wait(drain: bool = False) -> None:
            while ckpt_pending and (drain or ckpt_pending[0].done() or len(ckpt_pending) > 2):
                ckpt_pending.pop(0).result()

        t_start = time.time() - self.wall_offset
        t_log = time.time()
        step_acc = 0.0
        agg = {"wm": [], "wm8": [], "pi": [], "v": [], "ir": [], "gn": [], "surv": []}

        for it in range(self.start_it, cfg.iterations):
            lr = self._lr_at(it)
            pi_mult = self._pi_mult_at(it)
            for o in (self.opt_wm, self.opt_pi, self.opt_v):
                for gparam in o.param_groups:
                    gparam["lr"].fill_(lr * (pi_mult if o is self.opt_pi else 1.0))

            step_acc += 1.0 / cfg.utd
            n = int(step_acc)
            step_acc -= n
            self._collect(n, stats)

            for _ in range(cfg.wm_batches):
                l_wm, e8 = wm_update_g()
            agg["wm"].append(l_wm), agg["wm8"].append(e8)

            n_avg0 = int(self.pi_avg.n_averaged) if self.pi_avg is not None else 0
            pl, vl, ir, gn, surv = policy_update_g()
            if self.pi_avg is not None and int(self.pi_avg.n_averaged) == n_avg0:
                self.pi_avg.n_averaged += 1
            agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)

            if (it + 1) % cfg.log_every == 0:
                mean = lambda xs: float(sum(float(v) for v in xs) / max(len(xs), 1))  # noqa: E731
                mean_nn = lambda xs: mean([v for v in (float(v) for v in xs) if v == v])  # noqa: E731
                ips = cfg.log_every / (time.time() - t_log)
                t_log = time.time()
                wall_h = (time.time() - t_start) / 3600
                term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
                row = [
                    it + 1, wall_h, self.sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["v"]),
                    mean(agg["ir"]), mean(agg["gn"]), mean(agg["surv"]), mean(stats["r"]), mean_nn(stats["ep_len"]),
                    mean_nn(stats["ep_ret"]), term_frac, ips, lr, lr * pi_mult, float(pi_mult), int(self.nonfinite),
                    int(self.wm_skip), int(self.v_skip), float(self.v_sat),
                ]
                log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
                log_f.flush()

                deadline = cfg.lr_decay_by > 0 and it + 1 >= cfg.lr_decay_by
                if cfg.lr_decay_ret > 0 and self.decay_at is None and it + 1 >= cfg.pi_warmup and (row[12] >= cfg.lr_decay_ret or deadline):
                    self.decay_at = it + 1
                    why = f"return {row[12]:.3f} >= {cfg.lr_decay_ret}" if row[12] >= cfg.lr_decay_ret else f"deadline {cfg.lr_decay_by}"
                    print(f"lr_decay_ret: {why} at it {it + 1}: policy LR x{cfg.pi_lr_mult} -> x1 over {cfg.lr_decay_len} its", flush=True)

                print(
                    f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f}"
                    + (f" (st {self.wm_diag[0]:.4f} wr {self.wm_diag[1]:.4f} res {self.wm_diag[2]:.4f})" if self.is_dynamimic else "")
                    + f" | pi {row[5]:.3f} v {row[6]:.4f} "
                    f"imag_r {row[7]:.3f} surv {row[9]:.3f} | sim_r {row[10]:.3f} ep_len {row[11]:.1f} ep_ret {row[12]:.3f} "
                    f"term {term_frac:.2f} | {ips:.2f} it/s"
                    + (f" | G>V {self.sil_diag[0]:.2f} sil {self.sil_diag[1]:.4f}" if cfg.sil > 0 else "")
                    + f" | gcons err {self.gc_diag[0]:.3f} cos {self.gc_diag[1]:.3f}"
                    + f" | v_sat {float(self.v_sat):.3f} | skip wm {int(self.wm_skip)} v {int(self.v_skip)}",
                    flush=True,
                )
                self.wm_skip.zero_(), self.v_skip.zero_()
                stats = {k: [] for k in stats}
                agg = {k: [] for k in agg}

            final_ck = it + 1 == cfg.iterations
            if not final_ck and (it + 1) % cfg.ckpt_every == 0:
                sd = self.pi_avg.module.state_dict() if self.pi_avg is not None else self.pi.state_dict()
                small = {
                    "pi": {k: v.detach().to("cpu", copy=True) for k, v in sd.items()},
                    "iteration": it + 1,
                    "wall_time": time.time() - t_start,
                    "sim_steps": self.sim_steps,
                    "args": asdict(cfg),
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                ckpt_wait()
                ckpt_pending.append(ckpt_pool.submit(_save_atomic, small, os.path.join(cfg.log_dir, f"ckpt_{it + 1:06d}.pt")))
            elif final_ck:
                ck = {
                    "wm": self.wm.state_dict(),
                    "pi": self.pi_avg.module.state_dict() if self.pi_avg is not None else self.pi.state_dict(),
                    "pi_live": self.pi.state_dict(),
                    "critic": self.critic.state_dict(),
                    "opt_wm": self.opt_wm.state_dict(),
                    "opt_pi": self.opt_pi.state_dict(),
                    "opt_v": self.opt_v.state_dict(),
                    "iteration": it + 1,
                    "wall_time": time.time() - t_start,
                    "sim_steps": self.sim_steps,
                    "args": asdict(cfg),
                    "pi_avg": self.pi_avg.state_dict() if self.pi_avg is not None else None,
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "ctrl": {
                        "decay_at": self.decay_at,
                        "env_bins": {
                            "bin_G": self.env.bin_G.cpu(),
                            "bin_fail": self.env.bin_fail.cpu(),
                            "bin_w_avg": self.env.bin_w_avg.cpu(),
                        },
                    },
                }
                _save_atomic(ck, os.path.join(cfg.log_dir, "last.pt"))
                small = {k: ck[k] for k in ("pi", "pi_live", "wm", "iteration", "wall_time", "sim_steps", "args", "saved_at")}
                _save_atomic(small, os.path.join(cfg.log_dir, f"ckpt_{it + 1:06d}.pt"))

        ckpt_wait(drain=True)
        ckpt_pool.shutdown()
        log_f.close()

    # ---------------- Batch GPU evaluation helper ----------------
    @staticmethod
    @torch.no_grad()
    def evaluate_checkpoint(ckpt_path: str, robot_name: str, motion_dir: str | None = None, device: str = "cuda:0") -> dict:
        """Evaluate a checkpoint across all clips in ``motion_dir`` in parallel on GPU."""
        torch.backends.cuda.matmul.allow_tf32 = True
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        robot = get_robot(robot_name)
        kin = Kinematics(robot, device)
        motion = MotionLib.from_dir(motion_dir or robot.motion_dir, robot, kin, device)
        mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=device), XiLayout(robot, device).dim, robot.sensing)
        pi, K, Hh = build_policy_from_ckpt(ck, robot, device)

        C = len(motion.names)
        clip_of = torch.arange(C, device=device)
        env = TrackingSim(make_sim(robot), C, robot, motion, mdp, device, eval_mode=True)
        env.reset(clip_of, motion.clip_start[clip_of].clone())
        clip_end = motion.clip_end[clip_of]

        ret = torch.zeros(C, device=device)
        steps = torch.zeros(C, device=device)
        bpos_err_sum = torch.zeros(C, device=device)
        q_err_sum = torch.zeros(C, device=device)
        acc_sum = torch.zeros((), device=device)
        acc_cnt = torch.zeros((), device=device)
        rate_sum = torch.zeros((), device=device)
        rate_cnt = torch.zeros((), device=device)
        hist = None
        a_prev1 = None
        a_prev2 = None
        step_i = 0
        while not bool(env.done_eval.all()):
            o = env.observe()
            hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            a_out = pi(hist, motion.goal(env.f, K))
            alive = ~env.done_eval.clone()
            out = env.step_eval(a_out)
            ret += torch.where(alive, out["r"], 0.0)
            steps += alive.float()

            f1 = torch.minimum(env.f, clip_end - 1)
            p, R, v, w, q, qd = env.state()
            bp = kin.forward(p, R, v, w, q, qd)[0]
            rp, rR = motion.root_p[f1], motion.root_R[f1]
            dR = rotations.yaw_mat(rotations.mm3(R, rR.transpose(-1, -2)))
            anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
            ref_bp = anchor.unsqueeze(-2) + rotations.mv3(dR.unsqueeze(-3), motion.body_p[f1] - rp.unsqueeze(-2))
            bpe = (ref_bp - bp).norm(dim=-1).mean(-1)
            qe = (motion.q[f1] - q).abs().mean(-1)
            bpos_err_sum += torch.where(alive, bpe, 0.0)
            q_err_sum += torch.where(alive, qe, 0.0)

            af = alive.float()
            if step_i >= 1:
                da = a_out - a_prev1
                rate_sum += ((da**2).mean(-1) * af).sum()
                rate_cnt += af.sum()
            if step_i >= 2:
                dd = a_out - 2.0 * a_prev1 + a_prev2
                acc_sum += ((dd**2).mean(-1) * af).sum()
                acc_cnt += af.sum()
            a_prev2 = a_prev1
            a_prev1 = a_out
            step_i += 1
            env.f = f1

        clip_len = motion.clip_len[clip_of]
        norm = ret / ((clip_len - 1).float() * MAX_STEP_REWARD)
        tot_steps = steps.sum().clamp(min=1.0)
        act_acc = (acc_sum / acc_cnt.clamp(min=1.0)).item()
        act_rate = (rate_sum / rate_cnt.clamp(min=1.0)).item()
        return {
            "action_head": pi.action_head,
            "iteration": int(ck.get("iteration", -1)),
            "norm_return": norm.mean().item(),
            "norm_return_framew": (ret.sum() / ((clip_len - 1).sum() * MAX_STEP_REWARD)).item(),
            "n_failed": int(env.failed_eval.sum().item()),
            "fail_rate": env.failed_eval.float().mean().item(),
            "failed": [motion.names[i] for i in env.failed_eval.nonzero().flatten().tolist()],
            "body_pos_err_mm": (bpos_err_sum.sum() / tot_steps).item() * 1000.0,
            "joint_pos_err_deg": (q_err_sum.sum() / tot_steps).item() * (180.0 / math.pi),
            "action_acc": act_acc,
            "action_acc_1e3": act_acc * 1e3,
            "action_rate": act_rate,
            "action_rate_1e3": act_rate * 1e3,
            "per_clip": {motion.names[i]: round(norm[i].item(), 4) for i in range(C)},
            "per_clip_progress": dict(
                zip(motion.names, (steps / (clip_len - 1).float()).clamp(max=1).round(decimals=3).tolist())
            ),
        }
