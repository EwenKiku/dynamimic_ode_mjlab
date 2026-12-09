"""Train DynaMimic whole-body motion tracking (physics-informed world model, ODE action head, v_gcons).

Example:
    python scripts/train.py --robot g1 --log_dir logs/g1_dynamimic
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "ThirdParty", "mjlab", "src"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from dynamimic import DynaMimicRunner, TrainCfg  # noqa: E402

ON = argparse.BooleanOptionalAction


def parse_args() -> TrainCfg:
    d = TrainCfg()
    p = argparse.ArgumentParser(description="Train DynaMimic humanoid motion tracking on ThirdParty/mjlab.")
    p.add_argument("--robot", type=str, default=d.robot, help="robot package under assets/ (default: g1)")
    p.add_argument("--motion_dir", type=str, default=d.motion_dir, help="directory of .npz or .csv motion clips (defaults to robot's assets/motions dir)")
    p.add_argument("--log_dir", type=str, default=d.log_dir)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--resume", type=str, default=d.resume, help="resume from last.pt (weights + optimizers + stats)")
    p.add_argument("--init", type=str, default=d.init, help="initialize weights from last.pt for fine-tuning")
    p.add_argument("--iterations", type=int, default=d.iterations)
    p.add_argument("--ckpt_every", type=int, default=d.ckpt_every)
    p.add_argument("--log_every", type=int, default=d.log_every)

    # Simulator, replay, and imagination
    p.add_argument("--num_envs", type=int, default=d.num_envs)
    p.add_argument("--buffer_steps", type=int, default=d.buffer_steps)
    p.add_argument("--utd", type=float, default=d.utd)
    p.add_argument("--warmup_steps", type=int, default=d.warmup_steps)
    p.add_argument("--horizon", type=int, default=d.horizon)
    p.add_argument("--goal_frames", type=int, default=d.goal_frames)
    p.add_argument("--hist", type=int, default=d.hist)
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--lam", type=float, default=d.lam)
    p.add_argument("--action_noise", type=float, default=d.action_noise)
    p.add_argument("--act_lag", type=str, default=d.act_lag, help="min,max command lag in 5 ms substeps (0,0 = off)")
    p.add_argument("--amp", type=str, default=d.amp, choices=("none", "bf16"))

    # Reward, DR, and resets
    p.add_argument("--std_scale", type=float, default=d.std_scale)
    p.add_argument("--wrist_kernel", type=float, default=d.wrist_kernel)
    p.add_argument("--wrist_std_mult", type=float, default=d.wrist_std_mult)
    p.add_argument("--wrist_payload", type=float, default=d.wrist_payload)
    p.add_argument("--payload_p0", type=float, default=d.payload_p0)
    p.add_argument("--contact_reward", type=float, default=d.contact_reward)
    p.add_argument("--fail_reset", type=float, default=d.fail_reset)
    p.add_argument("--div_k", type=int, default=d.div_k)
    p.add_argument("--div_tau", type=float, default=d.div_tau)

    # World model
    p.add_argument("--wm_type", type=str, default=d.wm_type, choices=("dynamimic", "supermimic"), help="world model type (default: dynamimic)")
    p.add_argument("--wm_wrench_weight", type=float, default=d.wm_wrench_weight, help="DynaMimic contact wrench loss weight")
    p.add_argument("--wm_res_weight", type=float, default=d.wm_res_weight, help="DynaMimic residual generalized force regularization weight")
    p.add_argument("--wm_hidden", type=str, default=d.wm_hidden)
    p.add_argument("--wm_mirror", type=float, default=d.wm_mirror)
    p.add_argument("--wm_window", type=int, default=d.wm_window)
    p.add_argument("--wm_batches", type=int, default=d.wm_batches)
    p.add_argument("--wm_batch", type=int, default=d.wm_batch)

    # Policy (joint interface; ODE action dynamics by default, or legacy ref_skip)
    p.add_argument("--action_head", type=str, default=d.action_head, choices=("ode", "ref_skip"))
    p.add_argument("--ode_delta_bound", type=float, default=d.ode_delta_bound, help="per-step action delta clamp for ODE head (0 = off)")
    p.add_argument("--ode_action_margin", type=float, default=d.ode_action_margin, help="PD torque margin added to per-joint MJCF action limits")
    p.add_argument("--ref_enc", type=str, default=d.ref_enc, choices=("mlp", "xattn"))
    p.add_argument("--xattn_dim", type=int, default=d.xattn_dim)
    p.add_argument("--xattn_heads", type=int, default=d.xattn_heads)
    p.add_argument("--enc_hidden", type=str, default=d.enc_hidden)
    p.add_argument("--dec_hidden", type=str, default=d.dec_hidden)
    p.add_argument("--pi_batch", type=int, default=d.pi_batch)
    p.add_argument("--muon_wd", type=float, default=d.muon_wd)
    p.add_argument("--pi_muon_io", action=ON, default=d.pi_muon_io)
    p.add_argument("--pi_beta1", type=float, default=d.pi_beta1)
    p.add_argument("--pi_clip_value", type=float, default=d.pi_clip_value)
    p.add_argument("--pi_ema", type=float, default=d.pi_ema)
    p.add_argument("--sil", type=float, default=d.sil)
    p.add_argument("--sil_wmax", type=float, default=d.sil_wmax)

    # Critic + Value-Gradient Consistency
    p.add_argument("--critic_epochs", type=int, default=d.critic_epochs)
    p.add_argument("--critic_minibatches", type=int, default=d.critic_minibatches)
    p.add_argument("--v_gcons", type=float, default=d.v_gcons)
    p.add_argument("--v_gcons_n", type=int, default=d.v_gcons_n)
    p.add_argument("--v_gcons_epochs", type=int, default=d.v_gcons_epochs)

    # Long-run stability guards
    p.add_argument("--v_clip", type=float, default=d.v_clip)
    p.add_argument("--v_clip_raw", action=ON, default=d.v_clip_raw)
    p.add_argument("--wm_guard", type=float, default=d.wm_guard)
    p.add_argument("--v_guard", type=float, default=d.v_guard)

    # Learning rate schedule (WSD: warmup -> stable flat -> cooldown cosine decay)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--lr_decay_iters", type=int, default=d.lr_decay_iters, help="total schedule horizon (0 = match --iterations)")
    p.add_argument("--lr_stable_frac", type=float, default=d.lr_stable_frac, help="fraction of horizon held at constant --lr before cosine cooldown")
    p.add_argument("--lr_min_ratio", type=float, default=d.lr_min_ratio, help="final cosine LR ratio relative to --lr")
    p.add_argument("--pi_warmup", type=int, default=d.pi_warmup, help="linear policy LR warmup iterations")
    p.add_argument("--pi_lr_mult", type=float, default=d.pi_lr_mult)
    p.add_argument("--lr_decay_ret", type=float, default=d.lr_decay_ret)
    p.add_argument("--lr_decay_len", type=int, default=d.lr_decay_len)
    p.add_argument("--lr_decay_by", type=int, default=d.lr_decay_by)

    return TrainCfg(**vars(p.parse_args()))


def main() -> None:
    cfg = parse_args()
    runner = DynaMimicRunner(cfg)
    runner.train()


if __name__ == "__main__":
    main()
