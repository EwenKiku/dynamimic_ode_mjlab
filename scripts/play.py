"""Play back or batch-evaluate a trained SuperMimic checkpoint on ThirdParty/mjlab.

Examples:
    # Interactive MuJoCo playback with a translucent reference ghost robot (anchored to robot XY + yaw)
    python scripts/play.py --ckpt logs/run/ckpt_012000.pt --clip_idx 0 --loop

    # Headless batch GPU evaluation across every clip in motion_dir
    python scripts/play.py --ckpt logs/run/ckpt_012000.pt --eval --out eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "ThirdParty", "mjlab", "src"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from supermimic import SuperMimicRunner, build_policy_from_ckpt  # noqa: E402
from supermimic.dr import XiLayout  # noqa: E402
from supermimic.env import TrackingSim, make_sim  # noqa: E402
from supermimic.kinematics import Kinematics  # noqa: E402
from supermimic.mdp import MAX_STEP_REWARD, MDP  # noqa: E402
from supermimic.motion import CONTROL_DT, MotionLib  # noqa: E402
from supermimic.robot import RobotSpec, get_robot  # noqa: E402
from supermimic.rotations import mat_to_quat, mm3, yaw_mat  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Play (with ghost robot) or evaluate a trained SuperMimic policy.")
    p.add_argument("--ckpt", type=str, required=True, help="checkpoint .pt file")
    p.add_argument("--robot", type=str, default=None, help="override robot name (defaults to checkpoint's robot)")
    p.add_argument("--motion_dir", type=str, default=None, help="directory of .npz or .csv motion clips")
    p.add_argument("--eval", action="store_true", help="batch-evaluate all clips in motion_dir on GPU (no viewer)")
    p.add_argument("--out", type=str, default=None, help="with --eval: save full JSON metrics to this file")
    p.add_argument("--clip_idx", type=int, default=0, help="clip index to play (interactive / single-clip mode)")
    p.add_argument("--clip_name", type=str, default=None, help="clip name substring to select instead of --clip_idx")
    p.add_argument("--viewer", type=str, default="native", choices=("native", "none"), help="viewer backend for playback")
    p.add_argument("--ghost_alpha", type=float, default=0.35, help="opacity of the reference ghost robot (0..1)")
    p.add_argument("--loop", action="store_true", help="loop playback continuously in viewer mode")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier (1.0 = real-time 50 Hz)")
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args()


def _build_ghost_viewer_model(env: TrackingSim, robot: RobotSpec, ghost_alpha: float):
    """Build a visual-only MjModel containing the real robot plus a translucent reference ghost robot."""
    vis_spec = env.scene.spec.copy()
    ghost_spec = robot.robot_cfg().spec_fn()

    # Strip non-visual elements from ghost spec so it only contributes kinematic visuals
    for item in list(ghost_spec.actuators) + list(ghost_spec.sensors) + list(ghost_spec.equalities) + list(ghost_spec.tendons):
        ghost_spec.delete(item)
    for key in list(ghost_spec.keys):
        ghost_spec.delete(key)

    ghost_rgba = np.array([0.2, 0.65, 1.0, float(np.clip(ghost_alpha, 0.05, 1.0))], dtype=np.float32)
    for geom in list(ghost_spec.geoms):
        is_collision = geom.group == 3 or geom.contype != 0 or geom.conaffinity != 0 or geom.name.endswith("_collision")
        if is_collision:
            ghost_spec.delete(geom)
            continue
        geom.contype = 0
        geom.conaffinity = 0
        geom.material = ""
        geom.rgba = ghost_rgba

    free_jnt = next(j.name for j in ghost_spec.joints if j.type == mujoco.mjtJoint.mjJNT_FREE)
    vis_spec.attach(ghost_spec, prefix="ghost/", frame=vis_spec.worldbody.add_frame())

    vis_model = vis_spec.compile()
    vis_data = mujoco.MjData(vis_model)
    real_nq = env.sim.mj_model.nq
    ghost_root_adr = int(vis_model.jnt_qposadr[vis_model.joint(f"ghost/{free_jnt}").id])
    ghost_joint_adrs = np.array(
        [int(vis_model.jnt_qposadr[vis_model.joint(f"ghost/{name}").id]) for name in robot.joint_names],
        dtype=np.int64,
    )
    return vis_model, vis_data, real_nq, ghost_root_adr, ghost_joint_adrs


@torch.no_grad()
def play_single_clip(args: argparse.Namespace, ck: dict, robot_name: str) -> None:
    dev = args.device
    robot = get_robot(robot_name)
    kin = Kinematics(robot, dev)
    motion = MotionLib.from_dir(args.motion_dir or ck["args"].get("motion_dir") or robot.motion_dir, robot, kin, dev)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot.sensing)
    pi, K, Hh = build_policy_from_ckpt(ck, robot, dev)

    if args.clip_name is not None:
        matches = [i for i, n in enumerate(motion.names) if args.clip_name in n]
        if not matches:
            raise SystemExit(f"No clip matching '{args.clip_name}' in {len(motion.names)} clips")
        cid = matches[0]
    else:
        cid = args.clip_idx % len(motion.names)

    clip_name = motion.names[cid]
    start_f = int(motion.clip_start[cid].item())
    clip_len = int(motion.clip_len[cid].item())
    print(f"Playing clip [{cid}/{len(motion.names)}] '{clip_name}' ({clip_len} frames, {clip_len * CONTROL_DT:.2f} s)", flush=True)

    env = TrackingSim(make_sim(robot), 1, robot, motion, mdp, dev, eval_mode=True)
    env_ids = torch.zeros(1, dtype=torch.long, device=dev)
    start_frame = torch.tensor([start_f], dtype=torch.long, device=dev)
    clip_end = motion.clip_end[cid]

    vis_model = vis_data = real_nq = ghost_root_adr = ghost_joint_adrs = None
    if args.viewer == "native":
        vis_model, vis_data, real_nq, ghost_root_adr, ghost_joint_adrs = _build_ghost_viewer_model(env, robot, args.ghost_alpha)

    def sync_viewer(viewer) -> None:
        vis_data.qpos[:real_nq] = env.sim.data.qpos[0].cpu().numpy()
        ref_p, ref_R, _, _, ref_q, _ = motion.ref_state(env.f)
        sim_p, sim_R = env.state()[:2]
        dR = yaw_mat(mm3(sim_R, ref_R.transpose(-1, -2)))
        ref_p = torch.cat((sim_p[:, :2], ref_p[:, 2:3]), -1)
        ref_R = mm3(dR, ref_R)
        ref_quat = mat_to_quat(ref_R)
        vis_data.qpos[ghost_root_adr : ghost_root_adr + 3] = ref_p[0].cpu().numpy()
        vis_data.qpos[ghost_root_adr + 3 : ghost_root_adr + 7] = ref_quat[0].cpu().numpy()
        vis_data.qpos[ghost_joint_adrs] = ref_q[0].cpu().numpy()
        mujoco.mj_kinematics(vis_model, vis_data)
        viewer.sync()

    def run_episode(viewer=None) -> tuple[float, int, bool]:
        env.done_eval[:] = False
        env.failed_eval[:] = False
        env.reset(env_ids, start_frame.clone())
        hist = None
        ret, steps = 0.0, 0
        if viewer is not None:
            sync_viewer(viewer)
        while not bool(env.done_eval.all()):
            if viewer is not None and not viewer.is_running():
                break
            t0 = time.perf_counter()
            o = env.observe()
            hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            a = pi(hist, motion.goal(env.f, K))
            out = env.step_eval(a)
            ret += float(out["r"].item())
            steps += 1
            env.f = torch.minimum(env.f, clip_end - 1)

            if viewer is not None:
                sync_viewer(viewer)
                sleep_s = CONTROL_DT / max(args.speed, 1e-3) - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        norm_ret = ret / max((clip_len - 1) * MAX_STEP_REWARD, 1e-6)
        return norm_ret, steps, bool(env.failed_eval.item())

    if args.viewer == "native":
        from mujoco import viewer as mj_viewer

        with mj_viewer.launch_passive(vis_model, vis_data) as viewer:
            while viewer.is_running():
                norm_ret, steps, failed = run_episode(viewer)
                print(
                    f"  finished: steps={steps}/{clip_len - 1}, norm_return={norm_ret:.4f}, failed={failed}",
                    flush=True,
                )
                if not args.loop:
                    break
    else:
        norm_ret, steps, failed = run_episode(None)
        print(
            json.dumps(
                {
                    "clip_idx": cid,
                    "clip_name": clip_name,
                    "steps": steps,
                    "clip_frames": clip_len - 1,
                    "norm_return": round(norm_ret, 4),
                    "failed": failed,
                },
                indent=2,
            )
        )


def main() -> None:
    args = parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    robot_name = args.robot or ck["args"].get("robot", "g1")

    if args.eval:
        res = SuperMimicRunner.evaluate_checkpoint(
            args.ckpt,
            robot_name=robot_name,
            motion_dir=args.motion_dir or ck["args"].get("motion_dir"),
            device=args.device,
        )
        print(json.dumps({k: v for k, v in res.items() if not k.startswith("per_clip")}, indent=2))
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w") as fp:
                json.dump(res, fp, indent=2)
        return

    play_single_clip(args, ck, robot_name)


if __name__ == "__main__":
    main()
