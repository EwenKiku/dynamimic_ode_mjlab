"""Export a trained joint-interface SuperMimic checkpoint to ONNX + deploy YAML (with numerical checks)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "ThirdParty", "mjlab", "src"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402

import supermimic.networks as networks  # noqa: E402
from supermimic import build_policy_from_ckpt  # noqa: E402
from supermimic.kinematics import Kinematics  # noqa: E402
from supermimic.motion import CONTROL_DT, MotionLib, load_npz  # noqa: E402
from supermimic.networks import Policy  # noqa: E402
from supermimic.robot import RobotSpec, get_robot  # noqa: E402
from supermimic.rotations import mat_to_6d, mat_to_quat, mm3, mv3, quat_to_mat, quat_to_rotvec, yaw_mat  # noqa: E402


def _qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        -1,
    )


class DeployJointPolicy(nn.Module):
    """Wraps a joint-interface Policy to accept raw deploy tensors:
    proprio [H*(3J+6)], root_quat_hist [H*8], ref_joint_pos [(K+2)*J], ref_root [(K+2)*7].
    """

    def __init__(self, pi: Policy, hist: int, K: int, J: int):
        super().__init__()
        self.pi, self.H, self.K, self.J = pi, hist, K, J
        self.P = 3 * J + 6
        self.register_buffer("conj", torch.tensor([1.0, -1.0, -1.0, -1.0]))

    def obs(self, proprio: torch.Tensor, root_quat_hist: torch.Tensor) -> torch.Tensor:
        qh = root_quat_hist.view(self.H, 8)
        rel = mat_to_6d(mm3(quat_to_mat(qh[:, :4]).transpose(-1, -2), quat_to_mat(qh[:, 4:])))
        return torch.cat((proprio.view(self.H, self.P), rel), -1).unsqueeze(0)

    def goal(self, ref_joint_pos: torch.Tensor, ref_root: torch.Tensor) -> torch.Tensor:
        K = self.K
        jp = ref_joint_pos.view(K + 2, self.J)
        rr = ref_root.view(K + 2, 7)
        p, q = rr[:, :3], rr[:, 3:]
        R = quat_to_mat(q)
        Rf = R[1 : K + 1]
        Rft = Rf.transpose(-1, -2)
        v = (p[2:] - p[:-2]) / (2 * CONTROL_DT)
        w = quat_to_rotvec(_qmul(q[2:], q[:-2] * self.conj)) / (2 * CONTROL_DT)
        Ht = yaw_mat(R[0]).transpose(-1, -2).unsqueeze(0)
        dp = mv3(Ht, p[1 : K + 1] - p[0:1])
        rot = mat_to_6d(mm3(Ht, Rf))
        qd = (jp[2:] - jp[:-2]) / (2 * CONTROL_DT)
        return torch.cat((dp, rot, mv3(Rft, v), mv3(Rft, w), jp[1 : K + 1], qd * 0.1), -1).reshape(1, -1)

    def forward(self, proprio, root_quat_hist, ref_joint_pos, ref_root):
        return self.pi(self.obs(proprio, root_quat_hist), self.goal(ref_joint_pos, ref_root)).reshape(self.J)


def build_deploy_yaml(model_file: str, future: int, hist: int, spec: RobotSpec) -> dict:
    m = mujoco.MjModel.from_xml_path(spec.mjcf_path)
    joints = list(spec.joint_names)
    acts = spec.robot_cfg().articulation.actuators
    gain = lambda j, attr: next(  # noqa: E731
        float(getattr(a, attr)) for a in acts if any(re.fullmatch(p, j) for p in a.target_names_expr)
    )
    root = spec.tracked_bodies[0]
    steps = list(range(-1, future + 1))
    return {
        "model_path": model_file,
        "joint_names_simulation": joints,
        "body_names_simulation": [m.body(i).name for i in range(1, m.nbody)],
        "policy_joint_names": joints,
        "default_joint_pos": dict(zip(joints, map(float, spec.default_joint_pos_list()))),
        "action_scale": {j: float(spec.action_scale[j]) for j in joints},
        "joint_kp": {j: gain(j, "stiffness") for j in joints},
        "joint_kd": {j: gain(j, "damping") for j in joints},
        "motion": {
            "future_steps": steps,
            "joint_names": joints,
            "body_names": [root],
            "root_body_name": root,
            "anchor_body_name": root,
        },
        "observation": {
            "proprio": {"proprio": {"_target_": "supermimic.proprio_history", "history_steps": hist}},
            "root_quat_hist": {"root_quat_hist": {"_target_": "supermimic.root_quat_history", "history_steps": hist}},
            "ref_joint_pos": {"ref_joint_pos": {"_target_": "supermimic.ref_joint_pos", "future_steps": steps}},
            "ref_root": {"ref_root": {"_target_": "supermimic.ref_anchor", "future_steps": steps}},
        },
    }


def _window(motion: MotionLib, f: int, K: int):
    end = int(motion.clip_end[motion.clip_id[f]])
    idx = torch.clamp(torch.arange(f, f + K + 2), max=end)
    root = torch.cat((motion.root_p[idx], mat_to_quat(motion.root_R[idx])), -1)
    return motion.q[idx].reshape(-1), root.reshape(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export trained joint-interface checkpoint to ONNX + deploy YAML.")
    ap.add_argument("ckpt", type=str)
    ap.add_argument("out", type=str)
    ap.add_argument("--motion_dir", type=str, default=None, help="optional motion dir for parity verification")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    spec = get_robot(a.get("robot", "g1"))
    pi, K, H = build_policy_from_ckpt(ck, spec, "cpu")
    networks.AMP_DTYPE = None
    J = spec.num_joints
    P = 3 * J + 6
    dep = DeployJointPolicy(pi, H, K, J).eval()

    g = torch.Generator().manual_seed(0)
    prop = torch.randn(H * P, generator=g) * 0.3
    rq = torch.nn.functional.normalize(torch.randn(H, 2, 4, generator=g), dim=-1).reshape(-1)
    jp = torch.zeros((K + 2) * J)
    rr = torch.cat((torch.zeros(K + 2, 3), torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(K + 2, 4)), -1).reshape(-1)

    geo_err, pol_err = None, None
    md_path = args.motion_dir or a.get("motion_dir") or os.environ.get("MOTION_DIR") or spec.motion_dir
    md = Path(md_path)
    if md.is_dir():
        files, loader = sorted(md.glob(spec.motion_glob))[:8], spec.load_motion
        if not files:
            files, loader = sorted(md.glob("*.npz"))[:8], load_npz
        if files:
            kin = Kinematics(spec, "cpu")
            motion = MotionLib([str(f) for f in files], kin, "cpu", loader)
            with torch.no_grad():
                ok = (motion.clip_end[motion.clip_id] - torch.arange(motion.num_frames)) > K + 1
                ok &= torch.arange(motion.num_frames) > motion.clip_start[motion.clip_id]
                frames = ok.nonzero().flatten()
                if len(frames) > 0:
                    sample_f = frames[torch.randint(len(frames), (min(200, len(frames)),), generator=g)]
                    geo_err = max(
                        (dep.goal(*_window(motion, f, K)) - motion.goal(torch.tensor([f]), K)).abs().max().item()
                        for f in sample_f.tolist()
                    )
                    pol_err = 0.0
                    for f in sample_f[:20].tolist():
                        jp, rr = _window(motion, f, K)
                        prop = torch.randn(H * P, generator=g) * 0.3
                        rq_a = torch.nn.functional.normalize(torch.randn(H, 4, generator=g), dim=-1)
                        rq = torch.cat((rq_a, mat_to_quat(motion.root_R[f]).expand(H, 4)), -1).reshape(-1)
                        Rr = quat_to_mat(rq_a)
                        rel_ref = mat_to_6d(mm3(Rr.transpose(-1, -2), motion.root_R[f]))
                        obs_ref = torch.cat((prop.view(H, P), rel_ref), -1).unsqueeze(0)
                        pol_err = max(
                            pol_err,
                            (dep(prop, rq, jp, rr) - pi(obs_ref, motion.goal(torch.tensor([f]), K))[0]).abs().max().item(),
                        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    names = ["proprio", "root_quat_hist", "ref_joint_pos", "ref_root"]
    inputs = (prop, rq, jp, rr)
    torch.onnx.export(dep, inputs, str(out), input_names=names, output_names=["action"], opset_version=17, dynamo=False)
    np.savez(
        out.with_suffix(".check.npz"),
        **{n: x.numpy() for n, x in zip(names, inputs)},
        action=dep(*inputs).detach().numpy(),
    )
    cfg = build_deploy_yaml(out.name, K, H, spec)
    out.with_suffix(".yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(
        json.dumps(
            {
                "onnx": str(out),
                "yaml": str(out.with_suffix(".yaml")),
                "robot": spec.name,
                "action_head": pi.action_head,
                "future": K,
                "history": H,
                "geometry_max_err": geo_err,
                "policy_vs_training_max_err": pol_err,
                "inputs": names,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
