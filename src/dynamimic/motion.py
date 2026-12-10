"""Reference motion library (joint-angle interface, 50 Hz resampling, FK, diversity bins, foot contact)."""

from __future__ import annotations

import glob
import os
import pickle
from typing import Callable

import numpy as np
import torch

from .kinematics import Kinematics
from .robot import MotionArrays, RobotSpec
from .rotations import mat_to_6d, mm3, mv3, quat_slerp, quat_to_mat, so3_log, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for reset sampling
LAZY_FK_FRAMES = 20_000_000


class MotionLib:
    def __init__(self, files: list[str], kin: Kinematics, device: str, load_motion: Callable[[str], MotionArrays]):
        assert files, "No motion files found"
        self.device = device
        self.names = [os.path.splitext(os.path.basename(f))[0] for f in files]
        ps, qs, js, lens = [], [], [], []
        for f in files:
            p, quat, j, src_fps = load_motion(f)
            p, quat, j = (torch.tensor(x, dtype=torch.float32) for x in (p, quat, j))
            T_src = p.shape[0]
            dur = (T_src - 1) / src_fps
            n = int(np.floor(dur / CONTROL_DT)) + 1
            t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * src_fps
            i0 = torch.clamp(t.floor().long(), max=T_src - 2)
            a = (t - i0.float()).clamp(0, 1)
            p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
            j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
            quat = quat_slerp(quat[i0], quat[i0 + 1], a)
            ps.append(p), qs.append(quat), js.append(j)
            lens.append(n)

        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(
            torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0
        ).to(device)
        self.clip_end = self.clip_start + self.clip_len - 1
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for p, quat, j in zip(ps, qs, js):
            R = quat_to_mat(quat)
            v = _gradient(p, CONTROL_DT)
            qd = _gradient(j, CONTROL_DT)
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
            w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
            w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
            root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)

        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        self.root_p, self.root_R, self.root_v, self.root_w = cat(root_p), cat(root_R), cat(root_v), cat(root_w)
        self.q, self.qd = cat(jq), cat(jqd)
        del ps, qs, js, root_p, root_R, root_v, root_w, jq, jqd

        self.kin = kin
        lazy = os.environ.get("SM_LAZY_FK")
        self.lazy_fk = self.num_frames > LAZY_FK_FRAMES if lazy is None else lazy == "1"
        if self.lazy_fk:
            self.body_p, self.body_R, self.body_v, self.body_w = (_LazyBodies(self, k) for k in range(4))
        else:
            with torch.no_grad():
                bp, bR, bv, bw = [], [], [], []
                for s in range(0, self.num_frames, 65536):
                    e = min(s + 65536, self.num_frames)
                    out = kin.forward(
                        self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e]
                    )
                    bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
                self.body_p, self.body_R, self.body_v, self.body_w = (
                    torch.cat(bp), torch.cat(bR), torch.cat(bv), torch.cat(bw),
                )

        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)

        # 1 s bins
        bin_clip, bin_start = [], []
        for c in range(len(lens)):
            nb = int(np.ceil(lens[c] / BIN_FRAMES))
            for b in range(nb):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        fr = torch.arange(self.num_frames, device=device)
        self.frame_bin = torch.searchsorted(self.bin_start, fr, right=True) - 1
        self.ref_contact: torch.Tensor | None = None

    def bin_features(self) -> torch.Tensor:
        """(num_bins, 5): root height mean/std, log(1 + horiz root speed), |yaw rate|, log(1 + joint speed norm)."""
        fb, nb = self.frame_bin, self.num_bins
        cnt = torch.zeros(nb, device=self.device).index_add_(0, fb, torch.ones_like(fb, dtype=torch.float32))
        mean = lambda x: torch.zeros(nb, device=self.device).index_add_(0, fb, x) / cnt  # noqa: E731
        z = self.root_p[:, 2]
        mz = mean(z)
        sz = (mean(z * z) - mz**2).clamp(min=0).sqrt()
        sp = torch.log1p(mean(self.root_v[:, :2].norm(dim=-1)))
        return torch.stack((mz, sz, sp, mean(self.root_w[:, 2].abs()), torch.log1p(mean(self.qd.norm(dim=-1)))), -1)

    def bin_clusters(self, k: int, iters: int = 50, seed: int = 0) -> torch.Tensor:
        """k-means cluster labels (num_bins,) of standardized bin_features."""
        x = self.bin_features()
        x = (x - x.mean(0)) / x.std(0).clamp(min=1e-6)
        k = min(k, len(x))
        g = torch.Generator(device="cpu").manual_seed(seed)
        c = x[torch.randperm(len(x), generator=g)[:k].to(x.device)]
        for _ in range(iters):
            lab = torch.cdist(x, c).argmin(1)
            for j in range(k):
                m = lab == j
                if m.any():
                    c[j] = x[m].mean(0)
        return torch.cdist(x, c).argmin(1)

    @staticmethod
    def from_dir(path: str, robot: RobotSpec, kin: Kinematics, device: str) -> MotionLib:
        files = sorted(glob.glob(os.path.join(path, robot.motion_glob)))
        assert files, f"No motion files matching '{robot.motion_glob}' in {path}"
        return MotionLib(files, kin, device, robot.load_motion)

    def set_ref_contact(self, feet: list[int], margin: float = 0.015, vmax: float = 0.5, q: float = 0.05) -> None:
        """Adaptive per-clip reference foot contact indicator (num_frames, len(feet))."""
        z, vh = [], []
        with torch.no_grad():
            for s in range(0, self.num_frames, 65536):
                f = torch.arange(s, min(s + 65536, self.num_frames), device=self.device)
                bp, _, bv, _ = self.bodies(f)
                z.append(bp[:, feet, 2])
                vh.append(bv[:, feet, :2].norm(dim=-1))
        z, vh = torch.cat(z), torch.cat(vh)
        floor = torch.zeros_like(z)
        for s, n in zip(self.clip_start.tolist(), self.clip_len.tolist()):
            floor[s : s + n] = z[s : s + n].quantile(q, dim=0)
        self.ref_contact = ((z < floor + margin) & (vh < vmax)).float()

    def bodies(self, f: torch.Tensor):
        if self.lazy_fk:
            return self.kin.forward(self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f])
        return self.body_p[f], self.body_R[f], self.body_v[f], self.body_w[f]

    def goal_dim(self, K: int) -> int:
        return K * (15 + 2 * self.q.shape[-1])

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to each clip's end, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Joint-interface reference goal: K future frames in current reference heading frame."""
        fut = self.future_frames(f, K)
        Ht = yaw_mat(self.root_R[f]).transpose(-1, -2).unsqueeze(1)
        dp = mv3(Ht, self.root_p[fut] - self.root_p[f].unsqueeze(1))
        rot = mat_to_6d(mm3(Ht, self.root_R[fut]))
        feats = torch.cat(
            (dp, rot, self.root_v_local[fut], self.root_w_local[fut], self.q[fut], self.qd[fut] * 0.1), -1
        )
        return feats.reshape(f.shape[0], -1)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]


class _LazyBodies:
    def __init__(self, lib: MotionLib, k: int):
        self.lib, self.k = lib, k

    def __getitem__(self, f):
        return self.lib.bodies(f)[self.k]


def load_pkl(path: str, joint_names: tuple[str, ...] | list[str] | None = None) -> MotionArrays:
    """Load a retargeted motion dict from ``.pkl``.

    Expected keys: ``fps``, ``root_pos`` (T, 3), ``root_rot`` (T, 4), ``dof_pos`` (T, J),
    and optional ``joint_names`` / ``quaternion_order`` (``"wxyz"`` or ``"xyzw"``).
    """
    with open(path, "rb") as f:
        d = pickle.load(f)
    p = np.asarray(d["root_pos"], dtype=np.float32)
    q = np.asarray(d["root_rot"], dtype=np.float32)
    if str(d.get("quaternion_order", "wxyz")).lower() == "xyzw":
        q = np.concatenate((q[:, 3:4], q[:, :3]), axis=-1)
    j = np.asarray(d["dof_pos"], dtype=np.float32)
    src_names = d.get("joint_names")
    if joint_names is not None and src_names is not None:
        src_list = list(src_names)
        tgt_list = list(joint_names)
        if src_list != tgt_list:
            idx = [src_list.index(n) for n in tgt_list]
            j = j[:, idx]
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    return p, q, j, fps


def make_pkl_loader(joint_names: tuple[str, ...] | list[str]) -> Callable[[str], MotionArrays]:
    """Return a ``load_motion`` callable that reads ``.pkl`` files in ``joint_names`` order."""
    names = tuple(joint_names)
    return lambda path: load_pkl(path, names)


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g
