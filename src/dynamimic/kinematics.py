"""Differentiable forward kinematics in PyTorch, parsed directly from the robot MJCF."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from .robot import RobotSpec
from .rotations import axis_angle_to_mat, mat_to_quat, mm3, mv3, quat_to_mat


class Kinematics:
    def __init__(self, robot: RobotSpec, device: str):
        m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        self.device = device
        jname_to_idx = {n: i for i, n in enumerate(robot.joint_names)}
        bodies, parent, joint_idx, axes, offs_p, offs_R = [], [], [], [], [], []
        mj_to_local: dict[int, int] = {}
        # 1. All movable bodies (root + hinge joints)
        for b in range(1, m.nbody):
            name = m.body(b).name
            if m.body_jntnum[b] == 0:
                continue
            jid = m.body_jntadr[b]
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                parent.append(-1)
                joint_idx.append(-1)
                off_p = m.body_pos[b].copy()
                off_q = m.body_quat[b].copy()
            else:
                pb = int(m.body_parentid[b])
                off_p = m.body_pos[b].copy()
                off_R = quat_to_mat(torch.tensor(m.body_quat[b], dtype=torch.float64)).numpy()
                while pb > 0 and pb not in mj_to_local:
                    pR = quat_to_mat(torch.tensor(m.body_quat[pb], dtype=torch.float64)).numpy()
                    off_p = m.body_pos[pb] + pR @ off_p
                    off_R = pR @ off_R
                    pb = int(m.body_parentid[pb])
                if pb not in mj_to_local:
                    raise RuntimeError(f"fixed parent for {name}")
                parent.append(mj_to_local[pb])
                joint_idx.append(jname_to_idx[m.joint(jid).name])
                off_q = mat_to_quat(torch.tensor(off_R, dtype=torch.float64)).numpy()
            axes.append(m.jnt_axis[jid].copy())
            offs_p.append(off_p)
            offs_R.append(off_q)

        self.movable_body_names = list(bodies)

        # 2. Also include any fixed child bodies requested in robot.tracked_bodies
        tracked_set = set(robot.tracked_bodies)
        for b in range(1, m.nbody):
            if m.body_jntnum[b] != 0:
                continue
            name = m.body(b).name
            if name not in tracked_set or name in bodies:
                continue
            pb = int(m.body_parentid[b])
            off_p = m.body_pos[b].copy()
            off_R = quat_to_mat(torch.tensor(m.body_quat[b], dtype=torch.float64)).numpy()
            while pb > 0 and pb not in mj_to_local:
                pR = quat_to_mat(torch.tensor(m.body_quat[pb], dtype=torch.float64)).numpy()
                off_p = m.body_pos[pb] + pR @ off_p
                off_R = pR @ off_R
                pb = int(m.body_parentid[pb])
            if pb not in mj_to_local:
                raise RuntimeError(f"no movable ancestor for fixed tracked body {name}")
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            parent.append(mj_to_local[pb])
            joint_idx.append(-2)  # fixed rigid attachment
            axes.append(np.zeros(3, dtype=np.float64))
            offs_p.append(off_p)
            offs_R.append(mat_to_quat(torch.tensor(off_R, dtype=torch.float64)).numpy())

        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_R), dtype=torch.float32, device=device))
        self.tracked_idx = [bodies.index(n) for n in robot.tracked_bodies]
        self.num_bodies = len(bodies)

        lo, hi = np.zeros(robot.num_joints), np.zeros(robot.num_joints)
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in jname_to_idx:
                lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=device)

    def forward(self, p, R, v, w, q, qd):
        """Tracked-body world positions, rotations, linear and angular velocities."""
        P, Rs, V, W = (
            [None] * self.num_bodies,
            [None] * self.num_bodies,
            [None] * self.num_bodies,
            [None] * self.num_bodies,
        )
        for i in range(self.num_bodies):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + mv3(Rp, self.off_p[i])
            R_off = mm3(Rp, self.off_R[i])
            if j < 0:  # fixed tracked child body
                Ri = R_off
                wi = W[par]
            else:
                Ri = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
                axis_w = mv3(R_off, self.axes[i])
                wi = W[par] + axis_w * qd[..., j : j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        idx = self.tracked_idx
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            torch.stack([V[i] for i in idx], -2),
            torch.stack([W[i] for i in idx], -2),
        )
