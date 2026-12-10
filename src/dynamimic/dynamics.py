"""Differentiable rigid-body forward dynamics (CRBA, RNEA, implicit PD Euler) in PyTorch.

Parsed directly from a compiled MuJoCo ``MjModel`` so masses, inertias, armatures,
passive damping, PD gains, effort limits, and candidate support links match the
simulator identically. All operations are pure PyTorch, batched, ``torch.compile``-
friendly, and CUDA-graph capturable (no host syncs).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch

from .robot import RobotSpec
from .rotations import axis_angle_to_mat, mat_to_quat, mm3, mv3, quat_to_mat, skew, so3_exp


def _geom_max_lever(m: mujoco.MjModel, g: int) -> float:
    """Upper bound on distance from body origin to any point on geom ``g``."""
    pos = m.geom_pos[g]
    size = m.geom_size[g]
    gtype = int(m.geom_type[g])
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = float(size[0])
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        # Capsule extends along local z by +/- half_length (size[1]) with radius size[0]
        r = float(size[0] + size[1])
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        r = float(math.hypot(size[0], size[1]))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        r = float(np.linalg.norm(size[:3]))
    else:
        r = float(m.geom_rbound[g])
    return float(np.linalg.norm(pos)) + r


def discover_support_bodies(m: mujoco.MjModel, body_names: list[str]) -> tuple[list[str], list[float]]:
    """Find all movable robot bodies that own (directly or via fixed children) collision geoms, plus lever bounds."""
    name_to_local = {n: i for i, n in enumerate(body_names)}
    lever_by_local: dict[int, float] = {}
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        bid = int(m.geom_bodyid[g])
        if bid <= 0:
            continue
        # Walk up through any fixed child bodies to the nearest movable ancestor in body_names
        extra_offset = 0.0
        cur = bid
        while cur > 0:
            short = m.body(cur).name.split("/")[-1]
            if short in name_to_local:
                break
            extra_offset += float(np.linalg.norm(m.body_pos[cur]))
            cur = int(m.body_parentid[cur])
        if cur <= 0:
            continue
        short = m.body(cur).name.split("/")[-1]
        if short not in name_to_local:
            continue
        loc = name_to_local[short]
        lever = _geom_max_lever(m, g) + extra_offset
        if loc not in lever_by_local or lever > lever_by_local[loc]:
            lever_by_local[loc] = lever
    ordered = sorted(lever_by_local.keys())
    names = [body_names[i] for i in ordered]
    # Add small margin (1.2x, floor 0.05 m) so every real contact moment fits inside the bound
    levers = [max(lever_by_local[i] * 1.2, 0.05) for i in ordered]
    return names, levers


class RigidBodyDynamics:
    """Differentiable floating-base articulated rigid-body forward dynamics.

    Generalized velocity ordering is ``nu = [v_w (3), w_w (3), qd (J)]`` where
    ``v_w`` and ``w_w`` are the root origin's linear and angular velocities in
    world coordinates. This matches ``dynamimic``'s state tuple
    ``S = (p, R, v, w, q, qd)`` and world-frame link wrenches ``(F, n_b)``
    expressed at each link's origin ``p_b``.
    """

    def __init__(
        self,
        robot: RobotSpec,
        mj_model: mujoco.MjModel,
        device: str,
        xi_slices: dict[str, slice],
        support_bodies: tuple[str, ...] | list[str] | None = None,
        link_bodies: list[str] | None = None,
    ):
        self.device = device
        self.J = robot.num_joints
        self.nv = 6 + self.J
        self.xi_slices = xi_slices

        # Map short joint names (stripping any "robot/" prefix from mjlab Scene)
        jname_to_idx = {n: i for i, n in enumerate(robot.joint_names)}

        bodies: list[str] = []
        parent: list[int] = []
        joint_idx: list[int] = []
        mj_body_ids: list[int] = []
        axes, offs_p, offs_q = [], [], []
        masses, ipos, inertias = [], [], []
        mj_to_local: dict[int, int] = {}

        for b in range(1, mj_model.nbody):
            if mj_model.body_jntnum[b] == 0:
                continue
            full_name = mj_model.body(b).name
            short_name = full_name.split("/")[-1]
            jid = int(mj_model.body_jntadr[b])
            jtype = int(mj_model.jnt_type[jid])
            if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
                # Only include our robot's floating base (pelvis / root)
                if len(bodies) > 0:
                    continue
                mj_to_local[b] = 0
                bodies.append(short_name)
                parent.append(-1)
                joint_idx.append(-1)
                mj_body_ids.append(b)
                off_p = mj_model.body_pos[b].copy()
                off_q = mj_model.body_quat[b].copy()
            elif jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                jshort = mj_model.joint(jid).name.split("/")[-1]
                if jshort not in jname_to_idx:
                    continue
                pb = int(mj_model.body_parentid[b])
                off_p = mj_model.body_pos[b].copy()
                off_R = quat_to_mat(torch.tensor(mj_model.body_quat[b], dtype=torch.float64)).numpy()
                while pb > 0 and pb not in mj_to_local:
                    pR = quat_to_mat(torch.tensor(mj_model.body_quat[pb], dtype=torch.float64)).numpy()
                    off_p = mj_model.body_pos[pb] + pR @ off_p
                    off_R = pR @ off_R
                    pb = int(mj_model.body_parentid[pb])
                if pb not in mj_to_local:
                    raise RuntimeError(f"Non-movable parent for body {full_name}")
                mj_to_local[b] = len(bodies)
                bodies.append(short_name)
                parent.append(mj_to_local[pb])
                joint_idx.append(jname_to_idx[jshort])
                mj_body_ids.append(b)
                off_q = mat_to_quat(torch.tensor(off_R, dtype=torch.float64)).numpy()
            else:
                continue

            jpos = mj_model.jnt_pos[jid]
            if jtype != int(mujoco.mjtJoint.mjJNT_FREE) and np.linalg.norm(jpos) > 1e-6:
                raise RuntimeError(f"Non-zero joint offset {jpos} on {full_name} is not supported")

            axes.append(mj_model.jnt_axis[jid].copy())
            offs_p.append(off_p)
            offs_q.append(off_q)
            masses.append(float(mj_model.body_mass[b]))
            ipos.append(mj_model.body_ipos[b].copy())

            # Rotate principal inertia diag(body_inertia) into body frame via body_iquat
            iq = mj_model.body_iquat[b]
            R_in = quat_to_mat(torch.tensor(iq, dtype=torch.float64)).numpy()
            I_local = R_in @ np.diag(mj_model.body_inertia[b]) @ R_in.T
            inertias.append(I_local)

        assert len(bodies) == 1 + self.J, f"Expected {1 + self.J} movable bodies, got {len(bodies)}"

        # Fold any fixed child bodies (body_jntnum == 0) into their movable ancestor if present
        for b in range(1, mj_model.nbody):
            if mj_model.body_jntnum[b] != 0 or mj_model.body_mass[b] <= 0:
                continue
            # Walk up to nearest movable ancestor
            anc = int(mj_model.body_parentid[b])
            rel_p = mj_model.body_pos[b].copy()
            rel_R = quat_to_mat(torch.tensor(mj_model.body_quat[b], dtype=torch.float64)).numpy()
            while anc > 0 and anc not in mj_to_local:
                pR = quat_to_mat(torch.tensor(mj_model.body_quat[anc], dtype=torch.float64)).numpy()
                rel_p = mj_model.body_pos[anc] + pR @ rel_p
                rel_R = pR @ rel_R
                anc = int(mj_model.body_parentid[anc])
            if anc not in mj_to_local:
                continue
            loc = mj_to_local[anc]
            m1, c1, I1 = masses[loc], ipos[loc], inertias[loc]
            m2 = float(mj_model.body_mass[b])
            c2 = rel_p + rel_R @ mj_model.body_ipos[b]
            R_in2 = rel_R @ quat_to_mat(torch.tensor(mj_model.body_iquat[b], dtype=torch.float64)).numpy()
            I2 = R_in2 @ np.diag(mj_model.body_inertia[b]) @ R_in2.T
            mtot = m1 + m2
            c_new = (m1 * c1 + m2 * c2) / mtot
            d1, d2 = c1 - c_new, c2 - c_new
            I_new = (
                I1 + m1 * (np.dot(d1, d1) * np.eye(3) - np.outer(d1, d1))
                + I2 + m2 * (np.dot(d2, d2) * np.eye(3) - np.outer(d2, d2))
            )
            masses[loc], ipos[loc], inertias[loc] = mtot, c_new, I_new

        self.body_names = bodies
        self.num_bodies = len(bodies)
        self.parent = parent
        self.joint_idx = joint_idx
        self.mj_body_ids = mj_body_ids

        # Precompute ancestor chains for CRBA (static Python lists -> fully unrolled by torch.compile)
        self.ancestors: list[list[int]] = []
        for i in range(self.num_bodies):
            chain = []
            k = self.parent[i]
            while k >= 0:
                chain.append(k)
                k = self.parent[k]
            self.ancestors.append(chain)

        # Support links C and link-specific moment lever-arm bounds l_b
        auto_names, auto_levers = discover_support_bodies(mj_model, bodies)
        if support_bodies is None:
            self.support_names = auto_names
            lever_list = auto_levers
        else:
            lever_map = dict(zip(auto_names, auto_levers))
            self.support_names = list(support_bodies)
            lever_list = [lever_map.get(n, 0.15) for n in self.support_names]
        self.support_idx = [bodies.index(n) for n in self.support_names]
        self.support_local_to_c = {loc: c for c, loc in enumerate(self.support_idx)}
        self.num_support = len(self.support_idx)
        self.support_levers = torch.tensor(lever_list, dtype=torch.float32, device=device)  # (|C|,)

        # Body & joint tensors on device
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_q), dtype=torch.float32, device=device))
        self.mass = torch.tensor(np.array(masses), dtype=torch.float32, device=device)
        self.ipos = torch.tensor(np.array(ipos), dtype=torch.float32, device=device)
        self.inertia = torch.tensor(np.array(inertias), dtype=torch.float32, device=device)
        self.total_mass = float(sum(masses))
        self.gravity = torch.tensor(mj_model.opt.gravity.copy(), dtype=torch.float32, device=device)
        self.g_mag = float(np.linalg.norm(mj_model.opt.gravity))
        self.weight = self.total_mass * self.g_mag

        # DR body indices (torso CoM offset, mass/inertia scaling, and optional wrist payload)
        self.com_body_local = bodies.index(robot.com_body)
        self.body_mass_xi_idx: list[int] = [-1] * self.num_bodies
        if "com_mass" in xi_slices:
            self.body_mass_xi_idx[self.com_body_local] = int(xi_slices["com_mass"].start)
        if "link_mass" in xi_slices:
            assert link_bodies is not None, "link_mass DR requires link_bodies from XiLayout"
            lm_start = int(xi_slices["link_mass"].start)
            for k, bname in enumerate(link_bodies):
                short = bname.split("/")[-1]
                if short in bodies:
                    self.body_mass_xi_idx[bodies.index(short)] = lm_start + k
        self.wrist_body_locals: tuple[int, int] | None = None
        if "payload" in xi_slices:
            wn = list(robot.wrist_bodies)
            assert len(wn) == 2, f"payload DR requires 2 robot.wrist_bodies (left, right), got {wn}"

            def _resolve_movable_local(name: str) -> int:
                if name in bodies:
                    return bodies.index(name)
                # Fixed child body (e.g. l_wrist_link -> l_elbow_link): walk up to nearest movable ancestor
                for b in range(1, mj_model.nbody):
                    if mj_model.body(b).name.split("/")[-1] == name:
                        cur = int(mj_model.body_parentid[b])
                        while cur > 0 and cur not in mj_to_local:
                            cur = int(mj_model.body_parentid[cur])
                        if cur in mj_to_local:
                            return mj_to_local[cur]
                raise ValueError(f"wrist_body '{name}' not found in MJCF movable hierarchy")

            self.wrist_body_locals = (_resolve_movable_local(wn[0]), _resolve_movable_local(wn[1]))

        # Joint-level armature, passive damping, PD actuator gains & effort limits
        armature = np.zeros(self.J, dtype=np.float32)
        damping = np.zeros(self.J, dtype=np.float32)
        kp = np.zeros(self.J, dtype=np.float32)
        kd = np.zeros(self.J, dtype=np.float32)
        effort_lim = np.full(self.J, 1e6, dtype=np.float32)

        for j in range(mj_model.njnt):
            jshort = mj_model.joint(j).name.split("/")[-1]
            if jshort not in jname_to_idx:
                continue
            ji = jname_to_idx[jshort]
            dof = int(mj_model.jnt_dofadr[j])
            armature[ji] = float(mj_model.dof_armature[dof])
            damping[ji] = float(mj_model.dof_damping[dof])

        for act in range(mj_model.nu):
            if int(mj_model.actuator_trntype[act]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                continue
            jid = int(mj_model.actuator_trnid[act, 0])
            jshort = mj_model.joint(jid).name.split("/")[-1]
            if jshort not in jname_to_idx:
                continue
            ji = jname_to_idx[jshort]
            # MuJoCo position actuator: force = gainprm[0] * ctrl + biasprm[1] * q + biasprm[2] * qd
            kp[ji] = float(mj_model.actuator_gainprm[act, 0])
            kd[ji] = float(-mj_model.actuator_biasprm[act, 2])
            if mj_model.actuator_forcelimited[act]:
                lo_f, hi_f = mj_model.actuator_forcerange[act]
                effort_lim[ji] = float(max(abs(lo_f), abs(hi_f)))

        self.armature = torch.tensor(armature, dtype=torch.float32, device=device)
        self.damping = torch.tensor(damping, dtype=torch.float32, device=device)
        self.kp = torch.tensor(kp, dtype=torch.float32, device=device)
        self.kd = torch.tensor(kd, dtype=torch.float32, device=device)
        self.effort_lim = torch.tensor(effort_lim, dtype=torch.float32, device=device)
        self.default_q = torch.tensor(robot.default_joint_pos_list(), dtype=torch.float32, device=device)
        self.alpha = torch.tensor(robot.action_scale_list(), dtype=torch.float32, device=device)
        self._eye3 = torch.eye(3, dtype=torch.float32, device=device)
        self._warp_model = None
        self._warp_support_kin = None
        self._warp_substep = None
        if str(device).startswith("cuda"):
            from .warp_dynamics import WarpDynamicsModel, warp_substep, warp_support_kinematics

            self._warp_model = WarpDynamicsModel(self)
            self._warp_support_kin = warp_support_kinematics
            self._warp_substep = warp_substep

    def support_kinematics(self, S) -> tuple[torch.Tensor, torch.Tensor]:
        """World positions ``(B, |C|, 3)`` and linear velocities ``(B, |C|, 3)`` of candidate support links."""
        if self._warp_model is not None and S[0].is_cuda:
            return self._warp_support_kin(self._warp_model, S)
        return self._support_kinematics_torch(S)

    def _support_kinematics_torch(self, S) -> tuple[torch.Tensor, torch.Tensor]:
        p, R, v, w, q, qd = S
        P: list[torch.Tensor] = [None] * self.num_bodies  # type: ignore[list-item]
        Rs: list[torch.Tensor] = [None] * self.num_bodies  # type: ignore[list-item]
        V: list[torch.Tensor] = [None] * self.num_bodies  # type: ignore[list-item]
        W: list[torch.Tensor] = [None] * self.num_bodies  # type: ignore[list-item]
        for i in range(self.num_bodies):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + mv3(Rp, self.off_p[i])
            R_off = mm3(Rp, self.off_R[i])
            Ri = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
            axis_w = mv3(R_off, self.axes[i])
            wi = W[par] + axis_w * qd[..., j : j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        idx = self.support_idx
        return torch.stack([P[i] for i in idx], -2), torch.stack([V[i] for i in idx], -2)

    def _mass_and_com_offsets(self, xi: torch.Tensor):
        """Extract DR-dependent per-body CoM offset (torso) and mass offset (wrists) from raw ``xi``."""
        com_off = xi[..., self.xi_slices["com"]] if "com" in self.xi_slices else None
        payload = xi[..., self.xi_slices["payload"]] if "payload" in self.xi_slices else None
        return com_off, payload

    def total_weight(self, xi: torch.Tensor) -> torch.Tensor:
        """Total robot weight ``m_tot * g`` (accounting for mass-scale & wrist payload DR), shape ``(..., 1)``."""
        has_mass_scale = any(idx >= 0 for idx in self.body_mass_xi_idx)
        if has_mass_scale:
            m_tot = torch.zeros(xi.shape[:-1] + (1,), dtype=xi.dtype, device=xi.device)
            for i, xi_idx in enumerate(self.body_mass_xi_idx):
                if xi_idx >= 0:
                    m_tot = m_tot + self.mass[i] * xi[..., xi_idx : xi_idx + 1]
                else:
                    m_tot = m_tot + self.mass[i]
            if "payload" in self.xi_slices:
                m_tot = m_tot + xi[..., self.xi_slices["payload"]].sum(-1, keepdim=True)
            return m_tot * self.g_mag
        if "payload" in self.xi_slices:
            extra_m = xi[..., self.xi_slices["payload"]].sum(-1, keepdim=True)
            return (self.total_mass + extra_m) * self.g_mag
        return torch.full(xi.shape[:-1] + (1,), self.weight, dtype=xi.dtype, device=xi.device)

    def _compute_dynamics(
        self,
        S,
        xi: torch.Tensor,
        ext_force: torch.Tensor | None = None,
        ext_moment: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute mass matrix ``M (B, nv, nv)`` and ``sum(J_b^T lambda_b) - h (B, nv)``.

        Args:
            S: State tuple ``(p, R, v, w, q, qd)`` with leading batch dims ``B``.
            xi: Raw simulator context ``(B, xi_dim)`` (unnormalized!).
            ext_force: Optional world-frame contact forces ``(B, |C|, 3)`` on support links.
            ext_moment: Optional world-frame contact moments ``(B, |C|, 3)`` about link origins.
        """
        p, R, v, w, q, qd = S
        batch_shape = p.shape[:-1]
        dtype = p.dtype
        nb = self.num_bodies
        eye3 = self._eye3.expand(*batch_shape, 3, 3)

        com_off, payload = self._mass_and_com_offsets(xi)

        # ---- 1. Forward pass: kinematics, velocities, RNEA bias accelerations & inertial wrenches ----
        P: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        Rs: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        W: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        A_w: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        av: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        aw: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]

        # Composite spatial inertia about each body's origin p_i (for CRBA)
        M_sub: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        h_sub: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        J_sub: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]

        # Net wrench (external contact minus RNEA inertial) at each body's origin p_i
        F_net: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        N_net: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]

        neg_g = (-self.gravity).expand(*batch_shape, 3)
        zeros3 = torch.zeros(*batch_shape, 3, dtype=dtype, device=p.device)

        for i in range(nb):
            par = self.parent[i]
            if par < 0:
                pi, Ri, wi = p, R, w
                avi, awi = neg_g, zeros3
                axis_w = zeros3
            else:
                j = self.joint_idx[i]
                Rp = Rs[par]
                r_par = mv3(Rp, self.off_p[i])
                pi = P[par] + r_par
                R_off = mm3(Rp, self.off_R[i])
                Ri = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
                axis_w = mv3(R_off, self.axes[i])
                wp = W[par]
                wi = wp + axis_w * qd[..., j : j + 1]
                awi = aw[par] + torch.cross(wp, axis_w * qd[..., j : j + 1], dim=-1)
                avi = (
                    av[par]
                    + torch.cross(aw[par], r_par, dim=-1)
                    + torch.cross(wp, torch.cross(wp, r_par, dim=-1), dim=-1)
                )

            P[i], Rs[i], W[i], A_w[i], av[i], aw[i] = pi, Ri, wi, axis_w, avi, awi

            # Mass & inertia (with optional com_mass / link_mass scaling and wrist payload DR)
            ms_idx = self.body_mass_xi_idx[i]
            if ms_idx >= 0:
                ms = xi[..., ms_idx : ms_idx + 1]
                mi = self.mass[i] * ms
                I_loc = self.inertia[i] * ms.unsqueeze(-1)
            else:
                mi = self.mass[i].expand(*batch_shape, 1)
                I_loc = self.inertia[i]
            if payload is not None and self.wrist_body_locals is not None:
                if i == self.wrist_body_locals[0]:
                    mi = mi + payload[..., 0:1]
                elif i == self.wrist_body_locals[1]:
                    mi = mi + payload[..., 1:2]

            # Local CoM offset (with optional torso CoM DR)
            ipos_i = self.ipos[i]
            if com_off is not None and i == self.com_body_local:
                rc_i = mv3(Ri, ipos_i + com_off)
            else:
                rc_i = mv3(Ri, ipos_i)

            # World inertia tensor about CoM
            I_w = mm3(mm3(Ri, I_loc), Ri.transpose(-1, -2))

            # RNEA inertial wrench about body origin p_i
            ac_i = avi + torch.cross(awi, rc_i, dim=-1) + torch.cross(wi, torch.cross(wi, rc_i, dim=-1), dim=-1)
            fi = mi * ac_i
            Iw_wi = mv3(I_w, wi)
            tau_i = mv3(I_w, awi) + torch.cross(wi, Iw_wi, dim=-1) + torch.cross(rc_i, fi, dim=-1)

            # Combine with external contact wrench on candidate support link i (if any)
            c_idx = self.support_local_to_c.get(i, -1)
            if c_idx >= 0 and ext_force is not None and ext_moment is not None:
                F_net[i] = ext_force[..., c_idx, :] - fi
                N_net[i] = ext_moment[..., c_idx, :] - tau_i
            else:
                F_net[i] = -fi
                N_net[i] = -tau_i

            # Initialize composite rigid body inertia about p_i: parallel axis theorem
            rc_sq = (rc_i * rc_i).sum(-1, keepdim=True).unsqueeze(-1)
            rc_outer = rc_i.unsqueeze(-1) * rc_i.unsqueeze(-2)
            M_sub[i] = mi.squeeze(-1)  # (*B,)
            h_sub[i] = mi * rc_i  # (*B, 3)
            J_sub[i] = I_w + mi.unsqueeze(-1) * (rc_sq * eye3 - rc_outer)  # (*B, 3, 3)

        # ---- 2. Backward pass: accumulate RNEA+contact generalized forces and CRBA subtree inertias ----
        rhs_joints: list[torch.Tensor] = [None] * self.J  # type: ignore[list-item]
        for i in range(nb - 1, 0, -1):
            par = self.parent[i]
            j = self.joint_idx[i]
            d = P[i] - P[par]  # vector from parent origin to child origin

            # Generalized force for joint j: a_i . N_net[i]
            rhs_joints[j] = (A_w[i] * N_net[i]).sum(-1)

            # Propagate net wrench to parent
            F_net[par] = F_net[par] + F_net[i]
            N_net[par] = N_net[par] + N_net[i] + torch.cross(d, F_net[i], dim=-1)

            # Propagate composite inertia to parent
            mi_s = M_sub[i]
            hi_s = h_sub[i]
            M_sub[par] = M_sub[par] + mi_s
            h_sub[par] = h_sub[par] + hi_s + mi_s.unsqueeze(-1) * d

            d_dot_h = (d * hi_s).sum(-1)
            d_sq = (d * d).sum(-1)
            scalar_term = (2.0 * d_dot_h + mi_s * d_sq)[..., None, None] * eye3
            dh = d.unsqueeze(-1) * hi_s.unsqueeze(-2)
            dd = d.unsqueeze(-1) * d.unsqueeze(-2)
            J_sub[par] = J_sub[par] + J_sub[i] + scalar_term - dh - dh.transpose(-1, -2) - mi_s[..., None, None] * dd

        rhs = torch.cat((F_net[0], N_net[0], torch.stack(rhs_joints, -1)), -1)

        # ---- 3. Assemble generalized mass matrix M (B, nv, nv) functionally (no in-place slice mutations) ----
        zero1 = torch.zeros(*batch_shape, dtype=dtype, device=p.device)
        M_jj_grid: list[list[torch.Tensor]] = [[zero1] * self.J for _ in range(self.J)]
        M_base_cols: list[torch.Tensor] = [None] * self.J  # type: ignore[list-item]

        arm_eff = self.armature * xi[..., self.xi_slices["armature"]] if "armature" in self.xi_slices else self.armature
        for i in range(1, nb):
            j = self.joint_idx[i]
            ai = A_w[i]
            P_mom = torch.cross(ai, h_sub[i], dim=-1)  # linear momentum of subtree i
            L_mom = mv3(J_sub[i], ai)  # angular momentum about p_i
            M_jj_grid[j][j] = (ai * L_mom).sum(-1) + arm_eff[..., j]

            curr = i
            for anc in self.ancestors[i]:
                d_step = P[curr] - P[anc]
                L_mom = L_mom + torch.cross(d_step, P_mom, dim=-1)
                if anc == 0:
                    M_base_cols[j] = torch.cat((P_mom, L_mom), -1)  # (*B, 6)
                else:
                    ja = self.joint_idx[anc]
                    val = (A_w[anc] * L_mom).sum(-1)
                    M_jj_grid[ja][j] = val
                    M_jj_grid[j][ja] = val
                curr = anc

        h0_skew = skew(h_sub[0])
        M_bb = torch.cat(
            (
                torch.cat((M_sub[0][..., None, None] * eye3, -h0_skew), -1),
                torch.cat((h0_skew, J_sub[0]), -1),
            ),
            -2,
        )  # (*B, 6, 6)
        M_bj = torch.stack(M_base_cols, -1)  # (*B, 6, J)
        M_jj = torch.stack([torch.stack(row, -1) for row in M_jj_grid], -2)  # (*B, J, J)
        M = torch.cat(
            (
                torch.cat((M_bb, M_bj), -1),
                torch.cat((M_bj.transpose(-1, -2), M_jj), -1),
            ),
            -2,
        )

        return M, rhs

    def substep(
        self,
        S,
        a: torch.Tensor,
        xi: torch.Tensor,
        ext_force: torch.Tensor,
        ext_moment: torch.Tensor,
        tau_res: torch.Tensor,
        dt: float,
    ):
        """One semi-implicit Euler integration substep (DynaMimic Eq. 4-5)."""
        if self._warp_model is not None and S[0].is_cuda:
            return self._warp_substep(self._warp_model, S, a, xi, ext_force, ext_moment, tau_res, dt)
        return self._substep_torch(S, a, xi, ext_force, ext_moment, tau_res, dt)

    def _substep_torch(
        self,
        S,
        a: torch.Tensor,
        xi: torch.Tensor,
        ext_force: torch.Tensor,
        ext_moment: torch.Tensor,
        tau_res: torch.Tensor,
        dt: float,
    ):
        """One semi-implicit Euler integration substep (DynaMimic Eq. 4-5).

        Args:
            S: Current state ``(p, R, v, w, q, qd)``.
            a: Action ``(B, J)``.
            xi: Raw simulator context ``(B, xi_dim)``.
            ext_force: Mean world-frame contact forces ``(B, |C|, 3)`` over this substep.
            ext_moment: Mean world-frame contact moments ``(B, |C|, 3)`` about link origins.
            tau_res: Residual generalized force ``(B, 6 + J)`` in world/joint coords.
            dt: Substep duration in seconds (0.01 s for 2 substeps per 20 ms step).
        """
        p, R, v, w, q, qd = S

        # Compute M and (sum J_b^T lambda_b - h)
        M, rhs = self._compute_dynamics(S, xi, ext_force, ext_moment)

        # PD actuator torque + passive joint damping (with optional kp/kd/damping DR scales)
        dq0 = xi[..., self.xi_slices["joint_offset"]]
        kp_eff = self.kp * xi[..., self.xi_slices["kp"]] if "kp" in self.xi_slices else self.kp
        kd_eff = self.kd * xi[..., self.xi_slices["kd"]] if "kd" in self.xi_slices else self.kd
        damp_eff = self.damping * xi[..., self.xi_slices["damping"]] if "damping" in self.xi_slices else self.damping
        q_target = self.default_q + dq0 + self.alpha * a
        tau_raw = kp_eff * (q_target - q) - kd_eff * qd
        tau_act = torch.clamp(tau_raw, -self.effort_lim, self.effort_lim)
        tau_pass = -damp_eff * qd

        # Assemble total RHS: (sum J^T lambda - h) + tau_act + tau_pass + tau_res
        rhs_tot = rhs + tau_res
        rhs_tot = torch.cat((rhs_tot[..., :6], rhs_tot[..., 6:] + tau_act + tau_pass), -1)

        # Implicit damping diagonal B = d_pass + 1(|tau_raw| < tau_max) * k_d
        unsat = (tau_raw.abs() < self.effort_lim).to(q.dtype)
        B_j = damp_eff + unsat * kd_eff

        # Form A = M + dt * diag(0_6, B_j) + eps * I
        diag_add = torch.cat(
            (torch.full_like(p, 1e-5), torch.full_like(w, 1e-5), dt * B_j + 1e-5), -1
        )
        A = M + torch.diag_embed(diag_add)

        # Cholesky solve without host sync (CUDA-graph capturable!)
        L, _ = torch.linalg.cholesky_ex(A, check_errors=False)
        dnu = torch.cholesky_solve((dt * rhs_tot).unsqueeze(-1), L).squeeze(-1)

        # Velocity update with OOD safety bounds (prevents quadratic Coriolis blowup in 32-step BPTT)
        v1 = (v + dnu[..., 0:3]).clamp(-30.0, 30.0)
        w1 = (w + dnu[..., 3:6]).clamp(-50.0, 50.0)
        qd1 = (qd + dnu[..., 6:]).clamp(-60.0, 60.0)

        # Semi-implicit configuration update: Q^{i+1} = Q^i (+) (dt * nu^{i+1})
        p1 = p + dt * v1
        R1 = mm3(so3_exp(dt * w1), R)
        q1 = q + dt * qd1
        return (p1, R1, v1, w1, q1, qd1)

    def integrate_step(
        self,
        S,
        a: torch.Tensor,
        xi: torch.Tensor,
        W_world: torch.Tensor,
        tau_res_world: torch.Tensor,
        dt: float = 0.02,
    ):
        """Advance state by one 20 ms control step using 2 x 10 ms substeps (DynaMimic Eq. 4-5).

        Args:
            W_world: World-frame predicted wrenches ``(B, 4, |C|, 6)`` for the four 5 ms intervals.
            tau_res_world: World/joint-frame residual generalized force ``(B, 6 + J)``.
        """
        dt_sub = 0.5 * dt
        # Average adjacent 5 ms wrench intervals into two 10 ms integration substeps
        w0 = 0.5 * (W_world[..., 0, :, :] + W_world[..., 1, :, :])
        w1 = 0.5 * (W_world[..., 2, :, :] + W_world[..., 3, :, :])
        S1 = self.substep(S, a, xi, w0[..., :3], w0[..., 3:], tau_res_world, dt_sub)
        S2 = self.substep(S1, a, xi, w1[..., :3], w1[..., 3:], tau_res_world, dt_sub)
        return S2
