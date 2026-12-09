"""Fused NVIDIA Warp CUDA kernels for differentiable rigid-body forward dynamics.

All internal per-body and matrix scratch arrays place the batch/thread index ``tid``
as the **last (contiguous)** dimension — ``(nb, B)``, ``(nv, B)``, ``(nv, nv, B)`` —
so adjacent threads in a GPU warp perform 100% coalesced memory loads/stores.
A reusable per-batch-size scratch workspace eliminates per-substep allocations and
dramatically lowers VRAM during 32-step BPTT.
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp

wp.set_module_options({"enable_backward": True})


# ==============================================================================
# Warp math helpers (differentiable via Warp autodiff)
# ==============================================================================


@wp.func
def _axis_angle_to_mat(axis: wp.vec3, angle: float) -> wp.mat33:
    c = wp.cos(angle)
    s = wp.sin(angle)
    C = 1.0 - c
    x = axis[0]
    y = axis[1]
    z = axis[2]
    return wp.mat33(
        c + x * x * C, x * y * C - z * s, x * z * C + y * s,
        y * x * C + z * s, c + y * y * C, y * z * C - x * s,
        z * x * C - y * s, z * y * C + x * s, c + z * z * C,
    )


@wp.func
def _so3_exp(v: wp.vec3) -> wp.mat33:
    t2 = wp.dot(v, v)
    t = wp.sqrt(t2 + 1.0e-12)
    a = 1.0 - t2 / 6.0
    b = 0.5 - t2 / 24.0
    if t2 >= 1.0e-8:
        a = wp.sin(t) / t
        b = (1.0 - wp.cos(t)) / (t2 + 1.0e-12)
    x = v[0]
    y = v[1]
    z = v[2]
    K = wp.mat33(
        0.0, -z, y,
        z, 0.0, -x,
        -y, x, 0.0,
    )
    I3 = wp.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )
    return I3 + a * K + b * (K * K)


@wp.func
def _outer3(a: wp.vec3, b: wp.vec3) -> wp.mat33:
    return wp.mat33(
        a[0] * b[0], a[0] * b[1], a[0] * b[2],
        a[1] * b[0], a[1] * b[1], a[1] * b[2],
        a[2] * b[0], a[2] * b[1], a[2] * b[2],
    )


@wp.func
def _skew3(v: wp.vec3) -> wp.mat33:
    return wp.mat33(
        0.0, -v[2], v[1],
        v[2], 0.0, -v[0],
        -v[1], v[0], 0.0,
    )


# ==============================================================================
# Kernel 1: Fused support-link forward kinematics (coalesced (nb, B), SSA)
# ==============================================================================


@wp.kernel
def support_kinematics_kernel(
    p_root: wp.array(dtype=wp.vec3),
    R_root: wp.array(dtype=wp.mat33),
    v_root: wp.array(dtype=wp.vec3),
    w_root: wp.array(dtype=wp.vec3),
    q: wp.array2d(dtype=float),
    qd: wp.array2d(dtype=float),
    parent: wp.array(dtype=int),
    joint_idx: wp.array(dtype=int),
    axes: wp.array(dtype=wp.vec3),
    off_p: wp.array(dtype=wp.vec3),
    off_R: wp.array(dtype=wp.mat33),
    support_idx: wp.array(dtype=int),
    num_bodies: int,
    num_support: int,
    # Coalesced SSA scratch: (num_bodies, B)
    P: wp.array2d(dtype=wp.vec3),
    Rs: wp.array2d(dtype=wp.mat33),
    V: wp.array2d(dtype=wp.vec3),
    W: wp.array2d(dtype=wp.vec3),
    # Outputs: (B, num_support)
    out_p: wp.array2d(dtype=wp.vec3),
    out_v: wp.array2d(dtype=wp.vec3),
):
    tid = wp.tid()
    P[0, tid] = p_root[tid]
    Rs[0, tid] = R_root[tid]
    V[0, tid] = v_root[tid]
    W[0, tid] = w_root[tid]

    for i in range(1, num_bodies):
        par = parent[i]
        j = joint_idx[i]
        Rp = Rs[par, tid]
        r_par = Rp * off_p[i]
        pi = P[par, tid] + r_par
        R_off = Rp * off_R[i]
        Ri = R_off * _axis_angle_to_mat(axes[i], q[tid, j])
        axis_w = R_off * axes[i]
        wp_vec = W[par, tid]
        wi = wp_vec + axis_w * qd[tid, j]
        vi = V[par, tid] + wp.cross(wp_vec, r_par)
        P[i, tid] = pi
        Rs[i, tid] = Ri
        V[i, tid] = vi
        W[i, tid] = wi

    for c in range(num_support):
        bi = support_idx[c]
        out_p[tid, c] = P[bi, tid]
        out_v[tid, c] = V[bi, tid]


# ==============================================================================
# Kernel 2: Fused CRBA + RNEA + Contact Wrench + PD + Implicit Damping
#           Coalesced layout: scratch (nb, B), A_out (nv, nv, B), rhs_dt (nv, B)
# ==============================================================================


@wp.kernel
def crba_rnea_kernel(
    p_root: wp.array(dtype=wp.vec3),
    R_root: wp.array(dtype=wp.mat33),
    v_root: wp.array(dtype=wp.vec3),
    w_root: wp.array(dtype=wp.vec3),
    q: wp.array2d(dtype=float),
    qd: wp.array2d(dtype=float),
    act: wp.array2d(dtype=float),
    xi: wp.array2d(dtype=float),
    ext_force: wp.array2d(dtype=wp.vec3),
    ext_moment: wp.array2d(dtype=wp.vec3),
    tau_res: wp.array2d(dtype=float),
    parent: wp.array(dtype=int),
    joint_idx: wp.array(dtype=int),
    child_start: wp.array(dtype=int),
    child_end: wp.array(dtype=int),
    child_ids: wp.array(dtype=int),
    anc_start: wp.array(dtype=int),
    anc_end: wp.array(dtype=int),
    anc_ids: wp.array(dtype=int),
    body_to_support: wp.array(dtype=int),
    axes: wp.array(dtype=wp.vec3),
    off_p: wp.array(dtype=wp.vec3),
    off_R: wp.array(dtype=wp.mat33),
    mass: wp.array(dtype=float),
    ipos: wp.array(dtype=wp.vec3),
    inertia: wp.array(dtype=wp.mat33),
    armature: wp.array(dtype=float),
    damping: wp.array(dtype=float),
    kp: wp.array(dtype=float),
    kd: wp.array(dtype=float),
    effort_lim: wp.array(dtype=float),
    default_q: wp.array(dtype=float),
    alpha: wp.array(dtype=float),
    gravity: wp.vec3,
    com_body_local: int,
    com_xi_start: int,
    wrist_left_local: int,
    wrist_right_local: int,
    payload_xi_start: int,
    dq0_xi_start: int,
    num_bodies: int,
    num_joints: int,
    dt: float,
    # Coalesced SSA scratch: (num_bodies, B)
    P: wp.array2d(dtype=wp.vec3),
    Rs: wp.array2d(dtype=wp.mat33),
    W: wp.array2d(dtype=wp.vec3),
    A_w: wp.array2d(dtype=wp.vec3),
    av: wp.array2d(dtype=wp.vec3),
    aw: wp.array2d(dtype=wp.vec3),
    F_self: wp.array2d(dtype=wp.vec3),
    N_self: wp.array2d(dtype=wp.vec3),
    M_self: wp.array2d(dtype=float),
    h_self: wp.array2d(dtype=wp.vec3),
    J_self: wp.array2d(dtype=wp.mat33),
    F_sub: wp.array2d(dtype=wp.vec3),
    N_sub: wp.array2d(dtype=wp.vec3),
    M_sub: wp.array2d(dtype=float),
    h_sub: wp.array2d(dtype=wp.vec3),
    J_sub: wp.array2d(dtype=wp.mat33),
    # Coalesced outputs: A_out (nv, nv, B), rhs_dt_out (nv, B)
    A_out: wp.array3d(dtype=float),
    rhs_dt_out: wp.array2d(dtype=float),
):
    tid = wp.tid()
    I3 = wp.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )
    z3 = wp.vec3(0.0, 0.0, 0.0)

    # ---- 1. Forward pass ----
    for i in range(num_bodies):
        par = parent[i]
        pi = p_root[tid]
        Ri = R_root[tid]
        wi = w_root[tid]
        avi = -gravity
        awi = z3
        axis_w = z3

        if par >= 0:
            j = joint_idx[i]
            Rp = Rs[par, tid]
            r_par = Rp * off_p[i]
            pi = P[par, tid] + r_par
            R_off = Rp * off_R[i]
            Ri = R_off * _axis_angle_to_mat(axes[i], q[tid, j])
            axis_w = R_off * axes[i]
            wp_vec = W[par, tid]
            qd_j = qd[tid, j]
            wi = wp_vec + axis_w * qd_j
            awi = aw[par, tid] + wp.cross(wp_vec, axis_w * qd_j)
            avi = (
                av[par, tid]
                + wp.cross(aw[par, tid], r_par)
                + wp.cross(wp_vec, wp.cross(wp_vec, r_par))
            )

        P[i, tid] = pi
        Rs[i, tid] = Ri
        W[i, tid] = wi
        A_w[i, tid] = axis_w
        av[i, tid] = avi
        aw[i, tid] = awi

        mi = mass[i]
        if payload_xi_start >= 0:
            if i == wrist_left_local:
                mi = mi + xi[tid, payload_xi_start]
            elif i == wrist_right_local:
                mi = mi + xi[tid, payload_xi_start + 1]

        ipos_i = ipos[i]
        if com_xi_start >= 0 and i == com_body_local:
            ipos_i = ipos_i + wp.vec3(
                xi[tid, com_xi_start],
                xi[tid, com_xi_start + 1],
                xi[tid, com_xi_start + 2],
            )
        rc_i = Ri * ipos_i
        I_w = Ri * inertia[i] * wp.transpose(Ri)

        ac_i = avi + wp.cross(awi, rc_i) + wp.cross(wi, wp.cross(wi, rc_i))
        fi = mi * ac_i
        tau_i = I_w * awi + wp.cross(wi, I_w * wi) + wp.cross(rc_i, fi)

        c_idx = body_to_support[i]
        if c_idx >= 0:
            F_self[i, tid] = ext_force[tid, c_idx] - fi
            N_self[i, tid] = ext_moment[tid, c_idx] - tau_i
        else:
            F_self[i, tid] = -fi
            N_self[i, tid] = -tau_i

        rc_sq = wp.dot(rc_i, rc_i)
        M_self[i, tid] = mi
        h_self[i, tid] = mi * rc_i
        J_self[i, tid] = I_w + mi * (rc_sq * I3 - _outer3(rc_i, rc_i))

    # ---- 2. Backward pass (SSA via CSR children list) ----
    for rev in range(num_bodies):
        i = num_bodies - 1 - rev
        f_acc = F_self[i, tid]
        n_acc = N_self[i, tid]
        m_acc = M_self[i, tid]
        h_acc = h_self[i, tid]
        J_acc = J_self[i, tid]
        pi = P[i, tid]

        cs = child_start[i]
        ce = child_end[i]
        for ck in range(cs, ce):
            c = child_ids[ck]
            d = P[c, tid] - pi
            fc = F_sub[c, tid]
            f_acc = f_acc + fc
            n_acc = n_acc + N_sub[c, tid] + wp.cross(d, fc)

            mc = M_sub[c, tid]
            hc = h_sub[c, tid]
            m_acc = m_acc + mc
            h_acc = h_acc + hc + mc * d

            d_dot_h = wp.dot(d, hc)
            d_sq = wp.dot(d, d)
            dh = _outer3(d, hc)
            dd = _outer3(d, d)
            J_acc = (
                J_acc
                + J_sub[c, tid]
                + (2.0 * d_dot_h + mc * d_sq) * I3
                - dh
                - wp.transpose(dh)
                - mc * dd
            )

        F_sub[i, tid] = f_acc
        N_sub[i, tid] = n_acc
        M_sub[i, tid] = m_acc
        h_sub[i, tid] = h_acc
        J_sub[i, tid] = J_acc

    # ---- 3. Base RHS & Base-Base 6x6 block ----
    f0 = F_sub[0, tid]
    n0 = N_sub[0, tid]
    rhs_dt_out[0, tid] = dt * (f0[0] + tau_res[tid, 0])
    rhs_dt_out[1, tid] = dt * (f0[1] + tau_res[tid, 1])
    rhs_dt_out[2, tid] = dt * (f0[2] + tau_res[tid, 2])
    rhs_dt_out[3, tid] = dt * (n0[0] + tau_res[tid, 3])
    rhs_dt_out[4, tid] = dt * (n0[1] + tau_res[tid, 4])
    rhs_dt_out[5, tid] = dt * (n0[2] + tau_res[tid, 5])

    m0 = M_sub[0, tid]
    h0s = _skew3(h_sub[0, tid])
    J0 = J_sub[0, tid]
    for r in range(3):
        for c in range(3):
            diag_v = 0.0
            if r == c:
                diag_v = m0 + 1.0e-5
            A_out[r, c, tid] = diag_v
            A_out[r, 3 + c, tid] = -h0s[r, c]
            A_out[3 + r, c, tid] = h0s[r, c]
            j_diag = 0.0
            if r == c:
                j_diag = 1.0e-5
            A_out[3 + r, 3 + c, tid] = J0[r, c] + j_diag

    # ---- 4. Joint blocks & joint RHS ----
    for i in range(1, num_bodies):
        j = joint_idx[i]
        col = 6 + j
        ai = A_w[i, tid]

        rhs_j = wp.dot(ai, N_sub[i, tid])
        dq0_j = xi[tid, dq0_xi_start + j]
        q_target = default_q[j] + dq0_j + alpha[j] * act[tid, j]
        tau_raw = kp[j] * (q_target - q[tid, j]) - kd[j] * qd[tid, j]
        elim = effort_lim[j]
        tau_act = wp.clamp(tau_raw, -elim, elim)
        tau_pass = -damping[j] * qd[tid, j]
        rhs_dt_out[col, tid] = dt * (rhs_j + tau_act + tau_pass + tau_res[tid, col])

        B_j = damping[j]
        if wp.abs(tau_raw) < elim:
            B_j = B_j + kd[j]

        P_mom = wp.cross(ai, h_sub[i, tid])
        L_mom = J_sub[i, tid] * ai
        A_out[col, col, tid] = wp.dot(ai, L_mom) + armature[j] + dt * B_j + 1.0e-5

        pi = P[i, tid]
        a_s = anc_start[i]
        a_e = anc_end[i]
        for ak in range(a_s, a_e):
            anc = anc_ids[ak]
            L_anc = L_mom + wp.cross(pi - P[anc, tid], P_mom)
            if anc == 0:
                A_out[0, col, tid] = P_mom[0]
                A_out[1, col, tid] = P_mom[1]
                A_out[2, col, tid] = P_mom[2]
                A_out[col, 0, tid] = P_mom[0]
                A_out[col, 1, tid] = P_mom[1]
                A_out[col, 2, tid] = P_mom[2]
                A_out[3, col, tid] = L_anc[0]
                A_out[4, col, tid] = L_anc[1]
                A_out[5, col, tid] = L_anc[2]
                A_out[col, 3, tid] = L_anc[0]
                A_out[col, 4, tid] = L_anc[1]
                A_out[col, 5, tid] = L_anc[2]
            else:
                row = 6 + joint_idx[anc]
                val = wp.dot(A_w[anc, tid], L_anc)
                A_out[row, col, tid] = val
                A_out[col, row, tid] = val


# ==============================================================================
# Kernel 3: Coalesced Cholesky Solve (A, L are (nv, nv, B); b, y, x are (nv, B))
# ==============================================================================


@wp.kernel
def cholesky_solve_fwd_kernel(
    A: wp.array3d(dtype=float),
    b: wp.array2d(dtype=float),
    nv: int,
    L: wp.array3d(dtype=float),
    y_tmp: wp.array2d(dtype=float),
    x_out: wp.array2d(dtype=float),
):
    tid = wp.tid()

    for i in range(nv):
        for j in range(i):
            s = A[i, j, tid]
            for k in range(j):
                s = s - L[i, k, tid] * L[j, k, tid]
            L[i, j, tid] = s / L[j, j, tid]
        s = A[i, i, tid]
        for k in range(i):
            lik = L[i, k, tid]
            s = s - lik * lik
        if s < 1.0e-10:
            s = 1.0e-10
        L[i, i, tid] = wp.sqrt(s)

    for i in range(nv):
        s = b[i, tid]
        for k in range(i):
            s = s - L[i, k, tid] * y_tmp[k, tid]
        y_tmp[i, tid] = s / L[i, i, tid]

    for rev in range(nv):
        i = nv - 1 - rev
        s = y_tmp[i, tid]
        for k in range(i + 1, nv):
            s = s - L[k, i, tid] * x_out[k, tid]
        x_out[i, tid] = s / L[i, i, tid]


@wp.kernel
def cholesky_solve_bwd_kernel(
    L: wp.array3d(dtype=float),
    x: wp.array2d(dtype=float),
    grad_x: wp.array2d(dtype=float),
    nv: int,
    y_tmp: wp.array2d(dtype=float),
    grad_b: wp.array2d(dtype=float),
    grad_A: wp.array3d(dtype=float),
):
    tid = wp.tid()

    for i in range(nv):
        s = grad_x[i, tid]
        for k in range(i):
            s = s - L[i, k, tid] * y_tmp[k, tid]
        y_tmp[i, tid] = s / L[i, i, tid]

    for rev in range(nv):
        i = nv - 1 - rev
        s = y_tmp[i, tid]
        for k in range(i + 1, nv):
            s = s - L[k, i, tid] * grad_b[k, tid]
        grad_b[i, tid] = s / L[i, i, tid]

    for i in range(nv):
        gbi = grad_b[i, tid]
        xi_v = x[i, tid]
        for j in range(nv):
            grad_A[i, j, tid] = -0.5 * (gbi * x[j, tid] + xi_v * grad_b[j, tid])


# ==============================================================================
# Kernel 4: Semi-implicit Euler state integration (dnu is coalesced (nv, B))
# ==============================================================================


@wp.kernel
def euler_integrate_kernel(
    p: wp.array(dtype=wp.vec3),
    R: wp.array(dtype=wp.mat33),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
    q: wp.array2d(dtype=float),
    qd: wp.array2d(dtype=float),
    dnu: wp.array2d(dtype=float),
    num_joints: int,
    dt: float,
    p1: wp.array(dtype=wp.vec3),
    R1: wp.array(dtype=wp.mat33),
    v1: wp.array(dtype=wp.vec3),
    w1: wp.array(dtype=wp.vec3),
    q1: wp.array2d(dtype=float),
    qd1: wp.array2d(dtype=float),
):
    tid = wp.tid()
    v_new = wp.vec3(
        wp.clamp(v[tid][0] + dnu[0, tid], -30.0, 30.0),
        wp.clamp(v[tid][1] + dnu[1, tid], -30.0, 30.0),
        wp.clamp(v[tid][2] + dnu[2, tid], -30.0, 30.0),
    )
    w_new = wp.vec3(
        wp.clamp(w[tid][0] + dnu[3, tid], -50.0, 50.0),
        wp.clamp(w[tid][1] + dnu[4, tid], -50.0, 50.0),
        wp.clamp(w[tid][2] + dnu[5, tid], -50.0, 50.0),
    )
    v1[tid] = v_new
    w1[tid] = w_new
    p1[tid] = p[tid] + dt * v_new
    R1[tid] = _so3_exp(dt * w_new) * R[tid]

    for j in range(num_joints):
        qd_new = wp.clamp(qd[tid, j] + dnu[6 + j, tid], -60.0, 60.0)
        qd1[tid, j] = qd_new
        q1[tid, j] = q[tid, j] + dt * qd_new


# ==============================================================================
# Reusable scratch workspace & static Warp model wrapper
# ==============================================================================


class _ScratchPool:
    """Reusable coalesced scratch tensors for a given batch size ``B``."""

    def __init__(self, B: int, nb: int, nv: int, dev: torch.device):
        f32 = torch.float32
        self.P = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.Rs = torch.empty((nb, B, 3, 3), dtype=f32, device=dev)
        self.V = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.W = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.A_w = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.av = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.aw = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.F_self = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.N_self = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.M_self = torch.empty((nb, B), dtype=f32, device=dev)
        self.h_self = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.J_self = torch.empty((nb, B, 3, 3), dtype=f32, device=dev)
        self.F_sub = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.N_sub = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.M_sub = torch.empty((nb, B), dtype=f32, device=dev)
        self.h_sub = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.J_sub = torch.empty((nb, B, 3, 3), dtype=f32, device=dev)

        self.gP = torch.empty_like(self.P)
        self.gRs = torch.empty_like(self.Rs)
        self.gV = torch.empty_like(self.V)
        self.gW = torch.empty_like(self.W)
        self.gA_w = torch.empty_like(self.A_w)
        self.gav = torch.empty_like(self.av)
        self.gaw = torch.empty_like(self.aw)
        self.gF_self = torch.empty_like(self.F_self)
        self.gN_self = torch.empty_like(self.N_self)
        self.gM_self = torch.empty_like(self.M_self)
        self.gh_self = torch.empty_like(self.h_self)
        self.gJ_self = torch.empty_like(self.J_self)
        self.gF_sub = torch.empty_like(self.F_sub)
        self.gN_sub = torch.empty_like(self.N_sub)
        self.gM_sub = torch.empty_like(self.M_sub)
        self.gh_sub = torch.empty_like(self.h_sub)
        self.gJ_sub = torch.empty_like(self.J_sub)

        self.A = torch.empty((nv, nv, B), dtype=f32, device=dev)
        self.grad_A = torch.empty((nv, nv, B), dtype=f32, device=dev)
        self.rhs_dt = torch.empty((nv, B), dtype=f32, device=dev)
        self.grad_rhs_dt = torch.empty((nv, B), dtype=f32, device=dev)
        self.y_tmp = torch.empty((nv, B), dtype=f32, device=dev)
        self.gdnu = torch.empty((nv, B), dtype=f32, device=dev)

    def zero_crba_grads(self) -> None:
        for t in (
            self.gP, self.gRs, self.gW, self.gA_w, self.gav, self.gaw,
            self.gF_self, self.gN_self, self.gM_self, self.gh_self, self.gJ_self,
            self.gF_sub, self.gN_sub, self.gM_sub, self.gh_sub, self.gJ_sub,
        ):
            t.zero_()


class WarpDynamicsModel:
    """Static Warp arrays + reusable scratch pool parsed from ``RigidBodyDynamics``."""

    def __init__(self, dyn):
        self.dyn = dyn
        self.nb = dyn.num_bodies
        self.J = dyn.J
        self.nv = dyn.nv
        self.num_support = dyn.num_support
        self.wp_device = wp.device_from_torch(torch.device(dyn.device))
        self._scratch: dict[int, _ScratchPool] = {}

        # Build CSR children & ancestor lists
        children: list[list[int]] = [[] for _ in range(self.nb)]
        for i in range(1, self.nb):
            children[dyn.parent[i]].append(i)
        c_start, c_end, c_ids = [], [], []
        for i in range(self.nb):
            c_start.append(len(c_ids))
            c_ids.extend(children[i])
            c_end.append(len(c_ids))

        a_start, a_end, a_ids = [], [], []
        for i in range(self.nb):
            a_start.append(len(a_ids))
            a_ids.extend(dyn.ancestors[i])
            a_end.append(len(a_ids))

        body_to_sup = [-1] * self.nb
        for c, loc in enumerate(dyn.support_idx):
            body_to_sup[loc] = c

        dev = self.wp_device
        self.parent = wp.array(np.array(dyn.parent, dtype=np.int32), dtype=int, device=dev)
        self.joint_idx = wp.array(np.array(dyn.joint_idx, dtype=np.int32), dtype=int, device=dev)
        self.child_start = wp.array(np.array(c_start, dtype=np.int32), dtype=int, device=dev)
        self.child_end = wp.array(np.array(c_end, dtype=np.int32), dtype=int, device=dev)
        self.child_ids = wp.array(np.array(c_ids if c_ids else [0], dtype=np.int32), dtype=int, device=dev)
        self.anc_start = wp.array(np.array(a_start, dtype=np.int32), dtype=int, device=dev)
        self.anc_end = wp.array(np.array(a_end, dtype=np.int32), dtype=int, device=dev)
        self.anc_ids = wp.array(np.array(a_ids if a_ids else [0], dtype=np.int32), dtype=int, device=dev)
        self.support_idx = wp.array(np.array(dyn.support_idx, dtype=np.int32), dtype=int, device=dev)
        self.body_to_support = wp.array(np.array(body_to_sup, dtype=np.int32), dtype=int, device=dev)

        self.axes = wp.from_torch(dyn.axes.contiguous(), dtype=wp.vec3, requires_grad=False)
        self.off_p = wp.from_torch(dyn.off_p.contiguous(), dtype=wp.vec3, requires_grad=False)
        self.off_R = wp.from_torch(dyn.off_R.contiguous(), dtype=wp.mat33, requires_grad=False)
        self.mass = wp.from_torch(dyn.mass.contiguous(), dtype=wp.float32, requires_grad=False)
        self.ipos = wp.from_torch(dyn.ipos.contiguous(), dtype=wp.vec3, requires_grad=False)
        self.inertia = wp.from_torch(dyn.inertia.contiguous(), dtype=wp.mat33, requires_grad=False)
        self.armature = wp.from_torch(dyn.armature.contiguous(), dtype=wp.float32, requires_grad=False)
        self.damping = wp.from_torch(dyn.damping.contiguous(), dtype=wp.float32, requires_grad=False)
        self.kp = wp.from_torch(dyn.kp.contiguous(), dtype=wp.float32, requires_grad=False)
        self.kd = wp.from_torch(dyn.kd.contiguous(), dtype=wp.float32, requires_grad=False)
        self.effort_lim = wp.from_torch(dyn.effort_lim.contiguous(), dtype=wp.float32, requires_grad=False)
        self.default_q = wp.from_torch(dyn.default_q.contiguous(), dtype=wp.float32, requires_grad=False)
        self.alpha = wp.from_torch(dyn.alpha.contiguous(), dtype=wp.float32, requires_grad=False)

        g_np = dyn.gravity.cpu().numpy()
        self.gravity = wp.vec3(float(g_np[0]), float(g_np[1]), float(g_np[2]))

        self.com_body_local = int(dyn.com_body_local)
        self.com_xi_start = int(dyn.xi_slices["com"].start) if "com" in dyn.xi_slices else -1
        if dyn.wrist_body_locals is not None and "payload" in dyn.xi_slices:
            self.wrist_left_local = int(dyn.wrist_body_locals[0])
            self.wrist_right_local = int(dyn.wrist_body_locals[1])
            self.payload_xi_start = int(dyn.xi_slices["payload"].start)
        else:
            self.wrist_left_local = -1
            self.wrist_right_local = -1
            self.payload_xi_start = -1
        self.dq0_xi_start = int(dyn.xi_slices["joint_offset"].start)

    def scratch(self, B: int, dev: torch.device) -> _ScratchPool:
        sc = self._scratch.get(B)
        if sc is None:
            sc = _ScratchPool(B, self.nb, self.nv, dev)
            self._scratch[B] = sc
        return sc


def _wp_v3(t: torch.Tensor):
    return wp.from_torch(t.detach().contiguous(), dtype=wp.vec3, requires_grad=False)


def _wp_m3(t: torch.Tensor):
    return wp.from_torch(t.detach().contiguous(), dtype=wp.mat33, requires_grad=False)


def _wp_f(t: torch.Tensor):
    return wp.from_torch(t.detach().contiguous(), dtype=wp.float32, requires_grad=False)


def _current_wp_stream(wp_dev, torch_dev):
    tc = torch.cuda.current_stream(torch_dev)
    ws = wp.get_stream(wp_dev)
    if ws.cuda_stream == tc.cuda_stream:
        return ws
    return wp.stream_from_torch(tc)


class _WarpSupportKinFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, wm: WarpDynamicsModel, p, R, v, w, q, qd):
        batch_shape = p.shape[:-1]
        B = int(p.numel() // 3)
        dev = p.device
        pf = p.reshape(B, 3).contiguous()
        Rf = R.reshape(B, 3, 3).contiguous()
        vf = v.reshape(B, 3).contiguous()
        wf = w.reshape(B, 3).contiguous()
        qf = q.reshape(B, wm.J).contiguous()
        qdf = qd.reshape(B, wm.J).contiguous()

        sc = wm.scratch(B, dev)
        out_p = torch.empty((B, wm.num_support, 3), dtype=torch.float32, device=dev)
        out_v = torch.empty((B, wm.num_support, 3), dtype=torch.float32, device=dev)

        stream = _current_wp_stream(wm.wp_device, dev)
        wp.launch(
            support_kinematics_kernel,
            dim=B,
            inputs=[
                _wp_v3(pf), _wp_m3(Rf), _wp_v3(vf), _wp_v3(wf), _wp_f(qf), _wp_f(qdf),
                wm.parent, wm.joint_idx, wm.axes, wm.off_p, wm.off_R, wm.support_idx,
                wm.nb, wm.num_support,
                _wp_v3(sc.P), _wp_m3(sc.Rs), _wp_v3(sc.V), _wp_v3(sc.W),
            ],
            outputs=[_wp_v3(out_p), _wp_v3(out_v)],
            stream=stream,
            device=wm.wp_device,
        )
        ctx.wm = wm
        ctx.batch_shape = batch_shape
        ctx.save_for_backward(pf, Rf, vf, wf, qf, qdf)
        return out_p.reshape(*batch_shape, wm.num_support, 3), out_v.reshape(*batch_shape, wm.num_support, 3)

    @staticmethod
    def backward(ctx, grad_out_p, grad_out_v):
        wm = ctx.wm
        batch_shape = ctx.batch_shape
        pf, Rf, vf, wf, qf, qdf = ctx.saved_tensors
        B = pf.shape[0]
        dev = pf.device
        sc = wm.scratch(B, dev)

        gp = torch.zeros_like(pf)
        gR = torch.zeros_like(Rf)
        gv = torch.zeros_like(vf)
        gw = torch.zeros_like(wf)
        gq = torch.zeros_like(qf)
        gqd = torch.zeros_like(qdf)
        sc.gP.zero_(), sc.gRs.zero_(), sc.gV.zero_(), sc.gW.zero_()
        gop = grad_out_p.reshape(B, wm.num_support, 3).contiguous() if grad_out_p is not None else torch.zeros((B, wm.num_support, 3), device=dev)
        gov = grad_out_v.reshape(B, wm.num_support, 3).contiguous() if grad_out_v is not None else torch.zeros((B, wm.num_support, 3), device=dev)
        out_p_d = torch.empty_like(gop)
        out_v_d = torch.empty_like(gov)

        stream = _current_wp_stream(wm.wp_device, dev)
        fwd_in = [
            _wp_v3(pf), _wp_m3(Rf), _wp_v3(vf), _wp_v3(wf), _wp_f(qf), _wp_f(qdf),
            wm.parent, wm.joint_idx, wm.axes, wm.off_p, wm.off_R, wm.support_idx,
            wm.nb, wm.num_support,
            _wp_v3(sc.P), _wp_m3(sc.Rs), _wp_v3(sc.V), _wp_v3(sc.W),
        ]
        # Recompute forward scratch into shared pool
        wp.launch(
            support_kinematics_kernel,
            dim=B,
            inputs=fwd_in,
            outputs=[_wp_v3(out_p_d), _wp_v3(out_v_d)],
            stream=stream,
            device=wm.wp_device,
        )
        wp.launch(
            support_kinematics_kernel,
            dim=B,
            inputs=fwd_in,
            outputs=[_wp_v3(out_p_d), _wp_v3(out_v_d)],
            adj_inputs=[
                _wp_v3(gp), _wp_m3(gR), _wp_v3(gv), _wp_v3(gw), _wp_f(gq), _wp_f(gqd),
                None, None, None, None, None, None,
                0, 0,
                _wp_v3(sc.gP), _wp_m3(sc.gRs), _wp_v3(sc.gV), _wp_v3(sc.gW),
            ],
            adj_outputs=[_wp_v3(gop), _wp_v3(gov)],
            adjoint=True,
            stream=stream,
            device=wm.wp_device,
        )
        return (
            None,
            gp.reshape(*batch_shape, 3),
            gR.reshape(*batch_shape, 3, 3),
            gv.reshape(*batch_shape, 3),
            gw.reshape(*batch_shape, 3),
            gq.reshape(*batch_shape, wm.J),
            gqd.reshape(*batch_shape, wm.J),
        )


class _WarpSubstepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, wm: WarpDynamicsModel, dt: float, p, R, v, w, q, qd, act, xi, ext_f, ext_n, tau_res):
        batch_shape = p.shape[:-1]
        B = int(p.numel() // 3)
        dev = p.device
        nb, J, nv, C = wm.nb, wm.J, wm.nv, wm.num_support
        sc = wm.scratch(B, dev)

        pf = p.reshape(B, 3).contiguous()
        Rf = R.reshape(B, 3, 3).contiguous()
        vf = v.reshape(B, 3).contiguous()
        wf = w.reshape(B, 3).contiguous()
        qf = q.reshape(B, J).contiguous()
        qdf = qd.reshape(B, J).contiguous()
        actf = act.reshape(B, J).contiguous()
        xif = xi.reshape(B, -1).contiguous()
        ef = ext_f.reshape(B, C, 3).contiguous()
        en = ext_n.reshape(B, C, 3).contiguous()
        tr = tau_res.reshape(B, nv).contiguous()

        sc.A.zero_()
        stream = _current_wp_stream(wm.wp_device, dev)
        wp.launch(
            crba_rnea_kernel,
            dim=B,
            inputs=[
                _wp_v3(pf), _wp_m3(Rf), _wp_v3(vf), _wp_v3(wf), _wp_f(qf), _wp_f(qdf),
                _wp_f(actf), _wp_f(xif), _wp_v3(ef), _wp_v3(en), _wp_f(tr),
                wm.parent, wm.joint_idx, wm.child_start, wm.child_end, wm.child_ids,
                wm.anc_start, wm.anc_end, wm.anc_ids, wm.body_to_support,
                wm.axes, wm.off_p, wm.off_R, wm.mass, wm.ipos, wm.inertia,
                wm.armature, wm.damping, wm.kp, wm.kd, wm.effort_lim, wm.default_q, wm.alpha,
                wm.gravity, wm.com_body_local, wm.com_xi_start,
                wm.wrist_left_local, wm.wrist_right_local, wm.payload_xi_start, wm.dq0_xi_start,
                nb, J, float(dt),
                _wp_v3(sc.P), _wp_m3(sc.Rs), _wp_v3(sc.W), _wp_v3(sc.A_w), _wp_v3(sc.av), _wp_v3(sc.aw),
                _wp_v3(sc.F_self), _wp_v3(sc.N_self), _wp_f(sc.M_self), _wp_v3(sc.h_self), _wp_m3(sc.J_self),
                _wp_v3(sc.F_sub), _wp_v3(sc.N_sub), _wp_f(sc.M_sub), _wp_v3(sc.h_sub), _wp_m3(sc.J_sub),
            ],
            outputs=[_wp_f(sc.A), _wp_f(sc.rhs_dt)],
            stream=stream,
            device=wm.wp_device,
        )

        # Cholesky solve A dnu = rhs_dt (coalesced (nv, nv, B) & (nv, B))
        L = torch.zeros((nv, nv, B), dtype=torch.float32, device=dev)
        dnu = torch.empty((nv, B), dtype=torch.float32, device=dev)
        wp.launch(
            cholesky_solve_fwd_kernel,
            dim=B,
            inputs=[_wp_f(sc.A), _wp_f(sc.rhs_dt), nv],
            outputs=[_wp_f(L), _wp_f(sc.y_tmp), _wp_f(dnu)],
            stream=stream,
            device=wm.wp_device,
        )

        p1 = torch.empty_like(pf)
        R1 = torch.empty_like(Rf)
        v1 = torch.empty_like(vf)
        w1 = torch.empty_like(wf)
        q1 = torch.empty_like(qf)
        qd1 = torch.empty_like(qdf)
        wp.launch(
            euler_integrate_kernel,
            dim=B,
            inputs=[_wp_v3(pf), _wp_m3(Rf), _wp_v3(vf), _wp_v3(wf), _wp_f(qf), _wp_f(qdf), _wp_f(dnu), J, float(dt)],
            outputs=[_wp_v3(p1), _wp_m3(R1), _wp_v3(v1), _wp_v3(w1), _wp_f(q1), _wp_f(qd1)],
            stream=stream,
            device=wm.wp_device,
        )

        ctx.wm = wm
        ctx.dt = float(dt)
        ctx.batch_shape = batch_shape
        ctx.save_for_backward(pf, Rf, vf, wf, qf, qdf, actf, xif, ef, en, tr, L, dnu)
        return (
            p1.reshape(*batch_shape, 3),
            R1.reshape(*batch_shape, 3, 3),
            v1.reshape(*batch_shape, 3),
            w1.reshape(*batch_shape, 3),
            q1.reshape(*batch_shape, J),
            qd1.reshape(*batch_shape, J),
        )

    @staticmethod
    def backward(ctx, gp1, gR1, gv1, gw1, gq1, gqd1):
        wm = ctx.wm
        dt = ctx.dt
        batch_shape = ctx.batch_shape
        pf, Rf, vf, wf, qf, qdf, actf, xif, ef, en, tr, L, dnu = ctx.saved_tensors
        B = pf.shape[0]
        dev = pf.device
        nb, J, nv = wm.nb, wm.J, wm.nv
        sc = wm.scratch(B, dev)

        stream = _current_wp_stream(wm.wp_device, dev)

        # 1. Adjoint of Euler integration
        gp = torch.zeros_like(pf)
        gR = torch.zeros_like(Rf)
        gv = torch.zeros_like(vf)
        gw = torch.zeros_like(wf)
        gq = torch.zeros_like(qf)
        gqd = torch.zeros_like(qdf)
        sc.gdnu.zero_()

        gp1_f = gp1.reshape(B, 3).contiguous() if gp1 is not None else torch.zeros_like(pf)
        gR1_f = gR1.reshape(B, 3, 3).contiguous() if gR1 is not None else torch.zeros_like(Rf)
        gv1_f = gv1.reshape(B, 3).contiguous() if gv1 is not None else torch.zeros_like(vf)
        gw1_f = gw1.reshape(B, 3).contiguous() if gw1 is not None else torch.zeros_like(wf)
        gq1_f = gq1.reshape(B, J).contiguous() if gq1 is not None else torch.zeros_like(qf)
        gqd1_f = gqd1.reshape(B, J).contiguous() if gqd1 is not None else torch.zeros_like(qdf)

        p1_d = torch.empty_like(pf)
        R1_d = torch.empty_like(Rf)
        v1_d = torch.empty_like(vf)
        w1_d = torch.empty_like(wf)
        q1_d = torch.empty_like(qf)
        qd1_d = torch.empty_like(qdf)

        wp.launch(
            euler_integrate_kernel,
            dim=B,
            inputs=[_wp_v3(pf), _wp_m3(Rf), _wp_v3(vf), _wp_v3(wf), _wp_f(qf), _wp_f(qdf), _wp_f(dnu), J, dt],
            outputs=[_wp_v3(p1_d), _wp_m3(R1_d), _wp_v3(v1_d), _wp_v3(w1_d), _wp_f(q1_d), _wp_f(qd1_d)],
            adj_inputs=[_wp_v3(gp), _wp_m3(gR), _wp_v3(gv), _wp_v3(gw), _wp_f(gq), _wp_f(gqd), _wp_f(sc.gdnu), 0, 0.0],
            adj_outputs=[_wp_v3(gp1_f), _wp_m3(gR1_f), _wp_v3(gv1_f), _wp_v3(gw1_f), _wp_f(gq1_f), _wp_f(gqd1_f)],
            adjoint=True,
            stream=stream,
            device=wm.wp_device,
        )

        # 2. Closed-form adjoint of Cholesky solve (coalesced)
        wp.launch(
            cholesky_solve_bwd_kernel,
            dim=B,
            inputs=[_wp_f(L), _wp_f(dnu), _wp_f(sc.gdnu), nv],
            outputs=[_wp_f(sc.y_tmp), _wp_f(sc.grad_rhs_dt), _wp_f(sc.grad_A)],
            stream=stream,
            device=wm.wp_device,
        )

        # 3. Recompute SSA scratch into shared pool & run Warp reverse-mode autodiff on crba_rnea_kernel
        sc.A.zero_()
        sc.zero_crba_grads()
        gact = torch.zeros_like(actf)
        gxi = torch.zeros_like(xif)
        gef = torch.zeros_like(ef)
        gen = torch.zeros_like(en)
        gtr = torch.zeros_like(tr)

        crba_inputs = [
            _wp_v3(pf), _wp_m3(Rf), _wp_v3(vf), _wp_v3(wf), _wp_f(qf), _wp_f(qdf),
            _wp_f(actf), _wp_f(xif), _wp_v3(ef), _wp_v3(en), _wp_f(tr),
            wm.parent, wm.joint_idx, wm.child_start, wm.child_end, wm.child_ids,
            wm.anc_start, wm.anc_end, wm.anc_ids, wm.body_to_support,
            wm.axes, wm.off_p, wm.off_R, wm.mass, wm.ipos, wm.inertia,
            wm.armature, wm.damping, wm.kp, wm.kd, wm.effort_lim, wm.default_q, wm.alpha,
            wm.gravity, wm.com_body_local, wm.com_xi_start,
            wm.wrist_left_local, wm.wrist_right_local, wm.payload_xi_start, wm.dq0_xi_start,
            nb, J, dt,
            _wp_v3(sc.P), _wp_m3(sc.Rs), _wp_v3(sc.W), _wp_v3(sc.A_w), _wp_v3(sc.av), _wp_v3(sc.aw),
            _wp_v3(sc.F_self), _wp_v3(sc.N_self), _wp_f(sc.M_self), _wp_v3(sc.h_self), _wp_m3(sc.J_self),
            _wp_v3(sc.F_sub), _wp_v3(sc.N_sub), _wp_f(sc.M_sub), _wp_v3(sc.h_sub), _wp_m3(sc.J_sub),
        ]
        wp.launch(
            crba_rnea_kernel,
            dim=B,
            inputs=crba_inputs,
            outputs=[_wp_f(sc.A), _wp_f(sc.rhs_dt)],
            stream=stream,
            device=wm.wp_device,
        )
        wp.launch(
            crba_rnea_kernel,
            dim=B,
            inputs=crba_inputs,
            outputs=[_wp_f(sc.A), _wp_f(sc.rhs_dt)],
            adj_inputs=[
                _wp_v3(gp), _wp_m3(gR), _wp_v3(gv), _wp_v3(gw), _wp_f(gq), _wp_f(gqd),
                _wp_f(gact), _wp_f(gxi), _wp_v3(gef), _wp_v3(gen), _wp_f(gtr),
                None, None, None, None, None,
                None, None, None, None,
                None, None, None, None, None, None,
                None, None, None, None, None, None, None,
                wp.vec3(0.0, 0.0, 0.0), 0, 0,
                0, 0, 0, 0,
                0, 0, 0.0,
                _wp_v3(sc.gP), _wp_m3(sc.gRs), _wp_v3(sc.gW), _wp_v3(sc.gA_w), _wp_v3(sc.gav), _wp_v3(sc.gaw),
                _wp_v3(sc.gF_self), _wp_v3(sc.gN_self), _wp_f(sc.gM_self), _wp_v3(sc.gh_self), _wp_m3(sc.gJ_self),
                _wp_v3(sc.gF_sub), _wp_v3(sc.gN_sub), _wp_f(sc.gM_sub), _wp_v3(sc.gh_sub), _wp_m3(sc.gJ_sub),
            ],
            adj_outputs=[_wp_f(sc.grad_A), _wp_f(sc.grad_rhs_dt)],
            adjoint=True,
            stream=stream,
            device=wm.wp_device,
        )

        return (
            None,
            None,
            gp.reshape(*batch_shape, 3),
            gR.reshape(*batch_shape, 3, 3),
            gv.reshape(*batch_shape, 3),
            gw.reshape(*batch_shape, 3),
            gq.reshape(*batch_shape, J),
            gqd.reshape(*batch_shape, J),
            gact.reshape(*batch_shape, J),
            gxi.reshape(*batch_shape, -1),
            gef.reshape(*batch_shape, wm.num_support, 3),
            gen.reshape(*batch_shape, wm.num_support, 3),
            gtr.reshape(*batch_shape, nv),
        )


def warp_support_kinematics(wm: WarpDynamicsModel, S):
    p, R, v, w, q, qd = S
    return _WarpSupportKinFn.apply(wm, p, R, v, w, q, qd)


def warp_substep(wm: WarpDynamicsModel, S, a, xi, ext_force, ext_moment, tau_res, dt: float):
    p, R, v, w, q, qd = S
    return _WarpSubstepFn.apply(wm, dt, p, R, v, w, q, qd, a, xi, ext_force, ext_moment, tau_res)
