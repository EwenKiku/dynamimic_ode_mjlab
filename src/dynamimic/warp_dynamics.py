"""High-performance NVIDIA Warp CUDA kernels for differentiable rigid-body forward dynamics.

Key optimizations for high-SM GPUs (e.g., RTX 5090):
1. Tiled shared-memory Cholesky factorization & solve (``wp.tile_cholesky_inplace`` /
   ``wp.tile_cholesky_solve``) launched with ``gridDim = B`` (one thread-block per sample)
   so all SMs are saturated and the ``nv x nv`` factor stays in shared memory.
2. Rank-2 analytical Cholesky adjoint: ``grad_A = -0.5 * (gb * dnu^T + dnu * gb^T)`` is
   evaluated on the fly inside ``crba_rnea_bwd_kernel`` without ever allocating, writing,
   or reading a dense ``(B, nv, nv)`` gradient matrix.
3. Hand-written, atomic-free analytical backward kernels (``enable_backward=False``) for
   CRBA/RNEA, support kinematics, and semi-implicit Euler integration, launched with
   ``block_dim=32`` (1 warp/block) to maximize SM concurrency and eliminate Warp AD's
   hundreds of global ``atomicAdd``s, register spills, and per-substep ``.zero_()`` calls.
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp

wp.set_module_options({"enable_backward": False})


# ==============================================================================
# Warp math helpers & analytical VJP primitives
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
def _axis_angle_grad(axis: wp.vec3, angle: float, gR: wp.mat33) -> float:
    """Scalar gradient dL/d(angle) = <gR, d(_axis_angle_to_mat)/d(angle)>."""
    c = wp.cos(angle)
    s = wp.sin(angle)
    x = axis[0]
    y = axis[1]
    z = axis[2]
    # dc = -s, ds = c, dC = s
    return (
        gR[0, 0] * (-s + x * x * s)
        + gR[0, 1] * (x * y * s - z * c)
        + gR[0, 2] * (x * z * s + y * c)
        + gR[1, 0] * (y * x * s + z * c)
        + gR[1, 1] * (-s + y * y * s)
        + gR[1, 2] * (y * z * s - x * c)
        + gR[2, 0] * (z * x * s - y * c)
        + gR[2, 1] * (z * y * s + x * c)
        + gR[2, 2] * (-s + z * z * s)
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
def _frob_dot(A: wp.mat33, B: wp.mat33) -> float:
    return (
        A[0, 0] * B[0, 0] + A[0, 1] * B[0, 1] + A[0, 2] * B[0, 2]
        + A[1, 0] * B[1, 0] + A[1, 1] * B[1, 1] + A[1, 2] * B[1, 2]
        + A[2, 0] * B[2, 0] + A[2, 1] * B[2, 1] + A[2, 2] * B[2, 2]
    )


@wp.func
def _so3_exp_vjp(v: wp.vec3, gE: wp.mat33) -> wp.vec3:
    """Analytical VJP of ``_so3_exp(v)`` given upstream ``gE = dL/dE``."""
    t2 = wp.dot(v, v)
    a = 1.0 - t2 / 6.0
    b = 0.5 - t2 / 24.0
    da_dt2 = -1.0 / 6.0
    db_dt2 = -1.0 / 24.0
    if t2 >= 1.0e-8:
        t2e = t2 + 1.0e-12
        t = wp.sqrt(t2e)
        s = wp.sin(t)
        c = wp.cos(t)
        a = s / t
        b = (1.0 - c) / t2e
        da_dt2 = (c - a) / (2.0 * t2e)
        db_dt2 = (0.5 * a - b) / t2e

    x = v[0]
    y = v[1]
    z = v[2]
    K = wp.mat33(
        0.0, -z, y,
        z, 0.0, -x,
        -y, x, 0.0,
    )
    K2 = K * K
    ga = _frob_dot(gE, K)
    gb = _frob_dot(gE, K2)
    gt2 = ga * da_dt2 + gb * db_dt2
    # K^T = -K => d<gE, K*K>/dK = gE*K^T + K^T*gE = -(gE*K + K*gE)
    gK = a * gE - b * (gE * K + K * gE)
    g_skew = wp.vec3(
        gK[2, 1] - gK[1, 2],
        gK[0, 2] - gK[2, 0],
        gK[1, 0] - gK[0, 1],
    )
    return 2.0 * gt2 * v + g_skew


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
# Kernel 1: Support-link forward kinematics + atomic-free analytical backward
# ==============================================================================


@wp.kernel(enable_backward=False)
def support_kinematics_fwd_kernel(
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
    # Coalesced scratch: (num_bodies, B)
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


@wp.kernel(enable_backward=False)
def support_kinematics_bwd_kernel(
    q: wp.array2d(dtype=float),
    qd: wp.array2d(dtype=float),
    grad_out_p: wp.array2d(dtype=wp.vec3),
    grad_out_v: wp.array2d(dtype=wp.vec3),
    parent: wp.array(dtype=int),
    joint_idx: wp.array(dtype=int),
    axes: wp.array(dtype=wp.vec3),
    off_p: wp.array(dtype=wp.vec3),
    off_R: wp.array(dtype=wp.mat33),
    support_idx: wp.array(dtype=int),
    num_bodies: int,
    num_support: int,
    # Saved forward state: (num_bodies, B)
    Rs: wp.array2d(dtype=wp.mat33),
    W: wp.array2d(dtype=wp.vec3),
    # Coalesced scratch: (num_bodies, B)
    gP: wp.array2d(dtype=wp.vec3),
    gRs: wp.array2d(dtype=wp.mat33),
    gV: wp.array2d(dtype=wp.vec3),
    gW: wp.array2d(dtype=wp.vec3),
    # Gradient outputs
    gp: wp.array(dtype=wp.vec3),
    gR: wp.array(dtype=wp.mat33),
    gv: wp.array(dtype=wp.vec3),
    gw: wp.array(dtype=wp.vec3),
    gq: wp.array2d(dtype=float),
    gqd: wp.array2d(dtype=float),
):
    tid = wp.tid()
    z3 = wp.vec3(0.0, 0.0, 0.0)
    zM = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # 1. Zero per-body adjoints in-place (Rs, W are already saved from forward!)
    for i in range(num_bodies):
        gP[i, tid] = z3
        gRs[i, tid] = zM
        gV[i, tid] = z3
        gW[i, tid] = z3

    # 2. Seed support-link gradients (each support_idx[c] is distinct)
    for c in range(num_support):
        bi = support_idx[c]
        gP[bi, tid] = grad_out_p[tid, c]
        gV[bi, tid] = grad_out_v[tid, c]

    # 3. Reverse tree pass (atomic-free: thread tid owns column [:, tid])
    for rev in range(num_bodies - 1):
        i = num_bodies - 1 - rev
        par = parent[i]
        j = joint_idx[i]

        gpi = gP[i, tid]
        gRi = gRs[i, tid]
        gvi = gV[i, tid]
        gwi = gW[i, tid]

        Rp = Rs[par, tid]
        wp_vec = W[par, tid]
        r_par = Rp * off_p[i]
        R_off = Rp * off_R[i]
        ax_i = axes[i]
        qj = q[tid, j]
        qdj = qd[tid, j]
        Rj = _axis_angle_to_mat(ax_i, qj)
        axis_w = R_off * ax_i

        # vi = V[par] + cross(wp_vec, r_par); pi = P[par] + r_par
        gV[par, tid] = gV[par, tid] + gvi
        gP[par, tid] = gP[par, tid] + gpi
        g_rpar = gpi + wp.cross(gvi, wp_vec)
        g_wp = gwi + wp.cross(r_par, gvi)
        gW[par, tid] = gW[par, tid] + g_wp

        # wi = wp_vec + axis_w * qdj
        g_axis_w = gwi * qdj
        gqd[tid, j] = wp.dot(gwi, axis_w)

        # Ri = R_off * Rj; axis_w = R_off * ax_i
        g_Roff = gRi * wp.transpose(Rj) + _outer3(g_axis_w, ax_i)
        g_Rj = wp.transpose(R_off) * gRi
        gq[tid, j] = _axis_angle_grad(ax_i, qj, g_Rj)

        # R_off = Rp * off_R[i]; r_par = Rp * off_p[i]
        gRs[par, tid] = gRs[par, tid] + g_Roff * wp.transpose(off_R[i]) + _outer3(g_rpar, off_p[i])

    gp[tid] = gP[0, tid]
    gR[tid] = gRs[0, tid]
    gv[tid] = gV[0, tid]
    gw[tid] = gW[0, tid]


# ==============================================================================
# Kernel 2: CRBA + RNEA + Contact Wrench + PD + Implicit Damping (Forward,
#           Cache-only recompute, and atomic-free Analytical Backward)
# ==============================================================================


@wp.kernel(enable_backward=False)
def crba_rnea_fwd_kernel(
    p_root: wp.array(dtype=wp.vec3),
    R_root: wp.array(dtype=wp.mat33),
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
    anc_start: wp.array(dtype=int),
    anc_end: wp.array(dtype=int),
    anc_ids: wp.array(dtype=int),
    body_to_support: wp.array(dtype=int),
    body_mass_xi: wp.array(dtype=int),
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
    kp_xi_start: int,
    kd_xi_start: int,
    armature_xi_start: int,
    damping_xi_start: int,
    num_bodies: int,
    dt: float,
    # Coalesced scratch: (num_bodies, B)
    P: wp.array2d(dtype=wp.vec3),
    Rs: wp.array2d(dtype=wp.mat33),
    W: wp.array2d(dtype=wp.vec3),
    A_w: wp.array2d(dtype=wp.vec3),
    av: wp.array2d(dtype=wp.vec3),
    aw: wp.array2d(dtype=wp.vec3),
    F_sub: wp.array2d(dtype=wp.vec3),
    N_sub: wp.array2d(dtype=wp.vec3),
    M_sub: wp.array2d(dtype=float),
    h_sub: wp.array2d(dtype=wp.vec3),
    J_sub: wp.array2d(dtype=wp.mat33),
    # Row-major per-sample outputs for tiled Cholesky: A_out (B, nv, nv), rhs_dt_out (B, nv)
    A_out: wp.array3d(dtype=float),
    rhs_dt_out: wp.array2d(dtype=float),
):
    tid = wp.tid()
    I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    z3 = wp.vec3(0.0, 0.0, 0.0)

    # ---- 1. Forward pass: kinematics, RNEA inertial wrenches, self spatial inertias ----
    # Dynamics depend only on relative link offsets (P[i] - P[par]), so anchor P[0] = 0
    # to avoid floating-point cancellation in root position gradients.
    for i in range(num_bodies):
        par = parent[i]
        pi = z3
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

        ms_idx = body_mass_xi[i]
        m_scale = 1.0
        if ms_idx >= 0:
            m_scale = xi[tid, ms_idx]
        mi = mass[i] * m_scale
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
        I_w = (Ri * (m_scale * inertia[i])) * wp.transpose(Ri)

        ac_i = avi + wp.cross(awi, rc_i) + wp.cross(wi, wp.cross(wi, rc_i))
        fi = mi * ac_i
        tau_i = I_w * awi + wp.cross(wi, I_w * wi) + wp.cross(rc_i, fi)

        c_idx = body_to_support[i]
        if c_idx >= 0:
            F_sub[i, tid] = ext_force[tid, c_idx] - fi
            N_sub[i, tid] = ext_moment[tid, c_idx] - tau_i
        else:
            F_sub[i, tid] = -fi
            N_sub[i, tid] = -tau_i

        rc_sq = wp.dot(rc_i, rc_i)
        M_sub[i, tid] = mi
        h_sub[i, tid] = mi * rc_i
        J_sub[i, tid] = I_w + mi * (rc_sq * I3 - _outer3(rc_i, rc_i))

    # ---- 2. Backward tree pass (in-place accumulation directly into parent) ----
    for rev in range(num_bodies - 1):
        i = num_bodies - 1 - rev
        par = parent[i]
        d = P[i, tid] - P[par, tid]
        fc = F_sub[i, tid]
        F_sub[par, tid] = F_sub[par, tid] + fc
        N_sub[par, tid] = N_sub[par, tid] + N_sub[i, tid] + wp.cross(d, fc)

        mc = M_sub[i, tid]
        hc = h_sub[i, tid]
        M_sub[par, tid] = M_sub[par, tid] + mc
        h_sub[par, tid] = h_sub[par, tid] + hc + mc * d

        d_dot_h = wp.dot(d, hc)
        d_sq = wp.dot(d, d)
        dh = _outer3(d, hc)
        dd = _outer3(d, d)
        J_sub[par, tid] = (
            J_sub[par, tid]
            + J_sub[i, tid]
            + (2.0 * d_dot_h + mc * d_sq) * I3
            - dh
            - wp.transpose(dh)
            - mc * dd
        )

    # ---- 3. Base RHS & Base-Base 6x6 block (lower triangle + diagonal for fill_mode="lower") ----
    f0 = F_sub[0, tid]
    n0 = N_sub[0, tid]
    rhs_dt_out[tid, 0] = dt * (f0[0] + tau_res[tid, 0])
    rhs_dt_out[tid, 1] = dt * (f0[1] + tau_res[tid, 1])
    rhs_dt_out[tid, 2] = dt * (f0[2] + tau_res[tid, 2])
    rhs_dt_out[tid, 3] = dt * (n0[0] + tau_res[tid, 3])
    rhs_dt_out[tid, 4] = dt * (n0[1] + tau_res[tid, 4])
    rhs_dt_out[tid, 5] = dt * (n0[2] + tau_res[tid, 5])

    m0 = M_sub[0, tid] + 1.0e-5
    h0s = _skew3(h_sub[0, tid])
    J0 = J_sub[0, tid]
    A_out[tid, 0, 0] = m0
    A_out[tid, 1, 1] = m0
    A_out[tid, 2, 2] = m0
    for r in range(3):
        for c in range(3):
            A_out[tid, 3 + r, c] = h0s[r, c]
            A_out[tid, r, 3 + c] = -h0s[r, c]
            A_out[tid, 3 + r, 3 + c] = J0[r, c] + (1.0e-5 if r == c else 0.0)

    # ---- 4. Joint blocks & joint RHS ----
    for i in range(1, num_bodies):
        j = joint_idx[i]
        col = 6 + j
        ai = A_w[i, tid]

        rhs_j = wp.dot(ai, N_sub[i, tid])
        dq0_j = xi[tid, dq0_xi_start + j]
        kp_j = kp[j]
        if kp_xi_start >= 0:
            kp_j = kp_j * xi[tid, kp_xi_start + j]
        kd_j = kd[j]
        if kd_xi_start >= 0:
            kd_j = kd_j * xi[tid, kd_xi_start + j]
        damp_j = damping[j]
        if damping_xi_start >= 0:
            damp_j = damp_j * xi[tid, damping_xi_start + j]
        arm_j = armature[j]
        if armature_xi_start >= 0:
            arm_j = arm_j * xi[tid, armature_xi_start + j]

        q_target = default_q[j] + dq0_j + alpha[j] * act[tid, j]
        tau_raw = kp_j * (q_target - q[tid, j]) - kd_j * qd[tid, j]
        elim = effort_lim[j]
        tau_act = wp.clamp(tau_raw, -elim, elim)
        tau_pass = -damp_j * qd[tid, j]
        rhs_dt_out[tid, col] = dt * (rhs_j + tau_act + tau_pass + tau_res[tid, col])

        B_j = damp_j
        if wp.abs(tau_raw) < elim:
            B_j = B_j + kd_j

        P_mom = wp.cross(ai, h_sub[i, tid])
        L_mom = J_sub[i, tid] * ai
        A_out[tid, col, col] = wp.dot(ai, L_mom) + arm_j + dt * B_j + 1.0e-5

        pi = P[i, tid]
        a_s = anc_start[i]
        a_e = anc_end[i]
        for ak in range(a_s, a_e):
            anc = anc_ids[ak]
            L_anc = L_mom + wp.cross(pi - P[anc, tid], P_mom)
            if anc == 0:
                # Only lower triangle (col >= 6 > 0..5) is needed by Cholesky fill_mode="lower",
                # write lower triangle directly (and upper for completeness if needed -> lower suffices!)
                A_out[tid, col, 0] = P_mom[0]
                A_out[tid, col, 1] = P_mom[1]
                A_out[tid, col, 2] = P_mom[2]
                A_out[tid, col, 3] = L_anc[0]
                A_out[tid, col, 4] = L_anc[1]
                A_out[tid, col, 5] = L_anc[2]
            else:
                row = 6 + joint_idx[anc]
                val = wp.dot(A_w[anc, tid], L_anc)
                if col > row:
                    A_out[tid, col, row] = val
                else:
                    A_out[tid, row, col] = val


@wp.kernel(enable_backward=False)
def crba_rnea_bwd_kernel(
    q: wp.array2d(dtype=float),
    qd: wp.array2d(dtype=float),
    act: wp.array2d(dtype=float),
    xi: wp.array2d(dtype=float),
    gb: wp.array2d(dtype=float),   # (B, nv) = grad_rhs_dt
    dnu: wp.array2d(dtype=float),  # (B, nv) = solution x
    parent: wp.array(dtype=int),
    joint_idx: wp.array(dtype=int),
    anc_start: wp.array(dtype=int),
    anc_end: wp.array(dtype=int),
    anc_ids: wp.array(dtype=int),
    body_to_support: wp.array(dtype=int),
    body_mass_xi: wp.array(dtype=int),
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
    com_body_local: int,
    com_xi_start: int,
    wrist_left_local: int,
    wrist_right_local: int,
    payload_xi_start: int,
    dq0_xi_start: int,
    kp_xi_start: int,
    kd_xi_start: int,
    armature_xi_start: int,
    damping_xi_start: int,
    num_bodies: int,
    dt: float,
    # Forward cached scratch: (num_bodies, B)
    P: wp.array2d(dtype=wp.vec3),
    Rs: wp.array2d(dtype=wp.mat33),
    W: wp.array2d(dtype=wp.vec3),
    A_w: wp.array2d(dtype=wp.vec3),
    av: wp.array2d(dtype=wp.vec3),
    aw: wp.array2d(dtype=wp.vec3),
    F_sub: wp.array2d(dtype=wp.vec3),
    N_sub: wp.array2d(dtype=wp.vec3),
    M_sub: wp.array2d(dtype=float),
    h_sub: wp.array2d(dtype=wp.vec3),
    J_sub: wp.array2d(dtype=wp.mat33),
    # Backward scratch (zeroed in-kernel, no external .zero_() needed): (num_bodies, B)
    gP: wp.array2d(dtype=wp.vec3),
    gRs: wp.array2d(dtype=wp.mat33),
    gW: wp.array2d(dtype=wp.vec3),
    gA_w: wp.array2d(dtype=wp.vec3),
    gav: wp.array2d(dtype=wp.vec3),
    gaw: wp.array2d(dtype=wp.vec3),
    gF_sub: wp.array2d(dtype=wp.vec3),
    gN_sub: wp.array2d(dtype=wp.vec3),
    gM_sub: wp.array2d(dtype=float),
    gh_sub: wp.array2d(dtype=wp.vec3),
    gJ_sub: wp.array2d(dtype=wp.mat33),
    # Gradient outputs (gp, gR, gw, gq, gqd are accumulated onto Euler adjoint values!)
    gp: wp.array(dtype=wp.vec3),
    gR: wp.array(dtype=wp.mat33),
    gw: wp.array(dtype=wp.vec3),
    gq: wp.array2d(dtype=float),
    gqd: wp.array2d(dtype=float),
    gact: wp.array2d(dtype=float),
    gxi: wp.array2d(dtype=float),
    gef: wp.array2d(dtype=wp.vec3),
    gen: wp.array2d(dtype=wp.vec3),
    gtr: wp.array2d(dtype=float),
    compute_gxi: int,
):
    """Exact atomic-free analytical reverse pass of ``crba_rnea_fwd_kernel``."""
    tid = wp.tid()
    z3 = wp.vec3(0.0, 0.0, 0.0)
    zM = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # ---- Reverse Pass 3: Base 6x6 block & Base RHS (also initializes root scratch) ----
    v_gb = wp.vec3(gb[tid, 0], gb[tid, 1], gb[tid, 2])
    w_gb = wp.vec3(gb[tid, 3], gb[tid, 4], gb[tid, 5])
    v_x = wp.vec3(dnu[tid, 0], dnu[tid, 1], dnu[tid, 2])
    w_x = wp.vec3(dnu[tid, 3], dnu[tid, 4], dnu[tid, 5])

    gtr[tid, 0] = dt * v_gb[0]
    gtr[tid, 1] = dt * v_gb[1]
    gtr[tid, 2] = dt * v_gb[2]
    gtr[tid, 3] = dt * w_gb[0]
    gtr[tid, 4] = dt * w_gb[1]
    gtr[tid, 5] = dt * w_gb[2]

    gP[0, tid] = z3
    gRs[0, tid] = zM
    gW[0, tid] = z3
    gA_w[0, tid] = z3
    gav[0, tid] = z3
    gaw[0, tid] = z3
    gF_sub[0, tid] = dt * v_gb
    gN_sub[0, tid] = dt * w_gb
    gM_sub[0, tid] = -wp.dot(v_gb, v_x)
    gh_sub[0, tid] = wp.cross(w_x, v_gb) + wp.cross(w_gb, v_x)
    gJ_sub[0, tid] = -0.5 * (_outer3(w_gb, w_x) + _outer3(w_x, w_gb))

    # Only zero scratch arrays that are accumulated across multiple passes/children
    # (gN_sub, gh_sub, gJ_sub are assigned in Pass 4; gF_sub, gM_sub are assigned in Pass 2).
    for i in range(1, num_bodies):
        gP[i, tid] = z3
        gRs[i, tid] = zM
        gW[i, tid] = z3
        gA_w[i, tid] = z3
        gav[i, tid] = z3
        gaw[i, tid] = z3

    # ---- Reverse Pass 4: Joint blocks & joint RHS ----
    for i in range(1, num_bodies):
        j = joint_idx[i]
        col = 6 + j
        gb_c = gb[tid, col]
        x_c = dnu[tid, col]
        ai = A_w[i, tid]
        pi = P[i, tid]

        # Joint RHS + PD actuator
        g_rhs = dt * gb_c
        gtr[tid, col] = g_rhs
        g_ai = g_rhs * N_sub[i, tid]
        gN_sub[i, tid] = g_rhs * ai

        dq0_j = xi[tid, dq0_xi_start + j]
        kp_j = kp[j]
        if kp_xi_start >= 0:
            kp_j = kp_j * xi[tid, kp_xi_start + j]
        kd_j = kd[j]
        if kd_xi_start >= 0:
            kd_j = kd_j * xi[tid, kd_xi_start + j]
        damp_j = damping[j]
        if damping_xi_start >= 0:
            damp_j = damp_j * xi[tid, damping_xi_start + j]

        q_target = default_q[j] + dq0_j + alpha[j] * act[tid, j]
        q_err = q_target - q[tid, j]
        qd_j_val = qd[tid, j]
        tau_raw = kp_j * q_err - kd_j * qd_j_val
        unsat = wp.abs(tau_raw) < effort_lim[j]
        g_traw = 0.0
        if unsat:
            g_traw = g_rhs
        gact[tid, j] = g_traw * kp_j * alpha[j]
        gq[tid, j] = gq[tid, j] - g_traw * kp_j
        gqd[tid, j] = gqd[tid, j] - g_traw * kd_j - g_rhs * damp_j

        # Mass matrix diagonal & ancestor coupling entries
        hi = h_sub[i, tid]
        Ji = J_sub[i, tid]
        P_mom = wp.cross(ai, hi)
        L_mom = Ji * ai

        g_Acc = -gb_c * x_c
        if compute_gxi != 0:
            gxi[tid, dq0_xi_start + j] = g_traw * kp_j
            if kp_xi_start >= 0:
                gxi[tid, kp_xi_start + j] = g_traw * q_err * kp[j]
            if kd_xi_start >= 0:
                g_kd_s = -g_traw * qd_j_val * kd[j]
                if unsat:
                    g_kd_s = g_kd_s + g_Acc * dt * kd[j]
                gxi[tid, kd_xi_start + j] = g_kd_s
            if armature_xi_start >= 0:
                gxi[tid, armature_xi_start + j] = g_Acc * armature[j]
            if damping_xi_start >= 0:
                gxi[tid, damping_xi_start + j] = (-g_rhs * qd_j_val + g_Acc * dt) * damping[j]
        g_Lmom = g_Acc * ai
        g_ai = g_ai + g_Acc * L_mom
        g_Pmom = z3
        g_pi = z3

        a_s = anc_start[i]
        a_e = anc_end[i]
        for ak in range(a_s, a_e):
            anc = anc_ids[ak]
            d_ia = pi - P[anc, tid]
            L_anc = L_mom + wp.cross(d_ia, P_mom)
            if anc == 0:
                g_Pmom = g_Pmom - (x_c * v_gb + gb_c * v_x)
                g_Lanc = -(x_c * w_gb + gb_c * w_x)
                g_Lmom = g_Lmom + g_Lanc
                g_d = wp.cross(P_mom, g_Lanc)
                g_Pmom = g_Pmom + wp.cross(g_Lanc, d_ia)
                g_pi = g_pi + g_d
                gP[0, tid] = gP[0, tid] - g_d
            else:
                row = 6 + joint_idx[anc]
                g_val = -(gb[tid, row] * x_c + dnu[tid, row] * gb_c)
                gA_w[anc, tid] = gA_w[anc, tid] + g_val * L_anc
                g_Lanc = g_val * A_w[anc, tid]
                g_Lmom = g_Lmom + g_Lanc
                g_d = wp.cross(P_mom, g_Lanc)
                g_Pmom = g_Pmom + wp.cross(g_Lanc, d_ia)
                g_pi = g_pi + g_d
                gP[anc, tid] = gP[anc, tid] - g_d

        g_ai = g_ai + wp.cross(hi, g_Pmom) + wp.transpose(Ji) * g_Lmom
        gh_sub[i, tid] = wp.cross(g_Pmom, ai)
        gJ_sub[i, tid] = _outer3(g_Lmom, ai)
        gA_w[i, tid] = gA_w[i, tid] + g_ai
        gP[i, tid] = gP[i, tid] + g_pi

    # ---- Reverse Pass 2: Top-down tree propagation (parent -> child) ----
    for i in range(1, num_bodies):
        par = parent[i]
        gFp = gF_sub[par, tid]
        gNp = gN_sub[par, tid]
        gMp = gM_sub[par, tid]
        ghp = gh_sub[par, tid]
        gJp = gJ_sub[par, tid]

        d = P[i, tid] - P[par, tid]
        fc = F_sub[i, tid]
        mc = M_sub[i, tid]
        hc = h_sub[i, tid]

        tr_gJp = gJp[0, 0] + gJp[1, 1] + gJp[2, 2]
        gJp_sym = gJp + wp.transpose(gJp)
        h_plus_md = hc + mc * d

        gF_sub[i, tid] = gFp + wp.cross(gNp, d)
        gN_sub[i, tid] = gN_sub[i, tid] + gNp
        gM_sub[i, tid] = gMp + wp.dot(ghp, d) + tr_gJp * wp.dot(d, d) - wp.dot(d, gJp * d)
        gh_sub[i, tid] = gh_sub[i, tid] + ghp + (2.0 * tr_gJp) * d - gJp_sym * d
        gJ_sub[i, tid] = gJ_sub[i, tid] + gJp

        g_d = wp.cross(fc, gNp) + mc * ghp + (2.0 * tr_gJp) * h_plus_md - gJp_sym * h_plus_md
        gP[i, tid] = gP[i, tid] + g_d
        gP[par, tid] = gP[par, tid] - g_d

    # ---- Reverse Pass 1: Bottom-up self-dynamics & kinematics adjoint ----
    for rev in range(num_bodies):
        i = num_bodies - 1 - rev
        par = parent[i]

        gFi = gF_sub[i, tid]
        gNi = gN_sub[i, tid]
        gMi = gM_sub[i, tid]
        ghi = gh_sub[i, tid]
        gJi = gJ_sub[i, tid]

        c_idx = body_to_support[i]
        if c_idx >= 0:
            gef[tid, c_idx] = gFi
            gen[tid, c_idx] = gNi

        g_fi = -gFi
        g_taui = -gNi

        Ri = Rs[i, tid]
        wi = W[i, tid]
        avi = av[i, tid]
        awi = aw[i, tid]

        ms_idx = body_mass_xi[i]
        m_scale = 1.0
        if ms_idx >= 0:
            m_scale = xi[tid, ms_idx]
        mi = mass[i] * m_scale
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
        RI_base = Ri * inertia[i]
        RI = m_scale * RI_base
        I_w = RI * wp.transpose(Ri)
        wxrc = wp.cross(wi, rc_i)
        ac_i = avi + wp.cross(awi, rc_i) + wp.cross(wi, wxrc)
        fi = mi * ac_i
        Iwwi = I_w * wi

        tr_gJi = gJi[0, 0] + gJi[1, 1] + gJi[2, 2]
        gJi_sym = gJi + wp.transpose(gJi)

        g_Iw = gJi + _outer3(g_taui, awi)
        g_rci = mi * ghi + (2.0 * mi * tr_gJi) * rc_i - mi * (gJi_sym * rc_i) + wp.cross(fi, g_taui)
        g_mi = gMi + wp.dot(ghi, rc_i) + tr_gJi * wp.dot(rc_i, rc_i) - wp.dot(rc_i, gJi * rc_i)

        g_awi = gaw[i, tid] + wp.transpose(I_w) * g_taui
        g_wi = gW[i, tid] + wp.cross(Iwwi, g_taui)
        g_Iwwi = wp.cross(g_taui, wi)
        g_Iw = g_Iw + _outer3(g_Iwwi, wi)
        g_wi = g_wi + wp.transpose(I_w) * g_Iwwi
        g_fi = g_fi + wp.cross(g_taui, rc_i)

        g_mi = g_mi + wp.dot(g_fi, ac_i)
        g_aci = mi * g_fi

        g_avi = gav[i, tid] + g_aci
        g_awi = g_awi + wp.cross(rc_i, g_aci)
        g_rci = g_rci + wp.cross(g_aci, awi)
        g_wi = g_wi + wp.cross(wxrc, g_aci)
        g_wxrc = wp.cross(g_aci, wi)
        g_wi = g_wi + wp.cross(rc_i, g_wxrc)
        g_rci = g_rci + wp.cross(g_wxrc, wi)

        g_Ri = gRs[i, tid] + (g_Iw + wp.transpose(g_Iw)) * RI + _outer3(g_rci, ipos_i)

        if compute_gxi != 0:
            if ms_idx >= 0:
                I_w_base = RI_base * wp.transpose(Ri)
                gxi[tid, ms_idx] = g_mi * mass[i] + _frob_dot(g_Iw, I_w_base)
            if com_xi_start >= 0 and i == com_body_local:
                g_ipos = wp.transpose(Ri) * g_rci
                gxi[tid, com_xi_start] = g_ipos[0]
                gxi[tid, com_xi_start + 1] = g_ipos[1]
                gxi[tid, com_xi_start + 2] = g_ipos[2]
            if payload_xi_start >= 0:
                if i == wrist_left_local:
                    gxi[tid, payload_xi_start] = g_mi
                elif i == wrist_right_local:
                    gxi[tid, payload_xi_start + 1] = g_mi

        if par < 0:
            # P[0] is translation-invariant (only relative offsets P[i]-P[anc] enter dynamics),
            # so d(crba_rnea)/d(p_root) == 0 identically; leave gp from Euler unchanged.
            gR[tid] = gR[tid] + g_Ri
            gw[tid] = gw[tid] + g_wi
        else:
            j = joint_idx[i]
            Rp = Rs[par, tid]
            wp_vec = W[par, tid]
            awp = aw[par, tid]
            qd_j = qd[tid, j]
            ax_i = axes[i]
            qj = q[tid, j]
            r_par = Rp * off_p[i]
            R_off = Rp * off_R[i]
            axis_w = A_w[i, tid]
            ax_qd = axis_w * qd_j
            wpxr = wp.cross(wp_vec, r_par)

            # avi = av[par] + cross(awp, r_par) + cross(wp_vec, wpxr)
            gav[par, tid] = gav[par, tid] + g_avi
            gaw[par, tid] = gaw[par, tid] + wp.cross(r_par, g_avi) + g_awi
            g_rpar = gP[i, tid] + wp.cross(g_avi, awp)
            gP[par, tid] = gP[par, tid] + gP[i, tid]

            g_wp = g_wi + wp.cross(wpxr, g_avi) + wp.cross(ax_qd, g_awi)
            g_wpxr = wp.cross(g_avi, wp_vec)
            g_wp = g_wp + wp.cross(r_par, g_wpxr)
            g_rpar = g_rpar + wp.cross(g_wpxr, wp_vec)
            gW[par, tid] = gW[par, tid] + g_wp

            g_axqd = g_wi + wp.cross(g_awi, wp_vec)
            g_axis_w = gA_w[i, tid] + g_axqd * qd_j
            gqd[tid, j] = gqd[tid, j] + wp.dot(g_axqd, axis_w)

            Rj = _axis_angle_to_mat(ax_i, qj)
            g_Roff = g_Ri * wp.transpose(Rj) + _outer3(g_axis_w, ax_i)
            g_Rj = wp.transpose(R_off) * g_Ri
            gq[tid, j] = gq[tid, j] + _axis_angle_grad(ax_i, qj, g_Rj)

            gRs[par, tid] = gRs[par, tid] + g_Roff * wp.transpose(off_R[i]) + _outer3(g_rpar, off_p[i])


# ==============================================================================
# Kernel 3: Tiled shared-memory Cholesky factorization & solve (gridDim = B)
# ==============================================================================


_CHOL_KERNEL_CACHE: dict[int, tuple] = {}


def _get_tiled_chol_kernels(nv: int):
    pair = _CHOL_KERNEL_CACHE.get(nv)
    if pair is not None:
        return pair

    @wp.kernel(module="unique", enable_backward=False)
    def chol_fwd_tiled(
        A: wp.array3d(dtype=float),      # (B, nv, nv)
        b: wp.array2d(dtype=float),      # (B, nv)
        L_out: wp.array3d(dtype=float),  # (B, nv, nv)
        x_out: wp.array2d(dtype=float),  # (B, nv)
    ):
        bid = wp.tid()
        L = wp.tile_load(A[bid], shape=(wp.static(nv), wp.static(nv)), storage="shared")
        wp.tile_cholesky_inplace(L, fill_mode="lower")
        wp.tile_store(L_out[bid], L)
        rhs = wp.tile_load(b[bid], shape=(wp.static(nv),))
        sol = wp.tile_cholesky_solve(L, rhs, fill_mode="lower")
        wp.tile_store(x_out[bid], sol)

    @wp.kernel(module="unique", enable_backward=False)
    def chol_bwd_tiled(
        L_in: wp.array3d(dtype=float),   # (B, nv, nv)
        gx: wp.array2d(dtype=float),     # (B, nv)
        gb: wp.array2d(dtype=float),     # (B, nv)
    ):
        bid = wp.tid()
        L = wp.tile_load(L_in[bid], shape=(wp.static(nv), wp.static(nv)), storage="shared")
        g = wp.tile_load(gx[bid], shape=(wp.static(nv),))
        sol = wp.tile_cholesky_solve(L, g, fill_mode="lower")
        wp.tile_store(gb[bid], sol)

    _CHOL_KERNEL_CACHE[nv] = (chol_fwd_tiled, chol_bwd_tiled)
    return chol_fwd_tiled, chol_bwd_tiled


# ==============================================================================
# Kernel 4: Semi-implicit Euler integration + atomic-free analytical backward
# ==============================================================================


@wp.kernel(enable_backward=False)
def euler_integrate_fwd_kernel(
    p: wp.array(dtype=wp.vec3),
    R: wp.array(dtype=wp.mat33),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
    q: wp.array2d(dtype=float),
    qd: wp.array2d(dtype=float),
    dnu: wp.array2d(dtype=float),  # (B, nv)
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
        wp.clamp(v[tid][0] + dnu[tid, 0], -30.0, 30.0),
        wp.clamp(v[tid][1] + dnu[tid, 1], -30.0, 30.0),
        wp.clamp(v[tid][2] + dnu[tid, 2], -30.0, 30.0),
    )
    w_new = wp.vec3(
        wp.clamp(w[tid][0] + dnu[tid, 3], -50.0, 50.0),
        wp.clamp(w[tid][1] + dnu[tid, 4], -50.0, 50.0),
        wp.clamp(w[tid][2] + dnu[tid, 5], -50.0, 50.0),
    )
    v1[tid] = v_new
    w1[tid] = w_new
    p1[tid] = p[tid] + dt * v_new
    R1[tid] = _so3_exp(dt * w_new) * R[tid]

    for j in range(num_joints):
        qd_new = wp.clamp(qd[tid, j] + dnu[tid, 6 + j], -60.0, 60.0)
        qd1[tid, j] = qd_new
        q1[tid, j] = q[tid, j] + dt * qd_new


@wp.kernel(enable_backward=False)
def euler_integrate_bwd_kernel(
    R: wp.array(dtype=wp.mat33),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
    qd: wp.array2d(dtype=float),
    dnu: wp.array2d(dtype=float),  # (B, nv)
    gp1: wp.array(dtype=wp.vec3),
    gR1: wp.array(dtype=wp.mat33),
    gv1: wp.array(dtype=wp.vec3),
    gw1: wp.array(dtype=wp.vec3),
    gq1: wp.array2d(dtype=float),
    gqd1: wp.array2d(dtype=float),
    num_joints: int,
    dt: float,
    gp: wp.array(dtype=wp.vec3),
    gR: wp.array(dtype=wp.mat33),
    gv: wp.array(dtype=wp.vec3),
    gw: wp.array(dtype=wp.vec3),
    gq: wp.array2d(dtype=float),
    gqd: wp.array2d(dtype=float),
    gdnu: wp.array2d(dtype=float),  # (B, nv)
):
    tid = wp.tid()
    gp[tid] = gp1[tid]

    v_raw0 = v[tid][0] + dnu[tid, 0]
    v_raw1 = v[tid][1] + dnu[tid, 1]
    v_raw2 = v[tid][2] + dnu[tid, 2]
    gvn = gv1[tid] + dt * gp1[tid]
    gv0 = gvn[0] if (v_raw0 > -30.0 and v_raw0 < 30.0) else 0.0
    gv1_c = gvn[1] if (v_raw1 > -30.0 and v_raw1 < 30.0) else 0.0
    gv2 = gvn[2] if (v_raw2 > -30.0 and v_raw2 < 30.0) else 0.0
    gv[tid] = wp.vec3(gv0, gv1_c, gv2)
    gdnu[tid, 0] = gv0
    gdnu[tid, 1] = gv1_c
    gdnu[tid, 2] = gv2

    w_raw0 = w[tid][0] + dnu[tid, 3]
    w_raw1 = w[tid][1] + dnu[tid, 4]
    w_raw2 = w[tid][2] + dnu[tid, 5]
    w_new = wp.vec3(
        wp.clamp(w_raw0, -50.0, 50.0),
        wp.clamp(w_raw1, -50.0, 50.0),
        wp.clamp(w_raw2, -50.0, 50.0),
    )
    dt_w = dt * w_new
    E = _so3_exp(dt_w)
    gE = gR1[tid] * wp.transpose(R[tid])
    gR[tid] = wp.transpose(E) * gR1[tid]
    gwn = gw1[tid] + dt * _so3_exp_vjp(dt_w, gE)

    gw0 = gwn[0] if (w_raw0 > -50.0 and w_raw0 < 50.0) else 0.0
    gw1_c = gwn[1] if (w_raw1 > -50.0 and w_raw1 < 50.0) else 0.0
    gw2 = gwn[2] if (w_raw2 > -50.0 and w_raw2 < 50.0) else 0.0
    gw[tid] = wp.vec3(gw0, gw1_c, gw2)
    gdnu[tid, 3] = gw0
    gdnu[tid, 4] = gw1_c
    gdnu[tid, 5] = gw2

    for j in range(num_joints):
        gq1_j = gq1[tid, j]
        gq[tid, j] = gq1_j
        qd_raw = qd[tid, j] + dnu[tid, 6 + j]
        g_qdn = gqd1[tid, j] + dt * gq1_j
        g_q = g_qdn if (qd_raw > -60.0 and qd_raw < 60.0) else 0.0
        gqd[tid, j] = g_q
        gdnu[tid, 6 + j] = g_q


# ==============================================================================
# Reusable scratch workspace & static Warp model wrapper
# ==============================================================================


class _ScratchPool:
    """Reusable coalesced scratch tensors for a given batch size ``B``."""

    # Only keep scratch buffers that are NOT saved per-step for backward
    def __init__(self, B: int, nb: int, nv: int, dev: torch.device):
        f32 = torch.float32
        self.P = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.V = torch.empty((nb, B, 3), dtype=f32, device=dev)

        self.gP = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.gRs = torch.empty((nb, B, 3, 3), dtype=f32, device=dev)
        self.gV = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.gW = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.gA_w = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.gav = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.gaw = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.gF_sub = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.gN_sub = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.gM_sub = torch.empty((nb, B), dtype=f32, device=dev)
        self.gh_sub = torch.empty((nb, B, 3), dtype=f32, device=dev)
        self.gJ_sub = torch.empty((nb, B, 3, 3), dtype=f32, device=dev)

        # Row-major per-sample buffers for tiled Cholesky (no grad_A buffer needed!)
        self.A = torch.empty((B, nv, nv), dtype=f32, device=dev)
        self.rhs_dt = torch.empty((B, nv), dtype=f32, device=dev)
        self.grad_rhs_dt = torch.empty((B, nv), dtype=f32, device=dev)
        self.gdnu = torch.empty((B, nv), dtype=f32, device=dev)


_MODEL_REGISTRY: list[WarpDynamicsModel] = []


class WarpDynamicsModel:
    """Static Warp arrays + reusable scratch pool parsed from ``RigidBodyDynamics``."""

    def __init__(self, dyn):
        wp.init()
        self.model_id = len(_MODEL_REGISTRY)
        _MODEL_REGISTRY.append(self)
        self.dyn = dyn
        self.nb = dyn.num_bodies
        self.J = dyn.J
        self.nv = dyn.nv
        self.num_support = dyn.num_support
        self.wp_device = wp.device_from_torch(torch.device(dyn.device))
        self._scratch: dict[int, _ScratchPool] = {}
        self.chol_fwd_tiled, self.chol_bwd_tiled = _get_tiled_chol_kernels(self.nv)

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
        self.anc_start = wp.array(np.array(a_start, dtype=np.int32), dtype=int, device=dev)
        self.anc_end = wp.array(np.array(a_end, dtype=np.int32), dtype=int, device=dev)
        self.anc_ids = wp.array(np.array(a_ids if a_ids else [0], dtype=np.int32), dtype=int, device=dev)
        self.support_idx = wp.array(np.array(dyn.support_idx, dtype=np.int32), dtype=int, device=dev)
        self.body_to_support = wp.array(np.array(body_to_sup, dtype=np.int32), dtype=int, device=dev)
        self.body_mass_xi = wp.array(np.array(dyn.body_mass_xi_idx, dtype=np.int32), dtype=int, device=dev)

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
        self.kp_xi_start = int(dyn.xi_slices["kp"].start) if "kp" in dyn.xi_slices else -1
        self.kd_xi_start = int(dyn.xi_slices["kd"].start) if "kd" in dyn.xi_slices else -1
        self.armature_xi_start = int(dyn.xi_slices["armature"].start) if "armature" in dyn.xi_slices else -1
        self.damping_xi_start = int(dyn.xi_slices["damping"].start) if "damping" in dyn.xi_slices else -1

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


# ==============================================================================
# torch.library.custom_op wrappers (enables full torch.compile + CUDA graphs)
# ==============================================================================


@torch.library.custom_op("dynamimic::warp_support_kin_fwd", mutates_args=())
def _warp_support_kin_fwd_op(
    model_id: int,
    p: torch.Tensor,
    R: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    q: torch.Tensor,
    qd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    wm = _MODEL_REGISTRY[model_id]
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
    Rs_out = torch.empty((wm.nb, B, 3, 3), dtype=torch.float32, device=dev)
    W_out = torch.empty((wm.nb, B, 3), dtype=torch.float32, device=dev)
    out_p = torch.empty((B, wm.num_support, 3), dtype=torch.float32, device=dev)
    out_v = torch.empty((B, wm.num_support, 3), dtype=torch.float32, device=dev)

    stream = _current_wp_stream(wm.wp_device, dev)
    wp.launch(
        support_kinematics_fwd_kernel,
        dim=B,
        block_dim=16,
        inputs=[
            _wp_v3(pf), _wp_m3(Rf), _wp_v3(vf), _wp_v3(wf), _wp_f(qf), _wp_f(qdf),
            wm.parent, wm.joint_idx, wm.axes, wm.off_p, wm.off_R, wm.support_idx,
            wm.nb, wm.num_support,
            _wp_v3(sc.P), _wp_m3(Rs_out), _wp_v3(sc.V), _wp_v3(W_out),
        ],
        outputs=[_wp_v3(out_p), _wp_v3(out_v)],
        stream=stream,
        device=wm.wp_device,
    )
    return (
        out_p.reshape(*batch_shape, wm.num_support, 3),
        out_v.reshape(*batch_shape, wm.num_support, 3),
        Rs_out,
        W_out,
    )


@_warp_support_kin_fwd_op.register_fake
def _warp_support_kin_fwd_fake(model_id: int, p, R, v, w, q, qd):
    wm = _MODEL_REGISTRY[model_id]
    batch_shape = p.shape[:-1]
    B = p.numel() // 3
    return (
        p.new_empty(*batch_shape, wm.num_support, 3, dtype=torch.float32),
        v.new_empty(*batch_shape, wm.num_support, 3, dtype=torch.float32),
        R.new_empty(wm.nb, B, 3, 3, dtype=torch.float32),
        w.new_empty(wm.nb, B, 3, dtype=torch.float32),
    )


@torch.library.custom_op("dynamimic::warp_support_kin_bwd", mutates_args=())
def _warp_support_kin_bwd_op(
    model_id: int,
    q: torch.Tensor,
    qd: torch.Tensor,
    Rs_saved: torch.Tensor,
    W_saved: torch.Tensor,
    grad_out_p: torch.Tensor,
    grad_out_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    wm = _MODEL_REGISTRY[model_id]
    batch_shape = q.shape[:-1]
    B = int(q.numel() // wm.J)
    dev = q.device
    qf = q.reshape(B, wm.J).contiguous()
    qdf = qd.reshape(B, wm.J).contiguous()
    gop = grad_out_p.reshape(B, wm.num_support, 3).contiguous()
    gov = grad_out_v.reshape(B, wm.num_support, 3).contiguous()

    sc = wm.scratch(B, dev)
    gp = torch.empty((B, 3), dtype=torch.float32, device=dev)
    gR = torch.empty((B, 3, 3), dtype=torch.float32, device=dev)
    gv = torch.empty((B, 3), dtype=torch.float32, device=dev)
    gw = torch.empty((B, 3), dtype=torch.float32, device=dev)
    gq = torch.empty_like(qf)
    gqd = torch.empty_like(qdf)

    stream = _current_wp_stream(wm.wp_device, dev)
    wp.launch(
        support_kinematics_bwd_kernel,
        dim=B,
        block_dim=16,
        inputs=[
            _wp_f(qf), _wp_f(qdf),
            _wp_v3(gop), _wp_v3(gov),
            wm.parent, wm.joint_idx, wm.axes, wm.off_p, wm.off_R, wm.support_idx,
            wm.nb, wm.num_support,
            _wp_m3(Rs_saved), _wp_v3(W_saved),
            _wp_v3(sc.gP), _wp_m3(sc.gRs), _wp_v3(sc.gV), _wp_v3(sc.gW),
        ],
        outputs=[_wp_v3(gp), _wp_m3(gR), _wp_v3(gv), _wp_v3(gw), _wp_f(gq), _wp_f(gqd)],
        stream=stream,
        device=wm.wp_device,
    )
    return (
        gp.reshape(*batch_shape, 3),
        gR.reshape(*batch_shape, 3, 3),
        gv.reshape(*batch_shape, 3),
        gw.reshape(*batch_shape, 3),
        gq.reshape(*batch_shape, wm.J),
        gqd.reshape(*batch_shape, wm.J),
    )


@_warp_support_kin_bwd_op.register_fake
def _warp_support_kin_bwd_fake(model_id: int, q, qd, Rs_saved, W_saved, grad_out_p, grad_out_v):
    wm = _MODEL_REGISTRY[model_id]
    batch_shape = q.shape[:-1]
    return (
        q.new_empty(*batch_shape, 3, dtype=torch.float32),
        q.new_empty(*batch_shape, 3, 3, dtype=torch.float32),
        q.new_empty(*batch_shape, 3, dtype=torch.float32),
        q.new_empty(*batch_shape, 3, dtype=torch.float32),
        q.new_empty(*batch_shape, wm.J, dtype=torch.float32),
        qd.new_empty(*batch_shape, wm.J, dtype=torch.float32),
    )


def _support_kin_setup_context(ctx, inputs, output):
    model_id, p, R, v, w, q, qd = inputs
    Rs_saved, W_saved = output[2], output[3]
    ctx.model_id = model_id
    ctx.save_for_backward(q, qd, Rs_saved, W_saved)


def _support_kin_backward(ctx, grad_out_p, grad_out_v, _gRs, _gW):
    q, qd, Rs_saved, W_saved = ctx.saved_tensors
    wm = _MODEL_REGISTRY[ctx.model_id]
    batch_shape = q.shape[:-1]
    if grad_out_p is None:
        grad_out_p = torch.zeros((*batch_shape, wm.num_support, 3), dtype=torch.float32, device=q.device)
    if grad_out_v is None:
        grad_out_v = torch.zeros((*batch_shape, wm.num_support, 3), dtype=torch.float32, device=q.device)
    gp, gR, gv, gw, gq, gqd = _warp_support_kin_bwd_op(ctx.model_id, q, qd, Rs_saved, W_saved, grad_out_p, grad_out_v)
    return None, gp, gR, gv, gw, gq, gqd


_warp_support_kin_fwd_op.register_autograd(_support_kin_backward, setup_context=_support_kin_setup_context)


@torch.library.custom_op("dynamimic::warp_substep_fwd", mutates_args=())
def _warp_substep_fwd_op(
    model_id: int,
    dt: float,
    p: torch.Tensor,
    R: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    q: torch.Tensor,
    qd: torch.Tensor,
    act: torch.Tensor,
    xi: torch.Tensor,
    ext_f: torch.Tensor,
    ext_n: torch.Tensor,
    tau_res: torch.Tensor,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    wm = _MODEL_REGISTRY[model_id]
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

    # Allocate forward cache outputs directly so backward needs ZERO recomputation
    P_c = torch.empty((nb, B, 3), dtype=torch.float32, device=dev)
    Rs_c = torch.empty((nb, B, 3, 3), dtype=torch.float32, device=dev)
    W_c = torch.empty((nb, B, 3), dtype=torch.float32, device=dev)
    Aw_c = torch.empty((nb, B, 3), dtype=torch.float32, device=dev)
    av_c = torch.empty((nb, B, 3), dtype=torch.float32, device=dev)
    aw_c = torch.empty((nb, B, 3), dtype=torch.float32, device=dev)
    F_c = torch.empty((nb, B, 3), dtype=torch.float32, device=dev)
    N_c = torch.empty((nb, B, 3), dtype=torch.float32, device=dev)
    M_c = torch.empty((nb, B), dtype=torch.float32, device=dev)
    h_c = torch.empty((nb, B, 3), dtype=torch.float32, device=dev)
    J_c = torch.empty((nb, B, 3, 3), dtype=torch.float32, device=dev)

    sc.A.zero_()
    stream = _current_wp_stream(wm.wp_device, dev)
    wp.launch(
        crba_rnea_fwd_kernel,
        dim=B,
        block_dim=16,
        inputs=[
            _wp_v3(pf), _wp_m3(Rf), _wp_v3(wf), _wp_f(qf), _wp_f(qdf),
            _wp_f(actf), _wp_f(xif), _wp_v3(ef), _wp_v3(en), _wp_f(tr),
            wm.parent, wm.joint_idx,
            wm.anc_start, wm.anc_end, wm.anc_ids, wm.body_to_support, wm.body_mass_xi,
            wm.axes, wm.off_p, wm.off_R, wm.mass, wm.ipos, wm.inertia,
            wm.armature, wm.damping, wm.kp, wm.kd, wm.effort_lim, wm.default_q, wm.alpha,
            wm.gravity, wm.com_body_local, wm.com_xi_start,
            wm.wrist_left_local, wm.wrist_right_local, wm.payload_xi_start, wm.dq0_xi_start,
            wm.kp_xi_start, wm.kd_xi_start, wm.armature_xi_start, wm.damping_xi_start,
            nb, float(dt),
            _wp_v3(P_c), _wp_m3(Rs_c), _wp_v3(W_c), _wp_v3(Aw_c), _wp_v3(av_c), _wp_v3(aw_c),
            _wp_v3(F_c), _wp_v3(N_c), _wp_f(M_c), _wp_v3(h_c), _wp_m3(J_c),
        ],
        outputs=[_wp_f(sc.A), _wp_f(sc.rhs_dt)],
        stream=stream,
        device=wm.wp_device,
    )

    L = torch.empty((B, nv, nv), dtype=torch.float32, device=dev)
    dnu = torch.empty((B, nv), dtype=torch.float32, device=dev)
    wp.launch_tiled(
        wm.chol_fwd_tiled,
        dim=[B],
        inputs=[_wp_f(sc.A), _wp_f(sc.rhs_dt)],
        outputs=[_wp_f(L), _wp_f(dnu)],
        block_dim=64,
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
        euler_integrate_fwd_kernel,
        dim=B,
        block_dim=32,
        inputs=[_wp_v3(pf), _wp_m3(Rf), _wp_v3(vf), _wp_v3(wf), _wp_f(qf), _wp_f(qdf), _wp_f(dnu), J, float(dt)],
        outputs=[_wp_v3(p1), _wp_m3(R1), _wp_v3(v1), _wp_v3(w1), _wp_f(q1), _wp_f(qd1)],
        stream=stream,
        device=wm.wp_device,
    )

    return (
        p1.reshape(*batch_shape, 3),
        R1.reshape(*batch_shape, 3, 3),
        v1.reshape(*batch_shape, 3),
        w1.reshape(*batch_shape, 3),
        q1.reshape(*batch_shape, J),
        qd1.reshape(*batch_shape, J),
        L, dnu,
        P_c, Rs_c, W_c, Aw_c, av_c, aw_c, F_c, N_c, M_c, h_c, J_c,
    )


@_warp_substep_fwd_op.register_fake
def _warp_substep_fwd_fake(model_id: int, dt: float, p, R, v, w, q, qd, act, xi, ext_f, ext_n, tau_res):
    wm = _MODEL_REGISTRY[model_id]
    batch_shape = p.shape[:-1]
    B = p.numel() // 3
    nb = wm.nb
    return (
        p.new_empty(*batch_shape, 3, dtype=torch.float32),
        R.new_empty(*batch_shape, 3, 3, dtype=torch.float32),
        v.new_empty(*batch_shape, 3, dtype=torch.float32),
        w.new_empty(*batch_shape, 3, dtype=torch.float32),
        q.new_empty(*batch_shape, wm.J, dtype=torch.float32),
        qd.new_empty(*batch_shape, wm.J, dtype=torch.float32),
        p.new_empty(B, wm.nv, wm.nv, dtype=torch.float32),
        p.new_empty(B, wm.nv, dtype=torch.float32),
        p.new_empty(nb, B, 3, dtype=torch.float32),
        p.new_empty(nb, B, 3, 3, dtype=torch.float32),
        p.new_empty(nb, B, 3, dtype=torch.float32),
        p.new_empty(nb, B, 3, dtype=torch.float32),
        p.new_empty(nb, B, 3, dtype=torch.float32),
        p.new_empty(nb, B, 3, dtype=torch.float32),
        p.new_empty(nb, B, 3, dtype=torch.float32),
        p.new_empty(nb, B, 3, dtype=torch.float32),
        p.new_empty(nb, B, dtype=torch.float32),
        p.new_empty(nb, B, 3, dtype=torch.float32),
        p.new_empty(nb, B, 3, 3, dtype=torch.float32),
    )


@torch.library.custom_op("dynamimic::warp_substep_bwd", mutates_args=())
def _warp_substep_bwd_op(
    model_id: int,
    dt: float,
    need_gxi: bool,
    R: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    q: torch.Tensor,
    qd: torch.Tensor,
    act: torch.Tensor,
    xi: torch.Tensor,
    L: torch.Tensor,
    dnu: torch.Tensor,
    P_c: torch.Tensor,
    Rs_c: torch.Tensor,
    W_c: torch.Tensor,
    Aw_c: torch.Tensor,
    av_c: torch.Tensor,
    aw_c: torch.Tensor,
    F_c: torch.Tensor,
    N_c: torch.Tensor,
    M_c: torch.Tensor,
    h_c: torch.Tensor,
    J_c: torch.Tensor,
    gp1: torch.Tensor,
    gR1: torch.Tensor,
    gv1: torch.Tensor,
    gw1: torch.Tensor,
    gq1: torch.Tensor,
    gqd1: torch.Tensor,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    wm = _MODEL_REGISTRY[model_id]
    batch_shape = R.shape[:-2]
    B = int(R.numel() // 9)
    dev = R.device
    nb, J, nv, C = wm.nb, wm.J, wm.nv, wm.num_support
    sc = wm.scratch(B, dev)

    Rf = R.reshape(B, 3, 3).contiguous()
    vf = v.reshape(B, 3).contiguous()
    wf = w.reshape(B, 3).contiguous()
    qf = q.reshape(B, J).contiguous()
    qdf = qd.reshape(B, J).contiguous()
    actf = act.reshape(B, J).contiguous()
    xif = xi.reshape(B, -1).contiguous()
    Lf = L.contiguous()
    dnuf = dnu.contiguous()
    gp1_f = gp1.reshape(B, 3).contiguous()
    gR1_f = gR1.reshape(B, 3, 3).contiguous()
    gv1_f = gv1.reshape(B, 3).contiguous()
    gw1_f = gw1.reshape(B, 3).contiguous()
    gq1_f = gq1.reshape(B, J).contiguous()
    gqd1_f = gqd1.reshape(B, J).contiguous()

    stream = _current_wp_stream(wm.wp_device, dev)

    gp = torch.empty((B, 3), dtype=torch.float32, device=dev)
    gR = torch.empty_like(Rf)
    gv = torch.empty_like(vf)
    gw = torch.empty_like(wf)
    gq = torch.empty_like(qf)
    gqd = torch.empty_like(qdf)

    wp.launch(
        euler_integrate_bwd_kernel,
        dim=B,
        block_dim=32,
        inputs=[
            _wp_m3(Rf), _wp_v3(vf), _wp_v3(wf), _wp_f(qdf), _wp_f(dnuf),
            _wp_v3(gp1_f), _wp_m3(gR1_f), _wp_v3(gv1_f), _wp_v3(gw1_f), _wp_f(gq1_f), _wp_f(gqd1_f),
            J, float(dt),
        ],
        outputs=[
            _wp_v3(gp), _wp_m3(gR), _wp_v3(gv), _wp_v3(gw), _wp_f(gq), _wp_f(gqd), _wp_f(sc.gdnu),
        ],
        stream=stream,
        device=wm.wp_device,
    )

    wp.launch_tiled(
        wm.chol_bwd_tiled,
        dim=[B],
        inputs=[_wp_f(Lf), _wp_f(sc.gdnu)],
        outputs=[_wp_f(sc.grad_rhs_dt)],
        block_dim=64,
        stream=stream,
        device=wm.wp_device,
    )

    gact = torch.empty_like(actf)
    gxi = torch.zeros_like(xif) if need_gxi else xif.new_empty(0)
    gxi_arg = gxi if need_gxi else xif
    gef = torch.empty((B, C, 3), dtype=torch.float32, device=dev)
    gen = torch.empty((B, C, 3), dtype=torch.float32, device=dev)
    gtr = torch.empty((B, nv), dtype=torch.float32, device=dev)

    wp.launch(
        crba_rnea_bwd_kernel,
        dim=B,
        block_dim=16,
        inputs=[
            _wp_f(qf), _wp_f(qdf), _wp_f(actf), _wp_f(xif),
            _wp_f(sc.grad_rhs_dt), _wp_f(dnuf),
            wm.parent, wm.joint_idx,
            wm.anc_start, wm.anc_end, wm.anc_ids, wm.body_to_support, wm.body_mass_xi,
            wm.axes, wm.off_p, wm.off_R, wm.mass, wm.ipos, wm.inertia,
            wm.armature, wm.damping, wm.kp, wm.kd, wm.effort_lim, wm.default_q, wm.alpha,
            wm.com_body_local, wm.com_xi_start,
            wm.wrist_left_local, wm.wrist_right_local, wm.payload_xi_start, wm.dq0_xi_start,
            wm.kp_xi_start, wm.kd_xi_start, wm.armature_xi_start, wm.damping_xi_start,
            nb, float(dt),
            _wp_v3(P_c), _wp_m3(Rs_c), _wp_v3(W_c), _wp_v3(Aw_c), _wp_v3(av_c), _wp_v3(aw_c),
            _wp_v3(F_c), _wp_v3(N_c), _wp_f(M_c), _wp_v3(h_c), _wp_m3(J_c),
            _wp_v3(sc.gP), _wp_m3(sc.gRs), _wp_v3(sc.gW), _wp_v3(sc.gA_w), _wp_v3(sc.gav), _wp_v3(sc.gaw),
            _wp_v3(sc.gF_sub), _wp_v3(sc.gN_sub), _wp_f(sc.gM_sub), _wp_v3(sc.gh_sub), _wp_m3(sc.gJ_sub),
        ],
        outputs=[
            _wp_v3(gp), _wp_m3(gR), _wp_v3(gw), _wp_f(gq), _wp_f(gqd),
            _wp_f(gact), _wp_f(gxi_arg), _wp_v3(gef), _wp_v3(gen), _wp_f(gtr),
            1 if need_gxi else 0,
        ],
        stream=stream,
        device=wm.wp_device,
    )

    return (
        gp.reshape(*batch_shape, 3),
        gR.reshape(*batch_shape, 3, 3),
        gv.reshape(*batch_shape, 3),
        gw.reshape(*batch_shape, 3),
        gq.reshape(*batch_shape, J),
        gqd.reshape(*batch_shape, J),
        gact.reshape(*batch_shape, J),
        gxi.reshape(*batch_shape, xi.shape[-1]) if need_gxi else gxi,
        gef.reshape(*batch_shape, C, 3),
        gen.reshape(*batch_shape, C, 3),
        gtr.reshape(*batch_shape, nv),
    )


@_warp_substep_bwd_op.register_fake
def _warp_substep_bwd_fake(
    model_id: int, dt: float, need_gxi: bool,
    R, v, w, q, qd, act, xi, L, dnu,
    P_c, Rs_c, W_c, Aw_c, av_c, aw_c, F_c, N_c, M_c, h_c, J_c,
    gp1, gR1, gv1, gw1, gq1, gqd1,
):
    wm = _MODEL_REGISTRY[model_id]
    batch_shape = R.shape[:-2]
    return (
        v.new_empty(*batch_shape, 3, dtype=torch.float32),
        R.new_empty(*batch_shape, 3, 3, dtype=torch.float32),
        v.new_empty(*batch_shape, 3, dtype=torch.float32),
        w.new_empty(*batch_shape, 3, dtype=torch.float32),
        q.new_empty(*batch_shape, wm.J, dtype=torch.float32),
        qd.new_empty(*batch_shape, wm.J, dtype=torch.float32),
        act.new_empty(*batch_shape, wm.J, dtype=torch.float32),
        xi.new_empty(*batch_shape, xi.shape[-1], dtype=torch.float32) if need_gxi else xi.new_empty(0, dtype=torch.float32),
        v.new_empty(*batch_shape, wm.num_support, 3, dtype=torch.float32),
        v.new_empty(*batch_shape, wm.num_support, 3, dtype=torch.float32),
        v.new_empty(*batch_shape, wm.nv, dtype=torch.float32),
    )


def _substep_setup_context(ctx, inputs, output):
    model_id, dt, p, R, v, w, q, qd, act, xi, ext_f, ext_n, tau_res = inputs
    ctx.model_id = model_id
    ctx.dt = float(dt)
    ctx.save_for_backward(R, v, w, q, qd, act, xi, *output[6:])


def _substep_backward(ctx, gp1, gR1, gv1, gw1, gq1, gqd1, *_unused):
    R, v, w, q, qd, act, xi, L, dnu, P_c, Rs_c, W_c, Aw_c, av_c, aw_c, F_c, N_c, M_c, h_c, J_c = ctx.saved_tensors
    need_gxi = bool(ctx.needs_input_grad[9])
    if gp1 is None:
        gp1 = torch.zeros_like(v)
    if gR1 is None:
        gR1 = torch.zeros_like(R)
    if gv1 is None:
        gv1 = torch.zeros_like(v)
    if gw1 is None:
        gw1 = torch.zeros_like(w)
    if gq1 is None:
        gq1 = torch.zeros_like(q)
    if gqd1 is None:
        gqd1 = torch.zeros_like(qd)
    gp, gR, gv, gw, gq, gqd, gact, gxi, gef, gen, gtr = _warp_substep_bwd_op(
        ctx.model_id, ctx.dt, need_gxi, R, v, w, q, qd, act, xi, L, dnu,
        P_c, Rs_c, W_c, Aw_c, av_c, aw_c, F_c, N_c, M_c, h_c, J_c,
        gp1, gR1, gv1, gw1, gq1, gqd1,
    )
    return None, None, gp, gR, gv, gw, gq, gqd, gact, (gxi if need_gxi else None), gef, gen, gtr


_warp_substep_fwd_op.register_autograd(_substep_backward, setup_context=_substep_setup_context)


def warp_support_kinematics(wm: WarpDynamicsModel, S):
    p, R, v, w, q, qd = S
    out = _warp_support_kin_fwd_op(wm.model_id, p, R, v, w, q, qd)
    return out[0], out[1]


def warp_substep(wm: WarpDynamicsModel, S, a, xi, ext_force, ext_moment, tau_res, dt: float):
    p, R, v, w, q, qd = S
    out = _warp_substep_fwd_op(wm.model_id, float(dt), p, R, v, w, q, qd, a, xi, ext_force, ext_moment, tau_res)
    return out[:6]
