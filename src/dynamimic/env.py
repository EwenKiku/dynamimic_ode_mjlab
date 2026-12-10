"""Flat-ground motion-tracking simulator on ThirdParty/mjlab (MuJoCo-Warp), CUDA-graph capturable."""

from __future__ import annotations

import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp
import mujoco_warp._src.support as mjw_support
from mujoco_warp._src.types import ContactType as _MjwContactType
from mujoco_warp._src.types import vec5f as _mjw_vec5f
from mjlab.entity.data import EntityData
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .dr import DomainRandomizer, XiLayout
from .mdp import MAX_STEP_REWARD, MDP, flatten_state
from .motion import CONTROL_DT, MotionLib
from .robot import RobotSpec
from .rotations import mat_to_quat, quat_to_mat, so3_exp


def _dev_scalar(t: torch.Tensor, v) -> torch.Tensor:
    return torch.full((), v, dtype=t.dtype, device=t.device)


def _clear_state(self, env_ids=None) -> None:
    """mjlab EntityData.clear_state without host-to-device scalar syncs."""
    if self.is_actuated:
        env_ids = self._resolve_env_ids(env_ids)
        for t in (
            self.joint_pos_target, self.joint_vel_target, self.joint_effort_target,
            self.tendon_len_target, self.tendon_vel_target, self.tendon_effort_target, self.site_effort_target,
        ):
            t[env_ids] = _dev_scalar(t, 0.0)


def _sim_reset(self, env_ids=None) -> None:
    """mjlab Simulation.reset without host-to-device scalar syncs."""
    with wp.ScopedDevice(self.wp_device):
        if env_ids is None:
            self._reset_mask.fill_(True)
        else:
            self._reset_mask.fill_(False)
            self._reset_mask[env_ids] = _dev_scalar(self._reset_mask._tensor, True)
        if self.use_cuda_graph and self.reset_graph is not None:
            wp.capture_launch(self.reset_graph)
        else:
            mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)


EntityData.clear_state, Simulation.reset = _clear_state, _sim_reset

DECIMATION = 4  # 4 x 5 ms physics substeps per 50 Hz control step
PHYSICS_DT = CONTROL_DT / DECIMATION
_CONTACT_CONSTRAINT_BIT = int(_MjwContactType.CONSTRAINT)


@wp.kernel(enable_backward=False)
def _accumulate_support_wrenches_kernel(
    opt_cone: int,
    terrain_body_id: int,
    geom_bodyid: wp.array(dtype=int),
    body_to_support: wp.array(dtype=int),
    support_to_body: wp.array(dtype=int),
    contact_geom: wp.array(dtype=wp.vec2i),
    contact_pos: wp.array(dtype=wp.vec3),
    contact_frame: wp.array(dtype=wp.mat33),
    contact_friction: wp.array(dtype=_mjw_vec5f),
    contact_dim: wp.array(dtype=int),
    contact_efc_address: wp.array2d(dtype=int),
    contact_worldid: wp.array(dtype=int),
    contact_type: wp.array(dtype=int),
    contact_adhesion: wp.array(dtype=float),
    efc_force: wp.array2d(dtype=float),
    njmax: int,
    nacon: wp.array(dtype=int),
    xpos: wp.array2d(dtype=wp.vec3),
    f_scale: float,
    n_scale: float,
    sub_idx: int,
    out_w: wp.array4d(dtype=float),
):
    """Accumulate world-frame normalized contact wrenches ON each support link from terrain contacts."""
    cid = wp.tid()
    if cid >= nacon[0]:
        return
    if (contact_type[cid] & _CONTACT_CONSTRAINT_BIT) == 0:
        return
    geom = contact_geom[cid]
    b1 = geom_bodyid[geom[0]]
    b2 = geom_bodyid[geom[1]]
    sup = -1
    sign = 0.0
    if b1 == terrain_body_id:
        sup = body_to_support[b2]
        sign = 1.0
    elif b2 == terrain_body_id:
        sup = body_to_support[b1]
        sign = -1.0
    if sup < 0:
        return
    sbody = support_to_body[sup]
    wid = contact_worldid[cid]
    ft = mjw_support.contact_force_fn(
        opt_cone, contact_frame, contact_friction, contact_dim,
        contact_efc_address, contact_adhesion, efc_force,
        njmax, nacon, wid, cid, False,
    )
    ft = ft * sign
    frameT = wp.transpose(contact_frame[cid])
    f_g = frameT * wp.spatial_top(ft)
    t_g = frameT * wp.spatial_bottom(ft)
    n_b = t_g + wp.cross(contact_pos[cid] - xpos[wid, sbody], f_g)
    wp.atomic_add(out_w, wid, sub_idx, sup, 0, f_g[0] * f_scale)
    wp.atomic_add(out_w, wid, sub_idx, sup, 1, f_g[1] * f_scale)
    wp.atomic_add(out_w, wid, sub_idx, sup, 2, f_g[2] * f_scale)
    wp.atomic_add(out_w, wid, sub_idx, sup, 3, n_b[0] * n_scale)
    wp.atomic_add(out_w, wid, sub_idx, sup, 4, n_b[1] * n_scale)
    wp.atomic_add(out_w, wid, sub_idx, sup, 5, n_b[2] * n_scale)


def make_scene_cfg(robot: RobotSpec, num_envs: int, support_bodies: tuple[str, ...] | list[str] | None = None) -> SceneCfg:
    return SceneCfg(
        num_envs=num_envs,
        env_spacing=0.0,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": robot.robot_cfg()},
    )


def make_sim(robot: RobotSpec) -> SimulationCfg:
    return SimulationCfg(
        njmax=robot.njmax,
        nconmax=robot.nconmax,
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            integrator="implicitfast",
            cone="pyramidal",
            solver="newton",
            iterations=100,
            ls_iterations=50,
            tolerance=1e-6,
            ccd_iterations=35,
        ),
    )


def _bin_ema_w(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, wt: torch.Tensor, old: float) -> torch.Tensor:
    sums = torch.zeros_like(stat).index_add_(0, bins, torch.where(wt > 0, x, 0.0))
    cnt = torch.zeros_like(stat).index_add_(0, bins, wt)
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


class TrackingSim:
    """Batched motion-tracking simulator with diversity-balanced + failure-predecessor resets and command lag."""

    def __init__(
        self,
        sim_cfg: SimulationCfg,
        num_envs: int,
        robot: RobotSpec,
        motion: MotionLib,
        mdp: MDP,
        device: str,
        gamma: float = 0.99,
        eval_mode: bool = False,
        max_episode_steps: int = 500,
        fail_reset: float = 0.3,
        div_k: int = 24,
        div_tau: float = 0.0,
        support_bodies: tuple[str, ...] | list[str] | None = None,
        wrench_moment_scale: float = 0.1,
    ):
        self.device = device
        self.support_bodies = list(support_bodies) if support_bodies else None
        self.scene = Scene(make_scene_cfg(robot, num_envs, self.support_bodies), device=device)
        self.sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=self.scene.compile(), device=device)
        if hasattr(self.sim.wp_model.opt, "warn_overflow") and hasattr(mjwarp, "OverflowType"):
            self.sim.wp_model.opt.warn_overflow &= ~int(mjwarp.OverflowType.EPA_HORIZON)
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        self.robot = self.scene["robot"]
        assert list(self.robot.joint_names) == list(robot.joint_names), self.robot.joint_names

        # Optional direct Warp per-link contact wrench accumulator for DynaMimic supervision
        self._wp_device = wp.device_from_torch(torch.device(device))
        self._terrain_body_id: int = -1
        self._body_to_support_wp = None
        self._support_to_body_wp = None
        self._wrench_f_scale: float = 1.0
        self._wrench_n_scale: float = 1.0
        if self.support_bodies is not None:
            mj_m = self.sim.mj_model
            self._terrain_body_id = int(mj_m.body("terrain").id)
            ent_bnames = list(self.robot.body_names)
            local_ids = [ent_bnames.index(b) for b in self.support_bodies]
            support_mj_ids = self.robot.indexing.body_ids[local_ids].cpu().tolist()
            b2s = np.full(mj_m.nbody, -1, dtype=np.int32)
            for c, bid in enumerate(support_mj_ids):
                b2s[bid] = c
            # Also map fixed child bodies (body_jntnum == 0) to their nearest movable support ancestor
            for bid in range(1, mj_m.nbody):
                if b2s[bid] >= 0 or mj_m.body_jntnum[bid] != 0:
                    continue
                anc = int(mj_m.body_parentid[bid])
                while anc > 0 and mj_m.body_jntnum[anc] == 0:
                    anc = int(mj_m.body_parentid[anc])
                if anc > 0 and b2s[anc] >= 0:
                    b2s[bid] = b2s[anc]
            self._body_to_support_wp = wp.array(b2s, dtype=int, device=self._wp_device)
            self._support_to_body_wp = wp.array(np.array(support_mj_ids, dtype=np.int32), dtype=int, device=self._wp_device)
            tot_m = float(mj_m.body_mass[self.robot.indexing.body_ids.cpu().numpy()].sum())
            g_mag = float(torch.tensor(mj_m.opt.gravity, dtype=torch.float32).norm().item())
            weight = tot_m * g_mag
            self._wrench_f_scale = 1.0 / weight
            self._wrench_n_scale = 1.0 / (weight * wrench_moment_scale)

        self.N, self.J = num_envs, robot.num_joints
        self.spec, self.motion, self.mdp, self.gamma = robot, motion, mdp, gamma
        self.eval_mode = eval_mode
        self.randomize = not eval_mode
        self.max_episode_steps = 10**9 if eval_mode else max_episode_steps
        self.reset_noise = not eval_mode
        dev = self.device

        self.default_q = self.robot.data.default_joint_pos[0].clone()
        self.alpha = torch.tensor(robot.action_scale_list(), device=dev)
        self.layout = XiLayout(robot, dev)
        assert self.layout.dim == mdp.xi_dim, (self.layout.dim, mdp.xi_dim)
        self.xi = torch.zeros(self.N, self.layout.dim, device=dev)
        self.randomizer = DomainRandomizer(robot, self.layout, self, eval_mode=eval_mode)
        self.randomizer.startup(self.xi)

        # Episode state
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, self.J, device=dev)
        self.lag_lo = self.lag_hi = 0
        self.prev_target = torch.zeros(self.N, self.J, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.G_max = MAX_STEP_REWARD / (1 - gamma)
        self.push_enabled = robot.dr.push_interval_s is not None and self.randomize
        self.push_timer = torch.zeros(self.N, device=dev)
        if self.push_enabled:
            assert robot.dr.push_interval_s is not None
            self.push_timer.uniform_(*robot.dr.push_interval_s)

        # Reset sampling statistics (diversity floor + return softmax + failure-predecessor share)
        self.bin_G = torch.zeros(motion.num_bins, device=dev)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        self.fail_reset = fail_reset
        self.bin_fail = torch.zeros(motion.num_bins, device=dev)
        self.div_p: torch.Tensor | None = None
        if div_k > 0:
            lab = motion.bin_clusters(div_k)
            k_eff = int(lab.max().item()) + 1
            n_c = torch.bincount(lab, minlength=k_eff).float()
            mass = torch.where(n_c > 0, n_c.clamp(min=1) ** div_tau, torch.zeros_like(n_c))
            self.div_p = (mass / mass.sum())[lab] / n_c[lab]
        prev = torch.arange(motion.num_bins, device=dev) - 1
        self.bin_prev = torch.where((prev >= 0) & (motion.bin_clip[prev.clamp(min=0)] == motion.bin_clip), prev, prev + 1)

        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reset(torch.arange(self.N, device=dev))

    @property
    def num_envs(self) -> int:
        return self.N

    def set_act_lag(self, lo: int, hi: int) -> None:
        assert 0 <= lo <= hi <= DECIMATION, (lo, hi)
        self.lag_lo, self.lag_hi = lo, hi

    def state(self):
        idx = self.robot.indexing
        root_q = self.sim.data.qpos[:, idx.free_joint_q_adr]
        root_v = self.sim.data.qvel[:, idx.free_joint_v_adr]
        p = root_q[:, :3] - self.scene.env_origins
        R = quat_to_mat(root_q[:, 3:7])
        w = (R @ root_v[:, 3:6].unsqueeze(-1)).squeeze(-1)
        d = self.robot.data
        return (p, R, root_v[:, :3].clone(), w, d.joint_pos.clone(), d.joint_vel.clone())

    def observe(self) -> torch.Tensor:
        o = self.mdp.obs(self.state(), self.a_prev, self.xi, self.f)
        return self.mdp.add_noise(o) if self.randomize else o

    def sample_frames(self, n: int, gate: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.motion
        soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
        if gate is None:
            self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        else:
            self.bin_w_avg.copy_(torch.where(gate, self.bin_w_avg * 0.999 + 0.001 * soft, self.bin_w_avg))
        floor = 1.0 / m.num_bins if self.div_p is None else self.div_p
        probs = 0.5 * floor + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        if self.fail_reset > 0:
            fail = torch.zeros_like(self.bin_fail).index_add_(0, self.bin_prev, self.bin_fail)
            fail_sum = fail.sum()
            fail_p = fail / fail_sum.clamp(min=1e-6)
            probs = (1 - self.fail_reset) * probs + self.fail_reset * torch.where(fail_sum > 0, fail_p, probs)
        bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        clip_end = m.clip_end[m.bin_clip[bins]]
        end = torch.minimum(start + 50, clip_end)
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return torch.minimum(f, clip_end - 1), bins

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None) -> None:
        if len(env_ids) == 0:
            return
        n, dev = len(env_ids), self.device
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            bins = self.motion.frame_bin[frames]
        c = self.spec.dr
        p, R, v, w, q, qd = (x.clone() for x in self.motion.ref_state(frames))
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(n, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = so3_exp(u(c.reset_rot)) @ R
            v = v + u(c.reset_lin_vel)
            w = w + u(c.reset_ang_vel)
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)

        self.sim.reset(env_ids)
        self.scene.reset(env_ids)
        pose = torch.cat((p + self.scene.env_origins[env_ids], mat_to_quat(R)), -1)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim(q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim(qd, env_ids=env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        self.f[env_ids] = frames
        self.ep_step.index_fill_(0, env_ids, 0)
        self.a_prev.index_fill_(0, env_ids, 0.0)
        self.start_bin[env_ids] = bins
        self.ep_disc_ret.index_fill_(0, env_ids, 0.0)
        self.ep_ret.index_fill_(0, env_ids, 0.0)
        if self.push_enabled and self.spec.dr.push_interval_s is not None:
            self.push_timer[env_ids] = torch.empty(n, device=dev).uniform_(*self.spec.dr.push_interval_s)
        self.randomizer.reset(self.xi, env_ids)

    def reset_masked(self, mask: torch.Tensor) -> None:
        """Fixed-size masked reset of all worlds where ``mask`` is True (CUDA-graph capturable)."""
        N, dev, c = self.N, self.device, self.spec.dr
        d, d1 = mask, mask.unsqueeze(-1)
        frames, bins = self.sample_frames(N, gate=d.any())
        p, R, v, w, q, qd = (x.clone() for x in self.motion.ref_state(frames))
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(N, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = so3_exp(u(c.reset_rot)) @ R
            v = v + u(c.reset_lin_vel)
            w = w + u(c.reset_ang_vel)
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)

        sim = self.sim
        sim._reset_mask.copy_(d)
        with wp.ScopedDevice(sim.wp_device):
            if sim.use_cuda_graph and sim.reset_graph is not None:
                wp.capture_launch(sim.reset_graph)
            else:
                mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)

        ed = self.robot.data
        for t in (
            ed.joint_pos_target, ed.joint_vel_target, ed.joint_effort_target,
            ed.tendon_len_target, ed.tendon_vel_target, ed.tendon_effort_target, ed.site_effort_target,
        ):
            t.masked_fill_(d.view(-1, *([1] * (t.dim() - 1))), 0.0)

        idx = self.robot.indexing
        qa, va = idx.free_joint_q_adr, idx.free_joint_v_adr
        qpos, qvel = sim.data.qpos, sim.data.qvel
        pose = torch.cat((p + self.scene.env_origins, mat_to_quat(R)), -1)
        qpos[:, qa] = torch.where(d1, pose, qpos[:, qa])
        qvel[:, va] = torch.where(d1, torch.cat((v, quat_apply_inverse(pose[:, 3:7], w)), -1), qvel[:, va])
        qpos[:, idx.joint_q_adr] = torch.where(d1, q, qpos[:, idx.joint_q_adr])
        qvel[:, idx.joint_v_adr] = torch.where(d1, qd, qvel[:, idx.joint_v_adr])
        ed.joint_pos_target.copy_(torch.where(d1, q, ed.joint_pos_target))

        self.f.copy_(torch.where(d, frames, self.f))
        self.ep_step.masked_fill_(d, 0)
        self.a_prev.masked_fill_(d1, 0.0)
        self.start_bin.copy_(torch.where(d, bins, self.start_bin))
        self.ep_disc_ret.masked_fill_(d, 0.0)
        self.ep_ret.masked_fill_(d, 0.0)
        if self.push_enabled and c.push_interval_s is not None:
            new_t = torch.empty(N, device=dev).uniform_(*c.push_interval_s)
            self.push_timer.copy_(torch.where(d, new_t, self.push_timer))
        self.randomizer.reset_masked(self.xi, d)

    def _push_masked(self, done: torch.Tensor) -> torch.Tensor:
        """CUDA-graph-safe root velocity kicks at random intervals (applied after s1 is recorded)."""
        c = self.spec.dr
        assert c.push_interval_s is not None
        self.push_timer.sub_(CONTROL_DT)
        due = (self.push_timer <= 0.0) & ~done
        kick = torch.stack([torch.empty(self.N, device=self.device).uniform_(-h, h) for h in c.push_velocity], -1)
        idx = self.robot.indexing
        root_quat = self.sim.data.qpos[:, idx.free_joint_q_adr][:, 3:7]
        va = idx.free_joint_v_adr
        dv = torch.cat((kick[:, :3], quat_apply_inverse(root_quat, kick[:, 3:6])), -1)
        qvel = self.sim.data.qvel
        qvel[:, va] = torch.where(due.unsqueeze(-1), qvel[:, va] + dv, qvel[:, va])
        new_t = torch.empty(self.N, device=self.device).uniform_(*c.push_interval_s)
        self.push_timer.copy_(torch.where(due, new_t, self.push_timer))
        return due

    def step_core(self, a: torch.Tensor) -> dict[str, torch.Tensor]:
        """Step physics by DECIMATION substeps without host syncs."""
        S = self.state()
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()

        target = self.default_q + xi[:, 1 : 1 + self.J] + self.alpha * a
        lagged = self.randomize and self.lag_hi > 0
        if lagged:
            lag = torch.randint(self.lag_lo, self.lag_hi + 1, (self.N,), device=self.device)
            lag = torch.where(ep_step == 0, 0, lag).unsqueeze(-1)
        else:
            self.robot.set_joint_position_target(target)

        w_all: torch.Tensor | None = (
            torch.zeros((self.N, DECIMATION, len(self.support_bodies), 6), dtype=torch.float32, device=self.device)
            if self._body_to_support_wp is not None and self.support_bodies is not None
            else None
        )
        w_all_wp = wp.from_torch(w_all, dtype=wp.float32, requires_grad=False) if w_all is not None else None
        for k in range(DECIMATION):
            if lagged:
                self.robot.set_joint_position_target(torch.where(k < lag, self.prev_target, target))
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(PHYSICS_DT)
            if w_all_wp is not None:
                d_wp, m_wp = self.sim.wp_data, self.sim.wp_model
                tc = torch.cuda.current_stream(self.device)
                ws = wp.get_stream(self._wp_device)
                stream = ws if ws.cuda_stream == tc.cuda_stream else wp.stream_from_torch(tc)
                wp.launch(
                    _accumulate_support_wrenches_kernel,
                    dim=d_wp.naconmax,
                    inputs=[
                        int(m_wp.opt.cone), self._terrain_body_id, m_wp.geom_bodyid,
                        self._body_to_support_wp, self._support_to_body_wp,
                        d_wp.contact.geom, d_wp.contact.pos, d_wp.contact.frame, d_wp.contact.friction,
                        d_wp.contact.dim, d_wp.contact.efc_address, d_wp.contact.worldid, d_wp.contact.type,
                        d_wp.contact.adhesion, d_wp.efc.force, int(d_wp.njmax), d_wp.nacon, d_wp.xpos,
                        float(self._wrench_f_scale), float(self._wrench_n_scale), k,
                    ],
                    outputs=[w_all_wp],
                    stream=stream,
                    device=self._wp_device,
                )
        if lagged:
            self.prev_target.copy_(target)

        S1 = self.state()
        f1 = f + 1
        r = self.mdp.reward(S1, f1, a, a_prev)
        term = self.mdp.termination(S1, f1)
        s, s1 = flatten_state(S), flatten_state(S1)
        bad = ~(torch.isfinite(s1).all(-1) & torch.isfinite(r)) | (s1.abs() > 1e3).any(-1) | (r.abs() > 1e2)
        r = torch.where(bad, 0.0, r)
        s1 = torch.where(bad.unsqueeze(-1), s, s1)
        term = term | bad
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout

        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()

        res = {
            "s": s, "a": a.clone(), "a_prev": a_prev, "f": f, "s1": s1, "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "cut": done,
        }
        if self.push_enabled:
            res["cut"] = done | self._push_masked(done)
        if w_all is not None:
            w_all = torch.where(bad.view(-1, 1, 1, 1), torch.zeros_like(w_all), w_all)
            res["w"] = w_all
        return res

    def step_tail_masked(self, out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Update per-bin return & failure-predecessor statistics and run masked reset (no host sync)."""
        done, term, f = out["done"], out["term"], out["f"]
        dw = done.float()
        T = self.ep_step.float()
        boot = torch.where(term, 0.0, (self.gamma**T) * (self.ep_ret / T) / (1 - self.gamma))
        G = self.ep_disc_ret + boot
        self.bin_G.copy_(_bin_ema_w(self.bin_G, self.start_bin, G, dw, 0.8))
        if self.fail_reset > 0:
            fb = self.motion.frame_bin[f.clamp(max=self.motion.num_frames - 1)]
            bf = torch.where(done.any(), self.bin_fail * 0.999, self.bin_fail)
            self.bin_fail.copy_(_bin_ema_w(bf, fb, term.float(), dw, 0.9))
        out["n_done"] = dw.sum()
        out["ep_len_sum"] = (T * dw).sum()
        out["ep_ret_norm_sum"] = (self.ep_ret / (T * MAX_STEP_REWARD) * dw).sum()
        self.reset_masked(done)
        return out

    def step_eval(self, a: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.step_core(a)
        self.failed_eval |= out["term"] & ~self.done_eval
        self.done_eval |= out["done"]
        return out
