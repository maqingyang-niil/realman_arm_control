"""DAgger teacher using the demonstration controller's trajectories and transitions."""

import torch
from isaaclab.utils.math import quat_apply_inverse

from expert_grasp import ExpertGraspController, FailureReason, GraspStage


class ReactiveExpertController(ExpertGraspController):
    def __init__(self, env, gravity_compensation=True, max_retries=3):
        if max_retries < 0:
            raise ValueError("max_retries must be nonnegative.")
        super().__init__(env, gravity_compensation)
        self.max_retries = max_retries
        self.issued_action = torch.zeros_like(self.env.action_manager.action)
        self.active = torch.zeros_like(self.env_done)
        self.success_ever = torch.zeros_like(self.active)
        self.recovery_attempts = torch.zeros_like(self.stage)
        self.recovery_reason_counts = self.stage.new_zeros(len(FailureReason))
        self.direct_transport_steps = torch.zeros_like(self.stage)
        self.lift_transport_steps = torch.zeros_like(self.stage)
        self.stage.fill_(GraspStage.FAILED)
        table = self.env.cfg.scene.table
        self.table_z = self.env.scene.env_origins[:, 2] + table.init_state.pos[2] + table.spawn.size[2] / 2
        self.half_size = self.target_pos.new_tensor(self.env.cfg.scene.object.spawn.size) / 2
        self.up = self.target_pos.new_tensor([0., 0., 1.]).expand_as(self.target_pos)

    def _grasp_contact(self, forces):
        # During mixed control the student may ignore the teacher's close command.
        return super()._grasp_contact(forces) & (self.env.action_manager.action[:, 6] <= 0)

    def _holding(self):
        return self._grasp_contact(self.finger_contact_forces())

    def _resume_transport(self, ids):
        if not ids.numel():
            return
        pos = self.grasp_frame.data.target_pos_w.torch[:, 0]
        quat = self.grasp_frame.data.target_quat_w.torch[:, 0]
        obj = self.object.data.root_pos_w.torch
        self.gripper_closed[ids] = True
        self.target_quat[ids] = quat[ids]
        self._enter_stage(ids, GraspStage.TRANSPORT, pos, quat, obj)
        obj_q = self.object.data.root_quat_w.torch[ids]
        extent = (quat_apply_inverse(obj_q, self.up[ids]).abs() * self.half_size).sum(-1)
        clear = ids[obj[ids, 2] - extent - self.table_z[ids] >= self.transport_min_object_rise]
        # Parent's diagonal path starts at start_pos + waypoint_height.
        self.stage_start_pos[clear, 2] -= self.transport_waypoint_height
        self.transport_start_step[clear] = 0

    @torch.inference_mode()
    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        super().reset(ids)
        for buf in (self.recovery_attempts, self.direct_transport_steps, self.lift_transport_steps, self.success_ever):
            buf[ids] = 0
        mask = torch.zeros_like(self.active)
        mask[ids] = True
        quat = self.grasp_frame.data.target_quat_w.torch[:, 0]
        valid = torch.isfinite(self.stage_start_pos).all(-1) & torch.isfinite(self.target_pos).all(-1)
        valid &= torch.isfinite(quat).all(-1) & (quat.norm(dim=-1) > 0.5)
        self.active[ids] = valid[ids]
        invalid = mask & ~valid
        self.stage[invalid] = GraspStage.FAILED
        self.failure_reason[invalid] = FailureReason.NON_FINITE
        holding = mask & valid & self._holding()
        self._resume_transport(holding.nonzero(as_tuple=True)[0])
        return {"holding": holding, "regrasp": mask & valid & ~holding, "invalid": invalid}

    def recover_from_state(self, active):
        self.active.zero_()
        self.stage.fill_(GraspStage.FAILED)
        self.recovery_reason_counts.zero_()
        return self.reset(active.nonzero(as_tuple=True)[0])

    @torch.inference_mode()
    def act(self):
        action = super().act()
        self.issued_action.copy_(action)
        self.active &= ~self.invalid_action
        self.failure_reason[self.invalid_action] = FailureReason.NON_FINITE
        self.stage[self.invalid_action] = GraspStage.FAILED
        return torch.where(self.active[:, None], action, 0.0)

    @torch.inference_mode()
    def update(self, terminated, truncated):
        done = terminated | truncated
        running = self.active & ~done
        # Keep supervising after success, including slips during the remaining episode.
        self.stage[running & (self.stage == GraspStage.SUCCESS)] = GraspStage.HOLD
        transport = running & (self.stage == GraspStage.TRANSPORT)
        self.direct_transport_steps += (transport & (self.transport_start_step >= 0)).long()
        self.lift_transport_steps += (transport & (self.transport_start_step < 0)).long()
        super().update(terminated, truncated)
        self.active[done] = False
        self.success_ever |= running & (self.stage == GraspStage.SUCCESS)

        # Replan from the measured pose if a student falls behind the reference.
        pos = self.grasp_frame.data.target_pos_w.torch[:, 0]
        obj = self.object.data.root_pos_w.torch
        reference, _ = self._reference_path(self.stage_steps)
        lag = (reference - pos).norm(dim=-1)
        changed = (self.env.action_manager.action - self.issued_action).abs().amax(-1) > 1e-5
        student = running & changed
        approach = student & (self.stage == GraspStage.APPROACH)
        held = running & self._holding()
        # A student may close before the teacher reaches the planned grasp pose.
        early_grasp = student & held & (self.stage < GraspStage.GRASP)
        self._resume_transport(early_grasp.nonzero(as_tuple=True)[0])
        approach &= ~early_grasp
        # Preserve the normal PD tracking lag. Only rebase substantial deviations.
        behind = approach & (lag > 0.04)
        self.stage_start_pos[behind] = pos[behind]
        self.stage_steps[behind] = 0

        # A shifted grasp changes the EE target even when both fingers still touch.
        holding = self.stage == GraspStage.HOLD
        moving = self.stage == GraspStage.TRANSPORT
        quat = self.grasp_frame.data.target_quat_w.torch[:, 0]
        slip = (quat_apply_inverse(quat, obj - pos) - self.grasp_relative_pos).norm(dim=-1)
        goal_error = (self.object_goal - obj).norm(dim=-1)
        replan = held & ((holding & (goal_error > 0.01)) | (student & moving & (lag > 0.025)) | ((holding | moving) & (slip > 0.005)))
        self._resume_transport(replan.nonzero(as_tuple=True)[0])

        failed = running & (self.stage == GraspStage.FAILED)
        retry = failed & (self.failure_reason != FailureReason.NON_FINITE) & (self.recovery_attempts < self.max_retries)
        self.active[failed & ~retry] = False
        if retry.any():
            self.recovery_attempts[retry] += 1
            self.recovery_reason_counts += torch.bincount(self.failure_reason[retry], minlength=len(FailureReason))
            super().reset(retry.nonzero(as_tuple=True)[0])
            self._resume_transport((retry & self._holding()).nonzero(as_tuple=True)[0])
