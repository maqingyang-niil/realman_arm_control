"""Live-state RM65 teacher. Query act() before stepping, update() after any executed action."""

import math

import torch
from isaaclab.utils.math import combine_frame_transforms, quat_apply_inverse, quat_error_magnitude

from expert_grasp import ExpertGraspController, FailureReason, GraspStage


class ReactiveExpertController:
    """Use the demonstration expert's IK/PD helpers only, never its trajectory or FSM."""

    def __init__(self, env, gravity_compensation=True, max_retries=3):
        if max_retries < 0:
            raise ValueError("max_retries must be nonnegative.")
        self.env = env.unwrapped
        self.control = ExpertGraspController(env, gravity_compensation)
        self.max_retries = max_retries
        self.stage = torch.zeros_like(self.control.stage)
        self.failure_reason = torch.zeros_like(self.stage)
        self.recovery_attempts = torch.zeros_like(self.stage)
        self.recovery_reason_counts = self.stage.new_zeros(len(FailureReason))
        self.direct_transport_steps = torch.zeros_like(self.stage)
        self.lift_transport_steps = torch.zeros_like(self.stage)
        self.contact_steps = torch.zeros_like(self.stage)
        self.loss_steps = torch.zeros_like(self.stage)
        self.close_steps = torch.zeros_like(self.stage)
        self.hold_steps = torch.zeros_like(self.stage)
        self.active = torch.zeros_like(self.stage, dtype=torch.bool)
        self.success_ever = torch.zeros_like(self.active)
        self.carrying = torch.zeros_like(self.active)
        self.closing = torch.zeros_like(self.active)
        self.descending = torch.zeros_like(self.active)
        self.retreat = torch.zeros_like(self.active)
        self.lifting = torch.zeros_like(self.active)
        self.grip_quat = torch.zeros_like(self.control.target_quat)
        self.grip_pos = torch.zeros_like(self.control.target_pos)
        table = self.env.cfg.scene.table
        self.table_z = self.env.scene.env_origins[:, 2] + table.init_state.pos[2] + table.spawn.size[2] / 2
        self.half_size = self.grip_pos.new_tensor(self.env.cfg.scene.object.spawn.size) / 2
        self.up = self.grip_pos.new_tensor([0., 0., 1.]).expand_as(self.grip_pos)
        self.hold_duration = math.ceil(0.5 / self.env.step_dt)
        self.close_timeout = math.ceil(0.55 / self.env.step_dt)

    def _state(self):
        c = self.control
        pos = c.grasp_frame.data.target_pos_w.torch[:, 0, :]
        quat = c.grasp_frame.data.target_quat_w.torch[:, 0, :]
        obj = c.object.data.root_pos_w.torch
        obj_q = c.object.data.root_quat_w.torch
        speed = c.object.data.root_lin_vel_w.torch.norm(dim=-1)
        forces = c.finger_contact_forces()
        cmd = self.env.command_manager.get_command("object_pose")[:, :3]
        goal, _ = combine_frame_transforms(c.robot.data.root_pos_w.torch, c.robot.data.root_quat_w.torch, cmd)
        valid = torch.isfinite(torch.cat((pos, quat, obj, obj_q, forces, goal, speed[:, None]), dim=-1)).all(-1)
        valid &= (quat.norm(dim=-1) > 0.5) & (obj_q.norm(dim=-1) > 0.5)
        extent = (quat_apply_inverse(obj_q, self.up).abs() * self.half_size).sum(-1)
        clearance = obj[:, 2] - extent - self.table_z
        contact = (forces > 0.1).all(-1)
        return pos, quat, obj, goal, speed, clearance, contact, valid

    @torch.inference_mode()
    def reset(self, env_ids=None):
        """Initialize selected rows after warmup, without resetting physics or other rows."""
        mask = torch.zeros_like(self.active)
        mask[slice(None) if env_ids is None else env_ids] = True
        pos, quat, obj, _, _, clearance, contact, valid = self._state()
        for buf in (self.failure_reason, self.recovery_attempts, self.direct_transport_steps, self.lift_transport_steps,
                    self.contact_steps, self.loss_steps, self.close_steps, self.hold_steps, self.success_ever,
                    self.closing, self.descending, self.retreat, self.lifting):
            buf[mask] = 0
        self.active[mask] = valid[mask]
        self.stage[mask] = GraspStage.PRE_GRASP
        invalid = mask & ~valid
        self.stage[invalid] = GraspStage.FAILED
        self.failure_reason[invalid] = FailureReason.NON_FINITE
        holding = mask & valid & contact & (self.env.action_manager.action[:, 6] <= 0)
        self.carrying[mask] = holding[mask]
        self.grip_quat[mask] = quat[mask]
        self.grip_pos[mask] = pos[mask]
        self.lifting[holding] = clearance[holding] < 0.02
        self.stage[holding] = GraspStage.TRANSPORT
        return {"holding": holding, "regrasp": mask & valid & ~holding, "invalid": invalid}

    @torch.inference_mode()
    def recover_from_state(self, active):
        self.active.zero_()
        self.recovery_reason_counts.zero_()
        return self.reset(active)

    @torch.inference_mode()
    def act(self):
        """Return [N,7] labels without stepping physics or advancing timers. Use active as validity mask."""
        pos, quat, obj, goal, speed, clearance, contact, valid = self._state()
        pre, down = self.control.compute_pregrasp_pose()
        grip = obj + self.up * 0.004
        xy = (pos[:, :2] - obj[:, :2]).norm(dim=-1)
        angle = quat_error_magnitude(quat, down)
        # During DAgger the student may ignore the close label and move away.
        self.closing &= ~((~contact) & ((grip - pos).norm(dim=-1) > 0.018))
        free = self.active & ~self.carrying & ~self.closing
        # Open and withdraw vertically before moving sideways after a missed grasp.
        self.retreat |= free & (pos[:, 2] < pre[:, 2] - 0.025) & ((xy > 0.018) | (angle > 0.15))
        self.retreat &= pos[:, 2] < pre[:, 2] - 0.005
        aligned = (xy < 0.007) & (angle < 0.08) & (speed < 0.04)
        self.descending = free & ~self.retreat & (self.descending | aligned) & (xy < 0.014) & (angle < 0.12)
        start_close = self.descending & ((grip - pos).norm(dim=-1) < 0.005) & aligned
        self.closing |= start_close
        self.grip_pos[start_close] = grip[start_close]
        self.grip_quat[start_close] = down[start_close]
        target = torch.where(self.retreat[:, None], pos + self.up * 0.012, pre)
        descent = grip - pos
        descent[:, 2].clamp_(min=-0.004, max=0.004)
        target = torch.where(self.descending[:, None], pos + descent, target)
        target = torch.where(self.closing[:, None], self.grip_pos, target)
        # Track measured object error, including small slips, with a bounded Cartesian increment.
        error = goal - obj
        delta = error * (0.008 / error.norm(dim=-1, keepdim=True).clamp_min(0.008))
        self.lifting &= self.carrying & (clearance < 0.025)
        self.lifting |= self.carrying & (clearance < 0.015)
        delta = torch.where(self.lifting[:, None], self.up * 0.006, delta)
        delta = torch.where(contact[:, None], delta, 0.0)
        target = torch.where(self.carrying[:, None], pos + delta, target)
        closed = self.carrying | self.closing
        orientation = torch.where(closed[:, None], self.grip_quat, down)
        self.stage[free] = GraspStage.PRE_GRASP
        self.stage[self.descending] = GraspStage.APPROACH
        self.stage[self.closing] = GraspStage.GRASP
        self.stage[self.carrying & self.active] = GraspStage.TRANSPORT
        self.stage[self.carrying & self.active & (error.norm(dim=-1) < 0.01)] = GraspStage.HOLD
        self.stage[self.active & (self.hold_steps >= self.hold_duration)] = GraspStage.SUCCESS
        action = self.control.compute_action(target, orientation, torch.where(closed, -1., 1.), self.control.stage_joint_delta_limits[self.stage])
        bad = self.active & (~valid | ~torch.isfinite(action).all(-1))
        self._fail(bad, FailureReason.NON_FINITE)
        return torch.where(self.active[:, None], action, 0.0)

    def _fail(self, mask, reason):
        self.failure_reason[mask] = reason
        self.stage[mask] = GraspStage.FAILED
        self.active[mask] = False
        self.carrying[mask] = False
        self.closing[mask] = False

    @torch.inference_mode()
    def update(self, terminated, truncated):
        """Only actual contact and executed gripper commands advance the grasp timers."""
        done = terminated | truncated
        self._fail(self.active & done & (self.stage != GraspStage.SUCCESS), FailureReason.EPISODE_ENDED)
        self.active[done] = False
        _, quat, obj, goal, speed, clearance, contact, valid = self._state()
        self._fail(self.active & ~valid, FailureReason.NON_FINITE)
        closed = self.env.action_manager.action[:, 6] <= 0
        self.direct_transport_steps += (self.active & (self.stage == GraspStage.TRANSPORT) & ~self.lifting).long()
        self.lift_transport_steps += (self.active & self.carrying & self.lifting).long()
        self.contact_steps = torch.where(self.active & contact & closed, self.contact_steps + 1, 0)
        self.close_steps = torch.where(self.active & self.closing & closed, self.close_steps + 1, 0)
        self.loss_steps = torch.where(self.active & self.carrying & ~contact, self.loss_steps + 1, 0)
        grasped = self.active & ~self.carrying & (self.contact_steps >= 3)
        self.grip_quat[grasped] = quat[grasped]
        self.carrying |= grasped
        self.closing[grasped] = False
        self.lifting[grasped] = clearance[grasped] < 0.02
        lost = self.active & self.carrying & (self.loss_steps >= 3)
        missed = self.active & self.closing & (self.close_steps >= self.close_timeout)
        for mask, reason in ((lost, FailureReason.GRASP_LOST), (missed, FailureReason.STAGE_TIMEOUT)):
            retry = mask & (self.recovery_attempts < self.max_retries)
            self._fail(mask & ~retry, reason)
            self.recovery_reason_counts[int(reason)] += retry.sum()
            self.recovery_attempts[retry] += 1
            self.retreat[retry] = True
            self.carrying[retry] = self.closing[retry] = self.descending[retry] = False
            self.stage[retry] = GraspStage.PRE_GRASP
        stable = self.active & self.carrying & contact & (speed < 0.03) & ((goal - obj).norm(dim=-1) < 0.01)
        self.hold_steps = torch.where(stable, self.hold_steps + 1, 0)
        success = self.hold_steps >= self.hold_duration
        self.success_ever |= success
        self.stage[self.active & (self.stage == GraspStage.SUCCESS) & ~success] = GraspStage.TRANSPORT
        self.stage[success] = GraspStage.SUCCESS
