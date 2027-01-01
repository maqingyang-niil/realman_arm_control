import argparse
import math
import time
from isaaclab.app import add_launcher_args, launch_simulation

import gymnasium as gym
import torch
from enum import IntEnum
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_tasks.core.lift import mdp as lift_mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_apply_inverse, quat_error_magnitude

import realman_arm_control.tasks.reach.config.rm65  # noqa: F401 - register the task

class GraspStage(IntEnum):
    PRE_GRASP=0
    APPROACH=1
    GRASP=2
    TRANSPORT=3
    HOLD=4
    SUCCESS=5
    FAILED=6

class FailureReason(IntEnum):
    NONE = 0
    EPISODE_ENDED = 1
    NON_FINITE = 2
    OBJECT_DISPLACED = 3
    GRASP_LOST = 4
    COMMAND_CHANGED = 5
    STAGE_TIMEOUT = 6
    HOLD_UNSTABLE = 7


class ExpertGraspController:
    def __init__(self,env,gravity_compensation=True):
        self.env=env.unwrapped
        self.gravity_compensation=gravity_compensation
        self.robot=self.env.scene["robot"]
        self.object=self.env.scene["object"]
        self.grasp_frame=self.env.scene["grasp_frame"]
        self.grasp_offset=torch.tensor(self.grasp_frame.cfg.target_frames[0].offset.pos, device=self.env.device)
        self.arm_action_scale=self.env.cfg.actions.arm_action.scale
        self.robot_cfg=SceneEntityCfg(
            "robot",
            joint_names=["joint[1-6]"],
            body_names=["hand"],
        )
        self.robot_cfg.resolve(self.env.scene)

        self.ik_cfg=DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=False,
            ik_method="dls",
        )
        self.ik_controller=DifferentialIKController(
            cfg=self.ik_cfg,
            num_envs=self.env.num_envs,
            device=self.env.device,
        )

        self.hand_id=self.robot_cfg.body_ids[0]#pyright:ignore
        self.jacobian_body_id=self.hand_id-1 if self.robot.is_fixed_base else self.hand_id
        self.jacobian_joint_ids=[
            i+self.robot.num_base_dofs
            for i in self.robot_cfg.joint_ids#pyright:ignore
        ]
        self.stage=torch.zeros(self.env.num_envs,dtype=torch.long,device=self.env.device)
        self.stage_steps=torch.zeros_like(self.stage)
        self.stable_steps=torch.zeros_like(self.stage)
        self.target_pos=torch.zeros((self.env.num_envs,3),device=self.env.device)
        self.target_quat=torch.zeros((self.env.num_envs,4),device=self.env.device)
        self.stage_start_pos=torch.zeros_like(self.target_pos)
        self.stage_start_object_pos=torch.zeros_like(self.target_pos)
        self.grasp_relative_pos=torch.zeros_like(self.target_pos)
        self.object_goal=torch.zeros_like(self.target_pos)
        self.goal_command=torch.zeros_like(self.target_pos)
        self.contact_loss_steps=torch.zeros_like(self.stage)
        self.transport_start_step=torch.full_like(self.stage,-1)
        self.transport_waypoint_height=0.03
        self.transport_min_object_rise=0.02
        self.failure_reason=torch.zeros_like(self.stage)
        self.gripper_closed=torch.zeros_like(self.stage,dtype=torch.bool)
        self.env_done=torch.zeros_like(self.gripper_closed)
        self.invalid_action=torch.zeros_like(self.gripper_closed)

        # Indexed by GraspStage. Zero speed means a fixed pose command.
        self.stage_speeds=self.target_pos.new_tensor([0.0,0.05,0.0,0.10,0.0,0.0,0.0])
        self.stage_limits=self.stage.new_tensor([240,240,90,180,120,0,0])
        self.required_steps=self.stage.new_tensor([math.ceil(0.1/self.env.step_dt),1,math.ceil(0.3/self.env.step_dt),1,math.ceil(0.5/self.env.step_dt),0,0])
        self.stage_joint_delta_limits = self.target_pos.new_tensor([0.04, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03])


    def compute_ik(self,target_pos,target_quat):
        joint_pos=self.robot.data.joint_pos.torch[:,self.robot_cfg.joint_ids]
        hand_pos=self.robot.data.body_link_pos_w.torch[:,self.hand_id]
        hand_quat=self.robot.data.body_link_quat_w.torch[:,self.hand_id]
        jacobian=self.robot.data.body_link_jacobian_w.torch[:,self.jacobian_body_id]
        jacobian=jacobian[:, :, self.jacobian_joint_ids]
        command=torch.cat((target_pos, target_quat),dim=-1)
        self.ik_controller.set_command(command)
        target_joint_pos=self.ik_controller.compute(
            hand_pos,
            hand_quat,
            jacobian,
            joint_pos,
        )

        return target_joint_pos

    def compute_grasp_ik(self, target_pos, target_quat):
        # Grasp frame and hand have the same orientation; compensate their translation.
        hand_target_pos = target_pos - quat_apply(target_quat, self.grasp_offset)
        return self.compute_ik(hand_target_pos, target_quat)

    def compute_gravity_offset(self):
        # The relative-position PD actuator produces Kp * delta_q at zero velocity.
        if not self.gravity_compensation:
            return self.target_pos.new_zeros((self.env.num_envs, len(self.robot_cfg.joint_ids)))# pyright:ignore
        stiffness = self.robot.data.joint_stiffness.torch[:, self.robot_cfg.joint_ids]
        gravity_torque = self.robot.data.gravity_compensation_forces.torch[:, self.jacobian_joint_ids]
        return torch.where(stiffness > 0.0, gravity_torque / stiffness.clamp_min(1.0e-6), 0.0)

    def limit_total_joint_delta(self, delta_joint_pos):
        joint_pos = self.robot.data.joint_pos.torch[:, self.robot_cfg.joint_ids]
        joint_limits = self.robot.data.soft_joint_pos_limits.torch[:, self.robot_cfg.joint_ids]
        stiffness = self.robot.data.joint_stiffness.torch[:, self.robot_cfg.joint_ids]
        effort_limits = self.robot.data.joint_effort_limits.torch[:, self.robot_cfg.joint_ids]
        # Bound the combined target at this control step and its proportional torque.
        delta_joint_pos = (joint_pos + delta_joint_pos).clamp(joint_limits[..., 0], joint_limits[..., 1]) - joint_pos
        max_delta = effort_limits / stiffness.clamp_min(1.0e-6)
        return delta_joint_pos.clamp(-max_delta, max_delta)

    def compute_action(self, target_pos, target_quat, gripper=1.0,max_delta=0.02):
        target_joint_pos = self.compute_grasp_ik(target_pos, target_quat)
        joint_pos = self.robot.data.joint_pos.torch[:, self.robot_cfg.joint_ids]
        joint_limits = self.robot.data.soft_joint_pos_limits.torch[:, self.robot_cfg.joint_ids]
        target_joint_pos = target_joint_pos.clamp(joint_limits[..., 0], joint_limits[..., 1])
        limit=torch.as_tensor(max_delta,device=joint_pos.device,dtype=joint_pos.dtype).expand(self.env.num_envs).unsqueeze(-1)
        # Limit only the motion contribution. The static gravity offset is additional.
        delta = target_joint_pos - joint_pos
        # Preserve the IK direction during descent without slowing transport.
        scale = (limit / delta.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.0)
        descending = (self.stage == GraspStage.APPROACH).unsqueeze(-1)
        delta_joint_pos = torch.where(descending, delta * scale, delta.clamp(-limit, limit))
        if self.gravity_compensation:
            delta_joint_pos = self.limit_total_joint_delta(delta_joint_pos + self.compute_gravity_offset())
        arm_action = delta_joint_pos / self.arm_action_scale
        gripper_action = torch.as_tensor(gripper, dtype=arm_action.dtype, device=arm_action.device).expand(self.env.num_envs).unsqueeze(-1)
        return torch.cat((arm_action, gripper_action), dim=-1)

    def compute_pregrasp_pose(self):
        target_pos=self.object.data.root_pos_w.torch.clone()
        target_pos[:,2]+=0.12
        target_quat=target_pos.new_tensor(
            [1.0,0.0,0.0,0.0]
        ).repeat(self.env.num_envs,1)
        return target_pos,target_quat

    def compute_approach_pose(self):
        # Lower the grasp center 1 cm below the top face of the 4 cm tall block.
        target_pos, target_quat = self.compute_pregrasp_pose()
        target_pos[:, 2] = self.object.data.root_pos_w.torch[:, 2] + 0.004
        return target_pos, target_quat

    def finger_contact_forces(self):
        sensor_names = ["left_finger_object_contact", "right_finger_object_contact"]
        forces = torch.stack([self.env.scene.sensors[name].data.normal_force_matrix_w.torch.view(self.env.num_envs, 3) for name in sensor_names], dim=1)
        return torch.linalg.norm(forces, dim=-1)

    @torch.inference_mode()
    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.stage[ids] = GraspStage.PRE_GRASP
        self.stage_steps[ids] = 0
        self.stable_steps[ids] = 0
        self.contact_loss_steps[ids] = 0
        self.transport_start_step[ids] = -1
        self.failure_reason[ids] = FailureReason.NONE
        self.gripper_closed[ids] = False
        self.env_done[ids] = False
        self.invalid_action[ids] = False
        self.grasp_relative_pos[ids] = 0.0
        self.object_goal[ids] = 0.0
        self.goal_command[ids] = 0.0

        target_pos, target_quat = self.compute_pregrasp_pose()
        self.target_pos[ids] = target_pos[ids]
        self.target_quat[ids] = target_quat[ids]
        self.stage_start_pos[ids] = self.grasp_frame.data.target_pos_w.torch[ids, 0, :]
        self.stage_start_object_pos[ids] = self.object.data.root_pos_w.torch[ids]
        self.ik_controller.reset(env_ids)

    def _reference_path(self, steps):
        speed = self.stage_speeds[self.stage]
        travel = speed * steps * self.env.step_dt
        # Keep the descent reference directly above the object, including after replanning.
        start = self.stage_start_pos.clone()
        approach = self.stage == GraspStage.APPROACH
        start[:, :2] = torch.where(approach[:, None], self.target_pos[:, :2], start[:, :2])
        distance = torch.linalg.norm(self.target_pos - start, dim=-1)
        fraction = torch.where(speed > 0, (travel / distance.clamp_min(1.0e-6)).clamp_max(1.0), 1.0)
        reference_pos = torch.lerp(start, self.target_pos, fraction[:, None])

        # TRANSPORT first clears the support surface, then moves directly to the goal.
        waypoint = self.stage_start_pos.clone()
        waypoint[:, 2] += self.transport_waypoint_height
        vertical_fraction = (travel / self.transport_waypoint_height).clamp_max(1.0)
        vertical_pos = torch.lerp(self.stage_start_pos, waypoint, vertical_fraction[:, None])
        diagonal_started = self.transport_start_step >= 0
        diagonal_travel = speed * (steps - self.transport_start_step).clamp_min(0) * self.env.step_dt
        diagonal_distance = torch.linalg.norm(self.target_pos - waypoint, dim=-1)
        diagonal_fraction = (diagonal_travel / diagonal_distance.clamp_min(1.0e-6)).clamp_max(1.0)
        diagonal_pos = torch.lerp(waypoint, self.target_pos, diagonal_fraction[:, None])
        transport_pos = torch.where(diagonal_started[:, None], diagonal_pos, vertical_pos)
        transporting = self.stage == GraspStage.TRANSPORT
        reference_pos = torch.where(transporting[:, None], transport_pos, reference_pos)
        path_done = torch.where(transporting, diagonal_started & (diagonal_fraction >= 1.0), fraction >= 1.0)
        return reference_pos, path_done

    @torch.inference_mode()
    def act(self):
        # Use the next reference point, but advance counters only after env.step().
        reference_pos, _ = self._reference_path(self.stage_steps + 1)
        gripper = torch.where(self.gripper_closed, -1.0, 1.0)
        action = self.compute_action(reference_pos, self.target_quat, gripper,self.stage_joint_delta_limits[self.stage])# pyright:ignore
        self.invalid_action.copy_(~torch.isfinite(action).all(dim=-1))
        stop = (self.stage == GraspStage.FAILED) | self.env_done | self.invalid_action
        action[:, :6] = torch.where(stop[:, None], 0.0, action[:, :6])
        action[:, 6] = torch.where(self.env_done, 1.0, gripper)
        return action

    def _enter_stage(self, ids, next_stage, grasp_pos, grasp_quat, object_pos):
        self.stage[ids] = next_stage
        if next_stage == GraspStage.SUCCESS:
            return
        self.stage_steps[ids] = 0
        self.stable_steps[ids] = 0
        self.stage_start_pos[ids] = grasp_pos[ids]
        self.stage_start_object_pos[ids] = object_pos[ids]

        if next_stage == GraspStage.APPROACH:
            target_pos, target_quat = self.compute_approach_pose()
            self.target_pos[ids] = target_pos[ids]
            self.target_quat[ids] = target_quat[ids]
        elif next_stage == GraspStage.GRASP:
            self.gripper_closed[ids] = True
        elif next_stage == GraspStage.TRANSPORT:
            # Capture the actual grasp immediately after closing; retain it for slip detection.
            self.grasp_relative_pos[ids] = quat_apply_inverse(grasp_quat[ids], object_pos[ids] - grasp_pos[ids])
            self.contact_loss_steps[ids] = 0
            self.transport_start_step[ids] = -1
            # Transform the commanded object position, then compensate the measured grasp offset.
            command = self.env.command_manager.get_command("object_pose")[ids, :3]
            self.goal_command[ids] = command
            goal, _ = combine_frame_transforms(self.robot.data.root_pos_w.torch[ids], self.robot.data.root_quat_w.torch[ids], command)
            self.object_goal[ids] = goal
            self.target_pos[ids] = goal - quat_apply(self.target_quat[ids], self.grasp_relative_pos[ids])
        # GRASP and HOLD intentionally keep the preceding target pose.

    def _grasp_contact(self, forces):
        return (forces > 0.1).all(dim=-1)

    @torch.inference_mode()
    def update(self, terminated, truncated):
        # Snapshot the old stages so an environment can advance at most once per physics step.
        stage = self.stage.clone()
        active = stage < GraspStage.SUCCESS
        done = terminated | truncated
        self.env_done |= done
        self.gripper_closed[done] = False
        running = active & (~done)
        self.stage_steps[running] += 1

        grasp_pos = self.grasp_frame.data.target_pos_w.torch[:, 0, :]
        grasp_quat = self.grasp_frame.data.target_quat_w.torch[:, 0, :]
        object_pos = self.object.data.root_pos_w.torch
        # Track the latest object position only before committing to the approach.
        pregrasp = running & (stage == GraspStage.PRE_GRASP)
        pregrasp_pos, _ = self.compute_pregrasp_pose()
        self.target_pos[pregrasp] = pregrasp_pos[pregrasp]
        forces = self.finger_contact_forces()
        position_error = torch.linalg.norm(self.target_pos - grasp_pos, dim=-1)
        orientation_error = quat_error_magnitude(self.target_quat, grasp_quat)
        object_speed = torch.linalg.norm(self.object.data.root_lin_vel_w.torch, dim=-1)
        object_displacement = torch.linalg.norm(object_pos - self.stage_start_object_pos, dim=-1)
        target_error = torch.linalg.norm(self.object_goal - object_pos, dim=-1)
        contact = self._grasp_contact(forces)
        relative_pos = quat_apply_inverse(grasp_quat, object_pos - grasp_pos)
        slip = torch.linalg.norm(relative_pos - self.grasp_relative_pos, dim=-1)
        carrying = running & (stage >= GraspStage.TRANSPORT)
        goal_stage = carrying
        self.contact_loss_steps[carrying] = torch.where(contact[carrying], 0, self.contact_loss_steps[carrying] + 1)

        # Determine failures from the actual post-step state. Done rows may already have auto-reset.
        reason = torch.zeros_like(self.failure_reason)
        finite = torch.isfinite(grasp_pos).all(dim=-1) & torch.isfinite(grasp_quat).all(dim=-1) & (grasp_quat.norm(dim=-1) > 0.5) & torch.isfinite(object_pos).all(dim=-1) & torch.isfinite(forces).all(dim=-1) & torch.isfinite(object_speed) & torch.isfinite(orientation_error)
        displaced = ((stage == GraspStage.APPROACH) & (object_displacement > 0.01)) | ((stage == GraspStage.GRASP) & (object_displacement > 0.02))
        command_changed = goal_stage & (self.env.command_manager.get_command("object_pose")[:, :3] != self.goal_command).any(dim=-1)
        for mask, code in ((done, FailureReason.EPISODE_ENDED), (~finite | self.invalid_action, FailureReason.NON_FINITE), (displaced, FailureReason.OBJECT_DISPLACED), (carrying & ((self.contact_loss_steps >= 3) | (slip > 0.01)), FailureReason.GRASP_LOST), (command_changed, FailureReason.COMMAND_CHANGED)):
            reason = torch.where(active & (reason == FailureReason.NONE) & mask, int(code), reason)

        # Permit lateral motion only after both the vertical reference and real object clearance.
        object_rise = object_pos[:, 2] - self.stage_start_object_pos[:, 2]
        vertical_reference_done = self.stage_steps * self.env.step_dt * self.stage_speeds[stage] >= self.transport_waypoint_height - 1.0e-6
        clearance_reached = running & (stage == GraspStage.TRANSPORT) & (self.transport_start_step < 0) & vertical_reference_done & (object_rise >= self.transport_min_object_rise) & contact & (slip <= 0.01) & (reason == FailureReason.NONE)
        self.transport_start_step[clearance_reached] = self.stage_steps[clearance_reached]

        # Reuse the verified stage-specific thresholds and sustained-contact timers.
        pose_ok = (position_error < 0.005) & (orientation_error < 0.05)
        _, path_done = self._reference_path(self.stage_steps)
        settled = contact & pose_ok & (object_speed < 0.03)
        # Contact with a supported object may displace the grasp frame from its approach target.
        grasp_settled = contact & (position_error < 0.012) & (orientation_error < 0.05) & (object_speed < 0.03)
        hand = self.robot.data
        omega = hand.body_link_ang_vel_w.torch[:, self.hand_id]
        offset = grasp_pos - hand.body_link_pos_w.torch[:, self.hand_id]
        grasp_vel = hand.body_link_lin_vel_w.torch[:, self.hand_id] + torch.cross(omega, offset, dim=-1)
        aligned = (position_error < 0.003) & (orientation_error < 0.03) & (object_speed < 0.03)
        pregrasp_ready = aligned & (grasp_vel.norm(dim=-1) < 0.02) & (omega.norm(dim=-1) < 0.1)
        conditions = (pregrasp_ready, path_done & pose_ok, grasp_settled, path_done & settled & (target_error < 0.01), settled & (target_error < 0.01))
        stable = torch.zeros_like(active)
        for i, condition in enumerate(conditions):
            stable |= (stage == i) & condition
        eligible = running & (reason == FailureReason.NONE)
        self.stable_steps[eligible] = torch.where(stable[eligible], self.stable_steps[eligible] + 1, 0)

        completed = eligible & (self.stable_steps >= self.required_steps[stage])
        timed_out = eligible & (~completed) & (self.stage_steps >= self.stage_limits[stage])
        reason[timed_out] = FailureReason.STAGE_TIMEOUT
        failed = active & (reason != FailureReason.NONE)
        self.failure_reason[failed] = reason[failed]
        self.stage[failed] = GraspStage.FAILED

        for i in range(int(GraspStage.SUCCESS)):
            ids = (completed & (stage == i)).nonzero(as_tuple=True)[0]
            if ids.numel():
                self._enter_stage(ids, GraspStage(i + 1), grasp_pos, grasp_quat, object_pos)



@torch.inference_mode()
def track_pose(env, expert, target_pos, target_quat, stage, real_time, max_steps=240, descent_speed=None, position_tolerance=0.01, orientation_tolerance=0.1):
    reference_pos = target_pos.clone()
    initial_pos = expert.grasp_frame.data.target_pos_w.torch[:, 0, :].clone()
    object_start = expert.object.data.root_pos_w.torch.clone()
    max_displacement = target_pos.new_zeros(expert.env.num_envs)
    max_descent_speed = target_pos.new_zeros(expert.env.num_envs)
    max_contact = target_pos.new_zeros(expert.env.num_envs)
    previous_z = initial_pos[:, 2].clone()

    for step in range(max_steps):
        start_time = time.perf_counter()
        if descent_speed is not None:
            # Advance the reference, rather than commanding the final low pose immediately.
            reference_pos[:, 2] = torch.maximum(initial_pos[:, 2] - descent_speed * (step + 1) * expert.env.step_dt, target_pos[:, 2])

        action = expert.compute_action(reference_pos, target_quat, gripper=1.0)
        if not torch.isfinite(action).all():
            raise RuntimeError(f"Non-finite expert action during {stage}.")
        _, _, terminated, truncated, _ = env.step(action)
        if (terminated | truncated).any():
            raise RuntimeError(f"Episode terminated during {stage} at step {step + 1}.")

        grasp_pos = expert.grasp_frame.data.target_pos_w.torch[:, 0, :]
        grasp_quat = expert.grasp_frame.data.target_quat_w.torch[:, 0, :]
        error = torch.linalg.norm(target_pos - grasp_pos, dim=-1)
        orientation_error = quat_error_magnitude(target_quat, grasp_quat)
        reached = (error < position_tolerance) & (orientation_error < orientation_tolerance)

        if descent_speed is not None:
            reached &= reference_pos[:, 2] <= target_pos[:, 2]
            displacement = torch.linalg.norm(expert.object.data.root_pos_w.torch - object_start, dim=-1)
            contact = lift_mdp.contact_count(expert.env, threshold=0.01, sensor_names=["left_finger_object_contact", "right_finger_object_contact"])
            max_displacement = torch.maximum(max_displacement, displacement)
            max_contact = torch.maximum(max_contact, contact)
            max_descent_speed = torch.maximum(max_descent_speed, (previous_z - grasp_pos[:, 2]) / expert.env.step_dt)
            previous_z.copy_(grasp_pos[:, 2])
            if (displacement > 0.01).any():
                raise RuntimeError(f"Object moved more than 1 cm during {stage}: {displacement.tolist()} m.")

        if step == 0 or (step + 1) % 10 == 0:
            print(f"{stage} step {step + 1:03d} | Position error [m]: {error.tolist()} | Orientation error [rad]: {orientation_error.tolist()}")
        if real_time:
            time.sleep(max(0.0, expert.env.step_dt - (time.perf_counter() - start_time)))
        if reached.all():
            break

    print(f"{stage} final grasp position:", grasp_pos)
    print(f"{stage} final position error [m]:", error.tolist())
    print(f"{stage} final orientation error [rad]:", orientation_error.tolist())
    print(f"{stage} reached: {int(reached.sum().item())}/{expert.env.num_envs} in {step + 1} steps")
    if descent_speed is not None:
        print("Max object displacement [m]:", max_displacement.tolist())
        print("Max actual downward speed [m/s]:", max_descent_speed.tolist())
        print("Max finger-object contact fraction (> 0.01 N):", max_contact.tolist())
    return bool(reached.all().item())


@torch.inference_mode()
def grasp_object(env, expert, target_pos, target_quat, real_time, max_steps=90, contact_threshold=0.1, hold_time=0.3):
    required_steps = max(1, math.ceil(hold_time / expert.env.step_dt))
    stable_steps = torch.zeros(expert.env.num_envs, dtype=torch.long, device=expert.env.device)
    object_start = expert.object.data.root_pos_w.torch.clone()

    for step in range(max_steps):
        start_time = time.perf_counter()
        # Keep the approach pose fixed and close the binary gripper.
        action = expert.compute_action(target_pos, target_quat, gripper=-1.0)
        if not torch.isfinite(action).all():
            raise RuntimeError("Non-finite expert action during GRASP.")
        _, _, terminated, truncated, _ = env.step(action)
        if (terminated | truncated).any():
            raise RuntimeError(f"Episode terminated during GRASP at step {step + 1}.")

        forces = expert.finger_contact_forces()
        grasp_pos = expert.grasp_frame.data.target_pos_w.torch[:, 0, :]
        grasp_quat = expert.grasp_frame.data.target_quat_w.torch[:, 0, :]
        position_error = torch.linalg.norm(target_pos - grasp_pos, dim=-1)
        orientation_error = quat_error_magnitude(target_quat, grasp_quat)
        object_speed = torch.linalg.norm(expert.object.data.root_lin_vel_w.torch, dim=-1)
        displacement = torch.linalg.norm(expert.object.data.root_pos_w.torch - object_start, dim=-1)
        if (displacement > 0.02).any():
            raise RuntimeError(f"Object moved more than 2 cm during GRASP: {displacement.tolist()} m.")

        # Require sustained bilateral contact while the arm and object settle.
        stable = (forces > contact_threshold).all(dim=-1) & (position_error < 0.005) & (orientation_error < 0.05) & (object_speed < 0.03)
        stable_steps = torch.where(stable, stable_steps + 1, 0).clamp_max(required_steps)
        grasped = stable_steps >= required_steps

        if step == 0 or (step + 1) % 10 == 0 or grasped.all():
            print(f"GRASP step {step + 1:03d} | Finger forces [N]: {forces.tolist()} | Object speed [m/s]: {object_speed.tolist()} | Stable steps: {stable_steps.tolist()}/{required_steps}")
        if real_time:
            time.sleep(max(0.0, expert.env.step_dt - (time.perf_counter() - start_time)))
        if grasped.all():
            break

    print("GRASP final finger forces [N]:", forces.tolist())
    print("GRASP final position error [m]:", position_error.tolist())
    print("GRASP final orientation error [rad]:", orientation_error.tolist())
    print("GRASP object displacement [m]:", displacement.tolist())
    print(f"GRASP reached: {int(grasped.sum().item())}/{expert.env.num_envs} in {step + 1} steps")
    return bool(grasped.all().item())


@torch.inference_mode()
def lift_object(env, expert, target_quat, real_time, lift_height=0.10, lift_speed=0.08, max_steps=120, contact_threshold=0.1):
    initial_pos = expert.grasp_frame.data.target_pos_w.torch[:, 0, :].clone()
    initial_quat = expert.grasp_frame.data.target_quat_w.torch[:, 0, :].clone()
    object_start = expert.object.data.root_pos_w.torch.clone()
    initial_relative_pos = quat_apply_inverse(initial_quat, object_start - initial_pos)
    target_pos = initial_pos.clone()
    target_pos[:, 2] += lift_height
    reference_pos = initial_pos.clone()
    max_slip = target_pos.new_zeros(expert.env.num_envs)
    contact_loss_steps = torch.zeros(expert.env.num_envs, dtype=torch.long, device=expert.env.device)
    stable_steps = torch.zeros_like(contact_loss_steps)
    required_steps = max(1, math.ceil(0.2 / expert.env.step_dt))
    print("Lift position target:", target_pos)

    for step in range(max_steps):
        start_time = time.perf_counter()
        reference_pos[:, 2] = torch.minimum(initial_pos[:, 2] + lift_speed * (step + 1) * expert.env.step_dt, target_pos[:, 2])
        action = expert.compute_action(reference_pos, target_quat, gripper=-1.0)
        if not torch.isfinite(action).all():
            raise RuntimeError("Non-finite expert action during LIFT.")
        _, _, terminated, truncated, _ = env.step(action)
        if (terminated | truncated).any():
            raise RuntimeError(f"Episode terminated during LIFT at step {step + 1}.")

        grasp_pos = expert.grasp_frame.data.target_pos_w.torch[:, 0, :]
        grasp_quat = expert.grasp_frame.data.target_quat_w.torch[:, 0, :]
        object_pos = expert.object.data.root_pos_w.torch
        forces = expert.finger_contact_forces()
        object_rise = object_pos[:, 2] - object_start[:, 2]
        relative_pos = quat_apply_inverse(grasp_quat, object_pos - grasp_pos)
        slip = torch.linalg.norm(relative_pos - initial_relative_pos, dim=-1)
        max_slip = torch.maximum(max_slip, slip)
        contact = (forces > contact_threshold).all(dim=-1)
        contact_loss_steps = torch.where(contact, 0, contact_loss_steps + 1)
        if (contact_loss_steps >= 3).any() or (slip > 0.01).any():
            raise RuntimeError(f"Grasp lost during LIFT: forces [N] {forces.tolist()}, relative slip [m] {slip.tolist()}.")

        error = torch.linalg.norm(target_pos - grasp_pos, dim=-1)
        orientation_error = quat_error_magnitude(target_quat, grasp_quat)
        object_speed = torch.linalg.norm(expert.object.data.root_lin_vel_w.torch, dim=-1)
        stable = (reference_pos[:, 2] >= target_pos[:, 2]) & (error < 0.005) & (orientation_error < 0.05) & (object_rise >= lift_height - 0.01) & contact & (object_speed < 0.03)
        stable_steps = torch.where(stable, stable_steps + 1, 0).clamp_max(required_steps)
        lifted = stable_steps >= required_steps

        if step == 0 or (step + 1) % 10 == 0 or lifted.all():
            print(f"LIFT step {step + 1:03d} | Object rise [m]: {object_rise.tolist()} | Position error [m]: {error.tolist()} | Finger forces [N]: {forces.tolist()} | Stable steps: {stable_steps.tolist()}/{required_steps}")
        if real_time:
            time.sleep(max(0.0, expert.env.step_dt - (time.perf_counter() - start_time)))
        if lifted.all():
            break

    print("LIFT final object rise [m]:", object_rise.tolist())
    print("LIFT final position error [m]:", error.tolist())
    print("LIFT final orientation error [rad]:", orientation_error.tolist())
    print("LIFT max relative object slip [m]:", max_slip.tolist())
    print("LIFT final finger forces [N]:", forces.tolist())
    print("LIFT final object speed [m/s]:", object_speed.tolist())
    print(f"LIFT reached: {int(lifted.sum().item())}/{expert.env.num_envs} in {step + 1} steps")
    return bool(lifted.all().item())


@torch.inference_mode()
def transport_and_hold(env, expert, target_quat, real_time, transport_speed=0.10, hold_time=1.0, contact_threshold=0.1):
    initial_pos = expert.grasp_frame.data.target_pos_w.torch[:, 0, :].clone()
    initial_quat = expert.grasp_frame.data.target_quat_w.torch[:, 0, :].clone()
    object_pos = expert.object.data.root_pos_w.torch
    relative_pos = quat_apply_inverse(initial_quat, object_pos - initial_pos)

    # The goal command describes the OBJECT, not the grasp frame.
    command = expert.env.command_manager.get_command("object_pose")[:, :3].clone()
    object_goal, _ = combine_frame_transforms(expert.robot.data.root_pos_w.torch, expert.robot.data.root_quat_w.torch, command)
    target_pos = object_goal - quat_apply(target_quat, relative_pos)
    delta = target_pos - initial_pos
    distance = torch.linalg.norm(delta, dim=-1, keepdim=True)
    max_slip = target_pos.new_zeros(expert.env.num_envs)
    contact_loss_steps = torch.zeros(expert.env.num_envs, dtype=torch.long, device=expert.env.device)
    print("Object position goal [world]:", object_goal)
    print("Transport grasp position target [world]:", target_pos)

    for stage, required_steps, max_steps in (("TRANSPORT", 1, 180), ("HOLD", max(1, math.ceil(hold_time / expert.env.step_dt)), 120)):
        stable_steps = torch.zeros_like(contact_loss_steps)
        for step in range(max_steps):
            start_time = time.perf_counter()
            fraction = (transport_speed * (step + 1) * expert.env.step_dt / distance.clamp_min(1.0e-6)).clamp_max(1.0) if stage == "TRANSPORT" else torch.ones_like(distance)
            reference_pos = initial_pos + fraction * delta
            action = expert.compute_action(reference_pos, target_quat, gripper=-1.0)
            if not torch.isfinite(action).all():
                raise RuntimeError(f"Non-finite expert action during {stage}.")
            _, _, terminated, truncated, _ = env.step(action)
            if (terminated | truncated).any():
                raise RuntimeError(f"Episode terminated during {stage} at step {step + 1}.")
            if not torch.equal(expert.env.command_manager.get_command("object_pose")[:, :3], command):
                raise RuntimeError(f"Object pose command changed during {stage}.")

            grasp_pos = expert.grasp_frame.data.target_pos_w.torch[:, 0, :]
            grasp_quat = expert.grasp_frame.data.target_quat_w.torch[:, 0, :]
            object_pos = expert.object.data.root_pos_w.torch
            forces = expert.finger_contact_forces()
            contact = (forces > contact_threshold).all(dim=-1)
            slip = torch.linalg.norm(quat_apply_inverse(grasp_quat, object_pos - grasp_pos) - relative_pos, dim=-1)
            max_slip = torch.maximum(max_slip, slip)
            contact_loss_steps = torch.where(contact, 0, contact_loss_steps + 1)
            if (contact_loss_steps >= 3).any() or (slip > 0.01).any():
                raise RuntimeError(f"Grasp lost during {stage}: forces [N] {forces.tolist()}, relative slip [m] {slip.tolist()}.")

            target_error = torch.linalg.norm(object_goal - object_pos, dim=-1)
            position_error = torch.linalg.norm(target_pos - grasp_pos, dim=-1)
            orientation_error = quat_error_magnitude(target_quat, grasp_quat)
            object_speed = torch.linalg.norm(expert.object.data.root_lin_vel_w.torch, dim=-1)
            stable = (fraction[:, 0] >= 1.0) & (target_error < 0.01) & (position_error < 0.005) & (orientation_error < 0.05) & contact & (object_speed < 0.03)
            stable_steps = torch.where(stable, stable_steps + 1, 0).clamp_max(required_steps)
            reached = stable_steps >= required_steps

            if step == 0 or (step + 1) % 10 == 0 or reached.all():
                print(f"{stage} step {step + 1:03d} | Object goal error [m]: {target_error.tolist()} | Object speed [m/s]: {object_speed.tolist()} | Finger forces [N]: {forces.tolist()} | Stable steps: {stable_steps.tolist()}/{required_steps}")
            if real_time:
                time.sleep(max(0.0, expert.env.step_dt - (time.perf_counter() - start_time)))
            if reached.all():
                break

        print(f"{stage} reached: {int(reached.sum().item())}/{expert.env.num_envs} in {step + 1} steps")
        if not reached.all():
            return False

    print("Final object position [world]:", object_pos)
    print("Final object goal error [m]:", target_error.tolist())
    print("Final grasp position error [m]:", position_error.tolist())
    print("Final grasp orientation error [rad]:", orientation_error.tolist())
    print("Final object speed [m/s]:", object_speed.tolist())
    print("Max transport/hold relative slip [m]:", max_slip.tolist())
    print("Final finger forces [N]:", forces.tolist())
    print(f"Stable hover duration [s]: {required_steps * expert.env.step_dt:.2f}")
    return True


def run_state_machine(env, expert, real_time):
    max_steps = math.ceil(expert.env.cfg.episode_length_s / expert.env.step_dt)
    for step in range(max_steps):
        if expert.env.sim.has_active_visualizers() and not expert.env.sim.is_running():
            break
        start_time = time.perf_counter()
        previous_stage = expert.stage.clone()
        action = expert.act()
        _, _, terminated, truncated, _ = env.step(action)
        expert.update(terminated, truncated)
        changed = (expert.stage != previous_stage).nonzero(as_tuple=True)[0].tolist()
        for i in changed:
            current = GraspStage(int(expert.stage[i].item()))
            reason = FailureReason(int(expert.failure_reason[i].item())).name
            print(f"Step {step + 1:03d} | Env {i}: {GraspStage(int(previous_stage[i].item())).name} -> {current.name}" + (f" ({reason})" if current == GraspStage.FAILED else ""))
            if current == GraspStage.SUCCESS:
                error = torch.linalg.norm(expert.object_goal[i] - expert.object.data.root_pos_w.torch[i]).item()
                print(f"Env {i} success | Object goal error [m]: {error:.6f}")
            elif current == GraspStage.FAILED and not expert.env_done[i]:
                grasp_pos = expert.grasp_frame.data.target_pos_w.torch[i, 0, :]
                grasp_quat = expert.grasp_frame.data.target_quat_w.torch[i, 0, :]
                position_error = torch.linalg.norm(expert.target_pos[i] - grasp_pos).item()
                orientation_error = quat_error_magnitude(expert.target_quat[i:i+1], grasp_quat.unsqueeze(0)).item()
                print(f"Env {i} failure | Grasp position error [m]: {position_error:.6f} | Orientation error [rad]: {orientation_error:.6f}")
                if previous_stage[i] == GraspStage.GRASP:
                    forces = expert.finger_contact_forces()[i].tolist()
                    object_speed = torch.linalg.norm(expert.object.data.root_lin_vel_w.torch[i]).item()
                    position_error_xyz = (expert.target_pos[i] - grasp_pos).tolist()
                    print(f"Env {i} grasp diagnostics | Finger forces [N]: {forces} | Object speed [m/s]: {object_speed:.6f} | Position error XYZ [m]: {position_error_xyz}")
        if real_time:
            time.sleep(max(0.0, expert.env.step_dt - (time.perf_counter() - start_time)))
        if (expert.stage >= GraspStage.SUCCESS).all():
            break

    succeeded = expert.stage == GraspStage.SUCCESS
    print("Final stages:", [GraspStage(i).name for i in expert.stage.tolist()])
    print(f"Expert success: {int(succeeded.sum().item())}/{expert.env.num_envs}")
    return bool(succeeded.all().item())


def initialize_expert_episode(env, expert):
    # The Newton frame sensor may still contain zeros immediately after reset.
    hold_action = torch.zeros((expert.env.num_envs, 7), device=expert.env.device)
    hold_action[:, 6] = 1.0
    if expert.gravity_compensation:
        gravity_offset = expert.compute_gravity_offset()
        hold_action[:, :6] = expert.limit_total_joint_delta(gravity_offset) / expert.arm_action_scale
        print("Initial max gravity offsets [rad]:", gravity_offset.abs().amax(dim=0).tolist())
    _, _, terminated, truncated, _ = env.step(hold_action)
    if (terminated | truncated).any():# pyright:ignore
        raise RuntimeError("Episode terminated while initializing the grasp frame.")

    # Validate the initial grasp frame before commanding the pre-grasp pose.
    initial_pos = expert.grasp_frame.data.target_pos_w.torch[:, 0, :].clone()
    initial_quat = expert.grasp_frame.data.target_quat_w.torch[:, 0, :].clone()
    if not torch.isfinite(initial_pos).all() or not torch.isfinite(initial_quat).all() or (initial_quat.norm(dim=-1) < 0.5).any():
        raise RuntimeError("The grasp frame is not initialized.")
    expert.reset()
    target_pos, target_quat = expert.target_pos.clone(), expert.target_quat.clone()
    print("Initial grasp position:", initial_pos)
    print("Object position:", expert.object.data.root_pos_w.torch)
    print("Pre-grasp position target:", target_pos)
    print("Pre-grasp orientation target [xyzw]:", target_quat)

    return target_pos, target_quat


def main():
    parser = argparse.ArgumentParser(description="ECO65 Expert Grasping")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--episode-length-s", type=float, default=13.0, help="Episode length for this expert test only.")
    parser.add_argument("--gravity", type=float, default=None, help="Fixed world Z gravity [m/s^2] for this expert test; omit to use the original curriculum.")
    parser.add_argument("--no-gravity-compensation", action="store_true", help="Disable the expert gravity feedforward for comparison.")
    parser.add_argument("--legacy", action="store_true", help="Run the original synchronized stage-by-stage test.")
    parser.add_argument("--real-time", action="store_true", help="Pace the tracking test at the control frequency.")
    parser.add_argument("--inspect", action="store_true", help="Keep the viewer open after tracking finishes.")
    parser.add_argument("--loop", action="store_true", help="Repeat expert episodes in the same viewer until closed.")
    add_launcher_args(parser)
    args_cli = parser.parse_args()
    if args_cli.loop and (args_cli.inspect or args_cli.legacy):
        parser.error("--loop is incompatible with --inspect and --legacy.")

    env_cfg = parse_env_cfg(
        "RealmanArmControl-Reach-ECO65",
        device=args_cli.device,
        num_envs=args_cli.num_envs,
    )
    if not math.isfinite(args_cli.episode_length_s) or args_cli.episode_length_s <= 0:
        parser.error("--episode-length-s must be positive and finite.")
    env_cfg.episode_length_s = args_cli.episode_length_s
    # Keep one goal throughout the extended expert episode.
    resampling_time = args_cli.episode_length_s + 1.0
    env_cfg.commands.object_pose.resampling_time_range = (resampling_time, resampling_time)# pyright:ignore
    if args_cli.gravity is not None:
        if not math.isfinite(args_cli.gravity) or args_cli.gravity > 0.0:
            parser.error("--gravity must be a finite non-positive Z acceleration.")
        gravity = (0.0, 0.0, args_cli.gravity)
        env_cfg.sim.gravity = gravity
        print(f"Expert fixed gravity [m/s^2]: {gravity}")
    if args_cli.inspect:
        env_cfg.scene.grasp_frame.debug_vis = True# pyright:ignore

    with launch_simulation(env_cfg, args_cli):
        env = gym.make("RealmanArmControl-Reach-ECO65", cfg=env_cfg)
        try:
            env.reset()
            expert = ExpertGraspController(env, gravity_compensation=not args_cli.no_gravity_compensation and args_cli.gravity != 0.0)
            print("Expert gravity compensation:", expert.gravity_compensation)
            if args_cli.gravity is not None and hasattr(expert.env.sim.physics_manager, "get_model"):
                import warp as wp
                model = expert.env.sim.physics_manager.get_model()
                if model is not None and hasattr(model, "gravity"):
                    actual_gravity = wp.to_torch(model.gravity)[:expert.env.num_envs]
                    expected_gravity = actual_gravity.new_tensor(gravity).expand_as(actual_gravity)
                    if not torch.allclose(actual_gravity, expected_gravity, atol=1e-5, rtol=0.0):
                        raise RuntimeError("Fixed expert gravity was not applied by the physics backend.")
                    print("Verified world gravity [m/s^2]:", actual_gravity.unique(dim=0).tolist())

            if args_cli.loop:
                if not expert.env.sim.has_active_visualizers():
                    raise RuntimeError("--loop requires an active viewer; use --viz newton.")
                print("Continuous expert playback: close the viewer or press Ctrl+C to stop.")
                episode = 0
                try:
                    while expert.env.sim.is_running():
                        if episode:
                            env.reset()
                        print(f"\nExpert episode {episode + 1}")
                        initialize_expert_episode(env, expert)
                        run_state_machine(env, expert, args_cli.real_time)
                        episode += 1
                except KeyboardInterrupt:
                    pass
                return

            target_pos, target_quat = initialize_expert_episode(env, expert)
            if args_cli.legacy:
                if not track_pose(env, expert, target_pos, target_quat, "PRE_GRASP", args_cli.real_time):
                    raise RuntimeError("Pre-grasp not reached; refusing to descend.")

                target_pos, target_quat = expert.compute_approach_pose()
                print("Approach position target:", target_pos)
                if not track_pose(env, expert, target_pos, target_quat, "APPROACH", args_cli.real_time, descent_speed=0.05, position_tolerance=0.005, orientation_tolerance=0.05):
                    raise RuntimeError("Approach not reached; refusing to close the gripper.")

                if not grasp_object(env, expert, target_pos, target_quat, args_cli.real_time):
                    raise RuntimeError("Stable grasp not achieved; refusing to lift.")

                if not lift_object(env, expert, target_quat, args_cli.real_time):
                    raise RuntimeError("Stable lift not achieved; refusing to transport.")

                if not transport_and_hold(env, expert, target_quat, args_cli.real_time):
                    raise RuntimeError("Transport or stable hover not achieved.")

                print("Expert task completed successfully.")
            else:
                run_state_machine(env, expert, args_cli.real_time)

            if args_cli.inspect and expert.env.sim.has_active_visualizers():
                print("Expert task finished. Close the viewer or press Ctrl+C to exit.")
                try:
                    while expert.env.sim.is_running():
                        expert.env.sim.render()
                        time.sleep(expert.env.step_dt)
                except KeyboardInterrupt:
                    pass
            elif args_cli.inspect:
                print("--inspect requires an active viewer, e.g. --viz newton.")
        finally:
            env.close()

if __name__ == "__main__":
    main()
