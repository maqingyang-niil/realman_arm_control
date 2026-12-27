# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab_tasks.core.lift import mdp as lift_mdp
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms
from isaaclab_tasks.core.lift import mdp as lift_mdp
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

'''
统计任务成功率
'''
class TaskSuccessReward(lift_mdp.success_reward):
    """Success reward that also logs the episode task success rate."""

    def reset(self,env_ids=None)->None:
        ids=slice(None) if env_ids is None else env_ids
        self._env.extras.setdefault("log",{})[
            "Metrics/task_success_rate"
        ]=self.succeeded[ids].float().mean()
        super().reset(env_ids)

def object_target_hold(env: ManagerBasedRLEnv, std: float, contact_threshold: float) -> torch.Tensor:
    """Continuously reward keeping a grasped object close to the target."""
    robot = env.scene["robot"]
    object_pos = env.scene["object"].data.root_pos_w.torch
    command = env.command_manager.get_command("object_pose")
    target_pos, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3])
    target_error = torch.linalg.norm(target_pos - object_pos, dim=-1)
    grasping = lift_mdp.contacts(env, threshold=contact_threshold, thumb_name="left_finger_object_contact", finger_names=["right_finger_object_contact"])
    return (1.0 - torch.tanh(target_error / std)).square() * grasping.float()

def approach_velocity_penalty(env: ManagerBasedRLEnv, near_distance: float, gate_distance: float, near_speed: float, far_speed: float, speed_std: float, contact_threshold: float, hand_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize excessive closing speed near an object that is not yet grasped."""
    robot = env.scene[hand_cfg.name]
    object_data = env.scene["object"].data
    grasp_pos = env.scene["grasp_frame"].data.target_pos_w.torch[:, 0, :]
    hand_pos = robot.data.body_link_pos_w.torch[:, hand_cfg.body_ids].squeeze(1)
    hand_lin_vel = robot.data.body_link_lin_vel_w.torch[:, hand_cfg.body_ids].squeeze(1)
    hand_ang_vel = robot.data.body_link_ang_vel_w.torch[:, hand_cfg.body_ids].squeeze(1)

    # 抓取中心相对 hand 有固定偏移，补偿转动产生的线速度。
    grasp_vel = hand_lin_vel + torch.cross(hand_ang_vel, grasp_pos - hand_pos, dim=-1)
    relative_pos = object_data.root_pos_w.torch - grasp_pos
    distance = torch.linalg.norm(relative_pos, dim=-1)
    approach_direction = relative_pos / distance.clamp_min(1.0e-6).unsqueeze(-1)
    relative_vel = grasp_vel - object_data.root_link_lin_vel_w.torch
    approach_speed = (relative_vel * approach_direction).sum(dim=-1).clamp_min(0.0)

    # 远处允许快速接近，近处只惩罚超出距离相关阈值的速度。
    alpha = ((distance - near_distance) / (gate_distance - near_distance)).clamp(0.0, 1.0)
    max_speed = near_speed + (far_speed - near_speed) * alpha
    excess_speed = (approach_speed - max_speed).clamp_min(0.0)
    grasping = lift_mdp.contacts(env, threshold=contact_threshold, thumb_name="left_finger_object_contact", finger_names=["right_finger_object_contact"])
    gate = (distance < gate_distance) & (~grasping)
    return torch.where(gate, (excess_speed / speed_std).square(), 0.0)

class GraspStageReward(ManagerTermBase):

    def __init__(self, cfg: RewardTermCfg, env):
        super().__init__(cfg, env)

        # 每个并行环境的当前阶段
        self.stage = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        # 记录任务是否成功，供 ADR 和成功率统计使用
        self.succeeded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # 记录历史最佳接近距离
        self.best_distance = torch.full((env.num_envs,), float("inf"), device=env.device)
        # 双指有效接触、目标距离和速度连续满足条件的策略步数
        self.hold_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.stable_holding = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env, reach_threshold: float, contact_threshold: float, goal_threshold: float, stage_bonuses: tuple[float, float, float, float], progress_gain: float, hold_contact_threshold: float, hold_time: float, max_object_speed: float) -> torch.Tensor:

        # 获取物体和夹爪中心的位置
        object_pos = env.scene["object"].data.root_pos_w.torch
        grasp_pos = env.scene["grasp_frame"].data.target_pos_w.torch[:, 0, :]
        distance = torch.linalg.norm(grasp_pos - object_pos, dim=-1)

        # 获取接触信息
        contact = lift_mdp.contact_count(env, threshold=contact_threshold, sensor_names=["left_finger_object_contact", "right_finger_object_contact"])
        touching = contact > 0.0
        grasping = contact == 1.0

        # 计算物体与目标位置之间的距离
        robot = env.scene["robot"]
        command = env.command_manager.get_command("object_pose")
        target_pos, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3])
        target_error = torch.linalg.norm(target_pos - object_pos, dim=-1)

        # 每次条件中断都重新计时，防止短暂经过目标就判定成功。
        object_speed = torch.linalg.norm(env.scene["object"].data.root_lin_vel_w.torch, dim=-1)
        hold_contact = lift_mdp.contacts(env, threshold=hold_contact_threshold, thumb_name="left_finger_object_contact", finger_names=["right_finger_object_contact"])
        hold_condition = hold_contact & (target_error < goal_threshold) & (object_speed < max_object_speed)
        required_hold_steps = max(1, math.ceil(hold_time / env.step_dt))
        self.hold_steps.copy_(torch.where(hold_condition, self.hold_steps + 1, 0).clamp_max(required_hold_steps))
        self.stable_holding.copy_(self.hold_steps >= required_hold_steps)

        # 4. 接近进展奖励
        previous_best = torch.where(torch.isinf(self.best_distance), distance, self.best_distance)
        improvement = torch.clamp(previous_best - distance, min=0.0)
        reward = progress_gain * improvement * (self.stage < 3).float()
        self.best_distance.copy_(torch.minimum(previous_best, distance))

        # 5. 定义四个阶段的完成条件
        conditions = ((distance < reach_threshold) | touching, touching, grasping, self.stable_holding)

        # 6. 计算阶段奖励并推进状态机
        for i, (condition, bonus) in enumerate(zip(conditions, stage_bonuses, strict=True)):
            completed = (self.stage == i) & condition

            reward += completed.float() * bonus
            self.stage += completed.long()

        # 7. 记录成功状态
        self.succeeded.copy_(self.stage == 4)

        # 补偿 Isaac Lab Reward Manager 的 dt 缩放
        return reward / env.step_dt

    def reset(self, env_ids=None):

        ids = slice(None) if env_ids is None else env_ids
        log = self._env.extras.setdefault("log", {})

        # 在清除状态之前记录每个阶段的成功率
        log["Metrics/reach_rate"] = (self.stage[ids] >= 1).float().mean()
        log["Metrics/touch_rate"] = (self.stage[ids] >= 2).float().mean()
        log["Metrics/grasp_rate"] = (self.stage[ids] >= 3).float().mean()
        log["Metrics/task_success_rate"] = self.succeeded[ids].float().mean()
        log["Metrics/stable_hold_at_end_rate"] = self.stable_holding[ids].float().mean()

        # 清除本次 episode 的状态
        self.stage[ids] = 0
        self.succeeded[ids] = False
        self.best_distance[ids] = float("inf")
        self.hold_steps[ids] = 0
        self.stable_holding[ids] = False
