# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab_tasks.core.lift import mdp as lift_mdp
from isaaclab.managers import ManagerTermBase, RewardTermCfg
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

class GraspStageReward(ManagerTermBase):

    def __init__(self, cfg: RewardTermCfg, env):
        super().__init__(cfg, env)

        # 每个并行环境的当前阶段
        self.stage = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        # 记录任务是否成功，供 ADR 和成功率统计使用
        self.succeeded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # 记录历史最佳接近距离
        self.best_distance = torch.full((env.num_envs,), float("inf"), device=env.device)

    def __call__(self, env, reach_threshold: float, contact_threshold: float, goal_threshold: float, stage_bonuses: tuple[float, float, float, float], progress_gain: float) -> torch.Tensor:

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

        # 4. 接近进展奖励
        previous_best = torch.where(torch.isinf(self.best_distance), distance, self.best_distance)
        improvement = torch.clamp(previous_best - distance, min=0.0)
        reward = progress_gain * improvement * (self.stage < 3).float()
        self.best_distance.copy_(torch.minimum(previous_best, distance))

        # 5. 定义四个阶段的完成条件
        conditions = ((distance < reach_threshold) | touching, touching, grasping, grasping & (target_error < goal_threshold))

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

        # 清除本次 episode 的状态
        self.stage[ids] = 0
        self.succeeded[ids] = False
        self.best_distance[ids] = float("inf")
