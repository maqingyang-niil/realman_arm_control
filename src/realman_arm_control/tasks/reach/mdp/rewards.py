# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.utils.math import quat_error_magnitude, quat_mul
from isaaclab_tasks.core.lift import mdp as lift_mdp
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_grasp_distance(env:ManagerBasedEnv,height:float=0.1)->torch.Tensor:
    object_pos_w=env.scene["object"].data.root_pos_w.torch
    grasp_pos_w=env.scene["grasp_frame"].data.target_pos_w.torch[:,0,:]
    target_pos_w=object_pos_w.clone()
    target_pos_w[:,2]+=height
    return torch.linalg.norm(target_pos_w-grasp_pos_w,dim=-1)

def object_grasp_distance_tanh(env:ManagerBasedEnv,std:float=0.1,height:float=0.1)->torch.Tensor:
    distance=object_grasp_distance(env,height)
    return 1.0-torch.tanh(distance/std)

def grasp_orientation_error(env:ManagerBasedEnv)->torch.Tensor:
    robot=env.scene["robot"]
    grasp_frame=env.scene["grasp_frame"]

    grasp_quat_w=grasp_frame.data.target_quat_w.torch[:,0,:]
    desired_quat_b=torch.zeros_like(grasp_quat_w)
    desired_quat_b[:, 0]=1.0

    desired_quat_w=quat_mul(robot.data.root_quat_w.torch,desired_quat_b,)
    return quat_error_magnitude(grasp_quat_w,desired_quat_w)

def grasp_orientation_error_tanh(env:ManagerBasedEnv,std:float=0.1)->torch.Tensor:
    err=grasp_orientation_error(env)
    return 1.0-torch.tanh(err/std)

def grasp_below_object_penalty(env:ManagerBasedEnv,margin:float=0.0)->torch.Tensor:
    object_z=env.scene["object"].data.root_pos_w.torch[:,2]
    grasp_z=env.scene["grasp_frame"].data.target_pos_w.torch[:,0,2]
    return torch.clamp(object_z+margin-grasp_z,min=0.0)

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