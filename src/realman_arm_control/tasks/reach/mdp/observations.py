# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms,quat_inv,quat_mul

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

'''
目标位置的3维观测
'''
def target_object_position_b(env:ManagerBasedRLEnv)->torch.Tensor:
    return env.command_manager.get_command("object_pose")[:,:3]

'''
计算物体相对于机械臂root坐标系的方向
'''
def object_quat_b(
        env:ManagerBasedRLEnv,
        robot_cfg:SceneEntityCfg=SceneEntityCfg("robot"),
        object_cfg:SceneEntityCfg=SceneEntityCfg("object")
    )->torch.Tensor:
    robot=env.scene[robot_cfg.name]
    object_asset=env.scene[object_cfg.name]

    robot_quat_w=robot.data.root_quat_w.torch
    object_quat_w=object_asset.data.root_quat_w.torch

    return quat_mul(quat_inv(robot_quat_w),object_quat_w)


def object_position_in_robot_root_frame(
        env:ManagerBasedRLEnv,
        robot_cfg:SceneEntityCfg=SceneEntityCfg("robot"),
        object_cfg:SceneEntityCfg=SceneEntityCfg("object")
    )->torch.Tensor:
    robot=env.scene[robot_cfg.name]
    object_asset=env.scene[object_cfg.name]

    object_pos_w=object_asset.data.root_pos_w.torch
    object_pos_b,_=subtract_frame_transforms(
        robot.data.root_pos_w.torch,
        robot.data.root_quat_w.torch,
        object_pos_w,
    )

    return object_pos_b

def grasp_pose_b(env:ManagerBasedRLEnv)->torch.Tensor:
    robot=env.scene["robot"]
    grasp_frame=env.scene["grasp_frame"]
    grasp_pos_w=grasp_frame.data.target_pos_w.torch[:,0,:]
    grasp_quat_w=grasp_frame.data.target_quat_w.torch[:,0,:]
    grasp_pos_b,grasp_quat_b=subtract_frame_transforms(
        robot.data.root_pos_w.torch,
        robot.data.root_quat_w.torch,
        grasp_pos_w,
        grasp_quat_w,
    )

    return torch.cat((grasp_pos_b,grasp_quat_b),dim=-1)