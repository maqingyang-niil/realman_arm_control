# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def abnormal_robot_state(
    env: ManagerBasedRLEnv,
    velocity_threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate on non-finite arm states or clearly abnormal joint speeds."""
    robot = env.scene[asset_cfg.name]
    joint_pos = robot.data.joint_pos.torch[:, asset_cfg.joint_ids]
    joint_vel = robot.data.joint_vel.torch[:, asset_cfg.joint_ids]
    invalid = ~torch.isfinite(joint_pos).all(dim=1) | ~torch.isfinite(joint_vel).all(dim=1)
    return invalid | (joint_vel.abs() > velocity_threshold).any(dim=1)
