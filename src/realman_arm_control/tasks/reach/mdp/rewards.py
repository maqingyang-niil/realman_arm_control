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