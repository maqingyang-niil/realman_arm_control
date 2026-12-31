# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    device = "cpu"
    num_steps_per_env = 32
    max_iterations = 150
    save_interval = 10
    experiment_name = "eco65_reach_finetune"
    init_at_random_ep_len = False
    obs_groups = {
        "actor": ["policy", "proprio", "perception"],
        "critic": ["policy", "proprio", "perception", "privileged"],
    }
    actor = RslRlMLPModelCfg(
        hidden_dims=[256,256,128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.01,std_range=(0.005,0.025)),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256,256,128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="realman_arm_control.tasks.reach.config.rm65.agents.finetune_ppo:FineTunePPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.1,
        entropy_coef=0.0,
        num_learning_epochs=3,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="fixed",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.005,
        max_grad_norm=1.0,
    )
