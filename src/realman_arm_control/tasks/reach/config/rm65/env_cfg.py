# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.envs.mdp as isaac_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_newton.physics import FeatherstoneSolverCfg, NewtonCfg

from realman_arm_control.assets import RM65_PANDA_HAND_CFG

END_EFFECTOR_BODY_NAME = "Link6"


@configclass
class CommandsCfg:
    """机械臂末端位姿生成器，使用均匀位姿采样。"""

    ee_pose = isaac_mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=END_EFFECTOR_BODY_NAME,
        resampling_time_range=(12.0, 12.0),
        debug_vis=True,
        position_success_threshold=0.03,
        orientation_success_threshold=None,
        ranges=isaac_mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.25, 0.45),
            pos_y=(-0.20, 0.20),
            pos_z=(0.27, 0.57),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )


@configclass
class ReachSceneCfg(InteractiveSceneCfg):
    """RM65 reach-task scene."""

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    robot: ArticulationCfg = replace(
        RM65_PANDA_HAND_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
    )
    robot.init_state.joint_pos = {
        "joint1": 0.0,
        "joint2": -0.5,
        "joint3": 0.8,
        "joint4": 0.0,
        "joint5": 0.4,
        "joint6": 0.0,
    }


@configclass
class ActionsCfg:
    """RM65 arm position and Panda gripper open/close actions."""

    arm_action = isaac_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["joint[1-6]"],
        scale=0.5,
        use_default_offset=True,
    )

    gripper_action = isaac_mdp.AbsBinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["finger_joint[1-2]"],
        open_command_expr={"finger_joint[1-2]": 0.04},
        close_command_expr={"finger_joint[1-2]": 0.0},
        threshold=0.0,
    )


@configclass
class ObservationsCfg:
    """Policy observations."""

    @configclass
    class PolicyCfg(ObsGroup):
        '''
        joint_pos
        joint_vel
        ee_pose
        target_pose
        last_action
        '''
        joint_pos = ObsTerm(
            func=isaac_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint[1-6]"])},
            noise=Unoise(n_min=-0.01,n_max=0.01),
        )
        joint_vel = ObsTerm(
            func=isaac_mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint[1-6]"])},
            noise=Unoise(n_min=-0.01,n_max=0.01),
        )
        ee_pose = ObsTerm(
            func=isaac_mdp.body_pose_w,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=[END_EFFECTOR_BODY_NAME])},
        )
        target_pose = ObsTerm(
            func=isaac_mdp.generated_commands,
            params={"command_name": "ee_pose"},
        )
        last_action = ObsTerm(func=isaac_mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption=True
            self.concatenate_terms=True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Reset events."""

    reset_robot_joints = EventTerm(
        func=isaac_mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.1, 0.1),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=["joint[1-6]"]),
        },
    )

    reset_gripper_joints = EventTerm(
        func=isaac_mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=["finger_joint[1-2]"]),
        },
    )


@configclass
class RewardsCfg:
    """Position-reaching rewards."""

    '''
    end_effector_position_error         :
    end_effector_position_tracking
    success
    action_rate
    action_magnitude
    joint_velocity
    '''

    end_effector_position_error = RewTerm(
        func=isaac_mdp.position_command_error,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[END_EFFECTOR_BODY_NAME]),
            "command_name": "ee_pose",
        },
    )
    end_effector_position_tracking = RewTerm(
        func=isaac_mdp.position_command_error_tanh,
        weight=0.2,
        params={
            "std": 0.1,
            "asset_cfg": SceneEntityCfg("robot", body_names=[END_EFFECTOR_BODY_NAME]),
            "command_name": "ee_pose",
        },
    )
    success = RewTerm(
        func=isaac_mdp.is_terminated_term,  # pyright: ignore[reportArgumentType]
        weight=10.0,
        params={"term_keys": ["success"]},
    )
    action_rate = RewTerm(
        func=isaac_mdp.action_rate_l2,
        weight=-0.0001,
    )
    action_magnitude=RewTerm(
        func=isaac_mdp.action_l2,
        weight=-0.005
    )
    joint_velocity = RewTerm(
        func=isaac_mdp.joint_vel_l2,
        weight=-0.0001,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint[1-6]"])},
    )


@configclass
class TerminationsCfg:
    """Episode termination conditions."""

    success = DoneTerm(
        func=isaac_mdp.pose_command_success,
        params={"command_name": "ee_pose"},
    )
    time_out = DoneTerm(
        func=isaac_mdp.time_out,
        time_out=True,
    )

@configclass
class CurriculumsCfg:
    # 动作变化率
    action_rate=CurrTerm(
        func=isaac_mdp.modify_reward_weight,# pyright: ignore[reportArgumentType]
        params={
            "term_name":"action_rate",
            "weight":-0.005,
            "num_steps":4500
        }
    )
    # 关节速度
    joint_vel=CurrTerm(
        func=isaac_mdp.modify_reward_weight,# pyright: ignore[reportArgumentType]
        params={
            "term_name":"joint_velocity",
            "weight":-0.001,
            "num_steps":4500,
        }
    )

@configclass
class ReachEnvCfg(ManagerBasedRLEnvCfg):
    """RM65 manager-based position-reaching environment."""

    sim: SimulationCfg = SimulationCfg(
        device="cpu",
        dt=1.0 / 480.0,
        gravity=(0.0, 0.0, -9.81),
        physics=NewtonCfg(
            solver_cfg=FeatherstoneSolverCfg(),
            use_cuda_graph=False,
        ),
    )
    scene: ReachSceneCfg=ReachSceneCfg(num_envs=16, env_spacing=4.0)
    actions: ActionsCfg=ActionsCfg()
    observations: ObservationsCfg=ObservationsCfg()
    commands: CommandsCfg=CommandsCfg()
    events: EventCfg=EventCfg()
    rewards: RewardsCfg=RewardsCfg()
    terminations: TerminationsCfg=TerminationsCfg()
    curriculum: CurriculumsCfg=CurriculumsCfg()

    def __post_init__(self) -> None:
        """Set simulation timing and episode parameters."""
        self.decimation = 16
        self.episode_length_s = 12.0
        self.sim.render_interval = self.decimation

    def play_mode(self) -> None:
        """Display the target and current end-effector poses during playback."""
        super().play_mode()
        self.commands.ee_pose.debug_vis = True
