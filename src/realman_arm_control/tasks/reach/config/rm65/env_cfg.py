# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.envs.mdp as isaac_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg,AssetBaseCfg,RigidObjectCfg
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
from isaaclab_newton.physics import NewtonCfg,MJWarpSolverCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from realman_arm_control.assets import RM65_PANDA_HAND_CFG
from isaaclab_tasks.core.lift import mdp as lift_mdp
from realman_arm_control.tasks.reach.mdp.observations import (
    object_position_in_robot_root_frame,
    grasp_pose_b,
    object_quat_b,

)
from realman_arm_control.tasks.reach.mdp.rewards import (
    object_grasp_distance,
    object_grasp_distance_tanh,
    grasp_orientation_error,
    grasp_orientation_error_tanh,
    grasp_below_object_penalty
)

@configclass
class CommandsCfg:
    """command terms for the MDP"""
    object_pose=lift_mdp.ObjectUniformPoseCommandCfg(
        asset_name="robot",
        object_name="object",
        resampling_time_range=(12.0,12.0),
        debug_vis=False,
        ranges=lift_mdp.ObjectUniformPoseCommandCfg.Ranges(
            pos_x=(0.25,0.45),
            pos_y=(-0.15,0.15),
            pos_z=(0.12,0.15),
            roll=(-3.14,3.14),
            pitch=(-3.14,3.14),
            yaw=(0.0,0.0),
        )
    )


@configclass
class ReachSceneCfg(InteractiveSceneCfg):
    """RM65 reach-task scene."""

    # 灯光
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(1.0,1.0,1.0)),
    )

    # 地面
    #ground=AssetBaseCfg(prim_path="/World/Ground",spawn=sim_utils.GroundPlaneCfg(size=(20.0,20.0),color=(0.30, 0.33, 0.36)),collision_group=-1,)

    # 桌子
    table=AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.55,0.0,0.18)),
        spawn=sim_utils.CuboidCfg(
            size=(1.2,1.2,0.04),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.22, 0.13)),
        ),
    )

    # 物块
    object:RigidObjectCfg=RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.80, 0.0, 0.225)),
        spawn=sim_utils.CuboidCfg(
            size=(0.08, 0.04, 0.04),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=0.1),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.95, 0.15, 0.10)
            ),
        ),
    )

    # 机械臂
    robot: ArticulationCfg = replace(
        RM65_PANDA_HAND_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=replace(
            RM65_PANDA_HAND_CFG.init_state,
            pos=(0.32, 0.0, 0.20),
            joint_pos={
                "joint1": 0.0,
                "joint2": -0.5,
                "joint3": 0.8,
                "joint4": 0.0,
                "joint5": 0.4,
                "joint6": 0.0,
                "finger_joint1": 0.04,
                "finger_joint2": 0.04,
            },
        ),
    )


    grasp_frame=FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/Link1/Link2/Link3/Link4/Link5/Link6",# 指定源坐标系
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/Link1/Link2/Link3/Link4/Link5/Link6/PandaHand/Geometry/hand",
                name="grasp_center",
                offset=OffsetCfg(pos=(0.0,0.0,0.1034))
            ),
        ],
        debug_vis=True,
    )

@configclass
class ActionsCfg:
    """RM65 arm position and Panda gripper open/close actions."""

    arm_action = isaac_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["joint[1-6]"],
        scale=0.5,
        use_default_offset=True,
    )

    '''
    gripper_action = isaac_mdp.AbsBinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["finger_joint[1-2]"],
        open_command_expr={"finger_joint[1-2]": 0.04},
        close_command_expr={"finger_joint[1-2]": 0.0},
        threshold=0.0,
    )
    '''

@configclass
class ObservationsCfg:
    """Policy observations."""

    @configclass
    class PolicyCfg(ObsGroup):
        # 移动到的目标位置
        target_object_pose_b=ObsTerm(func=isaac_mdp.generated_commands,noise=Unoise(n_min=-0.0,n_max=0.0))

        # 上一步动作
        actions=ObsTerm(func=isaac_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption=True
            self.concatenate_terms=True
            self.history_length=3

    @configclass
    class ProprioObsCfg(ObsGroup):
        # 关节位姿
        joint_pos=ObsTerm(func=isaac_mdp.joint_pos,noise=Unoise(n_min=-0.0,n_max=0.0))

        # 关节速度
        joint_vel = ObsTerm(func=isaac_mdp.joint_vel,noise=Unoise(n_min=-0.0,n_max=0.0))

        # 指尖
        hand_tips_state_b = ObsTerm(
            func=lift_mdp.body_state_b,          # pyright: ignore[reportArgumentType]
            noise=Unoise(n_min=0.0, n_max=0.0),
            clip=(-2.0, 2.0),
            params={
                "include_vel": False,
                "body_asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=["left_finger", "right_finger"],
                ),
                "base_asset_cfg": SceneEntityCfg("robot"),
            },
        )

        # 夹爪位姿
        grasp_pose=ObsTerm(func=grasp_pose_b)

        def __post_init__(self):
            self.enable_corruption=True
            self.concatenate_terms=True
            self.history_length=3

    @configclass
    class PerceptionObsCfg(ObsGroup):

        # 物块位置
        object_pos_b=ObsTerm(func=object_position_in_robot_root_frame,noise=Unoise(n_min=-0.0,n_max=0.0))
        # 物体相对于机械臂root的方向
        object_quat_b=ObsTerm(func=object_quat_b,noise=Unoise(n_min=-0.0,n_max=0.0))

        def __post_init__(self) -> None:
            self.enable_corruption=True
            self.concatenate_terms=True
            self.history_length=3

    policy: PolicyCfg = PolicyCfg()
    proprio: ProprioObsCfg=ProprioObsCfg()
    perception: PerceptionObsCfg=PerceptionObsCfg()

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

    reset_object_position=EventTerm(
        func=isaac_mdp.reset_root_state_uniform, # pyright: ignore[reportArgumentType]
        mode="reset",
        params={
            "pose_range":{
                "x":(-0.05,0.05),
                "y":(-0.10,0.10),
                "z":(0.0,0.0),
            },
            "velocity_range":{},
            "asset_cfg":SceneEntityCfg("object"),
        },
    )

@configclass
class RewardsCfg:
    """Position-reaching rewards."""

    '''
    object_position_error
    object_position_tracking
    action_rate
    action_magnitude
    joint_velocity
    '''
    object_position_error=RewTerm(
        func=object_grasp_distance,
        weight=-0.2,
        params={"height":0.1}
    )

    object_position_tracking=RewTerm(
        func=object_grasp_distance_tanh,
        weight=0.2,
        params={
            "std":0.1,
            "height":0.1
        },
    )

    grasp_orientation_error=RewTerm(
        func=grasp_orientation_error,
        weight=-0.1,
    )

    grasp_orientation_tracking=RewTerm(
        func=grasp_orientation_error_tanh,
        weight=0.1,
        params={"std": 0.25},
    )

    grasp_below_object=RewTerm(
        func=grasp_below_object_penalty,
        weight=-1.0,
        params={"margin":0.0},
    )

    action_rate=RewTerm(
        func=isaac_mdp.action_rate_l2,
        weight=-0.0001,
    )

    action_magnitude=RewTerm(
        func=isaac_mdp.action_l2,
        weight=-0.001,
    )

    joint_velocity=RewTerm(
        func=isaac_mdp.joint_vel_l2,
        weight=-0.0001,
        params={
            "asset_cfg":SceneEntityCfg(
                "robot",
                joint_names=["joint[1-6]"],
            )
        },
    )

@configclass
class TerminationsCfg:
    """Episode termination conditions."""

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
            solver_cfg=MJWarpSolverCfg(),
            use_cuda_graph=False,
        ),
    )
    scene: ReachSceneCfg=ReachSceneCfg(num_envs=16, env_spacing=4.0)
    actions: ActionsCfg=ActionsCfg()
    observations: ObservationsCfg=ObservationsCfg()
    commands=None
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
