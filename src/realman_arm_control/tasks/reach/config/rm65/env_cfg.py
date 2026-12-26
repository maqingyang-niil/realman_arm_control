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
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from realman_arm_control.assets import RM65_PANDA_HAND_CFG
from isaaclab_tasks.core.lift import mdp as lift_mdp
from isaaclab_newton.physics import (
    NewtonCfg,
    MJWarpSolverCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
)
from realman_arm_control.tasks.reach.mdp.observations import (
    object_position_in_robot_root_frame,
    grasp_pose_b,
    object_quat_b,
    target_object_position_b,
)
from realman_arm_control.tasks.reach.mdp.rewards import (
    TaskSuccessReward,
)
from realman_arm_control.tasks.reach.mdp.terminations import abnormal_robot_state

# Keep the arm's rated speed separate from the solver request and emergency cutoff.
ARM_NOMINAL_VELOCITY = 3.14
ARM_SOLVER_VELOCITY = 6.28
ARM_ABNORMAL_VELOCITY = 12.56

@configclass
class CommandsCfg:
    """command terms for the MDP"""
    object_pose=lift_mdp.ObjectUniformPoseCommandCfg(
        asset_name="robot",
        object_name="object",
        resampling_time_range=(12.0,12.0),
        debug_vis=False,
        ranges=lift_mdp.ObjectUniformPoseCommandCfg.Ranges(
            # The robot is mounted on the right side of the table and faces
            # toward its local negative x direction.
            # IK-checked top-down grasp workspace (relative to robot base).
            pos_x=(-0.35,-0.25),
            pos_y=(-0.10,0.10),
            pos_z=(0.20,0.25),
            roll=(0.0,0.0),
            pitch=(0.0,0.0),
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
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.32, 0.0, 0.225)),
        spawn=sim_utils.CuboidCfg(
            size=(0.08, 0.04, 0.04),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=False),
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
        actuators={
            name: replace(
                actuator,
                actuator_velocity_limit=ARM_NOMINAL_VELOCITY,
                joint_velocity_limit=ARM_SOLVER_VELOCITY,
            )
            if name in ("shoulder", "elbow", "wrist")
            else actuator
            for name, actuator in RM65_PANDA_HAND_CFG.actuators.items()
        },
        init_state=replace(
            RM65_PANDA_HAND_CFG.init_state,
            pos=(0.80, 0.0, 0.20),
            # IK-checked ready pose: grasp center (0.60, 0.0, 0.55) m in
            # environment coordinates; hand approaches forward/down at ~45.6 deg.
            joint_pos={
                "joint1": 0.0,
                "joint2": -0.71142,
                "joint3": 1.84630,
                "joint4": 0.0,
                "joint5": 1.21071,
                "joint6": -0.04442,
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

    left_finger_object_contact = ContactSensorCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/Geometry/base_link/Link1/Link2/Link3/Link4/"
            "Link5/Link6/PandaHand/Geometry/hand/left_finger"
        ),
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )

    right_finger_object_contact = ContactSensorCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/Geometry/base_link/Link1/Link2/Link3/Link4/"
            "Link5/Link6/PandaHand/Geometry/hand/right_finger"
        ),
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )

    def __post_init__(self):
        super().__post_init__() #pyright: ignore
        self.robot.spawn.activate_contact_sensors = True #pyright: ignore

@configclass
class ActionsCfg:
    """RM65 arm position and Panda gripper open/close actions."""

    arm_action = isaac_mdp.RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=["joint[1-6]"],
        scale=0.1,
        use_zero_offset=True,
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
        # 移动到的目标位置
        target_object_position_b=ObsTerm(
            func=target_object_position_b,
            noise=Unoise(n_min=-0.0,n_max=0.0))

        # 上一步动作
        actions=ObsTerm(func=isaac_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption=True
            self.concatenate_terms=True
            self.history_length=5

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
            self.history_length=5

    @configclass
    class PerceptionObsCfg(ObsGroup):

        # 物块位置
        object_pos_b=ObsTerm(func=object_position_in_robot_root_frame,noise=Unoise(n_min=-0.0,n_max=0.0))
        # 物体相对于机械臂root的方向
        object_quat_b=ObsTerm(func=object_quat_b,noise=Unoise(n_min=-0.0,n_max=0.0))

        def __post_init__(self) -> None:
            self.enable_corruption=True
            self.concatenate_terms=True
            self.history_length=5

    @configclass
    class PrivilegedObsCfg(ObsGroup):
        # 仿真中的指尖接触力，仅供 Critic 使用。
        contact = ObsTerm(
            func=lift_mdp.fingers_contact_force_b,
            params={
                "contact_sensor_names": [
                    "left_finger_object_contact",
                    "right_finger_object_contact",
                ],
            },
            clip=(-20.0, 20.0),
        )

        def __post_init__(self):
            self.enable_corruption=False
            self.concatenate_terms=True
            self.history_length=5

    policy: PolicyCfg = PolicyCfg()
    proprio: ProprioObsCfg=ProprioObsCfg()
    perception: PerceptionObsCfg=PerceptionObsCfg()
    privileged: PrivilegedObsCfg=PrivilegedObsCfg()

@configclass
class EventCfg:
    """Reset events."""

    '''
    # 机械臂物理材质随机化
    robot_physics_material=EventTerm(
        func=isaac_mdp.randomize_rigid_body_material, # pyright: ignore[reportArgumentType]
        mode="startup",
        params={
            "asset_cfg":SceneEntityCfg(
                "robot",
                body_names=["left_finger","right_finger"],
            ),
            "static_friction_range":(0.7,1.0),
            "dynamic_friction_range":(0.7,1.0),
            "restitution_range":(0.0, 0.0),
            "make_consistent":True,
            "num_buckets":250,
        }
    )

    # 物块物理材质随机化
    object_physics_material = EventTerm(
        func=isaac_mdp.randomize_rigid_body_material, # pyright: ignore[reportArgumentType]
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "object",
                body_names=".*",
            ),
            "static_friction_range": (0.7, 1.0),
            "dynamic_friction_range": (0.7, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 250,
            "make_consistent": True,
        },
    )

    # 惯量随机化
    object_physics_inertia = EventTerm(
        func=isaac_mdp.randomize_rigid_body_inertia, # pyright: ignore[reportArgumentType]
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "inertia_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "diagonal_only": True,
        },
    )

    # 执行器刚度阻尼随机化
    joint_stiffness_and_damping=EventTerm(
        func=isaac_mdp.randomize_actuator_gains, # pyright: ignore
        mode="startup",
        params={
            "asset_cfg":SceneEntityCfg("robot",joint_names=["joint[1-6]"]),
            "stiffness_distribution_params":(0.8,1.2),
            "damping_distribution_params":(0.8,1.2),
            "operation":"scale",
        },
    )

    # 关节摩擦随机化
    joint_friction=EventTerm(
        func=isaac_mdp.randomize_joint_parameters, # pyright: ignore
        mode="startup",
        params={
            "asset_cfg":SceneEntityCfg("robot",joint_names=["joint[1-6]"]),
            "friction_distribution_params":(0.8,1.2),
            "operation":"scale",
        }
    )

    # 物体质量随机化
    object_scale_mass=EventTerm(
        func=isaac_mdp.randomize_rigid_body_mass,  #pyright: ignore
        mode="startup",
        params={
            "asset_cfg":SceneEntityCfg("object"),
            "mass_distribution_params":(0.8,1.2),
            "operation":"scale",
        }
    )
    '''
    # 可变重力
    variable_gravity=EventTerm(
        func=isaac_mdp.randomize_physics_scene_gravity, #pyright: ignore
        mode="reset",
        params={
            "gravity_distribution_params":((0.0,0.0,0.0),(0.0,0.0,0.0)),
            "operation":"abs",
        },
    )

    conditional_reset=EventTerm(
        func="isaaclab_tasks.core.lift.mdp.events:conditional_reset", #pyright: ignore
        mode="reset",
        params={
            "terms":{
                "reset_robot_joints":EventTerm(
                    func=isaac_mdp.reset_joints_by_offset,
                    mode="reset",
                    params={
                        # Expand exploration around the ready pose without
                        # exceeding its verified soft-joint-limit margin.
                        "position_range":(-0.3,0.3),
                        "velocity_range":(0.0,0.0),
                        "asset_cfg":SceneEntityCfg(
                            "robot",
                            joint_names=["joint[1-6]"],
                        ),
                    },
                ),
                "reset_gripper_joints":EventTerm(
                    func=isaac_mdp.reset_joints_by_offset,
                    mode="reset",
                    params={
                        "position_range":(0.0,0.0),
                        "velocity_range":(0.0,0.0),
                        "asset_cfg":SceneEntityCfg(
                            "robot",
                            joint_names=["finger_joint[1-2]"],
                        ),
                    },
                ),
                "reset_object":EventTerm(
                    func=isaac_mdp.reset_root_state_uniform, #pyright: ignore
                    mode="reset",
                    params={
                        "pose_range":{
                            # Relative to the object's default position
                            # (0.32, 0.0, 0.225): IK-checked world x=0.42--0.50 m,
                            # y=-0.10--0.10 m, z=0.225--0.325 m.
                            "x":(0.10,0.18),
                            "y":(-0.10,0.10),
                            "z":(0.0,0.10),
                            "roll":(0.0,0.0),
                            "pitch":(0.0,0.0),
                            "yaw":(0.0,0.0)
                        },
                        "velocity_range":{
                            "x":(0.0,0.0),
                            "y":(0.0,0.0),
                            "z":(0.0,0.0)
                        },
                        "asset_cfg":SceneEntityCfg("object"),
                    },
                ),
                "reset_object_to_grasp":EventTerm(
                    func=lift_mdp.reset_to_grasp,# pyright: ignore
                    mode="reset",
                    params={
                        "probability":0.0,
                        "target_cfg":SceneEntityCfg(
                            "robot",
                            body_names=["hand"],
                        ),
                        "gripper_cfg":SceneEntityCfg(
                            "robot",
                            joint_names=["finger_joint[1-2]"],
                        ),
                        "pose_range":{
                            "x":(-0.002,0.002),
                            "y":(-0.002,0.002),
                            "z":(0.101,0.105),
                        },
                        "grasp_configs":[
                            (
                                sim_utils.CuboidCfg(
                                    size=(0.08,0.04,0.04),
                                ),
                                0.021,
                                (0.0,0.0,0.0,1.0),
                            ),
                        ],
                        "asset_cfg":SceneEntityCfg("object"),
                    },
                ),
            },
            "valid_criteria":{
                "object_robot_clearance":lift_mdp.MeshClearanceCfg(
                    asset_name="robot",
                    body_names=".*",
                    object_name="object",
                    num_object_points=64,
                    min_clearance=0.0,
                ),
                "robot_table_clearance": lift_mdp.SlabClearanceCfg(
                    asset_name="robot",
                    # The base is mounted on the tabletop; exclude it from clearance checks.
                    body_names=["Link[1-6]", "hand", "left_finger", "right_finger"],
                    object_name="object",
                    obstacle_slabs=[((-0.05, 1.15), (-0.6, 0.6), 0.20)],
                    num_object_points=64,
                    # The table-reset object starts 5 mm above the tabletop.
                    min_clearance=0.002,
                ),
            },
            "buffer_size_per_group":1024,
            # Allow enough reset rolls even for single-environment playback.
            "max_prefill_iters":20_000,
            "diversity_feature":None,
            "success_monitor":lift_mdp.SuccessMonitorCfg(
                target_success_rate=0.5,
            ),
        }
    )


@configclass
class RewardsCfg:
    """Position-reaching rewards."""


    fingers_to_object = RewTerm(
        func=lift_mdp.object_ee_distance,
        weight=0.2,
        params={
            "std": 0.4,
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_finger", "right_finger"],
            ),
            "thumb_name": "left_finger_object_contact",
            "finger_names": ["right_finger_object_contact"],
            "contact_threshold": 1.0,
        },
    )

    action_rate=RewTerm(
        func=isaac_mdp.action_rate_l2,
        weight=-0.0001,
    )

    action_magnitude=RewTerm(
        func=isaac_mdp.action_l2,
        weight=-0.01,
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

    # Penalize exceeding the arm's nominal speed even at the lowest ADR difficulty.
    joint_velocity_limits = RewTerm(
        func=isaac_mdp.joint_vel_limits,
        weight=-0.1,
        params={
            "soft_ratio": 1.0,
            "asset_cfg": SceneEntityCfg("robot", joint_names=["joint[1-6]"]),
        },
    )

    object_target_progress = RewTerm(
        func=lift_mdp.position_command_progress, #pyright: ignore
        weight=5.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "align_asset_cfg": SceneEntityCfg("object"),
            "command_name": "object_pose",
            "min_improvement": 0.0025,
            "thumb_name": "left_finger_object_contact",
            "finger_names": ["right_finger_object_contact"],
            "contact_threshold": 0.1,
        },
    )

    contact_count = RewTerm(
        func=lift_mdp.contact_count,
        weight=0.1,
        params={
            "threshold": 0.01,
            "sensor_names": [
                "left_finger_object_contact",
                "right_finger_object_contact",
            ],
        },
    )

    good_finger_contact=RewTerm(
        func=lift_mdp.contacts,
        weight=0.75,
        params={
            "threshold":0.01,
            "thumb_name":"left_finger_object_contact",
            "finger_names":["right_finger_object_contact"],
        }
    )

    success = RewTerm(
        func=TaskSuccessReward, #pyright: ignore
        weight=10.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "align_asset_cfg": SceneEntityCfg("object"),
            "command_name": "object_pose",
            "pos_std": 0.05,
            "rot_std": None,
            "thumb_name": "left_finger_object_contact",
            "finger_names": ["right_finger_object_contact"],
            "contact_threshold": 0.01,
        },
    )

    early_termination=RewTerm(
        func=isaac_mdp.is_terminated_term, #pyright: ignore
        weight=-50.0,
        params={"term_keys": ["abnormal_robot","object_out_of_bound"]},
    )

@configclass
class TerminationsCfg:
    """Episode termination conditions."""

    time_out = DoneTerm(func=isaac_mdp.time_out,time_out=True)

    object_out_of_bound = DoneTerm(
        func=lift_mdp.out_of_bound, # pyright: ignore
        params={
            "in_bound_range": {
                "x": (-0.01, 1.11),
                "y": (-0.58, 0.58),
                "z": (0.19, 1.20),
            },
            "asset_cfg": SceneEntityCfg("object"),
        },
    )

    abnormal_robot=DoneTerm(
        func=abnormal_robot_state,
        params={
            "velocity_threshold": ARM_ABNORMAL_VELOCITY,
            "asset_cfg":SceneEntityCfg(
                "robot",
                joint_names=["joint[1-6]"],
            )
        }
    )

@configclass
class CurriculumCfg:

    adr=CurrTerm(
        func=lift_mdp.DifficultyScheduler, #pyright: ignore
        params={
            "init_difficulty":0,
            "min_difficulty":0,
            "max_difficulty":10,
            "success_term_name":"success",
        }
    )

    # 动作变化率
    action_rate=CurrTerm(
        func=lift_mdp.modify_term_cfg,# pyright:ignore
        params={
            "address":"rewards.action_rate.weight",
            "modify_fn":lift_mdp.difficulty_interpolate_float,
            "modify_params":{
                "initial_value":-1.0e-4,
                "final_value":-1e-1,
            }
        }
    )
    # 关节速度
    joint_velocity=CurrTerm(
        func=lift_mdp.modify_term_cfg,# pyright: ignore
        params={
            "address":"rewards.joint_velocity.weight",
            "modify_fn":lift_mdp.difficulty_interpolate_float,
            "modify_params":{
                "initial_value":-1.0e-4,
                "final_value":-1.0e-1,
            }
        }
    )

    gravity_adr=CurrTerm(
        func=lift_mdp.modify_term_cfg,# pyright: ignore
        params={
            "address":(
                "events.variable_gravity."
                "params.gravity_distribution_params"
            ),
            "modify_fn":lift_mdp.initial_final_interpolate_fn,# pyright: ignore
            "modify_params":{
                "initial_value":(
                    (0.0, 0.0, 0.0),
                    (0.0, 0.0, 0.0),
                ),
                "final_value":(
                    (0.0,0.0,-9.81),
                    (0.0,0.0,-9.81),
                ),
                "difficulty_term_str":"adr",
            },
        },
    )

@configclass
class ReachEnvCfg(ManagerBasedRLEnvCfg):
    """RM65 manager-based position-reaching environment."""

    sim: SimulationCfg=SimulationCfg(
        device="cpu",
        dt=1.0 / 120.0,
        gravity=(0.0, 0.0, -9.81),
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                solver="newton",
                integrator="implicitfast",
                njmax=300,
                nconmax=200,
                impratio=1.0,
                cone="pyramidal",
                update_data_interval=2,
                iterations=100,
                ls_iterations=50,
                use_mujoco_contacts=False,
                ccd_iterations=35,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(),
            default_shape_cfg=NewtonShapeCfg(),
            num_substeps=2,
            debug_mode=False,
            use_cuda_graph=False,
        ),
    )
    scene: ReachSceneCfg=ReachSceneCfg(num_envs=16, env_spacing=4.0)
    actions: ActionsCfg=ActionsCfg()
    observations: ObservationsCfg=ObservationsCfg()
    commands:CommandsCfg=CommandsCfg()
    events: EventCfg=EventCfg()
    rewards: RewardsCfg=RewardsCfg()
    terminations: TerminationsCfg=TerminationsCfg()
    curriculum: CurriculumCfg|None=CurriculumCfg()

    def __post_init__(self)->None:
        """Set simulation timing and episode parameters."""
        self.decimation=4
        self.episode_length_s=12.0
        self.sim.render_interval=self.decimation
        self.commands.object_pose.position_only=True

    def play_mode(self) -> None:
        """Keep playback at the maximum curriculum difficulty."""
        super().play_mode()
        if self.curriculum is not None:
            adr_params = self.curriculum.adr.params
            adr_params["init_difficulty"] = adr_params["max_difficulty"]
            adr_params["promotion_only"] = True
