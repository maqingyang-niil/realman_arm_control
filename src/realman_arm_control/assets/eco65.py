"""RealMan ECO65-B with project simulation gains (not factory servo gains)."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import replace
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from . import REALMAN_ARM_CONTROL_ASSETS_DIR

ECO65_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(REALMAN_ARM_CONTROL_ASSETS_DIR / "robots/eco65_bi/usd/rm_eco65_description.usda"),
        variants=None,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=1
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
        activate_contact_sensors=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),
        joint_pos={
            "joint1": 0.0,
            "joint2": 0.0,
            "joint3": 0.0,
            "joint4": 0.0,
            "joint5": 0.0,
            "joint6": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "shoulder": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-2]"],
            joint_effort_limit=60.0,
            joint_velocity_limit=3.141593,
            stiffness=150.0,
            damping=14.0,
            armature=0.05,
        ),
        "elbow": ImplicitActuatorCfg(
            joint_names_expr=["joint3"],
            joint_effort_limit=30.0,
            joint_velocity_limit=3.926991,
            stiffness=100.0,
            damping=10.0,
            armature=0.03,
        ),
        "wrist": ImplicitActuatorCfg(
            joint_names_expr=["joint[4-6]"],
            joint_effort_limit=10.0,
            joint_velocity_limit=3.926991,
            stiffness=25.0,
            damping=3.0,
            armature=0.01,
        ),
    },
    soft_joint_pos_limit_factor=0.95,
)


ECO65_PANDA_HAND_CFG = replace(
    ECO65_CFG,
    spawn=replace(
        ECO65_CFG.spawn,
        usd_path=str(REALMAN_ARM_CONTROL_ASSETS_DIR / "robots/eco65_bi/usd/eco65_with_panda_hand.usda"),
    ),
    init_state=replace(
        ECO65_CFG.init_state,
        joint_pos={**ECO65_CFG.init_state.joint_pos, "finger_joint1": 0.04, "finger_joint2": 0.04},
    ),
    actuators={
        **ECO65_CFG.actuators,
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["finger_joint[1-2]"],
            joint_effort_limit=50.0,
            joint_velocity_limit=0.2,
            stiffness=1000.0,
            damping=50.0,
        ),
    },
)
