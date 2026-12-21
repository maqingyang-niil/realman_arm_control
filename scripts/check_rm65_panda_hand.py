"""Check that the mounted Panda hand opens and closes on the RM65 articulation."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--zero-gravity", action="store_true", help="Isolate gripper mechanics from arm loading.")
parser.add_argument("--inspect", action="store_true", help="Keep the viewer open to inspect the grasp center.")
parser.add_argument("--approach-cube", action="store_true", help="Move the open gripper above the cube in the reach scene.")
parser.add_argument("--grasp-cube", action="store_true", help="Approach, close on, and lift a cube in the reach scene.")
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate, replace
from isaaclab_newton.physics import FeatherstoneSolverCfg, NewtonCfg

from realman_arm_control.assets import RM65_PANDA_HAND_CFG


class MountedSceneCfg(InteractiveSceneCfg):
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0))
    robot = replace(RM65_PANDA_HAND_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    grasp_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/Link1/Link2/Link3/Link4/Link5/Link6",
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path=(
                    "{ENV_REGEX_NS}/Robot/Geometry/base_link/Link1/Link2/Link3/"
                    "Link4/Link5/Link6/PandaHand/Geometry/hand"
                ),
                name="grasp_center",
                offset=OffsetCfg(pos=(0.0, 0.0, 0.1034)),
            ),
        ],
    )


def test_cube(grasp: bool) -> None:
    """Run a fixed grasp sequence using the registered scene without changing its training config."""
    import gymnasium as gym

    from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
    from isaaclab.utils.math import quat_apply

    import realman_arm_control.tasks.reach.config.rm65  # noqa: F401 - register the task
    from realman_arm_control.tasks.reach.config.rm65.env_cfg import ReachEnvCfg

    cfg = ReachEnvCfg()
    cfg.scene.num_envs = 1
    # Keep the original reach scene intact; move the cube closer only for this check.
    cfg.scene.object.init_state.pos = (0.30, 0.0, 0.225)
    cfg.scene.grasp_frame.debug_vis = True
    cfg.commands.ee_pose.debug_vis = False
    cfg.episode_length_s = 3600.0
    cfg.terminations.success = None
    cfg.rewards.success = None  # This reward requires the success termination.
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["joint[1-6]"],
        body_name="hand",
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=(0.0, 0.0, 0.1034)),
        controller=DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=False, ik_method="adaptive_dls",
            joint_limit_avoidance_gain=0.05,
        ),
    )
    args_cli.device = cfg.sim.device

    with launch_simulation(cfg, args_cli):
        env = gym.make("RealmanArmControl-Reach-RM65", cfg=cfg)
        try:
            env.reset()
            task = env.unwrapped
            robot = task.scene["robot"]
            hand_idx = robot.body_names.index("hand")
            hand_pose = robot.data.body_pose_w.torch[:, hand_idx, :].clone()
            hand_offset = hand_pose.new_tensor([[0.0, 0.0, 0.1034]])
            start = hand_pose[:, :3] + quat_apply(hand_pose[:, 3:7], hand_offset)
            cube_pos = task.scene["object"].data.root_pos_w.torch.clone()
            target = cube_pos.clone()
            target[:, 2] += 0.12

            target_marker = VisualizationMarkers(
                VisualizationMarkersCfg(
                    prim_path="/Visuals/CubeApproachTarget",
                    markers={
                        "target": sim_utils.SphereCfg(
                            radius=0.012,
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
                        )
                    },
                )
            )
            target_marker.visualize(target)
            # IK pose (x, y, z, qx, qy, qz, qw), followed by the gripper command.
            # 180 degrees around world X points the hand's +Z grasp axis down.
            action = torch.zeros((1, 8), device=task.device)
            action[:, 3] = 1.0
            action[:, 7] = 1.0  # open
            for step in range(330):
                fraction = min((step + 1) / 260.0, 1.0)
                fraction = fraction * fraction * (3.0 - 2.0 * fraction)
                action[:, :3] = start + fraction * (target - start)
                env.step(action)
                if not torch.isfinite(robot.data.joint_pos.torch).all():
                    raise RuntimeError("Non-finite robot joints during cube approach.")

            grasp_pos = task.scene["grasp_frame"].data.target_pos_w.torch[:, 0, :]
            grasp_quat = task.scene["grasp_frame"].data.target_quat_w.torch[:, 0, :]
            grasp_axis = quat_apply(grasp_quat, hand_offset)
            xy_error = torch.linalg.norm(grasp_pos[:, :2] - target[:, :2], dim=1).max().item()
            cube_rest_z = task.scene["object"].data.root_pos_w.torch[0, 2].item()
            print(f"Cube: {cube_pos[0].tolist()}")
            print(f"Approach target: {target[0].tolist()}")
            print(f"Grasp center: {grasp_pos[0].tolist()}")
            print(f"Approach XY error: {xy_error:.4f} m")
            if xy_error > 0.03 or grasp_pos[0, 2].item() < cube_rest_z + 0.06 or grasp_axis[0, 2].item() > -0.08:
                raise RuntimeError("The gripper is not safely above the cube and pointing down.")
            print("[SUCCESS] Open gripper is above the cube and pointing down.")

            if grasp:
                grasp_target = cube_pos.clone()
                grasp_target[:, 2] += 0.02
                for step in range(220):
                    fraction = min((step + 1) / 160.0, 1.0)
                    fraction = fraction * fraction * (3.0 - 2.0 * fraction)
                    action[:, :3] = target + fraction * (grasp_target - target)
                    env.step(action)
                    target_marker.visualize(action[:, :3])

                grasp_pos = task.scene["grasp_frame"].data.target_pos_w.torch[:, 0, :]
                cube_now = task.scene["object"].data.root_pos_w.torch
                center_error = torch.linalg.norm(grasp_pos - cube_now, dim=1).max().item()
                print(f"Grasp center before closing: {grasp_pos[0].tolist()}")
                print(f"Cube center before closing: {cube_now[0].tolist()}")
                if center_error > 0.04:
                    raise RuntimeError("Grasp center missed the cube; stopping before closing.")

                action[:, 7] = -1.0  # close while holding the same pose
                for _ in range(100):
                    env.step(action)
                print(f"Closed finger positions: {robot.data.joint_pos.torch[0, -2:].tolist()}")

                for step in range(230):
                    fraction = min((step + 1) / 170.0, 1.0)
                    fraction = fraction * fraction * (3.0 - 2.0 * fraction)
                    action[:, :3] = grasp_target + fraction * (target - grasp_target)
                    env.step(action)
                    target_marker.visualize(action[:, :3])

                lifted_z = task.scene["object"].data.root_pos_w.torch[0, 2].item()
                print(f"Cube height: {cube_rest_z:.4f} m -> {lifted_z:.4f} m")
                if lifted_z - cube_rest_z < 0.05:
                    raise RuntimeError("The cube did not rise at least 5 cm; inspect finger contact and alignment.")
                print("[SUCCESS] The gripper lifted the cube at least 5 cm.")
            if args_cli.inspect:
                print("Inspect the grasp frame, cube, and green target marker; press Ctrl+C to exit.")
                while task.sim.is_running():
                    env.step(action)
                    target_marker.visualize(action[:, :3])
        finally:
            env.close()


def main() -> None:
    if args_cli.approach_cube or args_cli.grasp_cube:
        test_cube(grasp=args_cli.grasp_cube)
        return
    sim_cfg = sim_utils.SimulationCfg(
        device=args_cli.device,
        dt=1.0 / 480.0,
        gravity=(0.0, 0.0, 0.0 if args_cli.zero_gravity else -9.81),
        physics=NewtonCfg(
            solver_cfg=FeatherstoneSolverCfg(), use_cuda_graph=args_cli.device != "cpu"
        ),
    )
    with launch_simulation(sim_cfg, args_cli):
        sim = SimulationContext(sim_cfg)
        scene = instantiate(MountedSceneCfg(num_envs=1, env_spacing=2.0))
        sim.reset()
        grasp_marker = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/GraspCenter",
                markers={
                    "center": sim_utils.SphereCfg(
                        radius=0.008,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
                    )
                },
            )
        )
        robot = scene["robot"]
        print("Joints:", robot.joint_names)
        print("Bodies:", robot.body_names)
        fingers = [robot.joint_names.index(name) for name in ("finger_joint1", "finger_joint2")]

        target = robot.data.default_joint_pos.torch.clone()
        robot.write_joint_position_to_sim_index(position=target)
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
        robot.reset()

        previous = 0.04
        for phase, opening in (("close", 0.0), ("open", 0.04)):
            for step in range(480):
                target[:, fingers] = previous + (opening - previous) * min((step + 1) / 240.0, 1.0)
                robot.actuators.target_command.set_position_index(value=target)
                scene.write_data_to_sim()
                sim.step()
                scene.update(sim.get_physics_dt())
                grasp_marker.visualize(scene["grasp_frame"].data.target_pos_w.torch[:, 0, :])
                if not torch.isfinite(robot.data.joint_pos.torch).all():
                    raise RuntimeError(f"Non-finite joint position during {phase} at step {step}.")
            actual = robot.data.joint_pos.torch[:, fingers]
            print(f"{phase}: finger joint positions (m): {actual.tolist()}")
            if (actual - opening).abs().max().item() > 0.005:
                raise RuntimeError(f"The fingers did not reach the {phase} target.")
            previous = opening
        print("[SUCCESS] Mounted Panda gripper completed an open/close cycle.")
        if args_cli.inspect:
            print("Inspect the red grasp-center marker; close the viewer or press Ctrl+C to exit.")
            while sim.is_running():
                robot.actuators.target_command.set_position_index(value=target)
                scene.write_data_to_sim()
                sim.step()
                scene.update(sim.get_physics_dt())
                grasp_marker.visualize(scene["grasp_frame"].data.target_pos_w.torch[:, 0, :])


if __name__ == "__main__":
    main()
