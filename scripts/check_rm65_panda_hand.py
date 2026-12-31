"""Check that the mounted Panda hand opens and closes on the ECO65 articulation."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--zero-gravity", action="store_true", help="Isolate gripper mechanics from arm loading.")
parser.add_argument("--inspect", action="store_true", help="Keep the viewer open to inspect the grasp center.")
parser.add_argument(
    "--approach-cube", action="store_true", help="Move the open gripper above the cube in the reach scene."
)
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
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from realman_arm_control.assets import ECO65_PANDA_HAND_CFG


class MountedSceneCfg(InteractiveSceneCfg):
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0))
    robot = replace(ECO65_PANDA_HAND_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    grasp_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/baselink/Link1/Link2/Link3/Link4/Link5/Link6",
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path=(
                    "{ENV_REGEX_NS}/Robot/Geometry/baselink/Link1/Link2/Link3/Link4/Link5/Link6/PandaHand/Geometry/hand"
                ),
                name="grasp_center",
                offset=OffsetCfg(pos=(0.0, 0.0, 0.1034)),
            ),
        ],
    )


def test_cube(grasp: bool) -> None:
    """Run a fixed grasp sequence using the registered scene without changing its training config."""
    import gymnasium as gym

    from expert_grasp import ExpertGraspController, GraspStage, FailureReason
    from isaaclab.utils.math import quat_apply

    import realman_arm_control.tasks.reach.config.rm65  # noqa: F401 - register the task
    from realman_arm_control.tasks.reach.config.rm65.env_cfg import ReachEnvCfg

    cfg = ReachEnvCfg()
    cfg.scene.num_envs = 1
    # Keep the original reach scene intact; move the cube closer only for this check.
    cfg.scene.object.init_state.pos = (0.46, 0.0, 0.225)
    cfg.events.conditional_reset.params["terms"]["reset_object"].params["pose_range"] = {}
    cfg.scene.grasp_frame.debug_vis = True
    cfg.episode_length_s = 30.0
    cfg.commands.object_pose.resampling_time_range = (31.0, 31.0)
    cfg.events.conditional_reset.params["terms"]["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
    args_cli.device = cfg.sim.device

    with launch_simulation(cfg, args_cli):
        env = gym.make("RealmanArmControl-Reach-ECO65", cfg=cfg)
        try:
            env.reset()
            task = env.unwrapped
            expert = ExpertGraspController(env, gravity_compensation=True)
            hold = torch.zeros((1, 7), device=task.device)
            hold[:, 6] = 1
            hold[:, :6] = expert.limit_total_joint_delta(expert.compute_gravity_offset()) / expert.arm_action_scale
            env.step(hold)
            expert.reset()
            cube = task.scene["object"]
            start_z = cube.data.root_pos_w.torch[0, 2].item()
            approached = False
            for _ in range(900):
                action = expert.act()
                _, _, terminated, truncated, _ = env.step(action)
                expert.update(terminated, truncated)
                stage = GraspStage(expert.stage.item())
                if stage == GraspStage.FAILED:
                    raise RuntimeError(FailureReason(expert.failure_reason.item()).name)
                if not approached and stage == GraspStage.APPROACH:
                    frame = task.scene["grasp_frame"].data.target_pos_w.torch[0, 0]
                    quat = task.scene["grasp_frame"].data.target_quat_w.torch[0, 0]
                    delta = frame - cube.data.root_pos_w.torch[0]
                    axis = quat_apply(quat, frame.new_tensor([0.0, 0.0, 1.0]))
                    print("Grasp offset from cube (m):", delta.tolist())
                    if not (delta[:2].norm() < 0.03 and delta[2] > 0.06 and axis[2] < -0.8):
                        raise RuntimeError("Invalid approach pose")
                    approached = True
                    print("[SUCCESS] Open gripper above cube.")
                    if not grasp:
                        break
                if approached and grasp and cube.data.root_pos_w.torch[0, 2].item() - start_z >= 0.05:
                    print("[SUCCESS] Cube lifted at least 5 cm.")
                    break
            else:
                raise RuntimeError("Expert did not reach the requested stage")
            if args_cli.inspect:
                while task.sim.is_running():
                    task.sim.render()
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
            solver_cfg=MJWarpSolverCfg(integrator="implicitfast", use_mujoco_contacts=False),
            use_cuda_graph=args_cli.device != "cpu",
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
