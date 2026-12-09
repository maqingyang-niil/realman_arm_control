"""Load and validate the RealMan RM65-BI assets"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check the RM65 asset")
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate, replace
from isaaclab_newton.physics import FeatherstoneSolverCfg, NewtonCfg

from realman_arm_control.assets import RM65_CFG


class RM65SceneCfg(InteractiveSceneCfg):
    """Scene containing one RM65 arm."""

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            intensity=3000.0,
            color=(0.75, 0.75, 0.75),
        ),
    )
    robot = replace(
        RM65_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
    )


def main():
    use_cpu = args_cli.device == "cpu"
    sim_cfg = sim_utils.SimulationCfg(
        device=args_cli.device,
        dt=1.0 / 240.0,
        gravity=(0.0, 0.0, 0.0),
        physics=NewtonCfg(
            solver_cfg=FeatherstoneSolverCfg(),
            use_cuda_graph=not use_cpu,
        ),
    )

    with launch_simulation(sim_cfg, args_cli):
        sim = SimulationContext(sim_cfg)
        scene_cfg = RM65SceneCfg(num_envs=1, env_spacing=2.0)
        scene = instantiate(scene_cfg)
        sim.reset()
        robot = scene["robot"]

        print("\n========== RM65 Asset Check ==========")
        print(f"Joint names ({len(robot.joint_names)}): {robot.joint_names}")
        print(f"Body names  ({len(robot.body_names)}): {robot.body_names}")
        print(f"Device: {sim.device}")
        print("======================================\n")
        target_joint_pos = robot.data.default_joint_pos.torch.clone()
        joint_vel = robot.data.default_joint_vel.torch.clone()

        robot.write_joint_position_to_sim_index(position=target_joint_pos)
        robot.write_joint_velocity_to_sim_index(velocity=joint_vel)
        robot.reset()

        # 让机械臂保持初始位置并运行 200 个仿真步
        sim_dt = sim.get_physics_dt()

        for _ in range(200):
            robot.actuators.target_command.set_position_index(value=target_joint_pos)
            scene.write_data_to_sim()

            sim.step()
            scene.update(sim_dt)

        final_joint_pos = robot.data.joint_pos.torch
        if not torch.isfinite(final_joint_pos).all():
            raise RuntimeError("RM65 joint positions contain NaN or infinity.")
        max_error = (final_joint_pos - target_joint_pos).abs().max().item()

        print(f"Target joint positions: {target_joint_pos}")
        print(f"Final joint positions:  {final_joint_pos}")
        print(f"Maximum position error: {max_error:.6f} rad")
        print("[SUCCESS] RM65 loaded and simulation completed.")


if __name__ == "__main__":
    main()
