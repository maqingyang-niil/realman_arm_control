"""Test joint-position control for the RealMan ECO65-BI arm."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Test ECO65 joint-position control.")
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate, replace
from isaaclab_newton.physics import FeatherstoneSolverCfg, NewtonCfg

from realman_arm_control.assets import ECO65_CFG


class ECO65SceneCfg(InteractiveSceneCfg):
    """Scene containing one ECO65 arm."""

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            intensity=3000.0,
            color=(0.75, 0.75, 0.75),
        ),
    )
    robot = replace(
        ECO65_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
    )


def step_scene(sim: SimulationContext, scene, position_target: torch.Tensor, steps: int) -> None:
    """Step the scene while holding a joint-position target."""
    sim_dt = sim.get_physics_dt()
    robot = scene["robot"]

    for _ in range(steps):
        robot.actuators.target_command.set_position_index(value=position_target)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)


def main() -> None:
    """Run a smooth joint-space motion and validate the result."""
    use_cpu = args_cli.device == "cpu"
    sim_cfg = sim_utils.SimulationCfg(
        device=args_cli.device,
        dt=1.0 / 240.0,
        gravity=(0.0, 0.0, -9.81),
        physics=NewtonCfg(
            solver_cfg=FeatherstoneSolverCfg(),
            use_cuda_graph=not use_cpu,
        ),
    )

    with launch_simulation(sim_cfg, args_cli):
        sim = SimulationContext(sim_cfg)
        scene = instantiate(ECO65SceneCfg(num_envs=1, env_spacing=2.0))
        sim.reset()

        robot = scene["robot"]
        start_position = robot.data.default_joint_pos.torch.clone()
        start_velocity = robot.data.default_joint_vel.torch.clone()

        robot.write_joint_position_to_sim_index(position=start_position)
        robot.write_joint_velocity_to_sim_index(velocity=start_velocity)
        robot.reset()

        goal_position = start_position.new_tensor([[0.30, -0.50, 0.80, 0.20, 0.40, -0.20]]).repeat(
            start_position.shape[0], 1
        )

        trajectory_steps = 480
        for step in range(trajectory_steps):
            phase = (step + 1) / trajectory_steps
            smooth_phase = phase * phase * (3.0 - 2.0 * phase)
            position_target = start_position + smooth_phase * (goal_position - start_position)

            robot.actuators.target_command.set_position_index(value=position_target)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())

            if not torch.isfinite(robot.data.joint_pos.torch).all():
                raise RuntimeError(f"ECO65 produced NaN or infinity at trajectory step {step + 1}.")

        # Hold the final target for one second so the PD controller can settle.
        step_scene(sim, scene, goal_position, steps=240)

        final_position = robot.data.joint_pos.torch.clone()
        position_error = (final_position - goal_position).abs()

        if not torch.isfinite(final_position).all():
            raise RuntimeError("ECO65 final joint positions contain NaN or infinity.")

        print("\n========== ECO65 Joint Control Check ==========")
        print(f"Joint names: {robot.joint_names}")
        for index, joint_name in enumerate(robot.joint_names):
            target = goal_position[0, index].item()
            actual = final_position[0, index].item()
            error = position_error[0, index].item()
            print(f"{joint_name}: target={target:+.4f}, actual={actual:+.4f}, error={error:.6f} rad")

        max_error = position_error.max().item()
        print(f"Maximum position error: {max_error:.6f} rad")

        if max_error > 0.02:
            raise RuntimeError(f"ECO65 maximum joint error is too large: {max_error:.6f} rad")

        print("[SUCCESS] ECO65 joint-position control completed.")


if __name__ == "__main__":
    main()
