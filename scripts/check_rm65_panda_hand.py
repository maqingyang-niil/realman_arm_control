"""Check that the mounted Panda hand opens and closes on the RM65 articulation."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--zero-gravity", action="store_true", help="Isolate gripper mechanics from arm loading.")
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate, replace
from isaaclab_newton.physics import FeatherstoneSolverCfg, NewtonCfg

from realman_arm_control.assets import RM65_PANDA_HAND_CFG


class MountedSceneCfg(InteractiveSceneCfg):
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0))
    robot = replace(RM65_PANDA_HAND_CFG, prim_path="{ENV_REGEX_NS}/Robot")


def main() -> None:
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
                if not torch.isfinite(robot.data.joint_pos.torch).all():
                    raise RuntimeError(f"Non-finite joint position during {phase} at step {step}.")
            actual = robot.data.joint_pos.torch[:, fingers]
            print(f"{phase}: finger joint positions (m): {actual.tolist()}")
            if (actual - opening).abs().max().item() > 0.005:
                raise RuntimeError(f"The fingers did not reach the {phase} target.")
            previous = opening
        print("[SUCCESS] Mounted Panda gripper completed an open/close cycle.")


if __name__ == "__main__":
    main()
