"""Collect successful RM65 expert demonstrations for behavior cloning."""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import parse_env_cfg

from expert_grasp import ExpertGraspController, FailureReason, GraspStage
from realman_arm_control.tasks.reach.config.rm65.agents.rsl_rl_ppo_cfg import PPORunnerCfg

TASK = "RealmanArmControl-Reach-RM65"


def actor_observation(obs, groups):
    """Use exactly the same observation group order as the PPO actor."""
    return torch.cat([obs[name] for name in groups], dim=-1)


class DemoWriter:
    """Write variable-length trajectories in bounded-size shards."""

    def __init__(self, output, shard_size, metadata):
        self.output = output
        self.output.mkdir(parents=True, exist_ok=False)
        self.shard_size = shard_size
        self.metadata = metadata
        self.pending = []
        self.shards = []
        self.num_demos = 0
        self.num_samples = 0

    def append(self, obs, actions, stages):
        # Clone only the completed trajectory, not its full preallocated buffer.
        self.pending.append((obs.cpu().clone(), actions.cpu().clone(), stages.cpu().clone()))
        self.num_demos += 1
        self.num_samples += len(actions)
        if len(self.pending) >= self.shard_size:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        obs, actions, stages = zip(*self.pending, strict=True)
        lengths = torch.tensor([len(a) for a in actions], dtype=torch.long)
        data = {
            "observations": torch.cat(obs),
            "actions": torch.cat(actions),
            "stages": torch.cat(stages),
            "episode_lengths": lengths,
        }
        name = f"demos_{len(self.shards):04d}.pt"
        temporary = self.output / (name + ".tmp")
        torch.save(data, temporary)
        temporary.replace(self.output / name)
        self.shards.append({"file": name, "num_demos": len(lengths), "num_samples": int(lengths.sum())})
        self.pending.clear()

    def close(self, stats):
        self.flush()
        manifest = {**self.metadata, **stats, "num_demos": self.num_demos, "num_samples": self.num_samples, "shards": self.shards}
        temporary = self.output / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(self.output / "manifest.json")


def configure_env(args):
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.episode_length_s = args.episode_length_s
    cfg.commands.object_pose.resampling_time_range = (args.episode_length_s, args.episode_length_s)

    # Match the validated expert test: physical gravity is fixed for every reset.
    gravity = (0.0, 0.0, args.gravity)
    bounds = (gravity, gravity)
    cfg.sim.gravity = gravity
    cfg.events.variable_gravity.params["gravity_distribution_params"] = bounds
    if cfg.curriculum is not None and cfg.curriculum.gravity_adr is not None:
        params = cfg.curriculum.gravity_adr.params["modify_params"]
        params["initial_value"] = bounds
        params["final_value"] = bounds
    return cfg


@torch.inference_mode()
def collect(env, args):
    obs, _ = env.reset()
    base = env.unwrapped
    expert = ExpertGraspController(env, gravity_compensation=args.gravity != 0.0)
    groups = PPORunnerCfg().obs_groups["actor"]
    n, device = base.num_envs, base.device
    horizon = base.max_episode_length
    obs_dim = actor_observation(obs, groups).shape[-1]
    action_dim = base.action_manager.total_action_dim
    if action_dim != 7 or any(obs[name].ndim != 2 for name in groups):
        raise RuntimeError("Unexpected observation or action layout for the RM65 expert.")

    # Verify actual gravity in Newton, not just the requested configuration.
    if hasattr(base.sim.physics_manager, "get_model"):
        import warp as wp

        model = base.sim.physics_manager.get_model()
        if model is not None and hasattr(model, "gravity"):
            actual = wp.to_torch(model.gravity)[:n]
            expected = actual.new_tensor([0.0, 0.0, args.gravity]).expand_as(actual)
            if not torch.allclose(actual, expected, atol=1e-5, rtol=0.0):
                raise RuntimeError("Fixed expert gravity was not applied.")
            print("Verified gravity:", actual.unique(dim=0).tolist())

    metadata = {
        "task": TASK,
        "seed": args.seed,
        "num_envs": n,
        "requested_demos": args.num_demos,
        "gravity": args.gravity,
        "gravity_compensation": expert.gravity_compensation,
        "episode_length_s": args.episode_length_s,
        "step_dt": base.step_dt,
        "obs_groups": groups,
        "obs_group_dims": {name: obs[name].shape[-1] for name in groups},
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "stage_names": {int(stage): stage.name for stage in GraspStage},
        "warmup_steps": 1,
        "trajectory_end": "first_expert_success",
    }
    writer = DemoWriter(args.output, args.shard_size, metadata)

    # Each parallel environment owns its independent trajectory buffer.
    observations = torch.empty((n, horizon, obs_dim), device=device)
    actions = torch.empty((n, horizon, action_dim), device=device)
    stages = torch.empty((n, horizon), dtype=torch.long, device=device)
    lengths = torch.zeros(n, dtype=torch.long, device=device)
    valid = torch.ones(n, dtype=torch.bool, device=device)
    warmup = torch.ones_like(valid)
    expert.reset()
    successes, failures, sim_steps = 0, 0, 0
    failure_counts = {reason.name: 0 for reason in FailureReason if reason != FailureReason.NONE}
    failure_counts["INVALID_OBSERVATION"] = 0
    failure_counts["WARMUP_FAILED"] = 0
    max_steps = args.max_steps or horizon * (3 * math.ceil(args.num_demos / n) + 3)

    print(f"Actor observations: {metadata['obs_group_dims']} = {obs_dim}")
    print(f"Action dimension: {action_dim}; saving to {writer.output}")
    try:
        while writer.num_demos < args.num_demos and sim_steps < max_steps:
            # The frame sensor needs one physics step after each autoreset.
            action = expert.act()
            warm_ids = warmup.nonzero(as_tuple=True)[0]
            if warm_ids.numel():
                action[warm_ids] = 0.0
                action[warm_ids, 6] = 1.0
                if expert.gravity_compensation:
                    offset = expert.limit_total_joint_delta(expert.compute_gravity_offset()) / expert.arm_action_scale
                    action[warm_ids, :6] = offset[warm_ids]

            active_ids = ((~warmup) & (expert.stage < GraspStage.SUCCESS)).nonzero(as_tuple=True)[0]
            if active_ids.numel():
                # Record (observation_t, action_t, stage_t) BEFORE stepping.
                current_obs = actor_observation(obs, groups)[active_ids]
                indices = lengths[active_ids]
                observations[active_ids, indices] = current_obs
                actions[active_ids, indices] = action[active_ids]
                stages[active_ids, indices] = expert.stage[active_ids]
                lengths[active_ids] += 1
                valid[active_ids] &= torch.isfinite(current_obs).all(dim=-1) & torch.isfinite(action[active_ids]).all(dim=-1)

            obs, _, terminated, truncated, _ = env.step(action)
            sim_steps += 1
            done = terminated | truncated
            # Ignore warmup rows in the FSM until their frame sensor has initialized.
            expert.update(terminated | warmup, truncated)

            finished = active_ids[expert.stage[active_ids] >= GraspStage.SUCCESS]
            for i in finished.tolist():
                if expert.stage[i] == GraspStage.SUCCESS and valid[i]:
                    successes += 1
                    if writer.num_demos < args.num_demos:
                        length = int(lengths[i])
                        writer.append(observations[i, :length], actions[i, :length], stages[i, :length])
                else:
                    failures += 1
                    key = "INVALID_OBSERVATION" if not valid[i] else FailureReason(int(expert.failure_reason[i])).name
                    failure_counts[key] += 1

            # Do not force early resets: preserve other environments' observation histories.
            # Finished experts hold (or stop on failure) until Isaac Lab naturally resets them.
            reset_ids = done.nonzero(as_tuple=True)[0]
            lengths[reset_ids] = 0
            valid[reset_ids] = True

            ready = warmup & (~done)
            grasp_pos = expert.grasp_frame.data.target_pos_w.torch[:, 0, :]
            grasp_quat = expert.grasp_frame.data.target_quat_w.torch[:, 0, :]
            initialized = torch.isfinite(grasp_pos).all(dim=-1) & torch.isfinite(grasp_quat).all(dim=-1) & (grasp_quat.norm(dim=-1) > 0.5)
            invalid_warmup = warmup & (done | (~initialized))
            failed_warmups = int(invalid_warmup.sum())
            failures += failed_warmups
            failure_counts["WARMUP_FAILED"] += failed_warmups
            ready_ids = (ready & initialized).nonzero(as_tuple=True)[0]
            if ready_ids.numel():
                expert.reset(ready_ids)
            # Invalid sensor rows wait for a natural reset rather than recording bad data.
            warmup = done

            if finished.numel() or sim_steps % horizon == 0:
                print(f"Collected: {writer.num_demos}/{args.num_demos} | Expert success: {successes}/{successes + failures} | Samples: {writer.num_samples} | Sim steps: {sim_steps}")
    finally:
        writer.close({"successful_attempts": successes, "failed_attempts": failures, "failure_counts": failure_counts, "sim_steps": sim_steps, "complete": writer.num_demos == args.num_demos})

    print(f"Saved {writer.num_demos} demonstrations ({writer.num_samples} samples) to {writer.output}")
    if writer.num_demos < args.num_demos:
        raise RuntimeError("Collection step limit reached; partial dataset was saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--num-demos", type=int, default=2048)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--episode-length-s", type=float, default=12.0)
    parser.add_argument("--gravity", type=float, default=-9.81)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=None, help="Maximum vectorized environment steps.")
    parser.add_argument("--output", type=Path, default=None)
    add_launcher_args(parser)
    args = parser.parse_args()
    if min(args.num_envs, args.num_demos, args.shard_size) < 1:
        parser.error("Environment, demonstration and shard counts must be positive.")
    if not math.isfinite(args.episode_length_s) or args.episode_length_s <= 0:
        parser.error("--episode-length-s must be positive and finite.")
    if not math.isfinite(args.gravity) or args.gravity > 0:
        parser.error("--gravity must be finite and non-positive.")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive.")
    if args.output is None:
        args.output = Path("logs/bc_demos") / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    cfg = configure_env(args)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            collect(env, args)
        finally:
            env.close()


if __name__ == "__main__":
    main()
