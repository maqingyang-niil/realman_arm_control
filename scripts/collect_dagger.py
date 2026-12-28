"""Collect reactive-expert labels on RM65 DAgger rollouts, including failed episodes."""

import argparse
import math
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import torch
from tensordict import TensorDict
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg
from rsl_rl.utils import resolve_class

from collect_demos import DemoWriter, TASK, actor_observation, configure_env
from expert_grasp import GraspStage
from play_bc import ARM_ACTION_LIMITS
from reactive_expert import ReactiveExpertController
from realman_arm_control.tasks.reach.config.rm65.agents.rsl_rl_ppo_cfg import PPORunnerCfg


def load_actor(obs, base, checkpoint):
    cfg = handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), version("rsl-rl-lib"))
    groups = cfg.obs_groups["actor"]
    info = checkpoint["infos"]
    dims = {name: obs[name].shape[-1] for name in groups}
    if any(obs[name].ndim != 2 for name in groups) or groups != info["obs_groups"] or dims != info["obs_group_dims"] or base.action_manager.total_action_dim != info["action_dim"] or info["action_dim"] != 7:
        raise RuntimeError("BC checkpoint observation/action layout does not match the DAgger environment.")
    example = TensorDict({name: obs[name] for name in groups}, batch_size=[base.num_envs])
    actor_cls, actor_cfg = resolve_class(cfg.actor.to_dict())
    actor = actor_cls(example, cfg.obs_groups, "actor", info["action_dim"], **actor_cfg).to(base.device)
    actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    actor.eval()
    return actor, groups, dims


@torch.inference_mode()
def collect(env, checkpoint, args):
    obs, _ = env.reset()
    base = env.unwrapped
    actor, groups, dims = load_actor(obs, base, checkpoint)
    expert = ReactiveExpertController(env, gravity_compensation=args.gravity != 0.0, max_retries=args.expert_max_retries)
    n, device, horizon = base.num_envs, base.device, base.max_episode_length
    obs_dim, action_dim = sum(dims.values()), base.action_manager.total_action_dim
    if horizon < 2:
        raise ValueError("An episode needs at least one policy step after zero warmup.")
    limits = torch.tensor(args.arm_action_limits, device=device)
    generator = torch.Generator(device=device).manual_seed(args.seed + 100_000)

    if hasattr(base.sim.physics_manager, "get_model"):
        import warp as wp

        model = base.sim.physics_manager.get_model()
        if model is not None and hasattr(model, "gravity"):
            actual = wp.to_torch(model.gravity)[:n]
            expected = actual.new_tensor([0.0, 0.0, args.gravity]).expand_as(actual)
            if not torch.allclose(actual, expected, atol=1e-5, rtol=0.0):
                raise RuntimeError("Fixed DAgger gravity was not applied.")
            print("Verified gravity:", actual.unique(dim=0).tolist())

    metadata = {
        "task": TASK, "collection_method": "dagger", "dagger_round": args.round,
        "student_checkpoint": str(args.checkpoint.resolve()), "student_bc_epoch": checkpoint["bc_epoch"],
        "expert_type": "reactive", "expert_max_retries": args.expert_max_retries,
        "seed": args.seed, "mixing_seed": args.seed + 100_000, "beta": args.beta, "mixing_mode": "per_env_per_step",
        "num_envs": n, "requested_demos": args.num_episodes, "gravity": args.gravity,
        "gravity_compensation": expert.control.gravity_compensation, "episode_length_s": args.episode_length_s,
        "step_dt": base.step_dt, "obs_groups": groups, "obs_group_dims": dims, "obs_dim": obs_dim, "action_dim": action_dim,
        "stage_names": {int(stage): stage.name for stage in GraspStage}, "success_stage_label": "HOLD",
        "warmup_steps": 1, "warmup_mode": "zero", "trajectory_end": "episode_end",
        "label_filter": "finite observation and active finite reactive expert; retain valid contiguous prefix of failed episodes",
        "arm_action_limits": list(args.arm_action_limits), "gripper_binarization": True,
    }
    writer = DemoWriter(args.output, args.shard_size, metadata)
    observations = torch.empty((n, horizon, obs_dim), device=device)
    actions = torch.empty((n, horizon, action_dim), device=device)
    stages = torch.empty((n, horizon), dtype=torch.long, device=device)
    lengths = torch.zeros(n, dtype=torch.long, device=device)
    policy_steps = torch.zeros_like(lengths)
    expert_steps = torch.zeros_like(lengths)
    outside_limits = torch.zeros_like(lengths)
    forced_expert_steps = torch.zeros_like(lengths)
    warmup = torch.ones(n, dtype=torch.bool, device=device)
    recordable = torch.zeros_like(warmup)
    zero_action = torch.zeros((n, action_dim), device=device)
    zero_action[:, 6] = 1.0
    sim_steps = attempted = empty = failed_warmups = 0
    saved_policy_steps = saved_expert_steps = saved_forced_steps = saved_outside_limits = 0
    saved_terminated = saved_timeouts = saved_strict_hold = 0
    max_steps = args.max_steps or horizon * (3 * math.ceil(args.num_episodes / n) + 3)

    print(f"DAgger round {args.round} | Beta {args.beta:.2f} | Student epoch {checkpoint['bc_epoch']}")
    print(f"Actor observations: {dims} = {obs_dim}; actions: {action_dim}; horizon: {horizon}")
    print(f"Collecting {args.num_episodes} episodes with {n} environments; saving to {writer.output}", flush=True)
    try:
        while writer.num_demos < args.num_episodes and sim_steps < max_steps:
            current_obs = actor_observation(obs, groups)
            finite_obs = torch.isfinite(current_obs).all(dim=-1)
            # Never send invalid inputs into the policy. The affected row uses a safe fallback below.
            actor_input = TensorDict({name: torch.where(finite_obs[:, None], obs[name], 0.0) for name in groups}, batch_size=[n])
            student_action = actor(actor_input, stochastic_output=False)
            finite_student = finite_obs & torch.isfinite(student_action).all(dim=-1)
            student_action[:, :6] = student_action[:, :6].clamp(-limits, limits)
            student_action[:, 6] = torch.where(student_action[:, 6] > 0.0, 1.0, -1.0)
            student_action = torch.where(finite_student[:, None], student_action, zero_action)

            # Warmup rows are inactive in the expert until their first physics step has completed.
            expert_action = expert.act() if expert.active.any() else torch.zeros_like(student_action)
            stage = expert.stage.clamp_max(int(GraspStage.HOLD))
            valid_label = recordable & ~warmup & finite_obs & expert.active & torch.isfinite(expert_action).all(dim=-1)
            valid_label &= (expert.stage >= GraspStage.PRE_GRASP) & (expert.stage <= GraspStage.SUCCESS)
            valid_label &= (expert_action[:, 6] == 1.0) | (expert_action[:, 6] == -1.0)
            # Keep a contiguous valid prefix, never join two pieces across a missing label.
            recordable &= valid_label
            expert.active &= recordable

            # Bernoulli choice independently for each environment at each control step.
            forced_expert = valid_label & ~finite_student
            use_expert = valid_label & ((torch.rand(n, generator=generator, device=device) < args.beta) | forced_expert)
            executed_action = torch.where(use_expert[:, None], expert_action, student_action)
            executed_action = torch.where(warmup[:, None], zero_action, executed_action)

            # Action targets are ALWAYS the teacher labels, not the mixed executed actions.
            ids = valid_label.nonzero(as_tuple=True)[0]
            if ids.numel():
                indices = lengths[ids]
                observations[ids, indices] = current_obs[ids]
                actions[ids, indices] = expert_action[ids]
                stages[ids, indices] = stage[ids]
                lengths[ids] += 1
            policy_steps += (~warmup).long()
            expert_steps += use_expert.long()
            forced_expert_steps += forced_expert.long()
            outside_limits += (valid_label & (expert_action[:, :6].abs() > limits).any(dim=-1)).long()

            obs, _, terminated, truncated, _ = env.step(executed_action)
            sim_steps += 1
            done = terminated | truncated
            expert.update(terminated, truncated)
            reset_ids = done.nonzero(as_tuple=True)[0]
            for i in reset_ids.tolist():
                attempted += 1
                length = int(lengths[i])
                if length == 0:
                    empty += 1
                    continue
                if writer.num_demos >= args.num_episodes:
                    continue
                writer.append(observations[i, :length], actions[i, :length], stages[i, :length])
                saved_policy_steps += int(policy_steps[i])
                saved_expert_steps += int(expert_steps[i])
                saved_forced_steps += int(forced_expert_steps[i])
                saved_outside_limits += int(outside_limits[i])
                saved_terminated += int(terminated[i])
                saved_timeouts += int(truncated[i] & ~terminated[i])
                saved_strict_hold += int(expert.success_ever[i])

            for buf in (lengths, policy_steps, expert_steps, forced_expert_steps, outside_limits):
                buf[reset_ids] = 0
            recordable[reset_ids] = False
            ready_ids = (warmup & ~done).nonzero(as_tuple=True)[0]
            failed_warmups += int((warmup & done).sum())
            if ready_ids.numel():
                expert.reset(ready_ids)
                recordable[ready_ids] = expert.active[ready_ids]
                failed_warmups += int((~expert.active[ready_ids]).sum())
            warmup = done

            if reset_ids.numel() or sim_steps % 60 == 0:
                if sim_steps % 60 == 0 or writer.num_demos >= args.num_episodes or (reset_ids.numel() and writer.num_demos % n == 0):
                    print(f"Step {sim_steps:05d} | Episodes {writer.num_demos}/{args.num_episodes} | Labels {writer.num_samples} | Pending labels {int(lengths.sum())} | Empty episodes {empty}", flush=True)
            if base.sim.has_active_visualizers() and not base.sim.is_running():
                break
    finally:
        writer.close({
            "attempted_episodes": attempted, "empty_episodes": empty, "failed_warmups": failed_warmups,
            "saved_terminated_episodes": saved_terminated, "saved_time_out_episodes": saved_timeouts,
            "saved_episodes_with_expert_strict_hold_ever": saved_strict_hold,
            "policy_steps_in_saved_episodes": saved_policy_steps, "expert_executed_steps": saved_expert_steps,
            "forced_expert_steps": saved_forced_steps, "expert_labels_outside_student_limits": saved_outside_limits,
            "expert_execution_rate": saved_expert_steps / saved_policy_steps if saved_policy_steps else None,
            "expert_execution_rate_on_labeled_steps": saved_expert_steps / writer.num_samples if writer.num_samples else None,
            "label_coverage": writer.num_samples / saved_policy_steps if saved_policy_steps else None,
            "label_outside_student_limits_rate": saved_outside_limits / writer.num_samples if writer.num_samples else None,
            "sim_steps": sim_steps, "complete": writer.num_demos == args.num_episodes,
        })
    print(f"Saved {writer.num_demos} DAgger episodes ({writer.num_samples} expert labels) to {writer.output}")
    if saved_policy_steps:
        print(f"Label coverage: {writer.num_samples / saved_policy_steps:.2%} | Actual expert control: {saved_expert_steps / saved_policy_steps:.2%}")
    if writer.num_demos != args.num_episodes:
        raise RuntimeError("Collection interrupted or step limit reached; incomplete dataset saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="BC student checkpoint to collect rollouts from.")
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--num-episodes", type=int, default=1024)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--episode-length-s", type=float, default=12.0)
    parser.add_argument("--gravity", type=float, default=None, help="Defaults to the student BC dataset gravity.")
    parser.add_argument("--expert-max-retries", type=int, default=3)
    parser.add_argument("--arm-action-limits", type=float, nargs=6, default=ARM_ACTION_LIMITS)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    add_launcher_args(parser)
    args = parser.parse_args()
    if min(args.num_envs, args.num_episodes, args.round, args.shard_size) < 1 or args.expert_max_retries < 0 or args.seed < 0:
        parser.error("Counts and round must be positive; retry count and seed must be nonnegative.")
    if not 0.0 <= args.beta <= 1.0:
        parser.error("--beta must be between zero and one.")
    if not math.isfinite(args.episode_length_s) or args.episode_length_s <= 0:
        parser.error("--episode-length-s must be positive and finite.")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive.")
    if any(not math.isfinite(v) or v <= 0 for v in args.arm_action_limits):
        parser.error("All six arm action limits must be positive and finite.")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("infos", {}).get("training_method") != "bc":
        parser.error("Expected a BC-compatible actor checkpoint.")
    if args.gravity is None:
        args.gravity = float(checkpoint["infos"]["gravity"])
    if not math.isfinite(args.gravity) or args.gravity > 0:
        parser.error("Gravity must be finite and non-positive.")
    if args.output is None:
        args.output = Path("logs/dagger_demos") / f"round_{args.round:02d}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    cfg = configure_env(args)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            collect(env, checkpoint, args)
        finally:
            env.close()


if __name__ == "__main__":
    main()
