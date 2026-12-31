"""Evaluate BC, DAgger and fine-tuned PPO policies with identical execution and metrics."""

import argparse
import json
import math
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import torch
from tensordict import TensorDict
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.managers import RecorderTerm, RecorderTermCfg, RecorderManagerBaseCfg, DatasetExportMode
from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms
from isaaclab_tasks.core.lift import mdp as lift_mdp
from isaaclab_rl.entrypoints.common import resolve_checkpoint_selector
from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg
from rsl_rl.utils import resolve_class

from collect_demos import configure_env, TASK
from realman_arm_control.tasks.reach.config.rm65.agents.finetune_ppo import ARM_ACTION_LIMITS, process_policy_actions
from realman_arm_control.tasks.reach.config.rm65.agents.rsl_rl_ppo_cfg import PPORunnerCfg


class BCEvaluationMetrics(RecorderTerm):
    """Read physical state before autoreset; count only the first episode of each environment."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, device = env.num_envs, env.device
        self.finished = torch.zeros(n, dtype=torch.bool, device=device)
        self.terminated = torch.zeros_like(self.finished)
        self.abnormal_robot = torch.zeros_like(self.finished)
        self.object_out_of_bound = torch.zeros_like(self.finished)
        self.max_arm_action = torch.zeros(n, device=device)
        self.first_arm_action = torch.zeros_like(self.max_arm_action)
        self.max_raw_arm_action = torch.zeros_like(self.max_arm_action)
        self.policy_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.clipped_steps = torch.zeros_like(self.policy_steps)
        self.stage = torch.zeros(n, dtype=torch.long, device=device)
        self.hold_5cm_ever = torch.zeros_like(self.finished)
        self.hold_5cm_end = torch.zeros_like(self.finished)
        self.hold_1cm_ever = torch.zeros_like(self.finished)
        self.hold_1cm_end = torch.zeros_like(self.finished)
        self.hold_steps = torch.zeros_like(self.stage)
        self.success_step = torch.zeros_like(self.stage)
        self.goal_error = torch.full((n,), float("inf"), device=device)
        self.best_grasped_error = torch.full_like(self.goal_error, float("inf"))
        self.episode_steps = torch.zeros_like(self.stage)
        # Recorder terms are created before RewardManager; query it when stepping.
        env.bc_evaluation_metrics = self

    def record_policy_action(self, action, limits):
        active = ~self.finished
        arm = action[:, :6].abs()
        self.max_raw_arm_action[active] = torch.maximum(self.max_raw_arm_action[active], arm[active].amax(dim=-1))
        self.policy_steps[active] += 1
        if limits is not None:
            self.clipped_steps[active] += (arm[active] > limits).any(dim=-1).long()

    def record_post_step(self):
        # This callback runs AFTER rewards and BEFORE any auto-reset.
        env = self._env
        active = ~self.finished
        reward_cfg = env.reward_manager.get_term_cfg("success")
        reward = reward_cfg.func
        params = reward_cfg.params
        robot, obj = env.scene["robot"], env.scene["object"]
        command = env.command_manager.get_command("object_pose")
        target, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3])
        error = torch.linalg.norm(target - obj.data.root_pos_w.torch, dim=-1)
        speed = torch.linalg.norm(obj.data.root_lin_vel_w.torch, dim=-1)
        contact = lift_mdp.contacts(env, threshold=params["hold_contact_threshold"], thumb_name="left_finger_object_contact", finger_names=["right_finger_object_contact"])
        required = max(1, math.ceil(params["hold_time"] / env.step_dt))
        stable_1cm = contact & (error < 0.01) & (speed < params["max_object_speed"])
        self.hold_steps[active] = torch.where(stable_1cm[active], self.hold_steps[active] + 1, 0).clamp_max(required)
        hold_1cm = self.hold_steps >= required

        arm_action = env.action_manager.action[:, :6].abs().amax(dim=-1)
        first_step = active & (env.episode_length_buf == 1)
        self.first_arm_action[first_step] = arm_action[first_step]
        self.max_arm_action[active] = torch.maximum(self.max_arm_action[active], arm_action[active])
        self.stage[active] = reward.stage[active]
        self.hold_5cm_end[active] = reward.stable_holding[active]
        self.hold_5cm_ever |= active & reward.stable_holding
        self.hold_1cm_end[active] = hold_1cm[active]
        first_success = active & hold_1cm & (~self.hold_1cm_ever)
        self.success_step[first_success] = env.episode_length_buf[first_success].long()
        self.hold_1cm_ever |= active & hold_1cm
        self.goal_error[active] = error[active]
        self.best_grasped_error[active & contact] = torch.minimum(self.best_grasped_error[active & contact], error[active & contact])
        self.episode_steps[active] = env.episode_length_buf[active].long()

        self.abnormal_robot |= active & env.termination_manager.get_term("abnormal_robot")
        self.object_out_of_bound |= active & env.termination_manager.get_term("object_out_of_bound")
        self.terminated |= active & env.reset_terminated
        self.finished |= active & (env.reset_terminated | env.reset_time_outs)
        return None, None

    def record_pre_reset(self, env_ids):
        # Manual viewer resets are failures, but the initial env.reset() is not an episode.
        ids = torch.as_tensor(env_ids, device=self.finished.device, dtype=torch.long)
        manual = (~self.finished[ids]) & (self.episode_steps[ids] > 0)
        self.terminated[ids[manual]] = True
        self.finished[ids[manual]] = True
        return None, None

    def summary(self):
        finished = self.finished
        count = int(finished.sum())
        metrics = {
            "reach_rate": self.stage >= 1,
            "touch_rate": self.stage >= 2,
            "grasp_rate": self.stage >= 3,
            "stable_hold_5cm_ever_rate": self.hold_5cm_ever,
            "stable_hold_5cm_at_end_rate": self.hold_5cm_end,
            "stable_hold_1cm_ever_rate": self.hold_1cm_ever,
            "stable_hold_1cm_at_end_rate": self.hold_1cm_end,
            "early_termination_rate": self.terminated,
            "abnormal_robot_rate": self.abnormal_robot,
            "object_out_of_bound_rate": self.object_out_of_bound,
        }
        counts = {name: int((values & finished).sum()) for name, values in metrics.items()}
        successes = finished & self.hold_1cm_ever
        grasped = finished & torch.isfinite(self.best_grasped_error)
        finite_final = finished & torch.isfinite(self.goal_error)
        policy_steps = int(self.policy_steps[finished].sum())
        clipped_steps = int(self.clipped_steps[finished].sum())
        return {
            "completed_episodes": count,
            "requested_episodes": len(finished),
            "counts": counts,
            "rates": {name: n / count if count else None for name, n in counts.items()},
            "mean_final_goal_error_m": float(self.goal_error[finite_final].mean()) if finite_final.any() else None,
            "mean_best_grasped_goal_error_m": float(self.best_grasped_error[grasped].mean()) if grasped.any() else None,
            "mean_max_arm_action": float(self.max_arm_action[finished].mean()) if count else None,
            "max_arm_action": float(self.max_arm_action[finished].max()) if count else None,
            "max_first_arm_action": float(self.first_arm_action[finished].max()) if count else None,
            "max_raw_arm_action": float(self.max_raw_arm_action[finished].max()) if policy_steps else None,
            "policy_steps": policy_steps,
            "clipped_policy_steps": clipped_steps,
            "clipped_policy_step_rate": clipped_steps / policy_steps if policy_steps else None,
            "mean_strict_success_time_s": float(self.success_step[successes].float().mean() * self._env.step_dt) if successes.any() else None,
        }


@configclass
class EvaluationRecorderCfg(RecorderManagerBaseCfg):
    dataset_export_mode = DatasetExportMode.EXPORT_NONE
    export_in_record_pre_reset = False
    metrics: RecorderTermCfg = RecorderTermCfg(class_type=BCEvaluationMetrics)


def resolve_checkpoint(path, experiment_name):
    if path is None or path == "latest":
        return Path(resolve_checkpoint_selector(
            str(Path("logs/rsl_rl") / experiment_name), "latest", library="rsl_rl", task=TASK,
            checkpoint_pattern=r"model_.*\.pt", metadata={"agent": "rsl_rl_cfg_entry_point"},
        ))
    path = Path(path)
    if path.is_dir():
        if (path / "best.pt").is_file():
            return path / "best.pt"
        checkpoints = [p for p in path.glob("model_*.pt") if p.stem.removeprefix("model_").isdigit()]
        if checkpoints:
            return max(checkpoints, key=lambda p: int(p.stem.removeprefix("model_")))
        raise FileNotFoundError(f"No checkpoint found in {path}.")
    return path


def checkpoint_info(checkpoint):
    info = checkpoint.get("infos") or {}
    if info.get("training_method") == "bc" and "actor_state_dict" in checkpoint:
        return ("DAgger" if info.get("imitation_method") == "dagger" else "BC"), info
    if {"finetune_updates", "finetune_metadata", "actor_state_dict"} <= checkpoint.keys():
        return "PPO", checkpoint["finetune_metadata"]
    raise ValueError("Expected a BC, DAgger or FineTunePPO checkpoint.")


def play_loop(env, obs, actor, actor_obs, args, info, limits):
    """Replay single-environment episodes in the same viewer until it closes."""
    base = env.unwrapped
    if not base.sim.has_active_visualizers():
        raise RuntimeError("--loop requires an active visualizer; use --viz newton.")
    completed = 0
    first_step = True
    print("Continuous playback: close the viewer or press Ctrl+C to stop.", flush=True)
    try:
        while base.sim.is_running():
            start = time.perf_counter()
            if first_step:
                print(f"Episode {completed + 1}", flush=True)
            if first_step and args.zero_warmup:
                action = torch.zeros((base.num_envs, info["action_dim"]), device=base.device)
                action[:, 6] = 1.0
            else:
                action = actor(actor_obs(obs), stochastic_output=args.action_std > 0.0)
                if not torch.isfinite(action).all():
                    raise RuntimeError("Nonfinite policy action during continuous playback.")
                action = process_policy_actions(action, limits, binarize_gripper=not args.no_gripper_binarization)
            obs, _, terminated, truncated, _ = env.step(action)
            # IsaacLab autoresets on termination/time-out; obs already belongs to the next episode.
            first_step = bool((terminated | truncated).item())
            if first_step:
                completed += 1
            if args.real_time:
                time.sleep(max(0.0, base.step_dt - (time.perf_counter() - start)))
    except KeyboardInterrupt:
        pass
    print(f"Continuous playback stopped: {completed} completed episodes.", flush=True)


@torch.inference_mode()
def play(env, checkpoint, args, method, info):
    obs, _ = env.reset()
    base = env.unwrapped
    cfg = handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), version("rsl-rl-lib"))
    groups = cfg.obs_groups["actor"]
    dims = {name: obs[name].shape[-1] for name in groups}
    if groups != info["obs_groups"] or dims != info["obs_group_dims"] or base.action_manager.total_action_dim != info["action_dim"]:
        raise RuntimeError(f"{method} checkpoint observation/action layout does not match the evaluation environment.")

    def actor_obs(raw):
        return TensorDict({name: raw[name] for name in groups}, batch_size=[base.num_envs])

    actor_cls, actor_cfg = resolve_class(cfg.actor.to_dict())
    actor = actor_cls(actor_obs(obs), cfg.obs_groups, "actor", info["action_dim"], **actor_cfg).to(base.device)
    actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    actor.eval()
    stochastic = args.action_std > 0.0
    if stochastic:
        # Override the checkpoint's standard deviation only for a noise experiment.
        actor.distribution.std_param.fill_(args.action_std)
        torch.manual_seed(args.seed)
    policy_mode = "stochastic" if stochastic else "deterministic"
    print(f"{method} policy mode: {policy_mode} | Action std: {args.action_std:g}")
    limits = None if args.no_action_clip else torch.tensor(args.arm_action_limits, device=base.device)
    print("Arm action limits:", "disabled" if limits is None else list(args.arm_action_limits))
    print("Gripper binarization:", not args.no_gripper_binarization)
    if hasattr(base.sim.physics_manager, "get_model"):
        import warp as wp

        model = base.sim.physics_manager.get_model()
        if model is not None and hasattr(model, "gravity"):
            actual = wp.to_torch(model.gravity)[:base.num_envs]
            expected = actual.new_tensor([0.0, 0.0, args.gravity]).expand_as(actual)
            if not torch.allclose(actual, expected, atol=1e-5, rtol=0.0):
                raise RuntimeError("Fixed evaluation gravity was not applied.")
            print("Verified gravity:", actual.unique(dim=0).tolist())

    progress = f"{checkpoint['finetune_updates']} PPO updates" if method == "PPO" else f"{method} epoch {checkpoint['bc_epoch']}"
    if args.loop:
        print(f"{progress} | Continuous playback | seed {args.seed}")
        play_loop(env, obs, actor, actor_obs, args, info, limits)
        return None
    metrics = base.bc_evaluation_metrics
    print(f"{progress} | Evaluating {base.num_envs} episodes | seed {args.seed}")
    warmup_expert = None
    if args.demo_warmup:
        from expert_grasp import ExpertGraspController
        warmup_expert = ExpertGraspController(env, gravity_compensation=args.gravity != 0.0)
        print(f"Diagnostic mode: one expert gravity-compensation warmup step, then {policy_mode} Actor.")
    elif args.zero_warmup:
        print(f"Diagnostic mode: one zero-increment arm action with open gripper, then {policy_mode} Actor (no expert gravity compensation).")
    else:
        print(f"Starting with a {policy_mode} Actor, no warmup actions.")
    takeover_expert = None
    takeover = None
    takeover_step = args.expert_takeover_step
    if takeover_step is not None and not (1 + int(args.demo_warmup or args.zero_warmup) <= takeover_step < base.max_episode_length):
        raise ValueError("Expert takeover must occur after at least one student action and before the episode ends.")
    for step in range(base.max_episode_length):
        start = time.perf_counter()
        is_warmup = step == 0 and (args.demo_warmup or args.zero_warmup)
        if step == takeover_step:
            from reactive_expert import ReactiveExpertController
            print("Takeover controller: reactive")
            takeover_expert = ReactiveExpertController(env, gravity_compensation=args.gravity != 0.0, max_retries=args.expert_max_retries)
            active = ~metrics.finished
            takeover = takeover_expert.recover_from_state(active)
            takeover["active"] = active
            takeover["strict_hold_before"] = metrics.hold_1cm_ever.clone()
            takeover["goal_error_before"] = metrics.goal_error.clone()
            print(f"Expert takeover after step {step} | Active {int(active.sum())} | Preserve grasp {int(takeover['holding'].sum())} | Regrasp {int(takeover['regrasp'].sum())} | Invalid {int(takeover['invalid'].sum())}", flush=True)
        if is_warmup:
            action = torch.zeros((base.num_envs, info["action_dim"]), device=base.device)
            action[:, 6] = 1.0
            if warmup_expert is not None and warmup_expert.gravity_compensation:
                action[:, :6] = warmup_expert.limit_total_joint_delta(warmup_expert.compute_gravity_offset()) / warmup_expert.arm_action_scale
        elif takeover_expert is not None:
            action = takeover_expert.act()
        else:
            action = actor(actor_obs(obs), stochastic_output=stochastic)
        if not torch.isfinite(action).all():
            raise RuntimeError(f"Nonfinite {method} action at step {step + 1}.")
        # Post-process Actor commands only; expert controllers enforce their own limits.
        if not is_warmup and takeover_expert is None:
            metrics.record_policy_action(action, limits)
            action = process_policy_actions(action, limits, binarize_gripper=not args.no_gripper_binarization)
        obs, _, terminated, truncated, _ = env.step(action)
        if takeover_expert is not None:
            takeover_expert.update(terminated, truncated)
        if (step + 1) % 60 == 0 or metrics.finished.all():
            # Count successful first episodes, including ones still running.
            print(f"Step {step + 1:03d} | Grasp {int((metrics.stage >= 3).sum())}/{base.num_envs} | Hold 1cm {int(metrics.hold_1cm_ever.sum())}/{base.num_envs} | Finished {int(metrics.finished.sum())}/{base.num_envs}")
        if args.real_time:
            time.sleep(max(0.0, base.step_dt - (time.perf_counter() - start)))
        if metrics.finished.all() or (base.sim.has_active_visualizers() and not base.sim.is_running()):
            break
    summary = metrics.summary()
    if takeover_step is not None and takeover is None:
        summary["expert_takeover"] = {"requested_step": takeover_step, "active": 0}
    if takeover is not None:
        from expert_grasp import FailureReason, GraspStage
        active = takeover["active"]
        success = active & (takeover_expert.stage == GraspStage.SUCCESS)
        failures = active & (takeover_expert.stage == GraspStage.FAILED)
        finite_before = active & torch.isfinite(takeover["goal_error_before"])
        n = int(active.sum())
        result = {
            "expert_type": "reactive",
            "requested_step": takeover_step,
            "active": n,
            "preserved_grasp": int(takeover["holding"].sum()),
            "regrasp": int(takeover["regrasp"].sum()),
            "invalid": int(takeover["invalid"].sum()),
            "expert_success": int(success.sum()),
            "expert_success_rate": int(success.sum()) / n if n else None,
            "expert_success_ever": int((active & takeover_expert.success_ever).sum()),
            "max_retries": takeover_expert.max_retries,
            "retry_attempts": int(takeover_expert.recovery_attempts[active].sum()),
            "retried_environments": int((active & (takeover_expert.recovery_attempts > 0)).sum()),
            "retried_success": int((success & (takeover_expert.recovery_attempts > 0)).sum()),
            "direct_transport_steps": int(takeover_expert.direct_transport_steps[active].sum()),
            "lift_transport_steps": int(takeover_expert.lift_transport_steps[active].sum()),
            "direct_transport_environments": int((active & (takeover_expert.direct_transport_steps > 0)).sum()),
            "retry_reason_counts": {reason.name: int(takeover_expert.recovery_reason_counts[int(reason)]) for reason in FailureReason if reason != FailureReason.NONE},
            "preserved_grasp_success": int((success & takeover["holding"]).sum()),
            "regrasp_success": int((success & takeover["regrasp"]).sum()),
            "new_strict_hold": int((active & metrics.hold_1cm_ever & (~takeover["strict_hold_before"])).sum()),
            "strict_hold_at_end": int((active & metrics.hold_1cm_end).sum()),
            "mean_goal_error_before_m": float(takeover["goal_error_before"][finite_before].mean()) if finite_before.any() else None,
            "final_stage_counts": {stage.name: int((active & (takeover_expert.stage == stage)).sum()) for stage in GraspStage},
            "failure_counts": {reason.name: int((failures & (takeover_expert.failure_reason == reason)).sum()) for reason in FailureReason if reason != FailureReason.NONE},
        }
        summary["expert_takeover"] = result
        print("\n--- Expert takeover diagnostic ---")
        print(f"Expert success after takeover: {result['expert_success']}/{n}")
        print(f"Preserved grasp success: {result['preserved_grasp_success']}/{result['preserved_grasp']}")
        print(f"Regrasp success: {result['regrasp_success']}/{result['regrasp']}")
        print(f"Retry attempts: {result['retry_attempts']} | Retried environments: {result['retried_environments']} | Retried success: {result['retried_success']}")
        print("Recovery retry reasons:", result["retry_reason_counts"])
        print(f"Direct transport steps: {result['direct_transport_steps']} | Lift-path steps: {result['lift_transport_steps']} | Direct transport environments: {result['direct_transport_environments']}")
        print(f"New strict hold: {result['new_strict_hold']}")
        print("Final expert stages:", result["final_stage_counts"])
        print("Expert failure reasons:", result["failure_counts"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="latest")
    parser.add_argument("--experiment-name", default=PPORunnerCfg().experiment_name, help="PPO experiment used to resolve latest.")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=123, help="Different from the expert dataset seed.")
    parser.add_argument("--gravity", type=float, default=None, help="Defaults to the checkpoint's gravity.")
    parser.add_argument("--episode-length-s", type=float, default=None, help="Defaults to the checkpoint duration or 13 seconds.")
    parser.add_argument("--action-std", type=float, default=0.0, help="Gaussian action standard deviation; 0 evaluates the deterministic policy.")
    parser.add_argument("--real-time", action="store_true")
    parser.add_argument("--loop", action="store_true", help="Replay episodes continuously in one visualization window until closed (single environment).")
    parser.add_argument("--arm-action-limits", type=float, nargs=6, default=ARM_ACTION_LIMITS, metavar="LIMIT", help="Symmetric limits on the six normalized BC arm actions.")
    parser.add_argument("--no-action-clip", action="store_true", help="Disable arm action clipping for comparison with the original BC policy.")
    parser.add_argument("--no-gripper-binarization", action="store_true", help="Pass raw continuous gripper commands for comparison.")
    warmup = parser.add_mutually_exclusive_group()
    warmup.add_argument("--demo-warmup", action="store_true", help="Diagnostic only: replicate the single expert warmup action used during data collection.")
    warmup.add_argument("--zero-warmup", action="store_true", help="Diagnostic only: one zero arm increment and open gripper step, without expert gravity compensation.")
    # Accept existing reactive takeover commands; no alternative controller remains.
    parser.add_argument("--expert-type", choices=("reactive",), help=argparse.SUPPRESS)
    parser.add_argument("--expert-takeover-step", type=int, default=None, help="Diagnostic only: after this many total control steps (including warmup), switch from BC to the reactive expert.")
    parser.add_argument("--expert-max-retries", type=int, default=3, help="Maximum replans per environment after expert takeover; 0 disables retries.")
    parser.add_argument("--output", type=Path, default=None, help="Evaluation JSON output path.")
    add_launcher_args(parser)
    args = parser.parse_args()
    path = resolve_checkpoint(args.checkpoint, args.experiment_name)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    method, info = checkpoint_info(checkpoint)
    if args.episode_length_s is None:
        args.episode_length_s = float(info.get("episode_length_s", 13.0))
    if method == "PPO" and not args.demo_warmup:
        args.zero_warmup = True
    if args.num_envs < 1 or not math.isfinite(args.episode_length_s) or args.episode_length_s <= 0:
        parser.error("Positive environment count and finite episode duration required.")
    if args.loop and (args.num_envs != 1 or args.demo_warmup or args.expert_takeover_step is not None or args.output is not None):
        parser.error("--loop requires one environment and is incompatible with expert diagnostics or evaluation JSON output.")
    std_min, std_max = PPORunnerCfg().actor.distribution_cfg.std_range
    if not math.isfinite(args.action_std) or (args.action_std != 0.0 and not std_min <= args.action_std <= std_max):
        parser.error(f"--action-std must be 0 (deterministic) or in the configured PPO std range [{std_min}, {std_max}].")
    if args.expert_takeover_step is not None and args.expert_takeover_step < 1 + int(args.demo_warmup or args.zero_warmup):
        parser.error("Expert takeover requires at least one preceding policy action.")
    if args.expert_type == "reactive" and args.expert_takeover_step is None:
        parser.error("--expert-type reactive requires --expert-takeover-step.")
    if args.expert_max_retries < 0:
        parser.error("Expert max retries must be nonnegative.")
    if any(not math.isfinite(limit) or limit <= 0 for limit in args.arm_action_limits):
        parser.error("All six arm action limits must be positive and finite.")
    if args.gravity is None:
        args.gravity = float(info["gravity"])
    if not math.isfinite(args.gravity) or args.gravity > 0:
        parser.error("Gravity must be finite and non-positive.")
    cfg = configure_env(args)
    if not args.loop:
        cfg.recorders = EvaluationRecorderCfg()
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            summary = play(env, checkpoint, args, method, info)
        finally:
            env.close()

    if args.loop:
        return

    summary.update(checkpoint=str(path.resolve()), training_method=method.lower(), seed=args.seed, gravity=args.gravity, episode_length_s=args.episode_length_s, demo_warmup=args.demo_warmup, zero_warmup=args.zero_warmup, warmup_mode="gravity" if args.demo_warmup else "zero" if args.zero_warmup else "none", arm_action_limits=None if args.no_action_clip else list(args.arm_action_limits), gripper_binarization=not args.no_gripper_binarization)
    if method == "PPO":
        summary.update(ppo_iteration=checkpoint["iter"], finetune_updates=checkpoint["finetune_updates"])
    else:
        summary["bc_epoch"] = checkpoint["bc_epoch"]
    summary.update(policy_mode="stochastic" if args.action_std > 0.0 else "deterministic", action_std=args.action_std)
    total = summary["completed_episodes"]
    print(f"\n--- {method} + expert takeover evaluation ---" if args.expert_takeover_step is not None else f"\n--- {method} closed-loop evaluation ---")
    print(f"Policy mode: {summary['policy_mode']} | Action std: {summary['action_std']:g}")
    for name, rate in summary["rates"].items():
        if rate is not None:
            print(f"{name:30s}: {summary['counts'][name]}/{total} ({rate:.2%})")
    print("Mean final goal error [m]:", summary["mean_final_goal_error_m"])
    print("Mean strict success time [s]:", summary["mean_strict_success_time_s"])
    print("Maximum first-step arm action:", summary["max_first_arm_action"])
    print("Maximum arm action:", summary["max_arm_action"])
    print("Maximum raw arm action:", summary["max_raw_arm_action"])
    print("Clipped policy step rate:", summary["clipped_policy_step_rate"])
    output = args.output or Path("logs/bc_eval") / f"{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Saved evaluation:", output)


if __name__ == "__main__":
    main()
