"""PPO fine-tuning initialized from a behavior cloning or DAgger actor."""

import math

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from ..action_utils import ARM_ACTION_LIMITS, process_policy_actions


class FineTunePPO(PPO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # RSL-RL's adaptive schedule would overwrite both optimizer groups.
        if self.schedule != "fixed":
            raise ValueError("FineTunePPO requires schedule='fixed' for independent Actor/Critic learning rates.")
        if self.desired_kl is not None and not 0 < self.desired_kl < math.inf:
            raise ValueError("desired_kl must be positive and finite, or None to disable adaptation.")
        self.actor_lr_max = self.learning_rate
        self.actor_lr_min = min(5e-7, self.actor_lr_max)
        self.kl_lr_factor = 1.5
        self.actor_lr = self.actor_lr_max
        self.learning_rate = 0.0
        self.optimizer = torch.optim.Adam([
            {"params": self.actor.parameters(), "lr": self.learning_rate},
            {"params": self.critic.parameters(), "lr": 3.0e-4},
        ])

        # Preserve the configured exploration noise before loading pretrained weights.
        self._initial_std = self._raw_actor.distribution.std_param.detach().clone()
        self.critic_warmup_iterations = 50
        self.actor_lr_warmup_iterations = 10
        self.completed_updates = 0

        # One mask per rollout transition, for commands imposed at episode reset.
        self._arm_action_limits = torch.tensor(ARM_ACTION_LIMITS, device=self.device)
        self._warmup_masks = torch.zeros_like(self.storage.advantages, dtype=torch.bool)
        if self.normalize_advantage_per_mini_batch or self.entropy_coef != 0.0:
            raise ValueError("Reset-action masking requires rollout-wide advantage normalization and entropy_coef=0.")

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> "FineTunePPO":
        alg = PPO.construct_algorithm(obs, env, cfg, device)
        alg._env = env
        return alg

    def act(self, obs: TensorDict) -> torch.Tensor:
        # The original sample and its log probability remain in PPO's transition.
        raw_actions = super().act(obs)
        actions = process_policy_actions(raw_actions, self._arm_action_limits)

        # Each environment gets one zero-arm/open-gripper step after resetting.
        warmup = self._env.episode_length_buf.to(self.device) == 0
        self._warmup_masks[self.storage.step, :, 0].copy_(warmup)
        actions[:, :6].masked_fill_(warmup[:, None], 0.0)
        actions[:, 6].masked_fill_(warmup, 1.0)
        return actions

    def compute_returns(self, obs: TensorDict) -> None:
        super().compute_returns(obs)
        if not self._warmup_masks.any():
            return

        # Keep the critic's return targets for every transition. Normalize only
        # policy-selected advantages; forced reset actions contribute no policy loss.
        valid = ~self._warmup_masks
        advantages = (self.storage.returns - self.storage.values)[valid]
        self.storage.advantages.zero_()
        if advantages.numel() > 1:
            self.storage.advantages[valid] = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)

    @torch.no_grad()
    def _rollout_kl(self) -> dict[str, float]:
        """Measure KL(old || updated) on rollout states, excluding forced reset actions."""
        # PPO.update() only resets the storage cursor; the rollout data remain available.
        obs = self.storage.observations.flatten(0, 1)
        old_params = tuple(p.flatten(0, 1) for p in self.storage.distribution_params)
        valid_ids = (~self._warmup_masks.reshape(-1)).nonzero(as_tuple=True)[0]
        actor = self._raw_actor
        kl_sum = torch.zeros((), device=self.device)
        kl_max = torch.zeros_like(kl_sum)

        for ids in valid_ids.split(4096):
            if not ids.numel():
                continue
            # For our Gaussian MLP, deterministic output is the mean. No RNG is consumed.
            actor.distribution.update(actor(obs[ids], stochastic_output=False))
            kl = actor.get_kl_divergence(tuple(p[ids] for p in old_params), actor.output_distribution_params).clamp_min(0.0)
            kl_sum += kl.sum()
            kl_max = torch.maximum(kl_max, kl.max())

        count = torch.tensor(valid_ids.numel(), device=self.device)
        if self.is_multi_gpu:
            torch.distributed.all_reduce(kl_sum)
            torch.distributed.all_reduce(count)
            torch.distributed.all_reduce(kl_max, op=torch.distributed.ReduceOp.MAX)
        return {"kl": (kl_sum / count.clamp_min(1)).item(), "kl_max": kl_max.item()}

    def _next_actor_lr(self) -> float:
        step = self.completed_updates + 1 - self.critic_warmup_iterations
        if step <= 0:
            return 0.0
        if step <= self.actor_lr_warmup_iterations:
            return self.actor_lr_max * (step / self.actor_lr_warmup_iterations)
        return self.actor_lr

    def _adjust_actor_lr(self, kl: float) -> None:
        """Adjust the next update only, after both warmup phases."""
        if self.desired_kl is None or self.completed_updates <= self.critic_warmup_iterations + self.actor_lr_warmup_iterations:
            return
        if not math.isfinite(kl):
            raise FloatingPointError(f"Non-finite rollout KL: {kl}")
        if kl > 2.0 * self.desired_kl:
            self.actor_lr = max(self.actor_lr_min, self.actor_lr / self.kl_lr_factor)
        elif 0.0 < kl < 0.5 * self.desired_kl:
            self.actor_lr = min(self.actor_lr_max, self.actor_lr * self.kl_lr_factor)

    def update(self) -> dict[str, float]:
        warmup = self.completed_updates < self.critic_warmup_iterations
        self._raw_actor.requires_grad_(not warmup)
        self.learning_rate = self._next_actor_lr()
        self.optimizer.param_groups[0]["lr"] = self.learning_rate

        losses = super().update()
        losses.update(self._rollout_kl())
        self.completed_updates += 1
        self._adjust_actor_lr(losses["kl"])
        losses["next_actor_lr"] = self._next_actor_lr()

        if warmup and self.completed_updates == self.critic_warmup_iterations:
            self._raw_actor.requires_grad_(True)
            print(f"[FineTunePPO] Critic warmup finished. Ramping Actor LR to {self.actor_lr:g} over {self.actor_lr_warmup_iterations} updates.")

        return losses

    def save(self) -> dict:
        saved_dict = super().save()
        saved_dict["finetune_updates"] = self.completed_updates
        saved_dict["finetune_actor_lr"] = self.actor_lr
        groups = self._raw_actor.obs_groups
        saved_dict["finetune_metadata"] = {
            "obs_groups": list(groups),
            "obs_group_dims": {name: self.storage.observations[name].shape[-1] for name in groups},
            "action_dim": self.storage.actions.shape[-1],
            "gravity": float(self._env.cfg.sim.gravity[2]),
            "episode_length_s": float(self._env.cfg.episode_length_s),
        }
        return saved_dict

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        if (loaded_dict.get("infos") or {}).get("training_method") == "bc":
            # BC and DAgger checkpoints contain no trained critic or PPO optimizer.
            super().load(loaded_dict, {"actor": True, "critic": False, "optimizer": False, "iteration": False, "rnd": False}, strict)

            with torch.no_grad():
                self._raw_actor.distribution.std_param.copy_(self._initial_std)

            load_iteration = False
        else:
            load_iteration = super().load(loaded_dict, load_cfg, strict)

        self.completed_updates = int(loaded_dict["finetune_updates"]) if load_iteration else 0
        # Older checkpoints only stored the optimizer LR, which may still be ramping.
        target_lr = loaded_dict.get("finetune_actor_lr", self.actor_lr_max) if load_iteration else self.actor_lr_max
        self.actor_lr = min(self.actor_lr_max, max(self.actor_lr_min, float(target_lr)))
        self._raw_actor.requires_grad_(self.completed_updates >= self.critic_warmup_iterations)

        # Keep the pretrained actor's observation statistics fixed during PPO.
        normalizer = self._raw_actor.obs_normalizer
        normalizer.until = int(normalizer.count.item())

        return load_iteration
