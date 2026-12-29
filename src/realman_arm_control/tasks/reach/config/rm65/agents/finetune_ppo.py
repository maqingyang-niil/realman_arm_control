"""PPO fine-tuning initialized from a behavior cloning or DAgger actor."""

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from tensordict import TensorDict


# Normalized relative-position commands from the validated DAgger policy.
ARM_ACTION_LIMITS = (0.45, 1.25, 1.20, 0.85, 1.30, 0.45)


def process_policy_actions(actions: torch.Tensor, limits: torch.Tensor | None, binarize_gripper: bool = True) -> torch.Tensor:
    """Transform execution commands without modifying the original policy output."""
    actions = actions.clone()
    if limits is not None:
        actions[:, :6] = actions[:, :6].clamp(-limits, limits)
    if binarize_gripper:
        actions[:, 6] = torch.where(actions[:, 6] > 0.0, 1.0, -1.0)
    return actions


class FineTunePPO(PPO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.actor_lr = self.learning_rate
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

    def update(self) -> dict[str, float]:
        # Freeze all actor parameters, including the exploration standard deviation.
        warmup = self.completed_updates < self.critic_warmup_iterations
        self._raw_actor.requires_grad_(not warmup)

        # Ramp up only the actor learning rate after critic-only warmup.
        lr_progress = min(1.0, max(0.0, (self.completed_updates + 1 - self.critic_warmup_iterations) / self.actor_lr_warmup_iterations))
        self.learning_rate = self.actor_lr * lr_progress
        self.optimizer.param_groups[0]["lr"] = self.learning_rate

        losses = super().update()
        self.completed_updates += 1

        if warmup and self.completed_updates == self.critic_warmup_iterations:
            self._raw_actor.requires_grad_(True)
            print(f"[FineTunePPO] Critic warmup finished. Ramping Actor LR to {self.actor_lr:g} over {self.actor_lr_warmup_iterations} updates.")

        return losses

    def save(self) -> dict:
        saved_dict = super().save()
        saved_dict["finetune_updates"] = self.completed_updates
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
        self._raw_actor.requires_grad_(self.completed_updates >= self.critic_warmup_iterations)

        # Keep the pretrained actor's observation statistics fixed during PPO.
        normalizer = self._raw_actor.obs_normalizer
        normalizer.until = int(normalizer.count.item())

        return load_iteration
