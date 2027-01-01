"""Shared execution constraints for ECO65-B policy actions."""

import torch


# Normalized relative-position action limits validated against ECO65-B expert demonstrations.
ARM_ACTION_LIMITS = (0.45, 1.25, 1.30, 1.30, 1.30, 0.45)


def process_policy_actions(actions: torch.Tensor, limits: torch.Tensor | None, binarize_gripper: bool = True) -> torch.Tensor:
    """Transform execution commands without modifying the original policy output."""
    actions = actions.clone()
    if limits is not None:
        actions[:, :6] = actions[:, :6].clamp(-limits, limits)
    if binarize_gripper:
        actions[:, 6] = torch.where(actions[:, 6] > 0.0, 1.0, -1.0)
    return actions
