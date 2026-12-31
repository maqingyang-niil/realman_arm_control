"""Offline behavior cloning using the ECO65 PPO actor and expert demonstrations."""

import argparse
import json
import math
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import torch
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter

from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg
from rsl_rl.utils import resolve_class

from realman_arm_control.tasks.reach.config.rm65.agents.rsl_rl_ppo_cfg import PPORunnerCfg

TASK = "RealmanArmControl-Reach-ECO65"


class ExpertDataset:
    """Keep one CPU copy of the dataset and preserve episode boundaries."""

    def __init__(self, path):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        m = self.manifest
        if m["task"] != TASK or not m["complete"] or m["action_dim"] != 7:
            raise ValueError("Expected a complete ECO65 expert dataset with seven actions.")
        groups = PPORunnerCfg().obs_groups["actor"]
        if m["obs_groups"] != groups or sum(m["obs_group_dims"][g] for g in groups) != m["obs_dim"]:
            raise ValueError("Dataset observation layout does not match the PPO actor.")

        # Preallocate to avoid doubling memory by concatenating all shards.
        self.observations = torch.empty((m["num_samples"], m["obs_dim"]), dtype=torch.float32)
        self.actions = torch.empty((m["num_samples"], m["action_dim"]), dtype=torch.float32)
        self.stages = torch.empty(m["num_samples"], dtype=torch.long)
        self.lengths = []
        offset = 0
        for shard in m["shards"]:
            data = torch.load(self.path / shard["file"], map_location="cpu", weights_only=True)
            obs, actions, stages, lengths = (data[k] for k in ("observations", "actions", "stages", "episode_lengths"))
            n = int(lengths.sum())
            if (lengths.ndim != 1 or (lengths <= 0).any() or len(lengths) != shard["num_demos"] or n != shard["num_samples"]
                    or obs.shape != (n, m["obs_dim"]) or actions.shape != (n, 7) or stages.shape != (n,)
                    or offset + n > m["num_samples"]):
                raise ValueError(f"Invalid data layout in {shard['file']}.")
            if not torch.isfinite(obs).all() or not torch.isfinite(actions).all():
                raise ValueError(f"Nonfinite data in {shard['file']}.")
            if not ((actions[:, 6] == 1) | (actions[:, 6] == -1)).all():
                raise ValueError(f"Invalid binary gripper labels in {shard['file']}.")
            if not ((stages >= 0) & (stages < 5)).all():
                raise ValueError(f"Invalid expert stage labels in {shard['file']}.")
            self.observations[offset:offset + n] = obs
            self.actions[offset:offset + n] = actions
            self.stages[offset:offset + n] = stages
            self.lengths.extend(lengths.tolist())
            offset += n
        if offset != m["num_samples"] or len(self.lengths) != m["num_demos"]:
            raise ValueError("Dataset totals differ from the manifest.")
        self.lengths = torch.tensor(self.lengths, dtype=torch.long)
        self.offsets = torch.cat((torch.zeros(1, dtype=torch.long), self.lengths.cumsum(0)))
        # Mark the first closed-gripper command, independently of trajectory length.
        self.closing = torch.zeros(offset, dtype=torch.bool)
        self.closing[1:] = (self.actions[:-1, 6] > 0) & (self.actions[1:, 6] < 0)
        self.closing[self.offsets[:-1]] = False

    def split(self, val_fraction, generator):
        """Split by trajectory, never by individual samples."""
        n = len(self.lengths)
        if n < 2:
            raise ValueError("At least two complete demonstrations are required.")
        order = torch.randperm(n, generator=generator)
        n_val = max(1, min(n - 1, round(n * val_fraction)))
        train_ids, val_ids = order[n_val:], order[:n_val]

        def indices(ids):
            return torch.cat([torch.arange(self.offsets[i], self.offsets[i + 1]) for i in ids.tolist()])

        return indices(train_ids), indices(val_ids), train_ids, val_ids

    def observation_dict(self, observations):
        """Restore the same observation groups expected by RSL-RL."""
        groups = self.manifest["obs_groups"]
        dims = [self.manifest["obs_group_dims"][g] for g in groups]
        return TensorDict(dict(zip(groups, observations.split(dims, dim=-1), strict=True)), batch_size=[len(observations)])

    def batch(self, indices, device):
        return (
            self.observation_dict(self.observations[indices].to(device)),
            self.actions[indices].to(device),
            self.stages[indices].to(device),
            self.closing[indices].to(device),
        )


def make_actor(dataset, device):
    cfg = handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), version("rsl-rl-lib"))
    actor_cls, actor_cfg = resolve_class(cfg.actor.to_dict())
    example = dataset.observation_dict(dataset.observations[:1].to(device))
    return actor_cls(example, cfg.obs_groups, "actor", dataset.manifest["action_dim"], **actor_cfg).to(device)


@torch.no_grad()
def fit_normalizer(actor, dataset, train_indices, device, batch_size=8192):
    """Fit once on the training split only; validation must not affect statistics."""
    actor.train()
    for ids in train_indices.split(batch_size):
        obs = dataset.observation_dict(dataset.observations[ids].to(device))
        actor.update_normalization(obs)


def imitation_loss(predictions, actions, closing, gripper_weight, closing_weight):
    # Regress raw continuous PPO actions, including the +/-1 gripper target.
    arm_error = (predictions[:, :6] - actions[:, :6]).square().mean(dim=-1)
    gripper_error = (predictions[:, 6] - actions[:, 6]).square()
    # The opening-to-closing transition is rare but crucial for task execution.
    weighted_gripper_error = gripper_error * torch.where(closing, closing_weight, 1.0)
    loss = arm_error.mean() + gripper_weight * weighted_gripper_error.mean()
    return loss, arm_error, gripper_error, weighted_gripper_error


def run_epoch(actor, dataset, indices, args, optimizer=None, generator=None):
    """Use vectorized minibatch indexing rather than per-sample Python collation."""
    training = optimizer is not None
    actor.train(training)
    if training:
        indices = indices[torch.randperm(len(indices), generator=generator)]
    totals = torch.zeros(10, device=args.device)
    stage_counts = torch.zeros(5, device=args.device)
    stage_arms = torch.zeros_like(stage_counts)
    stage_correct = torch.zeros_like(stage_counts)

    with torch.set_grad_enabled(training):
        for ids in indices.split(args.batch_size):
            obs, actions, stages, closing = dataset.batch(ids, args.device)
            predictions = actor(obs, stochastic_output=False)
            loss, arm_error, gripper_error, weighted_gripper_error = imitation_loss(predictions, actions, closing, args.gripper_weight, args.closing_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite BC loss.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.mlp.parameters(), args.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()

            with torch.no_grad():
                # Isaac Lab's binary gripper opens iff action > 0.
                opened = actions[:, 6] > 0
                correct = (predictions[:, 6] > 0) == opened
                totals += torch.stack((
                    arm_error.sum(), gripper_error.sum(), weighted_gripper_error.sum(), correct.sum(),
                    (correct & opened).sum(), opened.sum(), (correct & ~opened).sum(), (~opened).sum(),
                    (correct & closing).sum(), closing.sum(),
                ))
                if not training:
                    stage_counts += torch.bincount(stages, minlength=5)
                    stage_arms += torch.bincount(stages, weights=arm_error, minlength=5)
                    stage_correct += torch.bincount(stages, weights=correct.float(), minlength=5)

    arm, gripper, weighted_gripper, correct, open_correct, open_n, close_correct, close_n, switch_correct, switch_n = totals.cpu().tolist()

    def accuracy(correct, count):
        return correct / count if count else None

    metrics = {
        "loss": (arm + args.gripper_weight * weighted_gripper) / len(indices),
        "arm_mse": arm / len(indices),
        "arm_rmse": math.sqrt(arm / len(indices)),
        "gripper_mse": gripper / len(indices),
        "weighted_gripper_mse": weighted_gripper / len(indices),
        "gripper_accuracy": correct / len(indices),
        "open_accuracy": accuracy(open_correct, open_n),
        "close_accuracy": accuracy(close_correct, close_n),
        "closing_transition_accuracy": accuracy(switch_correct, switch_n),
    }
    if not training:
        for i, (count, arm_sum, correct_sum) in enumerate(zip(stage_counts.cpu().tolist(), stage_arms.cpu().tolist(), stage_correct.cpu().tolist(), strict=True)):
            if count:
                name = dataset.manifest["stage_names"][str(i)]
                metrics[f"stage/{name}/arm_rmse"] = math.sqrt(arm_sum / count)
                metrics[f"stage/{name}/gripper_accuracy"] = correct_sum / count
    return metrics


def save_checkpoint(path, actor, optimizer, epoch, metrics, metadata, training_state):
    # Use RSL-RL's native actor key. Do NOT present a BC optimizer as a PPO optimizer.
    checkpoint = {
        "actor_state_dict": actor.state_dict(),
        "bc_optimizer_state_dict": optimizer.state_dict(),
        "bc_training_state": training_state,
        "bc_epoch": epoch,
        "iter": 0,
        "infos": {"training_method": "bc", **metadata, "validation": metrics},
    }
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_bc_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("infos", {}).get("training_method") != "bc" or not {"actor_state_dict", "bc_optimizer_state_dict", "bc_epoch"} <= checkpoint.keys():
        raise ValueError(f"Expected a BC training checkpoint: {path}")
    return checkpoint


def train(args, checkpoint=None):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    generator = torch.Generator().manual_seed(args.seed)
    dataset = ExpertDataset(args.dataset)
    train_indices, val_indices, train_ids, val_ids = dataset.split(args.val_fraction, generator)
    actor = make_actor(dataset, args.device)
    if checkpoint is None:
        fit_normalizer(actor, dataset, train_indices, args.device)
    else:
        actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    # Only the deterministic action-mean network is learned in BC.
    optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=30, threshold=0.01, threshold_mode="rel", min_lr=min(1e-6, args.learning_rate))
    metadata = {
        "dataset": str(dataset.path.resolve()),
        "seed": args.seed,
        "gravity": dataset.manifest["gravity"],
        "obs_groups": dataset.manifest["obs_groups"],
        "obs_group_dims": dataset.manifest["obs_group_dims"],
        "action_dim": dataset.manifest["action_dim"],
        "train_demos": len(train_ids),
        "val_demos": len(val_ids),
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "gripper_weight": args.gripper_weight,
        "closing_weight": args.closing_weight,
        "val_fraction": args.val_fraction,
        "max_grad_norm": args.max_grad_norm,
    }
    best_loss = math.inf
    start_epoch = 1
    initial_best = None
    if checkpoint is not None:
        previous = checkpoint["infos"]
        for key, value in metadata.items():
            if key in previous and previous[key] != value:
                raise ValueError(f"Resume configuration mismatch for {key}: checkpoint={previous[key]!r}, current={value!r}")
        start_epoch = int(checkpoint["bc_epoch"]) + 1
        if start_epoch > args.epochs:
            raise ValueError(f"--epochs is the total target epoch and must exceed {start_epoch - 1}.")
        optimizer.load_state_dict(checkpoint["bc_optimizer_state_dict"])
        initial_best = checkpoint
        # Preserve the best earlier model, but never select one from a later epoch.
        best_path = args.resume.parent / "best.pt"
        if best_path.is_file() and best_path.resolve() != args.resume.resolve():
            candidate = load_bc_checkpoint(best_path)
            if candidate["bc_epoch"] <= checkpoint["bc_epoch"] and all(candidate["infos"].get(key, value) == value for key, value in metadata.items()):
                if candidate["infos"]["validation"]["loss"] < previous["validation"]["loss"]:
                    initial_best = candidate
        best_loss = float(initial_best["infos"]["validation"]["loss"])
        state = checkpoint.get("bc_training_state")
        if state is not None:
            scheduler.load_state_dict(state["scheduler"])
            generator.set_state(state["generator"])
        else:
            # Older checkpoints have Adam/actor state, but no scheduler or shuffle state.
            scheduler.step(best_loss)
            generator.manual_seed(args.seed + start_epoch - 1)
            print("Legacy BC checkpoint: initializing scheduler from resumed validation loss; shuffle sequence restarts.")
        print(f"Resuming BC at epoch {start_epoch} | LR {optimizer.param_groups[0]['lr']:.2e}")

    args.output.mkdir(parents=True, exist_ok=False)
    if initial_best is not None:
        torch.save(initial_best, args.output / "best.pt")
    (args.output / "config.json").write_text(json.dumps({**metadata, "epochs": args.epochs, "resume": str(args.resume.resolve()) if args.resume else None, "start_epoch": start_epoch, "train_episode_ids": train_ids.tolist(), "val_episode_ids": val_ids.tolist(), "lr_scheduler": {"factor": 0.5, "patience": 30, "threshold": 0.01, "min_lr": min(1e-6, args.learning_rate)}, "checkpoint_interval": 50}, indent=2) + "\n")
    print(actor)
    print(f"Train: {len(train_ids)} demos, {len(train_indices)} samples | Validation: {len(val_ids)} demos, {len(val_indices)} samples")
    print(f"Saving BC checkpoints to {args.output}")
    with SummaryWriter(str(args.output)) as writer, (args.output / "metrics.jsonl").open("w") as log:
        for epoch in range(start_epoch, args.epochs + 1):
            started = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_metrics = run_epoch(actor, dataset, train_indices, args, optimizer, generator)
            val_metrics = run_epoch(actor, dataset, val_indices, args)
            val_loss = val_metrics["loss"]
            scheduler.step(val_loss)
            next_lr = optimizer.param_groups[0]["lr"]
            for split, metrics in (("train", train_metrics), ("val", val_metrics)):
                for name, value in metrics.items():
                    if value is not None:
                        writer.add_scalar(f"{split}/{name}", value, epoch)
            writer.add_scalar("train/learning_rate", lr, epoch)
            writer.add_scalar("train/next_learning_rate", next_lr, epoch)
            log.write(json.dumps({"epoch": epoch, "train": train_metrics, "val": val_metrics, "learning_rate": lr, "next_learning_rate": next_lr}) + "\n")
            log.flush()
            writer.flush()
            is_best = val_loss < best_loss
            if is_best:
                best_loss = val_loss
            training_state = {"scheduler": scheduler.state_dict(), "generator": generator.get_state()}
            save_checkpoint(args.output / "last.pt", actor, optimizer, epoch, val_metrics, metadata, training_state)
            if is_best:
                save_checkpoint(args.output / "best.pt", actor, optimizer, epoch, val_metrics, metadata, training_state)
            if epoch % 50 == 0:
                save_checkpoint(args.output / f"epoch_{epoch}.pt", actor, optimizer, epoch, val_metrics, metadata, training_state)
            switch_acc = val_metrics["closing_transition_accuracy"]
            switch_text = f"{switch_acc:.2%}" if switch_acc is not None else "n/a"
            print(f"Epoch {epoch:03d}/{args.epochs} | Train loss {train_metrics['loss']:.6f} | Val loss {val_loss:.6f} | Arm RMSE {val_metrics['arm_rmse']:.5f} | Gripper {val_metrics['gripper_accuracy']:.2%} | Close transition {switch_text} | LR {lr:.2e} | {time.perf_counter() - started:.1f}s", flush=True)
            if next_lr != lr:
                print(f"Learning rate reduced: {lr:.2e} -> {next_lr:.2e}", flush=True)
    print(f"Best validation loss: {best_loss:.6f}; checkpoint: {args.output / 'best.pt'}")


def latest_dataset():
    candidates = []
    for p in Path("logs/bc_demos").glob("*/manifest.json"):
        manifest = json.loads(p.read_text())
        if manifest.get("complete") and manifest.get("task") == TASK:
            candidates.append(p.parent)
    if not candidates:
        raise FileNotFoundError(f"No complete {TASK} demonstration dataset found under logs/bc_demos.")
    return max(candidates, key=lambda p: (p / "manifest.json").stat().st_mtime)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None, help="Dataset directory; defaults to the latest complete dataset.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="Resume a BC checkpoint in a new output directory; --epochs is the total target epoch.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--gripper-weight", type=float, default=0.1)
    parser.add_argument("--closing-weight", type=float, default=10.0, help="Gripper loss multiplier on the first close command.")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("Epochs, batch size and threads must be positive.")
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between zero and one.")
    if any(not math.isfinite(v) or v <= 0 for v in (args.learning_rate, args.gripper_weight, args.closing_weight, args.max_grad_norm)):
        parser.error("Learning rate, loss weights and gradient norm must be positive and finite.")
    checkpoint = load_bc_checkpoint(args.resume) if args.resume is not None else None
    if args.dataset is None:
        args.dataset = Path(checkpoint["infos"]["dataset"]) if checkpoint is not None else latest_dataset()
    if args.output is None:
        args.output = Path("logs/bc") / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    train(args, checkpoint)


if __name__ == "__main__":
    main()
