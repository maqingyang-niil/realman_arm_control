"""Fine-tune the RM65 BC actor on the original demonstrations and all DAgger rounds."""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from train_bc import ExpertDataset, TASK, load_bc_checkpoint, make_actor, run_epoch, save_checkpoint
from realman_arm_control.tasks.reach.config.rm65.agents.rsl_rl_ppo_cfg import PPORunnerCfg


class AggregatedDataset(ExpertDataset):
    """Load each shard once into one CPU buffer, without rewriting the source datasets."""

    def __init__(self, paths, arm_limits=None):
        self.paths = [Path(path).resolve() for path in paths]
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("Duplicate dataset paths in the aggregate.")
        manifests = [json.loads((path / "manifest.json").read_text()) for path in self.paths]
        self.path = self.paths[0]
        self.manifest = dict(manifests[0])
        self.manifest["num_samples"] = sum(m["num_samples"] for m in manifests)
        self.manifest["num_demos"] = sum(m["num_demos"] for m in manifests)
        groups = PPORunnerCfg().obs_groups["actor"]
        m0 = manifests[0]
        if m0["obs_groups"] != groups or sum(m0["obs_group_dims"][g] for g in groups) != m0["obs_dim"] or m0.get("collection_method") == "dagger":
            raise ValueError("The first dataset must be the original compatible BC demonstrations.")
        for i, m in enumerate(manifests):
            if m["task"] != TASK or not m["complete"] or m["action_dim"] != 7:
                raise ValueError(f"Incomplete or incompatible dataset: {self.paths[i]}")
            for key in ("obs_groups", "obs_group_dims", "obs_dim", "gravity", "step_dt", "stage_names", "action_dim"):
                if m[key] != m0[key]:
                    raise ValueError(f"Dataset mismatch for {key}: {self.paths[i]}")
            if i > 0 and (m.get("collection_method") != "dagger" or m.get("dagger_round") != i):
                raise ValueError(f"Expected DAgger round {i}: {self.paths[i]}")
            if i > 0 and m.get("arm_action_limits") != manifests[-1].get("arm_action_limits"):
                raise ValueError("DAgger rounds used different student action limits.")

        total = self.manifest["num_samples"]
        self.observations = torch.empty((total, m0["obs_dim"]), dtype=torch.float32)
        self.actions = torch.empty((total, 7), dtype=torch.float32)
        self.stages = torch.empty(total, dtype=torch.long)
        self.lengths = []
        self.sources = []
        offset = 0
        limits = torch.tensor(arm_limits) if arm_limits is not None else None
        for i, (path, m) in enumerate(zip(self.paths, manifests, strict=True)):
            start, first_episode = offset, len(self.lengths)
            projected = 0
            for shard in m["shards"]:
                data = torch.load(path / shard["file"], map_location="cpu", weights_only=True)
                obs, actions, stages, lengths = (data[k] for k in ("observations", "actions", "stages", "episode_lengths"))
                n = int(lengths.sum())
                if (lengths.ndim != 1 or (lengths <= 0).any() or len(lengths) != shard["num_demos"] or n != shard["num_samples"]
                        or obs.shape != (n, m0["obs_dim"]) or actions.shape != (n, 7) or stages.shape != (n,)
                        or offset + n > start + m["num_samples"]):
                    raise ValueError(f"Invalid shard: {path / shard['file']}")
                if not torch.isfinite(obs).all() or not torch.isfinite(actions).all():
                    raise ValueError(f"Nonfinite labels or observations: {path / shard['file']}")
                if not ((actions[:, 6] == 1) | (actions[:, 6] == -1)).all() or not ((stages >= 0) & (stages < 5)).all():
                    raise ValueError(f"Invalid gripper or stage labels: {path / shard['file']}")
                if limits is not None:
                    projected += int((actions[:, :6].abs() > limits).any(-1).sum())
                    actions[:, :6].clamp_(-limits, limits)
                self.observations[offset:offset + n] = obs
                self.actions[offset:offset + n] = actions
                self.stages[offset:offset + n] = stages
                self.lengths.extend(lengths.tolist())
                offset += n
                del data, obs, actions, stages, lengths
            if offset - start != m["num_samples"] or len(self.lengths) - first_episode != m["num_demos"]:
                raise ValueError(f"Dataset totals differ from manifest: {path}")
            self.sources.append({"name": "bc" if i == 0 else f"dagger_{i:02d}", "path": str(path), "num_demos": m["num_demos"], "num_samples": m["num_samples"], "first_episode": first_episode, "projected_labels": projected})
            print(f"Loaded {self.sources[-1]['name']}: {m['num_demos']} episodes, {m['num_samples']} samples, {projected} projected labels", flush=True)
        if offset != total or len(self.lengths) != self.manifest["num_demos"]:
            raise ValueError("Aggregate totals differ from the manifests.")
        self.lengths = torch.tensor(self.lengths, dtype=torch.long)
        self.offsets = torch.cat((torch.zeros(1, dtype=torch.long), self.lengths.cumsum(0)))
        self.closing = torch.zeros(total, dtype=torch.bool)
        self.closing[1:] = (self.actions[:-1, 6] > 0) & (self.actions[1:, 6] < 0)
        self.closing[self.offsets[:-1]] = False

    def sample_indices(self, episode_ids):
        return torch.cat([torch.arange(self.offsets[i], self.offsets[i + 1]) for i in episode_ids.tolist()])

    def split_sources(self, checkpoint, checkpoint_path, seed, val_fraction):
        """Keep earlier splits fixed; split only the unseen round by episode."""
        previous = checkpoint["infos"]
        previous_splits = previous.get("source_splits")
        if previous_splits is None:
            config = json.loads((checkpoint_path.parent / "config.json").read_text())
            if Path(config["dataset"]).resolve() != self.paths[0]:
                raise ValueError("The original BC dataset differs from the checkpoint split configuration.")
            previous_splits = [{"path": str(self.paths[0]), "train_episode_ids": config["train_episode_ids"], "val_episode_ids": config["val_episode_ids"]}]
        if len(previous_splits) != len(self.sources) - 1:
            raise ValueError("Expected earlier splits for every source except the new DAgger round.")

        train, val, val_by_source, splits = [], [], {}, []
        for i, source in enumerate(self.sources):
            count, first = source["num_demos"], source["first_episode"]
            if count < 2:
                raise ValueError(f"Need at least two episodes in {source['name']}.")
            if i < len(previous_splits):
                split = previous_splits[i]
                if Path(split["path"]).resolve() != Path(source["path"]):
                    raise ValueError("Earlier source split paths do not match the aggregate.")
                train_ids = torch.tensor(split["train_episode_ids"], dtype=torch.long)
                val_ids = torch.tensor(split["val_episode_ids"], dtype=torch.long)
            else:
                # A separate deterministic RNG keeps the split independent of minibatch shuffling.
                order = torch.randperm(count, generator=torch.Generator().manual_seed(seed + i))
                n_val = max(1, min(count - 1, round(count * val_fraction)))
                train_ids, val_ids = order[n_val:], order[:n_val]
            if not len(train_ids) or not len(val_ids) or not torch.equal(torch.cat((train_ids, val_ids)).sort().values, torch.arange(count)):
                raise ValueError(f"Invalid or overlapping split for {source['name']}.")
            train_samples = self.sample_indices(train_ids + first)
            val_samples = self.sample_indices(val_ids + first)
            train.append(train_samples)
            val.append(val_samples)
            val_by_source[source["name"]] = val_samples
            splits.append({**source, "train_episode_ids": train_ids.tolist(), "val_episode_ids": val_ids.tolist(), "train_samples": len(train_samples), "val_samples": len(val_samples)})
            print(f"{source['name']}: train {len(train_ids)} episodes / {len(train_samples)} labels | val {len(val_ids)} episodes / {len(val_samples)} labels", flush=True)
        return torch.cat(train), torch.cat(val), val_by_source, splits


def train(args, checkpoint, paths, arm_limits):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    generator = torch.Generator().manual_seed(args.seed)
    dataset = AggregatedDataset(paths, None if args.raw_arm_labels else arm_limits)
    info = checkpoint["infos"]
    for key in ("obs_groups", "obs_group_dims", "action_dim", "gravity"):
        if info[key] != dataset.manifest[key]:
            raise ValueError(f"Student checkpoint and aggregated dataset differ in {key}.")
    train_ids, val_ids, val_sources, source_splits = dataset.split_sources(checkpoint, args.checkpoint, args.seed, args.val_fraction)
    actor = make_actor(dataset, args.device)
    actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    # Preserve the BC input normalization; reset Adam and LR scheduler for this new objective.
    optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=15, threshold=0.01, threshold_mode="rel", min_lr=min(1e-6, args.learning_rate))
    start_epoch = int(checkpoint["bc_epoch"])
    metadata = {
        "imitation_method": "dagger", "dagger_round": len(paths) - 1, "dataset": str(dataset.paths[0]),
        "dagger_datasets": [str(path) for path in dataset.paths[1:]], "source_splits": source_splits,
        "parent_checkpoint": str(args.checkpoint.resolve()), "parent_bc_epoch": start_epoch,
        "seed": args.seed, "gravity": dataset.manifest["gravity"], "obs_groups": dataset.manifest["obs_groups"],
        "obs_group_dims": dataset.manifest["obs_group_dims"], "action_dim": dataset.manifest["action_dim"],
        "train_demos": sum(len(s["train_episode_ids"]) for s in source_splits), "val_demos": sum(len(s["val_episode_ids"]) for s in source_splits),
        "train_samples": len(train_ids), "val_samples": len(val_ids), "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "gripper_weight": args.gripper_weight, "closing_weight": args.closing_weight,
        "max_grad_norm": args.max_grad_norm, "val_fraction": args.val_fraction,
        "arm_label_projection": not args.raw_arm_labels, "arm_action_limits": arm_limits,
        "normalization": "frozen_from_parent", "optimizer_reset": True, "sampling": "uniform_over_all_training_samples",
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps({**metadata, "epochs": args.epochs, "lr_scheduler": {"factor": 0.5, "patience": 15, "threshold": 0.01, "min_lr": min(1e-6, args.learning_rate)}}, indent=2) + "\n")
    print(f"DAgger round {metadata['dagger_round']} | Starting from BC epoch {start_epoch} | Aggregate {dataset.manifest['num_demos']} episodes, {dataset.manifest['num_samples']} samples")
    print(f"Train {len(train_ids)} samples | Validation {len(val_ids)} samples | Output {args.output}", flush=True)
    best_loss = math.inf
    with SummaryWriter(str(args.output)) as writer, (args.output / "metrics.jsonl").open("w") as log:
        for epoch in range(0, args.epochs + 1):
            started = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_metrics = run_epoch(actor, dataset, train_ids, args, optimizer, generator) if epoch else None
            val_metrics = run_epoch(actor, dataset, val_ids, args)
            source_metrics = {name: run_epoch(actor, dataset, ids, args) for name, ids in val_sources.items()}
            val_loss = val_metrics["loss"]
            if epoch:
                scheduler.step(val_loss)
            next_lr = optimizer.param_groups[0]["lr"]
            for split, metrics in [("train", train_metrics), ("val", val_metrics), *((f"val/{name}", values) for name, values in source_metrics.items())]:
                for name, value in (metrics or {}).items():
                    if value is not None:
                        writer.add_scalar(f"{split}/{name}", value, epoch)
            writer.add_scalar("train/learning_rate", lr, epoch)
            writer.add_scalar("train/next_learning_rate", next_lr, epoch)
            log.write(json.dumps({"epoch": epoch, "train": train_metrics, "val": val_metrics, "val_by_source": source_metrics, "learning_rate": lr, "next_learning_rate": next_lr}, allow_nan=False) + "\n")
            log.flush()
            writer.flush()
            if not epoch:
                print(f"Initial student | Val loss {val_loss:.6f} | " + " | ".join(f"{name} {m['loss']:.6f}" for name, m in source_metrics.items()), flush=True)
                continue
            is_best = val_loss < best_loss
            if is_best:
                best_loss = val_loss
            state = {"scheduler": scheduler.state_dict(), "generator": generator.get_state(), "dagger_epoch": epoch}
            epoch_metadata = {**metadata, "dagger_epoch": epoch, "validation_by_source": source_metrics}
            def save(name):
                save_checkpoint(args.output / name, actor, optimizer, start_epoch + epoch, val_metrics, epoch_metadata, state)
            save("last.pt")
            if is_best:
                save("best.pt")
            if epoch % 25 == 0:
                save(f"epoch_{epoch:03d}.pt")
            print(f"Epoch {epoch:03d}/{args.epochs} | Train {train_metrics['loss']:.6f} | Val {val_loss:.6f} | " + " | ".join(f"{name} {m['loss']:.6f}" for name, m in source_metrics.items()) + f" | Gripper {val_metrics['gripper_accuracy']:.2%} | LR {lr:.2e} | {time.perf_counter() - started:.1f}s", flush=True)
            if next_lr != lr:
                print(f"Learning rate reduced: {lr:.2e} -> {next_lr:.2e}", flush=True)
    print(f"Best validation loss: {best_loss:.6f} | {args.output / 'best.pt'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="The student used to collect the new round.")
    parser.add_argument("--dagger-dataset", type=Path, required=True, help="New round directory; earlier rounds are read from the parent checkpoint.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=100, help="Additional epochs in this DAgger round, not cumulative BC epochs.")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--gripper-weight", type=float, default=0.1)
    parser.add_argument("--closing-weight", type=float, default=10.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--raw-arm-labels", action="store_true", help="Ablation: train on unprojected expert arm labels.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.seed < 0:
        parser.error("Epochs, batch size and threads must be positive; seed must be nonnegative.")
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between zero and one.")
    if any(not math.isfinite(v) or v <= 0 for v in (args.learning_rate, args.gripper_weight, args.closing_weight, args.max_grad_norm)):
        parser.error("Learning rate, loss weights and gradient norm must be finite and positive.")
    checkpoint = load_bc_checkpoint(args.checkpoint)
    info = checkpoint["infos"]
    earlier = info.get("dagger_datasets", [])
    round_id = len(earlier) + 1
    manifest = json.loads((args.dagger_dataset / "manifest.json").read_text())
    if manifest.get("dagger_round") != round_id or not manifest.get("complete") or manifest.get("collection_method") != "dagger":
        parser.error(f"Expected a complete dataset from DAgger round {round_id}.")
    if Path(manifest["student_checkpoint"]).resolve() != args.checkpoint.resolve() or manifest["student_bc_epoch"] != checkpoint["bc_epoch"]:
        parser.error("Use exactly the student checkpoint that collected this DAgger round.")
    arm_limits = manifest["arm_action_limits"]
    if len(arm_limits) != 6 or any(not math.isfinite(v) or v <= 0 for v in arm_limits):
        parser.error("Invalid arm action limits in the new dataset manifest.")
    paths = [Path(info["dataset"]), *map(Path, earlier), args.dagger_dataset]
    if args.output is None:
        args.output = Path("logs/dagger") / f"round_{round_id:02d}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    train(args, checkpoint, paths, arm_limits)


if __name__ == "__main__":
    main()
