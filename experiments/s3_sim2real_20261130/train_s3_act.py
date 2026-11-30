"""Train matched Task A ACT models for S3 sim2real comparison (R fresh vs S+R fine-tune).

Both arms share the same real training episode subset, train-only normalization statistics,
PositiveACT architecture, optimizer hyperparameters, seed, and step budget. The only controlled
change between R and S+R is initialization: ImageNet ResNet18 + fresh head versus strict
loading of a fixed simulation-pretrained PositiveACT checkpoint's model.safetensors.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, default=_json_default)
        stream.write("\n")


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported JSON value: {type(value).__name__}")


def validate_manifest_and_episodes(manifest: dict, train_episodes: list[int]) -> dict:
    """Verify selected train episodes exist, are unique, and share no session with development."""
    if not train_episodes or len(set(train_episodes)) != len(train_episodes):
        raise ValueError("train_episodes must be a non-empty list of unique episode indices")
    if train_episodes != sorted(train_episodes):
        raise ValueError("train_episodes must be sorted ascending for deterministic provenance")

    train_rows = {int(r["merged_episode"]): r for r in manifest["splits"]["train"]}
    dev_rows = manifest["splits"]["development"]
    missing = [ep for ep in train_episodes if ep not in train_rows]
    if missing:
        raise ValueError(f"selected train episodes missing from manifest: {missing}")

    selected_rows = [train_rows[ep] for ep in train_episodes]
    train_sessions = {r["source_session"] for r in selected_rows}
    dev_sessions = {r["source_session"] for r in dev_rows}
    overlap = sorted(train_sessions & dev_sessions)
    if overlap:
        raise ValueError(f"train/development session overlap detected: {overlap}")

    position_counts: dict[str, int] = {}
    for row in selected_rows:
        pos = row["position"].split("-")[0]
        position_counts[pos] = position_counts.get(pos, 0) + 1

    return {
        "episodes": list(train_episodes),
        "episode_count": len(selected_rows),
        "total_frames": int(sum(int(r["frames"]) for r in selected_rows)),
        "position_counts": dict(sorted(position_counts.items())),
        "train_sessions": sorted(train_sessions),
        "development_sessions": sorted(dev_sessions),
        "development_episodes": len(dev_rows),
    }


def compute_subset_statistics(
    episode_indices: np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    selected_episodes: list[int],
    *,
    chunk_size: int = 50,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int]:
    """Compute exact train-subset state stats and 50-step relative action stats (pure NumPy)."""
    from piper_policy.statistics import numeric_stats

    ep_idx = np.asarray(episode_indices, dtype=np.int64)
    states = np.asarray(states, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float64)
    if (
        states.ndim != 2
        or actions.ndim != 2
        or states.shape != actions.shape
        or states.shape[1] != 7
    ):
        raise ValueError("Task A S3 expects aligned N×7 state and action arrays")

    mask = np.isin(ep_idx, selected_episodes)
    if not np.any(mask):
        raise ValueError("selected_episodes matched zero frames")
    state_stats = numeric_stats(states[mask])

    rel_chunks = []
    frame_count = 0
    for ep in selected_episodes:
        rows = np.nonzero(ep_idx == ep)[0]
        if len(rows) == 0:
            raise ValueError(f"episode {ep} has zero frames in dataset parquet")
        s_ep = states[rows]
        a_ep = actions[rows]
        n = len(rows)
        frame_count += n
        offsets = np.arange(chunk_size, dtype=np.int64)[None, :]
        target_idx = np.minimum(np.arange(n, dtype=np.int64)[:, None] + offsets, n - 1)
        rel_chunks.append((a_ep[target_idx] - s_ep[:, None, :]).reshape(-1, 7))

    relative_stats = numeric_stats(np.concatenate(rel_chunks, axis=0))
    if not np.isfinite(state_stats["std"]).all() or not (state_stats["std"] > 0).all():
        raise ValueError("non-finite or non-positive state std on selected training subset")
    if not np.isfinite(relative_stats["std"]).all() or not (relative_stats["std"] > 0).all():
        raise ValueError(
            "non-finite or non-positive relative action std on selected training subset"
        )
    return state_stats, relative_stats, frame_count


def load_parquet_numeric(dataset_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parquet_files = sorted((dataset_root / "data").rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no parquet files found under {dataset_root / 'data'}")
    table = pa.concat_tables(
        [
            pq.read_table(p, columns=["episode_index", "observation.state", "action"])
            for p in parquet_files
        ]
    )
    ep_idx = table["episode_index"].to_numpy()
    states = np.stack(table["observation.state"].to_numpy())
    actions = np.stack(table["action"].to_numpy())
    return ep_idx, states, actions


def load_sim_weights_strict(
    model: torch.nn.Module,
    checkpoint_dir: Path,
    *,
    expected_sha256: str | None = None,
) -> dict:
    """Strictly load model.safetensors into a freshly constructed policy without inheriting stats."""
    weights_path = checkpoint_dir / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)
    actual_sha256 = file_sha256(weights_path)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"simulation checkpoint sha256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    expected = load_file(str(weights_path))
    actual_keys = set(model.state_dict().keys())
    expected_keys = set(expected.keys())
    if actual_keys != expected_keys:
        missing = sorted(actual_keys - expected_keys)
        unexpected = sorted(expected_keys - actual_keys)
        raise ValueError(
            f"state_dict key mismatch loading {weights_path}: missing={missing}, unexpected={unexpected}"
        )
    model.load_state_dict(expected, strict=True)
    loaded = model.state_dict()
    for name, ref_tensor in expected.items():
        if not torch.equal(loaded[name].detach().cpu(), ref_tensor.cpu()):
            raise ValueError(f"loaded tensor differs from checkpoint for {name}")
    return {
        "checkpoint": str(checkpoint_dir),
        "weights_file": str(weights_path),
        "weights_sha256": actual_sha256,
        "tensors": len(expected),
        "all_loaded_tensors_exact": True,
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "inherited_sim_normalizer": False,
    }


def build_policy_config(
    spec: dict,
    state_stats: dict[str, np.ndarray],
    relative_stats: dict[str, np.ndarray],
    *,
    input_features: dict,
):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from piper_policy.positive_act import PositiveACTConfig

    init_mode = spec["initialization"]["mode"]
    if init_mode not in ("fresh", "sim_pretrained"):
        raise ValueError(f"unsupported initialization.mode: {init_mode}")

    horizon = int(spec["input_contract"]["chunk_size"])
    opt = spec["optimization"]
    backbone_weights = spec["initialization"]["backbone_weights"] if init_mode == "fresh" else None
    pcfg = PositiveACTConfig(
        device=spec.get("device", "cuda"),
        push_to_hub=False,
        use_amp=False,
        chunk_size=horizon,
        n_action_steps=horizon,
        temporal_ensemble_coeff=None,
        input_features=input_features,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        vision_backbone="resnet18",
        pretrained_backbone_weights=backbone_weights,
        optimizer_lr=float(opt["learning_rate"]),
        optimizer_lr_backbone=float(opt["backbone_lr"]),
        gripper_state_mean=float(state_stats["mean"][6]),
        gripper_state_std=float(state_stats["std"][6]),
        gripper_action_mean=float(relative_stats["mean"][6]),
        gripper_action_std=float(relative_stats["std"][6]),
        positive_scale_m=float(spec["positive_scale_m"]),
        positive_floor_m=float(spec["positive_floor_m"]),
    )
    pcfg.drop_n_last_frames = 0
    return pcfg


def run(spec: dict, *, prepare_only: bool = False) -> dict:
    from accelerate import Accelerator
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    import lerobot.scripts.lerobot_train as upstream
    from lerobot.utils.constants import IMAGENET_STATS

    from piper_outcome_stack.training import select_policy_inputs
    from piper_policy.policy_execution import IMAGE_FEATURE
    from piper_policy.training import act_processors, register_act_factory

    run_root = Path(spec["run_root"])
    output_dir = Path(spec["output_dir"])
    if output_dir.exists() or (run_root / "training-status.json").exists():
        raise FileExistsError(f"refusing to overwrite existing run: {run_root}")

    manifest_path = Path(spec["dataset"]["manifest_path"])
    manifest_sha = file_sha256(manifest_path)
    expected_manifest_sha = spec["dataset"].get("manifest_sha256")
    if expected_manifest_sha is not None and manifest_sha != expected_manifest_sha:
        raise ValueError(
            f"manifest sha256 mismatch: expected {expected_manifest_sha}, got {manifest_sha}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected_episodes = [int(ep) for ep in spec["dataset"]["train_episodes"]]
    split_summary = validate_manifest_and_episodes(manifest, selected_episodes)

    train_root = Path(spec["dataset"]["train_root"])
    meta = LeRobotDatasetMetadata(spec["dataset"]["repo_id"], root=train_root)
    if set(meta.camera_keys) != {IMAGE_FEATURE} or meta.features["action"]["names"] != [
        f"joint_{i}.pos" for i in range(1, 7)
    ] + ["gripper.pos"]:
        raise ValueError("dataset does not match Task A RGB + 7D rad/m contract")

    ep_idx, states, actions = load_parquet_numeric(train_root)
    horizon = int(spec["input_contract"]["chunk_size"])
    state_stats, relative_stats, frame_count = compute_subset_statistics(
        ep_idx, states, actions, selected_episodes, chunk_size=horizon
    )
    if frame_count != split_summary["total_frames"]:
        raise ValueError(
            f"parquet frame count ({frame_count}) != manifest frame count ({split_summary['total_frames']})"
        )

    dataset_stats = deepcopy(meta.stats)
    dataset_stats["observation.state"] = state_stats
    dataset_stats[IMAGE_FEATURE] = {
        k: np.asarray(v, dtype=np.float32) for k, v in IMAGENET_STATS.items()
    }

    input_features = select_policy_inputs(meta.features, [IMAGE_FEATURE])
    pcfg = build_policy_config(spec, state_stats, relative_stats, input_features=input_features)
    opt = spec["optimization"]
    budget = spec["budget"]
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=spec["dataset"]["repo_id"],
            root=train_root,
            episodes=selected_episodes,
            video_backend=spec["dataset"].get("video_backend", "pyav"),
            eval_split=0.0,
        ),
        policy=pcfg,
        output_dir=output_dir,
        job_name=spec["run_id"],
        seed=int(opt["seed"]),
        batch_size=int(opt["batch_size"]),
        num_workers=int(opt["num_workers"]),
        steps=int(budget["max_steps"]),
        log_freq=int(budget.get("log_freq", 50)),
        save_freq=int(budget["save_interval_steps"]),
        eval_steps=0,
        env_eval_freq=0,
    )
    cfg.dataset.image_transforms.enable = False
    cfg.wandb.enable = False

    run_root.mkdir(parents=True, exist_ok=False)
    write_json(run_root / "spec.json", spec)
    provenance = {
        "run_id": spec["run_id"],
        "arm": spec["arm"],
        "preregistration_id": spec.get("preregistration_id"),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "split_summary": split_summary,
        "train_state_statistics": state_stats,
        "relative_action_statistics": relative_stats,
        "image_statistics": "IMAGENET_STATS",
        "initialization": spec["initialization"],
    }
    write_json(run_root / "dataset-view.json", provenance)
    if prepare_only:
        return provenance

    init_mode = spec["initialization"]["mode"]
    started = time.monotonic()
    status = {
        "status": "starting",
        "run_id": spec["run_id"],
        "arm": spec["arm"],
        "updates": 0,
        "start_step": 0,
        "hardware_io": False,
        "fresh_optimizer": True,
        "train_episodes": len(selected_episodes),
        "train_frames": frame_count,
    }

    def save_status():
        status["wall_seconds"] = time.monotonic() - started
        write_json(run_root / "training-status.json", status)

    def processors(policy_cfg, **kwargs):
        return act_processors(
            policy_cfg,
            dataset_stats=dataset_stats,
            relative_stats=relative_stats,
            joint_state_std_floor_rad=spec.get("joint_state_std_floor_rad"),
        )

    original_make_policy = upstream.make_policy

    def make_policy_hook(*args, **kwargs):
        policy = original_make_policy(*args, **kwargs)
        if init_mode == "sim_pretrained":
            sim_dir = Path(spec["initialization"]["sim_checkpoint"])
            info = load_sim_weights_strict(
                policy,
                sim_dir,
                expected_sha256=spec["initialization"].get("sim_weights_sha256"),
            )
            info["mode"] = "sim_pretrained"
            write_json(run_root / "initialization.json", info)
        else:
            cache = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
            backbone = torch.load(cache, map_location="cpu", weights_only=True)
            if not torch.equal(
                policy.model.backbone.conv1.weight.detach().cpu(), backbone["conv1.weight"]
            ):
                raise ValueError("ImageNet ResNet18 conv1 weight verification failed")
            write_json(
                run_root / "initialization.json",
                {
                    "mode": "fresh",
                    "policy_checkpoint": None,
                    "backbone": str(cache),
                    "verified_backbone_conv1": True,
                    "trainable_params": int(
                        sum(p.numel() for p in policy.parameters() if p.requires_grad)
                    ),
                    "inherited_sim_normalizer": False,
                },
            )
        return policy

    official_update = upstream.update_policy

    def update_hook(*args, **kwargs):
        if time.monotonic() - started > float(budget["max_wallclock_seconds"]):
            raise TimeoutError("S3 ACT training exceeded its fixed wall-clock ceiling")
        model, batch, optimizer = args[1:4]
        if status["updates"] == 0:
            if optimizer.state:
                raise ValueError("S3 training requires a fresh optimizer at step 0")
            status["first_batch_indices"] = batch["index"].detach().cpu().tolist()
        updated = official_update(*args, **kwargs)
        metrics = updated[1]
        if not all(np.isfinite(v) for v in metrics.values() if isinstance(v, (float, int))):
            raise ValueError("non-finite ACT objective")
        status["updates"] += 1
        if status["updates"] == 1 or status["updates"] % 50 == 0:
            with (run_root / "objective.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"step": status["updates"], **metrics}) + "\n")
            status.update(status="running", last_step=status["updates"])
            save_status()
        return updated

    save_status()
    try:
        torch.set_num_threads(4)
        with ExitStack() as stack:
            stack.enter_context(register_act_factory())
            stack.enter_context(patch.object(upstream, "make_pre_post_processors", processors))
            stack.enter_context(patch.object(upstream, "make_policy", make_policy_hook))
            stack.enter_context(patch.object(upstream, "update_policy", update_hook))
            upstream.train(
                cfg,
                accelerator=Accelerator(mixed_precision="no", step_scheduler_with_optimizer=False),
            )
        if status["updates"] != cfg.steps:
            raise RuntimeError(
                f"ACT update count ({status['updates']}) != requested budget ({cfg.steps})"
            )
        representation = {
            "schema": "experiment-relative-seven-v1",
            "model_type": "act_positive_gripper",
            "joint_representation": "relative",
            "horizon": horizon,
            "internal_action": "all seven target[t+k] minus observed_state[t]",
            "normalization": f"real train subset only ({len(selected_episodes)} episodes, IMAGENET_STATS for RGB)",
            "inverse": "add same generation-time seven-dimensional state to full chunk before TE",
            "initialization": spec["initialization"],
            "arm": spec["arm"],
        }
        for checkpoint in sorted((output_dir / "checkpoints").glob("*/pretrained_model")):
            write_json(checkpoint / "representation.json", representation)
        final_cp = output_dir / "checkpoints" / f"{cfg.steps:06d}" / "pretrained_model"
        status.update(status="complete", last_step=cfg.steps, final_checkpoint=str(final_cp))
    except BaseException as err:
        status.update(status="failed", error=repr(err))
        raise
    finally:
        save_status()
    return status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    run(spec, prepare_only=args.prepare_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
