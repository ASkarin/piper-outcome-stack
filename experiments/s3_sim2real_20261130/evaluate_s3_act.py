"""Offline Task A development evaluation for S3 sim2real candidates (S, R, S+R).

Evaluates any 7-axis relative-action PositiveACT checkpoint on the fixed 13-episode Task A
real development split (16 evenly spaced anchors per episode = 208 observations) at FP32
deployment precision, reporting overall and P1-P4 position-macro metrics, hold baseline,
and single-step limit compliance without accessing robot hardware.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def select_eval_anchors(
    episode_starts: np.ndarray,
    episode_ends: np.ndarray,
    *,
    samples_per_episode: int = 16,
    horizon: int = 50,
) -> list[tuple[int, int]]:
    """Deterministically select evenly spaced anchor indices within each development episode."""
    if samples_per_episode <= 0 or horizon <= 0:
        raise ValueError("samples_per_episode and horizon must be positive")
    anchors: list[tuple[int, int]] = []
    for ep, (start, end) in enumerate(zip(episode_starts, episode_ends, strict=True)):
        s, e = int(start), int(end)
        if e <= s:
            raise ValueError(f"empty episode {ep}: [{s}, {e})")
        valid_end = max(s, e - horizon)
        idxs = np.linspace(s, valid_end, samples_per_episode, dtype=int).tolist()
        anchors.extend((ep, idx) for idx in idxs)
    return anchors


def summarize_predictions(
    pred_chunks: np.ndarray,
    gt_chunks: np.ndarray,
    states: np.ndarray,
    positions: list[str],
    *,
    max_joint_step_deg: float = 10.0,
    max_gripper_step_mm: float = 15.0,
) -> dict:
    """Compute overall and P1-P4 macro-averaged offline metrics plus numeric safety checks."""
    pred = np.asarray(pred_chunks, dtype=np.float64)
    gt = np.asarray(gt_chunks, dtype=np.float64)
    state = np.asarray(states, dtype=np.float64)
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[2] != 7:
        raise ValueError("predictions and ground truth must be matching N×H×7 arrays")
    if state.shape != (len(pred), 7) or len(positions) != len(pred):
        raise ValueError("states and positions length must match prediction batch")
    if not np.isfinite(pred).all() or not np.isfinite(gt).all() or not np.isfinite(state).all():
        raise ValueError("non-finite values in offline evaluation arrays")

    joint_err_deg = np.rad2deg(np.abs(pred[:, :, :6] - gt[:, :, :6]))
    gripper_err_mm = np.abs(pred[:, :, 6] - gt[:, :, 6]) * 1000.0
    first_joint_step_deg = np.rad2deg(np.abs(pred[:, 0, :6] - state[:, :6])).max(axis=1)
    first_gripper_step_mm = np.abs(pred[:, 0, 6] - state[:, 6]) * 1000.0

    def slice_stats(mask: np.ndarray) -> dict:
        n = int(mask.sum())
        return {
            "observations": n,
            "chunk_joint_mae_deg": float(joint_err_deg[mask].mean()),
            "chunk_gripper_mae_mm": float(gripper_err_mm[mask].mean()),
            "first_joint_mae_deg": float(joint_err_deg[mask, 0, :].mean()),
            "first_gripper_mae_mm": float(gripper_err_mm[mask, 0].mean()),
            "first_joint_step_p95_deg": float(np.percentile(first_joint_step_deg[mask], 95)),
            "first_joint_step_max_deg": float(first_joint_step_deg[mask].max()),
            "first_joint_step_over_limit": int(
                (first_joint_step_deg[mask] > max_joint_step_deg).sum()
            ),
            "first_gripper_step_p95_mm": float(np.percentile(first_gripper_step_mm[mask], 95)),
            "first_gripper_step_max_mm": float(first_gripper_step_mm[mask].max()),
            "first_gripper_step_over_limit": int(
                (first_gripper_step_mm[mask] > max_gripper_step_mm).sum()
            ),
            "negative_first_gripper": int((pred[mask, 0, 6] < 0.0).sum()),
            "negative_all_gripper": int((pred[mask, :, 6] < 0.0).sum()),
        }

    all_mask = np.ones(len(pred), dtype=bool)
    pos_groups = sorted({p.split("-")[0] for p in positions})
    per_position = {}
    for group in pos_groups:
        mask = np.array([p.split("-")[0] == group for p in positions], dtype=bool)
        per_position[group] = slice_stats(mask)

    macro = {
        key: float(np.mean([per_position[g][key] for g in pos_groups]))
        for key in (
            "chunk_joint_mae_deg",
            "chunk_gripper_mae_mm",
            "first_joint_mae_deg",
            "first_gripper_mae_mm",
        )
    }
    return {
        "overall": slice_stats(all_mask),
        "position_macro": macro,
        "per_position": per_position,
        "limits": {
            "max_joint_step_deg": max_joint_step_deg,
            "max_gripper_step_mm": max_gripper_step_mm,
        },
    }


def evaluate_checkpoint(
    checkpoint: Path,
    dev_root: Path,
    manifest_path: Path,
    output_path: Path,
    *,
    repo_id: str = "local/act-a53-dev-20260923",
    samples_per_episode: int = 16,
    horizon: int = 50,
    batch_size: int = 16,
    export_reference_npz: Path | None = None,
) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from piper_outcome_stack.task_c_reference import act_reference_outputs, fp32_runtime
    from piper_policy.policy_execution import ACTChunkPredictor, IMAGE_FEATURE

    if output_path.exists():
        raise FileExistsError(output_path)
    if export_reference_npz is not None and export_reference_npz.exists():
        raise FileExistsError(export_reference_npz)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dev_meta_rows = {int(r["merged_episode"]): r for r in manifest["splits"]["development"]}

    ds = LeRobotDataset(repo_id, root=dev_root, video_backend="pyav")
    ep_starts = np.asarray(ds.meta.episodes["dataset_from_index"])
    ep_ends = np.asarray(ds.meta.episodes["dataset_to_index"])
    anchors = select_eval_anchors(
        ep_starts, ep_ends, samples_per_episode=samples_per_episode, horizon=horizon
    )

    images, states, gt_chunks, positions = [], [], [], []
    for ep, idx in anchors:
        item = ds[idx]
        images.append(item[IMAGE_FEATURE])
        states.append(item["observation.state"])
        end = int(ep_ends[ep])
        chunk = [ds.hf_dataset[min(idx + k, end - 1)]["action"] for k in range(horizon)]
        gt_chunks.append(torch.stack(chunk))
        positions.append(dev_meta_rows[ep]["position"])

    images_t = torch.stack(images)
    states_t = torch.stack(states)
    states_np = states_t.numpy()
    gt_np = torch.stack(gt_chunks).numpy()
    hold_np = np.repeat(states_np[:, None, :], horizon, axis=1)

    with fp32_runtime():
        predictor = ACTChunkPredictor.from_checkpoint(checkpoint, joint_representation="relative")
        predictor.model.float()
        predictor.model.config.use_amp = False
        preds = [
            predictor.predict_batch(images_t[i : i + batch_size], states_t[i : i + batch_size])
            for i in range(0, len(images_t), batch_size)
        ]
        pred_np = np.concatenate(preds, axis=0)

        reference_info = None
        if export_reference_npz is not None:
            # Export one fixed middle observation per development episode (13 references)
            # for controller FP32 cross-device verification.
            predictor.configure_action_steps(1)
            predictor.configure_temporal_ensemble(0.01)
            ref_indices = [
                (ep, (int(ep_starts[ep]) + int(ep_ends[ep])) // 2)
                for ep in range(ds.meta.total_episodes)
            ]
            ref_imgs, ref_states, ref_chunks, ref_goals, ref_pos = [], [], [], [], []
            for ep, idx in ref_indices:
                item = ds[idx]
                img_hwc = (
                    (item[IMAGE_FEATURE].permute(1, 2, 0).numpy() * 255.0)
                    .round()
                    .clip(0, 255)
                    .astype(np.uint8)
                )
                st = item["observation.state"].numpy().astype(np.float32)
                chunk, goals = act_reference_outputs(predictor, img_hwc, st)
                ref_imgs.append(img_hwc)
                ref_states.append(st)
                ref_chunks.append(chunk)
                ref_goals.append(goals)
                ref_pos.append(dev_meta_rows[ep]["position"])
            predictor.reset_execution()
            export_reference_npz.parent.mkdir(parents=True, exist_ok=True)
            with export_reference_npz.open("xb") as stream:
                np.savez_compressed(
                    stream,
                    images=np.stack(ref_imgs),
                    states=np.stack(ref_states),
                    positions=np.asarray(ref_pos),
                    policy_type=np.asarray("act"),
                    inference_precision=np.asarray("fp32"),
                    expected_absolute_chunks=np.stack(ref_chunks),
                    expected_ensemble_targets=np.stack(ref_goals),
                )
            reference_info = {
                "path": str(export_reference_npz),
                "count": len(ref_indices),
                "episode_indices": [ep for ep, _ in ref_indices],
                "frame_indices": [idx for _, idx in ref_indices],
            }

    report = {
        "checkpoint": str(checkpoint),
        "dev_root": str(dev_root),
        "manifest_path": str(manifest_path),
        "samples_per_episode": samples_per_episode,
        "horizon": horizon,
        "precision": "fp32",
        "hardware_io": False,
        "policy": summarize_predictions(pred_np, gt_np, states_np, positions),
        "hold_baseline": summarize_predictions(hold_np, gt_np, states_np, positions),
        "controller_reference": reference_info,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dev-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-episode", type=int, default=16)
    parser.add_argument("--export-reference", type=Path, default=None)
    args = parser.parse_args(argv)
    evaluate_checkpoint(
        args.checkpoint,
        args.dev_root,
        args.manifest,
        args.output,
        samples_per_episode=args.samples_per_episode,
        export_reference_npz=args.export_reference,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
