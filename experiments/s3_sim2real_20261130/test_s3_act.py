"""Offline unit tests for S3 sim2real ACT training preparation and evaluation."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_s3_act import select_eval_anchors, summarize_predictions
from train_s3_act import (
    compute_subset_statistics,
    load_sim_weights_strict,
    validate_manifest_and_episodes,
)


def _sample_manifest() -> dict:
    train = []
    ep = 0
    for pos in ("P1", "P2", "P3", "P4"):
        for k in range(6):
            train.append(
                {
                    "merged_episode": ep,
                    "source_session": f"train-sess-{k // 3}",
                    "source_episode": ep,
                    "position": f"{pos}-{k + 1}",
                    "frames": 100 + ep,
                }
            )
            ep += 1
    dev = [
        {
            "merged_episode": i,
            "source_session": "dev-sess-0",
            "source_episode": i,
            "position": f"P{(i % 4) + 1}-7",
            "frames": 120,
        }
        for i in range(4)
    ]
    return {"splits": {"train": train, "development": dev}}


def test_validate_manifest_nested_subset_and_session_isolation():
    manifest = _sample_manifest()
    r20 = [ep for ep in range(24) if ep % 6 < 5]  # 5 per position
    summary = validate_manifest_and_episodes(manifest, r20)
    assert summary["episode_count"] == 20
    assert summary["position_counts"] == {"P1": 5, "P2": 5, "P3": 5, "P4": 5}
    assert not (set(summary["train_sessions"]) & set(summary["development_sessions"]))

    # Overlap must fail fast
    manifest["splits"]["development"][0]["source_session"] = "train-sess-0"
    with pytest.raises(ValueError, match="session overlap"):
        validate_manifest_and_episodes(manifest, r20)


def test_compute_subset_statistics_uses_only_selected_episodes():
    # Episode 0 has small angles; episode 1 has huge values and must not affect subset [0]
    ep_idx = np.array([0] * 60 + [1] * 60, dtype=np.int64)
    states = np.zeros((120, 7), dtype=np.float64)
    actions = np.zeros((120, 7), dtype=np.float64)
    t0 = np.linspace(0.0, 0.2, 60)
    for axis in range(7):
        states[:60, axis] = 0.05 + (axis + 1) * 0.01 * t0
        actions[:60, axis] = states[:60, axis] + 0.005 * (axis + 1)
        states[60:, axis] = 50.0
        actions[60:, axis] = 100.0

    state_stats, rel_stats, count = compute_subset_statistics(
        ep_idx, states, actions, [0], chunk_size=50
    )
    assert count == 60
    assert np.allclose(state_stats["mean"], states[:60].mean(axis=0), atol=1e-6)
    assert np.all(state_stats["max"] < 1.0)
    assert np.all(rel_stats["max"] < 1.0)


def test_load_sim_weights_strict_verifies_sha256_and_exact_tensors(tmp_path: Path):
    model = torch.nn.Sequential(torch.nn.Linear(7, 4), torch.nn.Linear(4, 7))
    target = torch.nn.Sequential(torch.nn.Linear(7, 4), torch.nn.Linear(4, 7))
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.25)
        for p in target.parameters():
            p.fill_(-0.75)

    weights_path = tmp_path / "model.safetensors"
    save_file({k: v.cpu() for k, v in model.state_dict().items()}, str(weights_path))
    digest = hashlib.file_digest(weights_path.open("rb"), "sha256").hexdigest()

    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_sim_weights_strict(target, tmp_path, expected_sha256="0" * 64)

    info = load_sim_weights_strict(target, tmp_path, expected_sha256=digest)
    assert info["all_loaded_tensors_exact"] is True
    assert info["inherited_sim_normalizer"] is False
    assert info["tensors"] == len(model.state_dict())
    for k, v in model.state_dict().items():
        assert torch.equal(target.state_dict()[k], v)

    # Extra or missing key must fail fast
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    save_file({"0.weight": torch.zeros(4, 7)}, str(bad_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="key mismatch"):
        load_sim_weights_strict(target, bad_dir)


def test_eval_anchors_and_summary_metrics():
    anchors = select_eval_anchors(
        np.array([0, 100]), np.array([100, 220]), samples_per_episode=4, horizon=50
    )
    assert anchors == [(0, 0), (0, 16), (0, 33), (0, 50), (1, 100), (1, 123), (1, 146), (1, 170)]

    states = np.zeros((2, 7), dtype=np.float64)
    states[0, 6] = 0.005
    states[1, 6] = 0.050
    gt = np.repeat(states[:, None, :], 10, axis=1)
    pred = gt.copy()
    # Sample 0 (P1): 12 deg joint step (>10 deg limit) and negative gripper (-1 mm, 6 mm delta)
    pred[0, 0, 0] = np.deg2rad(12.0)
    pred[0, 0, 6] = -0.001
    # Sample 1 (P2): 20 mm gripper step (>15 mm limit)
    pred[1, 0, 6] = 0.070

    summary = summarize_predictions(pred, gt, states, ["P1-7", "P2-7"])
    assert summary["overall"]["first_joint_step_over_limit"] == 1
    assert summary["overall"]["first_gripper_step_over_limit"] == 1
    assert summary["overall"]["negative_first_gripper"] == 1
    assert set(summary["per_position"].keys()) == {"P1", "P2"}
    assert summary["position_macro"]["first_joint_mae_deg"] == pytest.approx(
        0.5
        * (
            summary["per_position"]["P1"]["first_joint_mae_deg"]
            + summary["per_position"]["P2"]["first_joint_mae_deg"]
        )
    )
