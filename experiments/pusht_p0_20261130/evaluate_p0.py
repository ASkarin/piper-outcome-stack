"""Evaluate three-joint Push-T P0 checkpoints (ACT, SmolVLA-P0a/P0b) with withdrawal & 5-step gates."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from piper_outcome_stack.smolvla_training import make_views, write_json
from piper_outcome_stack.task_c_reference import act_reference_outputs, fp32_runtime
from piper_policy.policy_execution import ACTChunkPredictor
from piper_policy.smolvla import IMAGE_FEATURE, SmolVLAChunkPredictor

PREV_STAGE = Path("/workspace/piper/staging/csm/pusht-c-01-02-03-six-joint-20k-20261129")
OLD_STAGE = PREV_STAGE.parent / "pusht-c-start01-03-20k-20261128"
SIX_STAGE = PREV_STAGE.parent / "pusht-c-six-joint-01-03-20261129"


def demo_final_withdrawal_anchors(dev_view, *, stride=10, window_frames=100):
    """Select active anchors from the final segment of each original development demonstration."""
    by_demo = {}
    for seg_idx, (start, end, prov) in enumerate(
        zip(dev_view.starts, dev_view.ends, dev_view.lineage, strict=True)
    ):
        key = (prov["source_session"], prov["source_episode"], prov["layout"])
        by_demo.setdefault(key, []).append((seg_idx, start, end))
    rows = []
    for (session, ep, layout), segs in sorted(by_demo.items()):
        _, start, end = segs[-1]
        # Exclude trailing stationary hold frames (<0.2 deg over next 10 steps)
        deg_s = np.degrees(dev_view.states[start:end, :3].astype(np.float64))
        deg_a = np.degrees(dev_view.actions[start:end, :3].astype(np.float64))
        last_active = end - 1
        while last_active > start:
            hi = min(end, last_active + 10)
            disp = float(
                np.abs(deg_a[last_active - start : hi - start] - deg_s[last_active - start]).max()
            )
            if disp >= 0.2:
                break
            last_active -= 1
        lo = max(start, last_active - window_frames)
        for ix in range(lo, last_active + 1, stride):
            if end - ix >= 10:
                rows.append(
                    dict(
                        index=int(ix),
                        segment_end=int(end),
                        source_session=session,
                        source_episode=int(ep),
                        layout=layout,
                    )
                )
    return rows


def evaluate_checkpoint(
    spec_path: Path,
    kind: str,
    step: int,
    output_dir: Path,
    *,
    num_steps: int = 10,
    rtc_stride: int = 25,
    rtc_delay: int = 20,
    act_n_steps: int = 10,
    act_te: float | None = None,
):
    spec = json.loads(spec_path.read_text())
    cp = Path(spec["output_dir"]) / "checkpoints" / f"{step:06d}" / "pretrained_model"
    st = json.loads((cp.parent / "training_state" / "training_step.json").read_text())
    if st["step"] != step:
        raise ValueError(f"checkpoint step mismatch: {st['step']} != {step}")
    axes = spec["input_contract"]["action_dim"]
    if axes != 3:
        raise ValueError(f"evaluate_p0 expects 3-axis P0 checkpoint, got {axes}")

    output_dir.mkdir(parents=True, exist_ok=True)
    _, dev_view = make_views(spec)
    imgs = np.load(PREV_STAGE / "cached-rgb.npy", mmap_mode="r", allow_pickle=False)
    with np.load(PREV_STAGE / "validation-inputs.npz", allow_pickle=False) as z:
        indices = z["indices"]
        states7 = z["states"]
        standard = z["standard"]
    slot = {int(ix): j for j, ix in enumerate(indices)}
    with np.load(PREV_STAGE / "recorded-development-inputs.npz", allow_pickle=False) as src:
        ref = {
            k: src[k].copy()
            for k in ("images", "states", "tasks", "seeds", "rtc_seeds", "start_ids")
        }
    with np.load(OLD_STAGE / "real-20261129/real-inputs.npz", allow_pickle=False) as z:
        low_im, low_q, low_seq = z["images"], z["states"], z["sequence"]
    with np.load(SIX_STAGE / "high-approach-inputs.npz", allow_pickle=False) as z:
        high_im, high_q, high_seq = z["images"], z["states"], z["sequences"]

    task = spec["input_contract"]["tasks"][0]
    if kind == "act":
        model = ACTChunkPredictor.from_checkpoint(str(cp))
        model.configure_action_steps(act_n_steps)
        model.configure_temporal_ensemble(act_te)
    else:
        model = SmolVLAChunkPredictor.from_checkpoint(
            str(cp), task=task, vlm_assets=spec["vlm_assets"]
        )
        model.model.config.num_steps = num_steps
    model.model.float()
    model.model.config.use_amp = False

    def predict_raw(im, q, seed):
        torch.manual_seed(int(seed))
        return model.predict(im.copy(), np.asarray(q[:3], dtype=np.float32).copy())

    t0 = time.monotonic()
    with fp32_runtime():
        # 1. Standard 1,032 dev anchors across 20 dev demos
        dev_preds = []
        dev_gt = []
        dev_pad = []
        dev_layouts = []
        dev_demos = []
        for ix in standard:
            ix_i = int(ix)
            pos = slot[ix_i]
            dev_preds.append(predict_raw(imgs[pos], states7[pos], 42 + ix_i))
            ep = int(np.searchsorted(dev_view.ends, ix_i, side="right"))
            end = dev_view.ends[ep]
            fut = np.arange(ix_i, ix_i + dev_view.chunk_size)
            dev_gt.append(dev_view.actions[np.minimum(fut, end - 1)])
            dev_pad.append(fut >= end)
            prov = dev_view.lineage[ep]
            dev_layouts.append(prov["layout"])
            dev_demos.append(f"{prov['source_session']}/{prov['source_episode']}")
        dev_preds = np.stack(dev_preds)  # (N, 50, 3)
        dev_gt = np.stack(dev_gt)
        dev_pad = np.stack(dev_pad)

        # Compute per-start demo-macro J1-J3 MAE (deg)
        metrics_by_start = {}
        for layout in sorted(set(dev_layouts)):
            demo_chunk_maes, demo_first_maes, demo_per_joint = [], [], []
            demos_in_layout = sorted({d for d, lay in zip(dev_demos, dev_layouts) if lay == layout})
            for dkey in demos_in_layout:
                mask_d = np.array([d == dkey for d in dev_demos])
                p_d, g_d, pad_d = dev_preds[mask_d], dev_gt[mask_d], dev_pad[mask_d]
                valid = ~pad_d
                err_deg = np.degrees(np.abs(p_d - g_d))
                demo_first_maes.append(float(err_deg[:, 0, :].mean()))
                demo_chunk_maes.append(float(err_deg[valid].mean()))
                demo_per_joint.append([float(err_deg[:, :, j][valid].mean()) for j in range(3)])
            metrics_by_start[layout] = dict(
                demos=len(demos_in_layout),
                anchors=int(sum(lay == layout for lay in dev_layouts)),
                first_j13_mae_deg=float(np.mean(demo_first_maes)),
                chunk_j13_mae_deg=float(np.mean(demo_chunk_maes)),
                per_joint_chunk_mae_deg=[float(x) for x in np.mean(demo_per_joint, axis=0)],
            )

        # 2. Final-segment withdrawal anchors (using cached or live dev_view RGB)
        w_rows = demo_final_withdrawal_anchors(dev_view)
        w_preds, w_gt, w_states, w_pad = [], [], [], []
        for r in w_rows:
            ix_i = r["index"]
            item = dev_view[ix_i]
            rgb = imgs[slot[ix_i]] if ix_i in slot else item[IMAGE_FEATURE].permute(1, 2, 0).numpy()
            st3 = item["observation.state"].numpy()
            w_preds.append(predict_raw(rgb, st3, 42 + ix_i))
            w_gt.append(item["action"].numpy())
            w_states.append(st3)
            w_pad.append(item["action_is_pad"].numpy())
        w_preds = np.stack(w_preds)
        w_gt = np.stack(w_gt)
        w_states = np.stack(w_states)
        w_pad = np.stack(w_pad)
        # Measure 0.5s (k=24) joint direction agreement on J2 (lifting lowers J2 or moves toward A)
        k_check = 24
        valid_24 = ~w_pad[:, k_check]
        gt_d24 = np.degrees(w_gt[valid_24, k_check, :] - w_states[valid_24, :])
        pr_d24 = np.degrees(w_preds[valid_24, k_check, :] - w_states[valid_24, :])
        # Cosine similarity of 3D joint motion vectors over 0.5s where human moved >= 2 deg
        hum_norm = np.linalg.norm(gt_d24, axis=-1)
        pr_norm = np.linalg.norm(pr_d24, axis=-1)
        moving = hum_norm >= 2.0
        cos = (gt_d24[moving] * pr_d24[moving]).sum(-1) / (
            hum_norm[moving] * np.maximum(pr_norm[moving], 1e-6)
        )
        withdrawal_summary = dict(
            anchors=len(w_rows),
            valid_half_s_anchors=int(valid_24.sum()),
            moving_anchors=int(moving.sum()),
            chunk_j13_mae_deg=float(np.degrees(np.abs(w_preds - w_gt))[~w_pad].mean()),
            half_s_direction_cos_median=float(np.median(cos)) if len(cos) else None,
            half_s_positive_alignment_frac=float((cos > 0.5).mean()) if len(cos) else None,
            half_s_magnitude_ratio_median=float(np.median(pr_norm[moving] / hum_norm[moving]))
            if len(cos)
            else None,
        )

        # 3. Historical low/high failure diagnostics
        low_preds = np.stack(
            [predict_raw(im, q, 42 + n) for im, q, n in zip(low_im, low_q, low_seq)]
        )
        high_preds = np.stack(
            [predict_raw(im, q, 42 + n) for im, q, n in zip(high_im, high_q, high_seq)]
        )

        # 4. Export 20-sample FP32 reference.npz
        if kind != "act":
            model.configure_rtc(True, num_steps=num_steps, guidance="native_joint6")
        firsts, seconds, projected = [], [], []
        for i, (im, q) in enumerate(zip(ref["images"], ref["states"], strict=True)):
            q3 = np.asarray(q[:3], dtype=np.float32)
            if kind == "act":
                first, second = act_reference_outputs(model, im, q3)
            else:
                torch.manual_seed(int(ref["seeds"][i]))
                fp = model.predict_chunk(im.copy(), q3.copy(), gripper_lower_bound="zero")
                if model.is_relative_action:
                    prefix = model.encode_execution_actions(
                        fp.execution_actions[rtc_stride:], anchor_state=q3
                    )
                else:
                    prefix = fp.committed_model_actions[rtc_stride:].copy()
                torch.manual_seed(int(ref["rtc_seeds"][i]))
                sp = model.predict_chunk(
                    im.copy(),
                    q3.copy(),
                    previous_model_actions=prefix,
                    inference_delay=rtc_delay,
                    overlap_steps=len(prefix),
                    gripper_lower_bound="zero",
                )
                first, second = fp.actions, sp.actions
                projected.append(sp.execution_actions)
            firsts.append(first)
            seconds.append(second)

    expected = dict(
        images=ref["images"],
        states=ref["states"],
        tasks=ref["tasks"],
        start_ids=ref["start_ids"],
        expected_absolute_chunks=np.stack(firsts),
        policy_type=np.asarray("act" if kind == "act" else "smolvla"),
        inference_precision=np.asarray("fp32"),
    )
    if kind == "act":
        expected["expected_ensemble_targets"] = np.stack(seconds)
    else:
        expected.update(
            seeds=ref["seeds"],
            rtc_seeds=ref["rtc_seeds"],
            expected_rtc_chunks=np.stack(seconds),
            expected_rtc_execution_chunks=np.stack(projected),
        )
    np.savez_compressed(output_dir / "reference.npz", **expected)
    np.savez_compressed(
        output_dir / "predictions.npz",
        standard_indices=standard,
        dev=dev_preds,
        dev_gt=dev_gt,
        dev_pad=dev_pad,
        withdrawal_preds=w_preds,
        withdrawal_gt=w_gt,
        withdrawal_states=w_states,
        withdrawal_pad=w_pad,
        low=low_preds,
        high=high_preds,
        ref_first=np.stack(firsts),
        ref_exec=np.stack(projected if kind != "act" else seconds),
        ref_states=ref["states"],
        ref_starts=ref["start_ids"],
    )
    summary = dict(
        status="complete",
        kind=kind,
        step=step,
        checkpoint=str(cp),
        action_dim=axes,
        action_encoding=spec.get("action_encoding", "relative" if kind == "act" else "absolute"),
        num_steps=num_steps if kind != "act" else None,
        rtc_stride=rtc_stride if kind != "act" else None,
        rtc_delay=rtc_delay if kind != "act" else None,
        act_n_steps=act_n_steps if kind == "act" else None,
        act_te=act_te if kind == "act" else None,
        metrics_by_start=metrics_by_start,
        mean_chunk_j13_mae_deg=float(
            np.mean([v["chunk_j13_mae_deg"] for v in metrics_by_start.values()])
        ),
        mean_first_j13_mae_deg=float(
            np.mean([v["first_j13_mae_deg"] for v in metrics_by_start.values()])
        ),
        withdrawal=withdrawal_summary,
        wall_seconds=round(time.monotonic() - t0, 2),
        device=torch.cuda.get_device_name(),
        reference_counts=dict(Counter(ref["start_ids"].tolist())),
        hardware_io=False,
    )
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--kind", choices=("act", "smolvla"), required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--rtc-stride", type=int, default=25)
    p.add_argument("--rtc-delay", type=int, default=20)
    p.add_argument("--act-n-steps", type=int, default=10)
    p.add_argument("--act-te", type=str, default="none")
    a = p.parse_args()
    te_val = None if a.act_te.lower() == "none" else float(a.act_te)
    evaluate_checkpoint(
        a.spec,
        a.kind,
        a.step,
        a.output,
        num_steps=a.num_steps,
        rtc_stride=a.rtc_stride,
        rtc_delay=a.rtc_delay,
        act_n_steps=a.act_n_steps,
        act_te=te_val,
    )
