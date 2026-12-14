"""Evaluate 3-joint Push-T P1-A checkpoints with dev MAE, MDH FK safety, smoothness, and real-failure replay."""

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
FIXED_WRIST_A = np.array([-0.037943, 0.590427, 0.029880], dtype=np.float64)


def mdh_fk_tip_xyz_mm(
    q_rad: np.ndarray, mdh: np.ndarray, wg: dict, fixed_wrist=FIXED_WRIST_A
) -> np.ndarray:
    """Vectorized Craig Modified DH FK returning (..., 3) tip [X, Y, table_height_Z] in mm."""
    q = np.asarray(q_rad, dtype=np.float64)
    lead = q.shape[:-1]
    q_flat = q.reshape(-1, q.shape[-1])
    if q_flat.shape[-1] == 3:
        wrist = np.broadcast_to(fixed_wrist[None, :], (q_flat.shape[0], 3))
        q6 = np.concatenate([q_flat, wrist], axis=-1)
    elif q_flat.shape[-1] >= 6:
        q6 = q_flat[:, :6]
    else:
        raise ValueError(f"Expected 3 or >=6 joint axes, got {q_flat.shape[-1]}")

    n = q6.shape[0]
    T = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
    for i in range(6):
        d_i, a_i, alpha, theta_off = mdh[i]
        theta = q6[:, i] + theta_off
        ca, sa = np.cos(alpha), np.sin(alpha)
        ct, st = np.cos(theta), np.sin(theta)
        L = np.zeros((n, 4, 4), dtype=np.float64)
        L[:, 0, 0] = ct
        L[:, 0, 1] = -st
        L[:, 0, 3] = a_i
        L[:, 1, 0] = ca * st
        L[:, 1, 1] = ca * ct
        L[:, 1, 2] = -sa
        L[:, 1, 3] = -sa * d_i
        L[:, 2, 0] = sa * st
        L[:, 2, 1] = sa * ct
        L[:, 2, 2] = ca
        L[:, 2, 3] = ca * d_i
        L[:, 3, 3] = 1.0
        T = T @ L

    tip_local = np.asarray(wg["tip_offset_m"], dtype=np.float64)
    tip_world = np.einsum("nij,j->ni", T[:, :3, :3], tip_local) + T[:, :3, 3]
    normal = np.asarray(wg["table_normal"], dtype=np.float64)
    z_table = tip_world @ normal - float(wg["table_offset_m"])
    xyz_mm = np.stack([tip_world[:, 0], tip_world[:, 1], z_table], axis=-1) * 1000.0
    return xyz_mm.reshape(*lead, 3)


def demo_final_withdrawal_anchors(dev_view, *, stride=10, window_frames=100):
    by_demo = {}
    for seg_idx, (start, end, prov) in enumerate(
        zip(dev_view.starts, dev_view.ends, dev_view.lineage, strict=True)
    ):
        key = (prov["source_session"], prov["source_episode"], prov["layout"])
        by_demo.setdefault(key, []).append((seg_idx, start, end))
    rows = []
    for (session, ep, layout), segs in sorted(by_demo.items()):
        _, start, end = segs[-1]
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


def fk_safety_summary(xyz_mm: np.ndarray, valid_mask: np.ndarray | None = None) -> dict:
    z = xyz_mm[..., 2] if valid_mask is None else xyz_mm[..., 2][valid_mask]
    push_z = z[z < 30.0]
    return dict(
        total_steps=int(z.size),
        z_min_mm=round(float(z.min()), 2),
        z_p01_mm=round(float(np.percentile(z, 1)), 2),
        z_p05_mm=round(float(np.percentile(z, 5)), 2),
        lt_7mm_steps=int((z < 7.0).sum()),
        lt_10mm_steps=int((z < 10.0).sum()),
        push_z_median_mm=round(float(np.median(push_z)), 2) if push_z.size else None,
        push_z_p10_mm=round(float(np.percentile(push_z, 10)), 2) if push_z.size else None,
    )


def evaluate_checkpoint(
    spec_path: Path,
    kind: str,
    step: int,
    output_dir: Path,
    *,
    checkpoint_override: Path | None = None,
    replay_npz: Path | None = None,
    rej_replay_npz: Path | None = None,
    hover_replay_npz: Path | None = None,
    num_steps: int = 5,
    noise_scale: float = 0.0,
    rtc_stride: int = 10,
    rtc_delay: int = 7,
    act_n_steps: int = 1,
    act_te: float | None = -0.03,
    export_reference: bool = True,
):
    spec = json.loads(spec_path.read_text())
    cp = (
        checkpoint_override.resolve(strict=True)
        if checkpoint_override is not None
        else Path(spec["output_dir"]) / "checkpoints" / f"{step:06d}" / "pretrained_model"
    )
    axes = spec["input_contract"]["action_dim"]
    if axes != 3:
        raise ValueError(f"evaluate_p1a expects 3-axis checkpoint, got {axes}")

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

    replay = None
    mdh, wg = None, None
    if replay_npz is not None and replay_npz.exists():
        with np.load(replay_npz, allow_pickle=False) as rz:
            replay = {k: rz[k].copy() for k in rz.files}
        mdh = replay["mdh"]
        wg = json.loads(str(replay["workspace_geometry_json"]))
        fk_check = mdh_fk_tip_xyz_mm(replay["states"], mdh, wg)
        fk_err = float(np.abs(fk_check - replay["obs_xyz_mm"]).max())
        if fk_err > 0.02:
            raise RuntimeError(f"Vectorized MDH FK error too large vs piper-local: {fk_err:.4f} mm")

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
        model.configure_noise_scale(noise_scale)
    model.model.float()
    model.model.config.use_amp = False

    def predict_raw(im, q, seed):
        torch.manual_seed(int(seed))
        return model.predict(im.copy(), np.asarray(q[:3], dtype=np.float32).copy())

    t0 = time.monotonic()
    with fp32_runtime():
        # 1. Standard 1,032 dev anchors across 20 unchanged dev demos
        dev_preds, dev_gt, dev_pad, dev_layouts, dev_demos = [], [], [], [], []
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
        dev_preds = np.stack(dev_preds)
        dev_gt = np.stack(dev_gt)
        dev_pad = np.stack(dev_pad)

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
                first_j13_mae_deg=round(float(np.mean(demo_first_maes)), 4),
                chunk_j13_mae_deg=round(float(np.mean(demo_chunk_maes)), 4),
                per_joint_chunk_mae_deg=[
                    round(float(x), 4) for x in np.mean(demo_per_joint, axis=0)
                ],
            )

        d2 = np.degrees(np.diff(dev_preds, n=2, axis=1))
        dev_d2_rms_deg = round(float(np.sqrt(np.mean(d2**2))), 5)
        dev_fk = (
            fk_safety_summary(mdh_fk_tip_xyz_mm(dev_preds, mdh, wg), ~dev_pad)
            if mdh is not None
            else None
        )

        # 2. Final-segment withdrawal anchors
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
        w_preds, w_gt, w_states, w_pad = map(np.stack, (w_preds, w_gt, w_states, w_pad))
        k_check = 24
        valid_24 = ~w_pad[:, k_check]
        gt_d24 = np.degrees(w_gt[valid_24, k_check, :] - w_states[valid_24, :])
        pr_d24 = np.degrees(w_preds[valid_24, k_check, :] - w_states[valid_24, :])
        hum_norm = np.linalg.norm(gt_d24, axis=-1)
        pr_norm = np.linalg.norm(pr_d24, axis=-1)
        moving = hum_norm >= 2.0
        cos = (gt_d24[moving] * pr_d24[moving]).sum(-1) / (
            hum_norm[moving] * np.maximum(pr_norm[moving], 1e-6)
        )
        withdrawal_summary = dict(
            anchors=len(w_rows),
            moving_anchors=int(moving.sum()),
            chunk_j13_mae_deg=round(float(np.degrees(np.abs(w_preds - w_gt))[~w_pad].mean()), 4),
            half_s_direction_cos_median=round(float(np.median(cos)), 4) if len(cos) else None,
            half_s_positive_alignment_frac=round(float((cos > 0.5).mean()), 4)
            if len(cos)
            else None,
            half_s_magnitude_ratio_median=(
                round(float(np.median(pr_norm[moving] / hum_norm[moving])), 4) if len(cos) else None
            ),
        )

        # 3. Historical low/high failure diagnostics
        low_preds = np.stack(
            [predict_raw(im, q, 42 + n) for im, q, n in zip(low_im, low_q, low_seq)]
        )
        high_preds = np.stack(
            [predict_raw(im, q, 42 + n) for im, q, n in zip(high_im, high_q, high_seq)]
        )
        low_fk = (
            fk_safety_summary(mdh_fk_tip_xyz_mm(low_preds, mdh, wg)) if mdh is not None else None
        )
        high_fk = (
            fk_safety_summary(mdh_fk_tip_xyz_mm(high_preds, mdh, wg)) if mdh is not None else None
        )

        # 4. 2026-12-01 real-robot failure replay diagnostics
        replay_summary = None
        replay_preds = None
        if replay is not None:
            replay_preds = np.stack(
                [
                    predict_raw(im, q, 42 + i)
                    for i, (im, q) in enumerate(
                        zip(replay["images"], replay["states"], strict=True)
                    )
                ]
            )
            r_xyz = mdh_fk_tip_xyz_mm(replay_preds, mdh, wg)
            r_obs = replay["obs_xyz_mm"]
            r_tags = replay["tags"]
            replay_summary = {}
            for tag in sorted(set(r_tags.tolist())):
                m = r_tags == tag
                xyz = r_xyz[m]  # (K, 50, 3)
                obs = r_obs[m]  # (K, 3)
                z = xyz[:, :, 2]
                x = xyz[:, :, 0]
                y = xyz[:, :, 1]
                entry = dict(
                    frames=int(m.sum()),
                    z_min_mm=round(float(z.min()), 2),
                    z_p05_mm=round(float(np.percentile(z, 5)), 2),
                    lt_7mm_steps=int((z < 7.0).sum()),
                    lt_10mm_steps=int((z < 10.0).sum()),
                    x_max_mm=round(float(x.max()), 2),
                    end_z_median_mm=round(float(np.median(z[:, -1])), 2),
                    half_s_xy_disp_median_mm=round(
                        float(np.median(np.linalg.norm(xyz[:, 24, :2] - obs[:, :2], axis=-1))), 2
                    ),
                )
                if tag == "start01_crush":
                    # Check descending points (Z < 25mm) and crush box (435 <= X <= 448, -12 <= Y <= 8, Z < 25)
                    desc = z < 25.0
                    crush = (x >= 435.0) & (x <= 448.0) & (y >= -12.0) & (y <= 8.0) & (z < 25.0)
                    clear_front = (x >= 455.0) & (z < 30.0)
                    entry.update(
                        desc_steps=int(desc.sum()),
                        crush_box_steps=int(crush.sum()),
                        crush_box_frames=int(crush.any(axis=1).sum()),
                        clear_front_x455_frames=int(clear_front.any(axis=1).sum()),
                        desc_x_median_mm=round(float(np.median(x[desc])), 2)
                        if desc.any()
                        else None,
                        desc_y_median_mm=round(float(np.median(y[desc])), 2)
                        if desc.any()
                        else None,
                    )
                elif tag == "start02_fine_withdraw":
                    entry.update(
                        lifting_gt35mm_frames=int((z.max(axis=1) > 35.0).sum()),
                        max_z_median_mm=round(float(np.median(z.max(axis=1))), 2),
                    )
                replay_summary[tag] = entry

        # 4b. 2026-12-02 7mm rejection replay diagnostics
        rej_replay_summary = None
        if rej_replay_npz is not None and rej_replay_npz.exists() and mdh is not None:
            with np.load(rej_replay_npz, allow_pickle=False) as rjz:
                rj_imgs, rj_states, rj_labels = rjz["images"], rjz["states"], rjz["labels"]
            rj_preds = np.stack(
                [
                    predict_raw(im, q, 42 + i)
                    for i, (im, q) in enumerate(zip(rj_imgs, rj_states, strict=True))
                ]
            )
            rj_xyz = mdh_fk_tip_xyz_mm(rj_preds, mdh, wg)
            z20 = rj_xyz[:, :20, 2]
            is_s01 = np.array(["start-01" in str(lbl) for lbl in rj_labels])
            z_s01 = z20[is_s01]
            z_s03 = z20[~is_s01]
            rej_replay_summary = dict(
                all_z_min_mm=round(float(z20.min()), 2),
                all_lt_7mm_steps=int((z20 < 7.0).sum()),
                all_lt_10mm_steps=int((z20 < 10.0).sum()),
                s01_z_min_mm=round(float(z_s01.min()), 2),
                s01_z_median_mm=round(float(np.median(z_s01)), 2),
                s01_lt_7mm_steps=int((z_s01 < 7.0).sum()),
                s01_lt_10mm_steps=int((z_s01 < 10.0).sum()),
                s03_z_min_mm=round(float(z_s03.min()), 2) if z_s03.size else None,
                s03_lt_7mm_steps=int((z_s03 < 7.0).sum()) if z_s03.size else 0,
            )

        # 4c. 2026-12-03 near-G hover-stall replay diagnostics
        hover_replay_summary = None
        if hover_replay_npz is not None and hover_replay_npz.exists() and mdh is not None:
            with np.load(hover_replay_npz, allow_pickle=False) as hvz:
                hv_imgs, hv_states, hv_obs = hvz["images"], hvz["states"], hvz["obs_xyz_mm"]
            hv_preds = np.stack(
                [
                    predict_raw(im, q, 42 + i)
                    for i, (im, q) in enumerate(zip(hv_imgs, hv_states, strict=True))
                ]
            )
            hv_xyz = mdh_fk_tip_xyz_mm(hv_preds, mdh, wg)
            hz = hv_xyz[:, :, 2]  # (N, 50)
            frame_min = hz.min(axis=1)
            obs_z = hv_obs[:, 2]
            hover_replay_summary = dict(
                frames=int(len(hz)),
                lt_7mm_steps=int((hz < 7.0).sum()),
                z_min_mm=round(float(hz.min()), 2),
                min_z_median_mm=round(float(np.median(frame_min)), 2),
                end_z_median_mm=round(float(np.median(hz[:, -1])), 2),
                delta_z_min_median_mm=round(float(np.median(frame_min - obs_z)), 2),
                descend_lt22_frames=int((frame_min < 22.0).sum()),
                descend_lt20_frames=int((frame_min < 20.0).sum()),
            )

        # 5. Export 20-sample eager strict FP32 reference.npz
        firsts, seconds, projected = [], [], []
        if export_reference:
            if kind != "act":
                model.configure_rtc(True, num_steps=num_steps, guidance="native_joint6")
            for i, (im, q) in enumerate(zip(ref["images"], ref["states"], strict=True)):
                q3 = np.asarray(q[:3], dtype=np.float32)
                if kind == "act":
                    first, second = act_reference_outputs(model, im, q3)
                else:
                    torch.manual_seed(int(ref["seeds"][i]))
                    fp = model.predict_chunk(im.copy(), q3.copy(), gripper_lower_bound="zero")
                    prefix = model.encode_execution_actions(
                        fp.execution_actions[rtc_stride:], anchor_state=q3
                    )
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

    if export_reference:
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

    summary = dict(
        status="complete",
        kind=kind,
        step=step,
        checkpoint=str(cp),
        action_dim=axes,
        num_steps=num_steps if kind != "act" else None,
        noise_scale=noise_scale if kind != "act" else None,
        rtc_stride=rtc_stride if kind != "act" else None,
        rtc_delay=rtc_delay if kind != "act" else None,
        act_n_steps=act_n_steps if kind == "act" else None,
        act_te=act_te if kind == "act" else None,
        metrics_by_start=metrics_by_start,
        mean_chunk_j13_mae_deg=round(
            float(np.mean([v["chunk_j13_mae_deg"] for v in metrics_by_start.values()])), 4
        ),
        mean_first_j13_mae_deg=round(
            float(np.mean([v["first_j13_mae_deg"] for v in metrics_by_start.values()])), 4
        ),
        dev_d2_rms_deg=dev_d2_rms_deg,
        dev_fk=dev_fk,
        withdrawal=withdrawal_summary,
        low_fk=low_fk,
        high_fk=high_fk,
        real_replay_20261201=replay_summary,
        rej_replay_20261202=rej_replay_summary,
        hover_replay_20261203=hover_replay_summary,
        wall_seconds=round(time.monotonic() - t0, 2),
        device=torch.cuda.get_device_name(),
        reference_counts=dict(Counter(ref["start_ids"].tolist())) if export_reference else None,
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
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--replay-npz", type=Path, default=None)
    p.add_argument("--rej-replay-npz", type=Path, default=None)
    p.add_argument("--hover-replay-npz", type=Path, default=None)
    p.add_argument("--num-steps", type=int, default=5)
    p.add_argument("--noise-scale", type=float, default=0.0)
    p.add_argument("--rtc-stride", type=int, default=10)
    p.add_argument("--rtc-delay", type=int, default=7)
    p.add_argument("--act-n-steps", type=int, default=1)
    p.add_argument("--act-te", type=str, default="-0.03")
    p.add_argument("--no-reference", action="store_true")
    a = p.parse_args()
    te_val = None if a.act_te.lower() == "none" else float(a.act_te)
    evaluate_checkpoint(
        a.spec,
        a.kind,
        a.step,
        a.output,
        checkpoint_override=a.checkpoint,
        replay_npz=a.replay_npz,
        rej_replay_npz=a.rej_replay_npz,
        hover_replay_npz=a.hover_replay_npz,
        num_steps=a.num_steps,
        noise_scale=a.noise_scale,
        rtc_stride=a.rtc_stride,
        rtc_delay=a.rtc_delay,
        act_n_steps=a.act_n_steps,
        act_te=te_val,
        export_reference=not a.no_reference,
    )
