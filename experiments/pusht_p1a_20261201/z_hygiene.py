"""Exact MDH FK low-Z dive filtering (preserving upward lifts) and flat-skim reweighting."""

import json
from pathlib import Path
import numpy as np


FIXED_WRIST_A = np.array([-0.037943, 0.590427, 0.029880], dtype=np.float64)


def mdh_fk_tip_xyz_mm(q_rad: np.ndarray, mdh: np.ndarray, wg: dict, fixed_wrist=FIXED_WRIST_A) -> np.ndarray:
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


def compute_z_hygiene_multipliers(raw, z_cfg: dict | None):
    """Build per-frame nonnegative multipliers for low-Z dive filtering & flat-skim downweighting."""
    if not z_cfg or not z_cfg.get("enable", True):
        return None, None

    geom_path = Path(z_cfg["geometry_npz"]).resolve(strict=True)
    with np.load(geom_path, allow_pickle=False) as z:
        mdh = z["mdh"]
        wg = json.loads(str(z["workspace_geometry_json"]))
        if "states" in z and "obs_xyz_mm" in z:
            err = float(np.abs(mdh_fk_tip_xyz_mm(z["states"], mdh, wg) - z["obs_xyz_mm"]).max())
            if err > 0.02:
                raise RuntimeError(f"MDH FK geometry verification failed: max err {err:.4f} mm")

    min_chunk_z = float(z_cfg.get("min_chunk_z_mm", 13.5))
    lift_target_z = float(z_cfg.get("lift_target_z_mm", 14.0))
    lift_delta = float(z_cfg.get("lift_delta_mm", 2.0))
    lift_horizon = int(z_cfg.get("lift_horizon", 25))
    lift_dip_tol = float(z_cfg.get("lift_dip_tol_mm", 0.5))
    lift_boost = float(z_cfg.get("lift_boost", 1.5))
    chunk_horizon = int(z_cfg.get("chunk_horizon", 50))

    skim_sessions = set(z_cfg.get("skim_sessions") or [])
    skim_lo, skim_hi = [float(x) for x in z_cfg.get("skim_z_range_mm", [24.0, 35.0])]
    skim_flat_delta = float(z_cfg.get("skim_flat_delta_mm", 4.0))
    skim_horizon = int(z_cfg.get("skim_horizon", 15))
    skim_weight = float(z_cfg.get("skim_weight", 1.0))

    st_z = mdh_fk_tip_xyz_mm(raw.states[:, :3], mdh, wg)[:, 2]
    ac_z = mdh_fk_tip_xyz_mm(raw.actions[:, :3], mdh, wg)[:, 2]
    mult = np.ones(len(raw), dtype=np.float64)

    dropped_low = 0
    rescued_lift = 0
    skim_downweighted = 0
    for start, end, prov in zip(raw.starts, raw.ends, raw.lineage, strict=True):
        is_skim_sess = prov["source_session"] in skim_sessions
        for i in range(start, end):
            hi = min(end, i + chunk_horizon)
            fut_min = float(ac_z[i:hi].min())
            if fut_min < min_chunk_z:
                check_idx = min(end - 1, i + lift_horizon)
                rising = (ac_z[check_idx] >= max(lift_target_z, st_z[i] + lift_delta)) and (
                    fut_min >= st_z[i] - lift_dip_tol
                )
                if rising:
                    mult[i] = lift_boost
                    rescued_lift += 1
                else:
                    mult[i] = 0.0
                    dropped_low += 1
            elif is_skim_sess and skim_weight < 1.0:
                check_idx = min(end - 1, i + skim_horizon)
                if skim_lo <= st_z[i] <= skim_hi and abs(ac_z[check_idx] - st_z[i]) < skim_flat_delta:
                    mult[i] = skim_weight
                    skim_downweighted += 1

    summary = dict(
        min_chunk_z_mm=min_chunk_z,
        lift_target_z_mm=lift_target_z,
        lift_delta_mm=lift_delta,
        lift_boost=lift_boost,
        skim_sessions=sorted(skim_sessions),
        skim_z_range_mm=[skim_lo, skim_hi],
        skim_weight=skim_weight,
        total_frames=len(raw),
        dropped_low_frames=dropped_low,
        rescued_lift_frames=rescued_lift,
        skim_downweighted_frames=skim_downweighted,
        kept_nonzero_frames=int((mult > 0).sum()),
    )
    return mult, summary


def apply_action_z_floor(raw, floor_cfg: dict | None):
    """Smoothly lift low-Z training action targets via exact 3x3 MDH IK while preserving (X, Y) and all states."""
    if not floor_cfg or not floor_cfg.get("enable", True):
        return None

    geom_path = Path(floor_cfg["geometry_npz"]).resolve(strict=True)
    with np.load(geom_path, allow_pickle=False) as z:
        mdh = z["mdh"]
        wg = json.loads(str(z["workspace_geometry_json"]))
        if "states" in z and "obs_xyz_mm" in z:
            err = float(np.abs(mdh_fk_tip_xyz_mm(z["states"], mdh, wg) - z["obs_xyz_mm"]).max())
            if err > 0.02:
                raise RuntimeError(f"MDH FK geometry verification failed: max err {err:.4f} mm")

    floor_mm = float(floor_cfg["floor_mm"])
    softness_mm = float(floor_cfg.get("softness_mm", 1.5))
    min_lift_mm = float(floor_cfg.get("min_lift_mm", 0.05))
    if softness_mm <= 0.0:
        raise ValueError(f"softness_mm must be positive, got {softness_mm}")

    q_act = raw.actions[:, :3].astype(np.float64)
    xyz_act = mdh_fk_tip_xyz_mm(q_act, mdh, wg)
    z_orig = xyz_act[:, 2]
    x_scaled = (floor_mm - z_orig) / softness_mm
    sp = np.where(x_scaled > 30.0, x_scaled, np.log1p(np.exp(np.clip(x_scaled, -50.0, 30.0))))
    z_tgt = z_orig + softness_mm * sp
    mask = (z_tgt - z_orig) > min_lift_mm

    q_new = q_act.copy()
    max_ik_err = 0.0
    if mask.any():
        q_sub = q_act[mask].copy()
        tgt_xyz = xyz_act[mask].copy()
        tgt_xyz[:, 2] = z_tgt[mask]
        eps = 1e-5
        for _ in range(6):
            cur = mdh_fk_tip_xyz_mm(q_sub, mdh, wg)
            err_xyz = tgt_xyz - cur
            max_ik_err = float(np.abs(err_xyz).max())
            if max_ik_err < 1e-5:
                break
            jac = np.empty((len(q_sub), 3, 3), dtype=np.float64)
            for j in range(3):
                qp = q_sub.copy()
                qp[:, j] += eps
                jac[:, :, j] = (mdh_fk_tip_xyz_mm(qp, mdh, wg) - cur) / eps
            q_sub += np.linalg.solve(jac, err_xyz[..., None])[..., 0]
        cur = mdh_fk_tip_xyz_mm(q_sub, mdh, wg)
        max_ik_err = float(np.abs(tgt_xyz - cur).max())
        if max_ik_err > 1e-3:
            raise RuntimeError(f"MDH IK action Z-floor failed to converge: max_err={max_ik_err:.6f} mm")
        q_new[mask] = q_sub

    # Fail-fast Piper standard J1-J3 joint bounds check
    bounds = [(-2.618, 2.618), (0.0, 3.14159), (-2.967, 0.0)]
    for j, (lo, hi) in enumerate(bounds):
        if float(q_new[:, j].min()) < lo or float(q_new[:, j].max()) > hi:
            raise RuntimeError(
                f"Lifted joint_{j+1} out of bounds [{lo}, {hi}]: "
                f"[{float(q_new[:, j].min()):.4f}, {float(q_new[:, j].max()):.4f}]"
            )

    raw.actions[:, :3] = q_new.astype(np.float32)
    z_after = mdh_fk_tip_xyz_mm(raw.actions[:, :3], mdh, wg)[:, 2]
    dq_deg = np.degrees(np.abs(q_new - q_act))
    return dict(
        floor_mm=floor_mm,
        softness_mm=softness_mm,
        total_frames=int(len(z_orig)),
        lifted_frames=int(mask.sum()),
        z_orig_min_mm=round(float(z_orig.min()), 3),
        z_new_min_mm=round(float(z_after.min()), 3),
        max_ik_err_mm=round(max_ik_err, 6),
        max_dq_deg=[round(float(dq_deg[:, j].max()), 4) for j in range(3)],
    )


def reproject_sessions_to_a_wrist(raw, reproj_cfg: dict | None):
    """Reproject recorded 6-DOF (states, actions) of offset-wrist sessions onto exact FIXED_WRIST_A tip XYZ."""
    if not reproj_cfg or not reproj_cfg.get("enable", True):
        return None
    import pandas as pd

    sessions = set(reproj_cfg.get("sessions") or [])
    if not sessions:
        return None

    geom_path = Path(reproj_cfg["geometry_npz"]).resolve(strict=True)
    with np.load(geom_path, allow_pickle=False) as z:
        mdh = z["mdh"]
        wg = json.loads(str(z["workspace_geometry_json"]))
        if "states" in z and "obs_xyz_mm" in z:
            err = float(np.abs(mdh_fk_tip_xyz_mm(z["states"], mdh, wg) - z["obs_xyz_mm"]).max())
            if err > 0.02:
                raise RuntimeError(f"MDH FK geometry verification failed: max err {err:.4f} mm")

    target_mask = np.zeros(len(raw), dtype=bool)
    for s, e, prov in zip(raw.starts, raw.ends, raw.lineage, strict=True):
        if prov["source_session"] in sessions:
            target_mask[s:e] = True
    n_target = int(target_mask.sum())
    if n_target == 0:
        raise RuntimeError(f"reproject_sessions_to_a_wrist matched 0 frames for sessions {sorted(sessions)}")

    def solve_ik_3x3(q3_init: np.ndarray, target_xyz: np.ndarray):
        q_sub = q3_init.astype(np.float64).copy()
        eps = 1e-5
        max_err = 0.0
        for _ in range(8):
            cur = mdh_fk_tip_xyz_mm(q_sub, mdh, wg)
            err_xyz = target_xyz - cur
            max_err = float(np.abs(err_xyz).max())
            if max_err < 1e-5:
                break
            jac = np.empty((len(q_sub), 3, 3), dtype=np.float64)
            for j in range(3):
                qp = q_sub.copy()
                qp[:, j] += eps
                jac[:, :, j] = (mdh_fk_tip_xyz_mm(qp, mdh, wg) - cur) / eps
            q_sub += np.linalg.solve(jac, err_xyz[..., None])[..., 0]
        max_err = float(np.abs(target_xyz - mdh_fk_tip_xyz_mm(q_sub, mdh, wg)).max())
        if max_err > 1e-3:
            raise RuntimeError(f"A-wrist IK reprojection failed to converge: max_err={max_err:.6f} mm")
        bounds = [(-2.618, 2.618), (0.0, 3.14159), (-2.967, 0.0)]
        for j, (lo, hi) in enumerate(bounds):
            if float(q_sub[:, j].min()) < lo or float(q_sub[:, j].max()) > hi:
                raise RuntimeError(
                    f"Reprojected joint_{j+1} out of bounds [{lo}, {hi}]: "
                    f"[{float(q_sub[:, j].min()):.4f}, {float(q_sub[:, j].max()):.4f}]"
                )
        return q_sub, max_err

    max_st_err, max_ac_err = 0.0, 0.0
    max_dq_st = np.zeros(3, dtype=np.float64)
    part_start = 0
    reprojected_count = 0
    for (base, ids), part_end in zip(raw.parts, raw.part_ends, strict=True):
        local_mask = target_mask[part_start:part_end]
        if local_mask.any():
            root = Path(base.root)
            table = pd.concat(
                [
                    pd.read_parquet(path, columns=["index", "observation.state", "action"])
                    for path in sorted((root / "data").rglob("*.parquet"))
                ],
                ignore_index=True,
            ).sort_values("index")
            sel_ids = ids[local_mask]
            q6_st = np.stack(table["observation.state"])[sel_ids, :6].astype(np.float64)
            q6_ac = np.stack(table["action"])[sel_ids, :6].astype(np.float64)
            xyz_st = mdh_fk_tip_xyz_mm(q6_st, mdh, wg)
            xyz_ac = mdh_fk_tip_xyz_mm(q6_ac, mdh, wg)
            q3_st_new, err_st = solve_ik_3x3(q6_st[:, :3], xyz_st)
            q3_ac_new, err_ac = solve_ik_3x3(q6_ac[:, :3], xyz_ac)
            max_st_err = max(max_st_err, err_st)
            max_ac_err = max(max_ac_err, err_ac)
            max_dq_st = np.maximum(max_dq_st, np.degrees(np.abs(q3_st_new - q6_st[:, :3])).max(axis=0))
            global_idx = np.arange(part_start, part_end)[local_mask]
            raw.states[global_idx, :3] = q3_st_new.astype(np.float32)
            raw.actions[global_idx, :3] = q3_ac_new.astype(np.float32)
            reprojected_count += int(local_mask.sum())
        part_start = part_end

    if reprojected_count != n_target:
        raise RuntimeError(f"Reprojected {reprojected_count} != matched {n_target}")

    return dict(
        sessions=sorted(sessions),
        reprojected_frames=reprojected_count,
        max_state_ik_err_mm=round(max_st_err, 6),
        max_action_ik_err_mm=round(max_ac_err, 6),
        max_state_dq_deg=[round(float(x), 3) for x in max_dq_st],
    )
