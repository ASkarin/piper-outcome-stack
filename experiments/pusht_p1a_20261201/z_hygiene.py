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
