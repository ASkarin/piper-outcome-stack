"""Build Push-T P1-B2 specs on clean native A-wrist data (base163 65% + new30 35%, 0% state deletion, 13.5mm IK floor):
- Cure upward hover-bias by removing 2.5x final-withdrawal inflation (2.5 -> 1.0),
- Upweight 3,422 native hover-to-push descent anchors and gently downweight new30 flat-skims (never 0),
- Compare pure reweight vs smooth C-infinity MDH-IK lowering of new30's 26.2mm pushing band (-4.0mm / -5.5mm).
"""

import argparse
import copy
import json
from pathlib import Path


def build_p1b2_specs(stage_root: Path, runs_root: Path, training_commit: str):
    specs_dir = stage_root / "specs"
    p1a3_spec = json.loads((specs_dir / "full-smolvla-p1a3-ikfloor135-from-p1a6k.json").read_text())
    p1a3_4k_cp = str(Path(p1a3_spec["output_dir"]) / "checkpoints/004000/pretrained_model")
    new30_sessions = list(p1a3_spec["clean_tail_sampling"]["boost_sessions"])
    geom_npz = str(stage_root / "real-replay-20261201.npz")

    def make_p1b2_smol(
        run_id: str,
        arm: str,
        *,
        final_withdrawal_boost: float,
        descent_boost: float,
        skim_weight: float,
        bump_delta_mm: float | None,
        bump_center_mm: float = 26.0,
        bump_sigma_mm: float = 4.5,
        max_steps: int,
        lr: float,
        vision_lr: float,
        decay_lr: float,
        warmup_steps: int,
        witness: bool,
        root_parent: Path,
    ):
        sp = copy.deepcopy(p1a3_spec)
        sp["run_id"] = run_id
        sp["arm"] = arm
        sp["run_root"] = str(root_parent / run_id)
        sp["output_dir"] = str(root_parent / run_id / "checkpoints-output")
        sp["witness"] = witness
        sp["training_commit"] = training_commit
        sp["data_version"] = f"pusht-p1b2-20261204-{arm}"
        sp["warm_start_from"] = p1a3_4k_cp
        sp["source_checkpoint"] = p1a3_4k_cp
        sp["frozen_processors_from"] = p1a3_4k_cp
        sp["clean_tail_sampling"] = {
            **p1a3_spec["clean_tail_sampling"],
            "final_withdrawal_boost": final_withdrawal_boost,
        }
        sp.pop("z_hygiene", None)
        sp.pop("reproject_to_a_wrist", None)
        sp["hover_descent_reweight"] = dict(
            enable=True,
            geometry_npz=geom_npz,
            descent_obs_z_range_mm=[24.0, 45.0],
            descent_target_z_min_mm=20.0,
            descent_min_drop_mm=4.0,
            descent_boost=descent_boost,
            chunk_horizon=50,
            skim_sessions=new30_sessions,
            skim_obs_z_range_mm=[24.0, 34.0],
            skim_max_abs_dz_mm=4.0,
            skim_min_fut_z_mm=22.0,
            skim_weight=skim_weight,
        )
        if bump_delta_mm is not None:
            sp["action_z_bump"] = dict(
                enable=True,
                geometry_npz=geom_npz,
                sessions=new30_sessions,
                delta_mm=bump_delta_mm,
                center_mm=bump_center_mm,
                sigma_mm=bump_sigma_mm,
                min_abs_shift_mm=0.05,
            )
        else:
            sp.pop("action_z_bump", None)
        sp["action_z_floor"] = dict(
            enable=True,
            geometry_npz=geom_npz,
            floor_mm=13.5,
            softness_mm=1.5,
            min_lift_mm=0.05,
        )
        sp["optimization"] = {
            **p1a3_spec["optimization"],
            "learning_rate": lr,
            "vision_lr": vision_lr,
            "decay_lr": decay_lr,
            "warmup_steps": 1 if witness else warmup_steps,
        }
        sp["budget"] = dict(
            max_steps=4 if witness else max_steps,
            max_wallclock_seconds=600 if witness else 14400,
            save_interval_steps=4 if witness else 2000,
            eval_interval_steps=4 if witness else 2000,
        )
        return sp

    w_root = stage_root / "witness-runs"
    out = {
        "witness-smolvla-p1b2.json": make_p1b2_smol(
            "witness-smolvla-p1b2",
            "p1b2_reweight_zlow40",
            final_withdrawal_boost=1.0,
            descent_boost=4.0,
            skim_weight=0.4,
            bump_delta_mm=-4.0,
            bump_center_mm=26.0,
            bump_sigma_mm=4.5,
            max_steps=4,
            lr=1.5e-5,
            vision_lr=1.5e-6,
            decay_lr=2e-6,
            warmup_steps=1,
            witness=True,
            root_parent=w_root,
        ),
        "full-smolvla-p1b2-reweight-only.json": make_p1b2_smol(
            "smolvla-p1b2-reweight-only-4k-20261204-seed42",
            "p1b2_reweight_only",
            final_withdrawal_boost=1.0,
            descent_boost=4.0,
            skim_weight=0.4,
            bump_delta_mm=None,
            max_steps=4000,
            lr=1.5e-5,
            vision_lr=1.5e-6,
            decay_lr=2e-6,
            warmup_steps=200,
            witness=False,
            root_parent=runs_root,
        ),
        "full-smolvla-p1b2-reweight-zlow40.json": make_p1b2_smol(
            "smolvla-p1b2-reweight-zlow40-4k-20261204-seed42",
            "p1b2_reweight_zlow40",
            final_withdrawal_boost=1.0,
            descent_boost=4.0,
            skim_weight=0.4,
            bump_delta_mm=-4.0,
            bump_center_mm=26.0,
            bump_sigma_mm=4.5,
            max_steps=4000,
            lr=1.5e-5,
            vision_lr=1.5e-6,
            decay_lr=2e-6,
            warmup_steps=200,
            witness=False,
            root_parent=runs_root,
        ),
        "full-smolvla-p1b2-reweight-zlow55.json": make_p1b2_smol(
            "smolvla-p1b2-reweight-zlow55-4k-20261204-seed42",
            "p1b2_reweight_zlow55",
            final_withdrawal_boost=1.0,
            descent_boost=6.0,
            skim_weight=0.3,
            bump_delta_mm=-5.5,
            bump_center_mm=26.5,
            bump_sigma_mm=4.5,
            max_steps=4000,
            lr=2.0e-5,
            vision_lr=2.0e-6,
            decay_lr=2e-6,
            warmup_steps=200,
            witness=False,
            root_parent=runs_root,
        ),
    }
    for name, doc in out.items():
        (specs_dir / name).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        bump = doc.get("action_z_bump")
        print(
            f"Wrote {name}: demos={doc['demonstrations']['train']}, "
            f"frames={doc['expected_train_frames']}, steps={doc['budget']['max_steps']}, "
            f"wd_boost={doc['clean_tail_sampling']['final_withdrawal_boost']}, "
            f"desc_boost={doc['hover_descent_reweight']['descent_boost']}, "
            f"skim_w={doc['hover_descent_reweight']['skim_weight']}, "
            f"z_bump={bump['delta_mm'] if bump else None}mm"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage-root", type=Path, default=Path("/workspace/piper/staging/csm/pusht-p1a-20261201")
    )
    p.add_argument("--runs-root", type=Path, default=Path("/workspace/piper/runs/csm"))
    p.add_argument("--training-commit", type=str, required=True)
    a = p.parse_args()
    build_p1b2_specs(a.stage_root, a.runs_root, a.training_commit)
