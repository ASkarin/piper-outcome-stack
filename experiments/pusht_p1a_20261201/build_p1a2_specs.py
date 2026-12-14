"""Build Push-T P1-A2 z-hygiene warm-start fine-tuning specs (witness + 3-GPU parallel runs)."""

import argparse
import copy
import json
from pathlib import Path


def build_p1a2_specs(stage_root: Path, runs_root: Path, training_commit: str):
    specs_dir = stage_root / "specs"
    base_smol = json.loads((specs_dir / "full-smolvla-p1a-all30.json").read_text())
    base_act = json.loads((specs_dir / "full-act-p1a-all30.json").read_text())
    geom_npz = str(stage_root / "real-replay-20261201.npz")
    rec_sessions = base_smol["clean_tail_sampling"]["boost_sessions"]

    def make_z_cfg(*, skim_weight: float):
        return dict(
            enable=True,
            geometry_npz=geom_npz,
            min_chunk_z_mm=13.5,
            lift_target_z_mm=14.0,
            lift_delta_mm=2.0,
            lift_horizon=25,
            lift_dip_tol_mm=0.5,
            lift_boost=1.5,
            chunk_horizon=50,
            skim_sessions=rec_sessions,
            skim_z_range_mm=[24.0, 35.0],
            skim_flat_delta_mm=4.0,
            skim_horizon=15,
            skim_weight=skim_weight,
        )

    def make_smol(
        run_id: str,
        arm: str,
        boost_frac: float,
        skim_weight: float,
        *,
        witness: bool,
        root_parent: Path,
    ):
        sp = copy.deepcopy(base_smol)
        sp["run_id"] = run_id
        sp["arm"] = arm
        sp["run_root"] = str(root_parent / run_id)
        sp["output_dir"] = str(root_parent / run_id / "checkpoints-output")
        sp["witness"] = witness
        sp["training_commit"] = training_commit
        sp["data_version"] = f"pusht-p1a2-20261203-{arm}"
        sp["clean_tail_sampling"] = {
            **base_smol["clean_tail_sampling"],
            "boost_cell_fraction": boost_frac,
        }
        sp["z_hygiene"] = make_z_cfg(skim_weight=skim_weight)
        sp["optimization"] = {
            **base_smol["optimization"],
            "learning_rate": 3e-5,
            "vision_lr": 3e-6,
            "decay_lr": 3e-6,
            "warmup_steps": 1 if witness else 300,
        }
        sp["budget"] = dict(
            max_steps=4 if witness else 6000,
            max_wallclock_seconds=600 if witness else 14400,
            save_interval_steps=4 if witness else 2000,
            eval_interval_steps=4 if witness else 2000,
        )
        return sp

    def make_act(
        run_id: str, boost_frac: float, skim_weight: float, *, witness: bool, root_parent: Path
    ):
        sp = copy.deepcopy(base_act)
        sp["run_id"] = run_id
        sp["run_root"] = str(root_parent / run_id)
        sp["output_dir"] = str(root_parent / run_id / "checkpoints-output")
        sp["witness"] = witness
        sp["training_commit"] = training_commit
        sp["data_version"] = "pusht-p1a2-20261203-act-z135-r15"
        sp["clean_tail_sampling"] = {
            **base_act["clean_tail_sampling"],
            "boost_cell_fraction": boost_frac,
        }
        sp["z_hygiene"] = make_z_cfg(skim_weight=skim_weight)
        sp["budget"] = dict(
            max_steps=4 if witness else 6000,
            max_wallclock_seconds=600 if witness else 7200,
            save_interval_steps=4 if witness else 2000,
            eval_interval_steps=4 if witness else 2000,
        )
        return sp

    w_root = stage_root / "witness-runs"
    out = {
        "witness-smolvla-p1a2-z135.json": make_smol(
            "witness-smolvla-p1a2-z135",
            "p1a2_z135_r25",
            0.25,
            0.5,
            witness=True,
            root_parent=w_root,
        ),
        "full-smolvla-p1a2-z135-r25-skim05.json": make_smol(
            "smolvla-p1a2-z135-r25-skim05-6k-20261203-seed42",
            "p1a2_z135_r25_skim05",
            0.25,
            0.5,
            witness=False,
            root_parent=runs_root,
        ),
        "full-smolvla-p1a2-z135-r20.json": make_smol(
            "smolvla-p1a2-z135-r20-6k-20261203-seed42",
            "p1a2_z135_r20",
            0.20,
            1.0,
            witness=False,
            root_parent=runs_root,
        ),
        "full-act-p1a2-z135-r15-skim03.json": make_act(
            "act-p1a2-z135-r15-skim03-6k-20261203-seed42",
            0.15,
            0.3,
            witness=False,
            root_parent=runs_root,
        ),
    }
    for name, doc in out.items():
        (specs_dir / name).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        print(
            f"Wrote {name}: max_steps={doc['budget']['max_steps']}, "
            f"boost_frac={doc['clean_tail_sampling']['boost_cell_fraction']}, "
            f"skim_w={doc['z_hygiene']['skim_weight']}, minZ={doc['z_hygiene']['min_chunk_z_mm']}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage-root", type=Path, default=Path("/workspace/piper/staging/csm/pusht-p1a-20261201")
    )
    p.add_argument("--runs-root", type=Path, default=Path("/workspace/piper/runs/csm"))
    p.add_argument("--training-commit", type=str, required=True)
    a = p.parse_args()
    build_p1a2_specs(a.stage_root, a.runs_root, a.training_commit)
