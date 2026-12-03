"""Build Push-T P1-A3 exact MDH-IK smooth action Z-floor specs (witness + 3-GPU parallel SmolVLA runs)."""

import argparse
import copy
import json
from pathlib import Path


def build_p1a3_specs(stage_root: Path, runs_root: Path, training_commit: str):
    specs_dir = stage_root / "specs"
    base_smol = json.loads((specs_dir / "full-smolvla-p1a-all30.json").read_text())
    p1a_6k_cp = str(
        Path(base_smol["output_dir"]) / "checkpoints/006000/pretrained_model"
    )
    geom_npz = str(stage_root / "real-replay-20261201.npz")

    def make_smol(
        run_id: str,
        arm: str,
        *,
        floor_mm: float,
        softness_mm: float,
        warm_start_from: str,
        max_steps: int,
        lr: float,
        vision_lr: float,
        decay_lr: float,
        warmup_steps: int,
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
        sp["data_version"] = f"pusht-p1a3-20261203-{arm}"
        sp["warm_start_from"] = warm_start_from
        sp["source_checkpoint"] = warm_start_from
        # Preserve P1-A proven 35% recovery cell share, 0% deleted states, 0% skim downweight
        sp["clean_tail_sampling"] = {
            **base_smol["clean_tail_sampling"],
            "boost_cell_fraction": 0.35,
        }
        sp.pop("z_hygiene", None)
        sp["action_z_floor"] = dict(
            enable=True,
            geometry_npz=geom_npz,
            floor_mm=floor_mm,
            softness_mm=softness_mm,
            min_lift_mm=0.05,
        )
        sp["optimization"] = {
            **base_smol["optimization"],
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
    p0b_30k_cp = base_smol["warm_start_from"]
    out = {
        "witness-smolvla-p1a3-ikfloor135.json": make_smol(
            "witness-smolvla-p1a3-ikfloor135",
            "p1a3_ikfloor135_r35",
            floor_mm=13.5,
            softness_mm=1.5,
            warm_start_from=p0b_30k_cp,
            max_steps=4,
            lr=3e-5,
            vision_lr=3e-6,
            decay_lr=3e-6,
            warmup_steps=1,
            witness=True,
            root_parent=w_root,
        ),
        "full-smolvla-p1a3-ikfloor135-r35.json": make_smol(
            "smolvla-p1a3-ikfloor135-r35-6k-20261203-seed42",
            "p1a3_ikfloor135_r35",
            floor_mm=13.5,
            softness_mm=1.5,
            warm_start_from=p0b_30k_cp,
            max_steps=6000,
            lr=3e-5,
            vision_lr=3e-6,
            decay_lr=3e-6,
            warmup_steps=300,
            witness=False,
            root_parent=runs_root,
        ),
        "full-smolvla-p1a3-ikfloor145-r35.json": make_smol(
            "smolvla-p1a3-ikfloor145-r35-6k-20261203-seed42",
            "p1a3_ikfloor145_r35",
            floor_mm=14.5,
            softness_mm=1.5,
            warm_start_from=p0b_30k_cp,
            max_steps=6000,
            lr=3e-5,
            vision_lr=3e-6,
            decay_lr=3e-6,
            warmup_steps=300,
            witness=False,
            root_parent=runs_root,
        ),
        "full-smolvla-p1a3-ikfloor135-from-p1a6k.json": make_smol(
            "smolvla-p1a3-ikfloor135-from-p1a6k-4k-20261203-seed42",
            "p1a3_ikfloor135_from_p1a6k",
            floor_mm=13.5,
            softness_mm=1.5,
            warm_start_from=p1a_6k_cp,
            max_steps=4000,
            lr=1.5e-5,
            vision_lr=1.5e-6,
            decay_lr=2e-6,
            warmup_steps=200,
            witness=False,
            root_parent=runs_root,
        ),
    }
    for name, doc in out.items():
        (specs_dir / name).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        print(
            f"Wrote {name}: max_steps={doc['budget']['max_steps']}, "
            f"floor={doc['action_z_floor']['floor_mm']}mm, "
            f"lr={doc['optimization']['learning_rate']}, "
            f"warm_start={Path(doc['warm_start_from']).parent.parent.parent.parent.name}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage-root", type=Path, default=Path("/workspace/piper/staging/csm/pusht-p1a-20261201"))
    p.add_argument("--runs-root", type=Path, default=Path("/workspace/piper/runs/csm"))
    p.add_argument("--training-commit", type=str, required=True)
    a = p.parse_args()
    build_p1a3_specs(a.stage_root, a.runs_root, a.training_commit)
