"""Build Push-T P1-B specs combining base163 + new30 + P1-B (18 near-G hover-descent demos) with A-wrist IK reprojection and 13.0mm smooth action Z-floor."""

import argparse
import copy
import json
from pathlib import Path

from build_p1a_specs import load_new_source, manifest_sha256


def build_p1b_specs(
    stage_root: Path, p1b_dataset_root: Path, runs_root: Path, training_commit: str
):
    specs_dir = stage_root / "specs"
    base_p1a = json.loads((specs_dir / "full-smolvla-p1a-all30.json").read_text())
    p1a3_spec = json.loads((specs_dir / "full-smolvla-p1a3-ikfloor135-from-p1a6k.json").read_text())
    p1a3_4k_cp = str(Path(p1a3_spec["output_dir"]) / "checkpoints/004000/pretrained_model")
    p0b_30k_cp = base_p1a["warm_start_from"]
    new30_sessions = list(base_p1a["clean_tail_sampling"]["boost_sessions"])
    geom_npz = str(stage_root / "real-replay-20261201.npz")
    task_text = base_p1a["input_contract"]["tasks"][0]

    p1b_src, p1b_sessions, p1b_demos, p1b_segs, p1b_frames = load_new_source(
        p1b_dataset_root, task_text, max_source_episode=None
    )
    print(
        f"Loaded P1-B dataset: sessions={p1b_sessions}, demos={p1b_demos}, "
        f"segs={p1b_segs}, frames={p1b_frames}"
    )

    def make_p1b_smol(
        run_id: str,
        arm: str,
        *,
        warm_start_from: str,
        p1b_frac: float,
        new30_frac: float,
        floor_mm: float,
        softness_mm: float,
        max_steps: int,
        lr: float,
        vision_lr: float,
        decay_lr: float,
        warmup_steps: int,
        witness: bool,
        root_parent: Path,
    ):
        sp = copy.deepcopy(base_p1a)
        sp["run_id"] = run_id
        sp["arm"] = arm
        sp["run_root"] = str(root_parent / run_id)
        sp["output_dir"] = str(root_parent / run_id / "checkpoints-output")
        sp["witness"] = witness
        sp["training_commit"] = training_commit
        sp["data_version"] = f"pusht-p1b-20261203-{arm}"
        sp["warm_start_from"] = warm_start_from
        sp["source_checkpoint"] = warm_start_from
        sp["frozen_processors_from"] = warm_start_from
        sp["train_sources"] = [*base_p1a["train_sources"], p1b_src]
        sp["expected_train_frames"] = base_p1a["expected_train_frames"] + p1b_frames
        sp["expected_train_episodes"] = base_p1a["expected_train_episodes"] + p1b_segs
        sp["demonstrations"] = dict(
            train=base_p1a["demonstrations"]["train"] + p1b_demos,
            development=base_p1a["demonstrations"]["development"],
            task_layout_cells=3,
        )
        sp["data_manifest_sha256"] = manifest_sha256(sp["train_sources"], sp["development_sources"])
        tail = {
            k: v
            for k, v in base_p1a["clean_tail_sampling"].items()
            if k not in ("boost_sessions", "boost_cell_fraction")
        }
        tail["session_group_fractions"] = [
            dict(name="p1b_near_g", sessions=p1b_sessions, fraction=p1b_frac),
            dict(name="p1a_new30", sessions=new30_sessions, fraction=new30_frac),
        ]
        sp["clean_tail_sampling"] = tail
        sp.pop("z_hygiene", None)
        sp["reproject_to_a_wrist"] = dict(
            enable=True,
            geometry_npz=geom_npz,
            sessions=p1b_sessions,
        )
        sp["action_z_floor"] = dict(
            enable=True,
            geometry_npz=geom_npz,
            floor_mm=floor_mm,
            softness_mm=softness_mm,
            min_lift_mm=0.05,
        )
        sp["optimization"] = {
            **base_p1a["optimization"],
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
        "witness-smolvla-p1b.json": make_p1b_smol(
            "witness-smolvla-p1b",
            "p1b_r25_n15_from_p1a3",
            warm_start_from=p1a3_4k_cp,
            p1b_frac=0.25,
            new30_frac=0.15,
            floor_mm=13.0,
            softness_mm=1.2,
            max_steps=4,
            lr=1.5e-5,
            vision_lr=1.5e-6,
            decay_lr=2e-6,
            warmup_steps=1,
            witness=True,
            root_parent=w_root,
        ),
        "full-smolvla-p1b-from-p1a3-r25-n15.json": make_p1b_smol(
            "smolvla-p1b-from-p1a3-r25-n15-4k-20261203-seed42",
            "p1b_from_p1a3_r25_n15",
            warm_start_from=p1a3_4k_cp,
            p1b_frac=0.25,
            new30_frac=0.15,
            floor_mm=13.0,
            softness_mm=1.2,
            max_steps=4000,
            lr=1.5e-5,
            vision_lr=1.5e-6,
            decay_lr=2e-6,
            warmup_steps=200,
            witness=False,
            root_parent=runs_root,
        ),
        "full-smolvla-p1b-from-p1a3-r35-n10.json": make_p1b_smol(
            "smolvla-p1b-from-p1a3-r35-n10-4k-20261203-seed42",
            "p1b_from_p1a3_r35_n10",
            warm_start_from=p1a3_4k_cp,
            p1b_frac=0.35,
            new30_frac=0.10,
            floor_mm=13.0,
            softness_mm=1.2,
            max_steps=4000,
            lr=2.0e-5,
            vision_lr=2.0e-6,
            decay_lr=2e-6,
            warmup_steps=200,
            witness=False,
            root_parent=runs_root,
        ),
        "full-smolvla-p1b-from-p0b-r25-n15.json": make_p1b_smol(
            "smolvla-p1b-from-p0b-r25-n15-6k-20261203-seed42",
            "p1b_from_p0b_r25_n15",
            warm_start_from=p0b_30k_cp,
            p1b_frac=0.25,
            new30_frac=0.15,
            floor_mm=13.0,
            softness_mm=1.2,
            max_steps=6000,
            lr=3.0e-5,
            vision_lr=3.0e-6,
            decay_lr=3e-6,
            warmup_steps=300,
            witness=False,
            root_parent=runs_root,
        ),
    }
    for name, doc in out.items():
        (specs_dir / name).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        print(
            f"Wrote {name}: demos={doc['demonstrations']['train']}, "
            f"frames={doc['expected_train_frames']}, steps={doc['budget']['max_steps']}, "
            f"floor={doc['action_z_floor']['floor_mm']}mm, "
            f"groups={[(g['name'], g['fraction']) for g in doc['clean_tail_sampling']['session_group_fractions']]}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage-root", type=Path, default=Path("/workspace/piper/staging/csm/pusht-p1a-20261201")
    )
    p.add_argument(
        "--p1b-dataset-root",
        type=Path,
        default=Path(
            "/workspace/piper/staging/csm/pusht-p1a-20261201/datasets/20261203T133024Z-tx0p18_n"
        ),
    )
    p.add_argument("--runs-root", type=Path, default=Path("/workspace/piper/runs/csm"))
    p.add_argument("--training-commit", type=str, required=True)
    a = p.parse_args()
    build_p1b_specs(a.stage_root, a.p1b_dataset_root, a.runs_root, a.training_commit)
