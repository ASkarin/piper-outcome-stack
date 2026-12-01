"""Build Push-T P1-A warm-start fine-tuning specs (witness + full all30/clean20 SmolVLA & ACT)."""

import argparse
import copy
import hashlib
import json
from pathlib import Path


P0_SPECS = Path("/workspace/piper/staging/csm/pusht-p0-20261130/specs")
SMOLVLA_P0B_30K = (
    "/workspace/piper/runs/csm/smolvla-p0b-3joint-rel-vis-30k-20261130-seed42"
    "/checkpoints-output/checkpoints/030000/pretrained_model"
)
ACT_P0_25K = (
    "/workspace/piper/runs/csm/act-p0-3joint-rel-40k-20261130-seed42"
    "/checkpoints-output/checkpoints/025000/pretrained_model"
)


def load_new_source(dataset_root: Path, task_text: str, *, max_source_episode: int | None = None):
    segs_doc = json.loads((dataset_root / "demonstration-segments.json").read_text())
    conv_doc = json.loads((dataset_root / "xbox-conversion.json").read_text())
    repo_id = conv_doc.get("repo_id") or f"local/xbox-{dataset_root.name}"

    outcomes = {}
    for ev_path in sorted((dataset_root / "telemetry").glob("*/events.jsonl")):
        saved, labels = set(), []
        for line in ev_path.read_text().splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev["event"] == "episode_saved":
                saved.add((ev["episode_index"], ev["attempt"]))
            elif ev["event"] == "episode_outcome":
                labels.append(ev)
        for lb in labels:
            if (lb["episode_index"], lb["attempt"]) in saved:
                outcomes[lb["episode_index"]] = lb

    segments = []
    source_sessions = set()
    included_demos = set()
    total_frames = 0
    for s in segs_doc["segments"]:
        src_ep = int(s["source_episode_index"])
        if max_source_episode is not None and src_ep > max_source_episode:
            continue
        out = outcomes[src_ep]
        if out.get("task_outcome") != "success" or out.get("data_valid") is not True:
            raise ValueError(f"Episode {src_ep} is not a valid successful demonstration")
        tc = dict(out["task_context"])
        layout = tc["start_id"]
        src_sess = str(s["source_session"])
        source_sessions.add(src_sess)
        included_demos.add((src_sess, src_ep))
        n_frames = int(s["frames"])
        total_frames += n_frames
        segments.append(
            dict(
                dataset_episode=int(s["episode_index"]),
                first_frame=0,
                end_frame_exclusive=n_frames,
                provenance=dict(
                    source_session=src_sess,
                    source_episode=src_ep,
                    task=task_text,
                    split="train",
                    task_context=tc,
                    layout=layout,
                    source_attempt=int(s["source_attempt"]),
                    original_first_frame=int(s["first_frame"]),
                ),
            )
        )
    if not segments:
        raise ValueError("No segments selected from recovery dataset")
    return (
        dict(root=str(dataset_root.resolve()), repo_id=repo_id, segments=segments),
        sorted(source_sessions),
        len(included_demos),
        len(segments),
        total_frames,
    )


def manifest_sha256(train_sources, dev_sources):
    payload = json.dumps(
        dict(train_sources=train_sources, development_sources=dev_sources),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_specs(stage_root: Path, dataset_root: Path, runs_root: Path, training_commit: str):
    specs_dir = stage_root / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    base_smolvla = json.loads((P0_SPECS / "full-smolvla-p0b.json").read_text())
    base_act = json.loads((P0_SPECS / "full-act-p0.json").read_text())
    task_text = base_smolvla["input_contract"]["tasks"][0]

    src_all30, sess_all30, demos_all30, segs_all30, frames_all30 = load_new_source(
        dataset_root, task_text, max_source_episode=None
    )
    src_clean20, sess_clean20, demos_clean20, segs_clean20, frames_clean20 = load_new_source(
        dataset_root, task_text, max_source_episode=19
    )

    def make_smolvla_spec(
        run_id: str,
        arm: str,
        new_src,
        boost_sessions,
        add_demos: int,
        add_segs: int,
        add_frames: int,
        *,
        witness: bool,
        run_root_parent: Path,
    ):
        sp = copy.deepcopy(base_smolvla)
        sp["run_id"] = run_id
        sp["arm"] = arm
        sp["run_root"] = str(run_root_parent / run_id)
        sp["output_dir"] = str(run_root_parent / run_id / "checkpoints-output")
        sp["source_checkpoint"] = SMOLVLA_P0B_30K
        sp["warm_start_from"] = SMOLVLA_P0B_30K
        sp["frozen_processors_from"] = SMOLVLA_P0B_30K
        sp["witness"] = witness
        sp["training_commit"] = training_commit
        sp["train_sources"] = [*base_smolvla["train_sources"], new_src]
        sp["expected_train_frames"] = base_smolvla["expected_train_frames"] + add_frames
        sp["expected_train_episodes"] = base_smolvla["expected_train_episodes"] + add_segs
        sp["demonstrations"] = dict(
            train=base_smolvla["demonstrations"]["train"] + add_demos,
            development=base_smolvla["demonstrations"]["development"],
            task_layout_cells=3,
        )
        sp["data_version"] = f"pusht-p1a-20261201-{arm}"
        sp["data_manifest_sha256"] = manifest_sha256(sp["train_sources"], sp["development_sources"])
        sp["optimization"] = {
            **base_smolvla["optimization"],
            "learning_rate": 3e-5,
            "vision_lr": 3e-6,
            "decay_lr": 3e-6,
            "warmup_steps": 1 if witness else 300,
        }
        sp["budget"] = dict(
            max_steps=4 if witness else 8000,
            max_wallclock_seconds=600 if witness else 18000,
            save_interval_steps=4 if witness else 2000,
            eval_interval_steps=4 if witness else 2000,
        )
        sp["clean_tail_sampling"] = {
            **base_smolvla["clean_tail_sampling"],
            "boost_sessions": boost_sessions,
            "boost_cell_fraction": 0.35,
        }
        sp["sampling_policy"] = (
            "Uniform over three starts; within each start 35% mass on P1-A recovery session "
            "and 65% mass on P0 base sessions, with clean-tail pause removal and 2.5x withdrawal boost."
        )
        return sp

    def make_act_spec(
        run_id: str,
        new_src,
        boost_sessions,
        add_demos: int,
        add_segs: int,
        add_frames: int,
        *,
        witness: bool,
        run_root_parent: Path,
    ):
        sp = copy.deepcopy(base_act)
        sp["run_id"] = run_id
        sp["run_root"] = str(run_root_parent / run_id)
        sp["output_dir"] = str(run_root_parent / run_id / "checkpoints-output")
        sp["warm_start_from"] = ACT_P0_25K
        sp["frozen_processors_from"] = ACT_P0_25K
        sp["witness"] = witness
        sp["training_commit"] = training_commit
        sp["train_sources"] = [*base_act["train_sources"], new_src]
        sp["expected_train_frames"] = base_act["expected_train_frames"] + add_frames
        sp["expected_train_episodes"] = base_act["expected_train_episodes"] + add_segs
        sp["demonstrations"] = dict(
            train=base_act["demonstrations"]["train"] + add_demos,
            development=base_act["demonstrations"]["development"],
            task_layout_cells=3,
        )
        sp["data_version"] = "pusht-p1a-20261201-act-all30"
        sp["data_manifest_sha256"] = manifest_sha256(sp["train_sources"], sp["development_sources"])
        sp["optimization"] = {
            **base_act["optimization"],
            "learning_rate": 2e-5,
            "backbone_lr": 4e-6,
        }
        sp["budget"] = dict(
            max_steps=4 if witness else 8000,
            max_wallclock_seconds=600 if witness else 10800,
            save_interval_steps=4 if witness else 2000,
            eval_interval_steps=4 if witness else 2000,
        )
        sp["clean_tail_sampling"] = {
            **base_act["clean_tail_sampling"],
            "boost_sessions": boost_sessions,
            "boost_cell_fraction": 0.35,
        }
        sp["sampling_policy"] = (
            "Uniform over three starts; within each start 35% mass on P1-A recovery session "
            "and 65% mass on P0 base sessions, with clean-tail pause removal and 2.5x withdrawal boost."
        )
        return sp

    witness_root = stage_root / "witness-runs"
    outputs = {
        "witness-smolvla-p1a-all30.json": make_smolvla_spec(
            "witness-smolvla-p1a-all30",
            "p1a_all30",
            src_all30,
            sess_all30,
            demos_all30,
            segs_all30,
            frames_all30,
            witness=True,
            run_root_parent=witness_root,
        ),
        "witness-act-p1a-all30.json": make_act_spec(
            "witness-act-p1a-all30",
            src_all30,
            sess_all30,
            demos_all30,
            segs_all30,
            frames_all30,
            witness=True,
            run_root_parent=witness_root,
        ),
        "full-smolvla-p1a-all30.json": make_smolvla_spec(
            "smolvla-p1a-all30-3joint-rel-vis-8k-20261201-seed42",
            "p1a_all30",
            src_all30,
            sess_all30,
            demos_all30,
            segs_all30,
            frames_all30,
            witness=False,
            run_root_parent=runs_root,
        ),
        "full-smolvla-p1a-clean20.json": make_smolvla_spec(
            "smolvla-p1a-clean20-3joint-rel-vis-8k-20261201-seed42",
            "p1a_clean20",
            src_clean20,
            sess_clean20,
            demos_clean20,
            segs_clean20,
            frames_clean20,
            witness=False,
            run_root_parent=runs_root,
        ),
        "full-act-p1a-all30.json": make_act_spec(
            "act-p1a-all30-3joint-rel-8k-20261201-seed42",
            src_all30,
            sess_all30,
            demos_all30,
            segs_all30,
            frames_all30,
            witness=False,
            run_root_parent=runs_root,
        ),
    }
    for name, doc in outputs.items():
        (specs_dir / name).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        print(
            f"Wrote {name}: train_demos={doc['demonstrations']['train']}, "
            f"train_segs={doc['expected_train_episodes']}, train_frames={doc['expected_train_frames']}, "
            f"dev_demos={doc['demonstrations']['development']}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage-root",
        type=Path,
        default=Path("/workspace/piper/staging/csm/pusht-p1a-20261201"),
    )
    p.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(
            "/workspace/piper/staging/csm/pusht-p1a-20261201/datasets/20261201T121327Z-t_vnso6n"
        ),
    )
    p.add_argument("--runs-root", type=Path, default=Path("/workspace/piper/runs/csm"))
    p.add_argument("--training-commit", type=str, required=True)
    a = p.parse_args()
    build_specs(a.stage_root, a.dataset_root, a.runs_root, a.training_commit)
