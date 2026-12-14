import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from piper_outcome_stack import task_c
from piper_outcome_stack.policy_trials import label, summarize
from piper_outcome_stack.retained_dataset import require_disjoint_sessions


@pytest.fixture
def c_config(tmp_path):
    start, goal = tmp_path / "start-03.png", tmp_path / "target-G.png"
    for n in (1, 2, 3):
        (tmp_path / f"start-{n:02d}.png").touch()
    goal.touch()
    return {
        "robot": {"scene": {"scene_id": "synthetic-c"}},
        "teleop": {},
        "dataset": {"num_episodes": 1, "fps": 50},
        "task_c": {
            "start_reference": str(start),
            "goal_reference": str(goal),
            "position_id": "start-03",
            "duration_s": 2.0,
        },
        "policy": {"checkpoint": None},
    }


@pytest.mark.parametrize("split", ["train", "development"])
def test_three_starts_and_one_shared_goal(c_config, split):
    before = json.dumps(c_config)
    cfg = task_c.configure_recording(c_config, split)
    assert json.dumps(c_config) == before
    assert "task_c" not in cfg and "policy" not in cfg
    assert cfg["dataset"]["episode_time_s"] == 2
    assert cfg["recording_tasks"] == dict.fromkeys(("1", "2", "3"), cfg["dataset"]["single_task"])
    assert cfg["recording_position"] is None and cfg["recording_split"] == split
    for key, context in cfg["recording_task_contexts"].items():
        assert context["start_id"] == f"start-0{key}"
        assert context["goal_reference"] == c_config["task_c"]["goal_reference"]
        assert context["skill_id"] == "push_to_G"


def test_other_start_missing_reference_or_budget_is_refused(c_config):
    with pytest.raises(ValueError, match="train or development"):
        task_c.configure_recording(c_config, None)
    with pytest.raises(ValueError, match="Unknown Push-T start"):
        task_c.select_task(c_config, position="start-04")
    Path(c_config["task_c"]["start_reference"]).with_name("start-02.png").unlink()
    with pytest.raises(FileNotFoundError, match="start-02.png"):
        task_c.configure_recording(c_config, "train")
    c_config["task_c"]["position_id"] = "start-02"
    with pytest.raises(ValueError, match="start-03"):
        task_c.select_task(c_config)
    c_config["task_c"]["position_id"] = "start-03"
    c_config["task_c"]["duration_s"] = None
    with pytest.raises(ValueError, match="positive"):
        task_c.select_task(c_config)
    Path(c_config["task_c"]["goal_reference"]).unlink()
    with pytest.raises(FileNotFoundError, match="goal_reference"):
        task_c.select_task(c_config)


def test_empty_template_does_not_claim_ready(tmp_path):
    from piper_outcome_stack.task_c_execution import execute

    path = Path(__file__).parents[1] / "configs/tasks/c.template.json"
    output = tmp_path / "check.json"
    with pytest.raises(ValueError, match="scene_id"):
        execute(path, "check", output)
    report = json.loads(output.read_text())
    assert report["status"] == "failed" and not report["hardware_io"]


def test_operator_start_correction_is_bound_to_original_session(tmp_path, c_config):
    old = task_c.select_task(c_config)["context"]
    new = task_c.select_task(c_config, position="start-01")["context"]
    config = dict(
        recording_context=old,
        recording_position="start-03",
        raw_root="/raw/session",
        recording_split="train",
    )
    record = dict(
        recorded_context=old,
        source_capture=config["raw_root"],
        intended_split="train",
        effective_start={k: new[k] for k in ("start_id", "start_condition", "start_reference")},
    )
    path = tmp_path / "operator-start-correction.json"
    path.write_text(json.dumps(record))
    assert task_c._fixed_capture_context(config, tmp_path) == new
    with pytest.raises(ValueError, match="original capture"):
        task_c._fixed_capture_context({**config, "raw_root": "/raw/another"}, tmp_path)


def test_whole_chain_cannot_cross_split_even_across_different_sessions():
    train = NS(lineage=[{"source_session": "a", "task_context": {"chain_id": "whole01"}}])
    dev = NS(lineage=[{"source_session": "b", "task_context": {"chain_id": "whole01"}}])
    with pytest.raises(ValueError, match="chains overlap"):
        require_disjoint_sessions(train, dev)


def test_outcome_is_independent_of_program_status_and_grouped_by_skill(tmp_path, c_config):
    selected = task_c.select_task(c_config)
    path = tmp_path / "push.json"
    report = dict(
        task=selected["task"],
        task_context=selected["context"],
        mode="run",
        position=selected["position"],
        status="segment_ended_held",
        hold_confirmed=True,
    )
    path.write_text(json.dumps(report))
    label(path, "success")
    assert next(iter(summarize([path.with_suffix(".outcome.json")]).values()))["success"] == 1
    path = tmp_path / "bad.json"
    report["status"] = "failed"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="program failure"):
        label(path, "success")
    report["mode"] = "check"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="not task trials"):
        label(path, "failure")


def test_batch_manifest_keeps_the_whole_mixed_demonstration_and_older_fine_rows(
    tmp_path, monkeypatch
):
    from lerobot.datasets import lerobot_dataset
    from lerobot_robot_outcome_piper import action_audit
    from piper_outcome_stack import training_selection

    context = dict(task_family="C", start_id=task_c.POSITION, skill_id=task_c.SKILL)
    config = dict(
        dataset=dict(root=str(tmp_path / "dataset"), repo_id="test/pusht"),
        recording_split="train",
        recording_context=context,
        recording_target_precision="fine",
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    base = dict(
        task=task_c.INSTRUCTION,
        task_context=context,
        intended_split="train",
        task_outcome="success",
        data_valid=True,
        session="one",
    )
    mixed = dict(
        base,
        precision="mixed",
        eligible_frames_by_precision={"normal": 5, "fine": 5},
        source_episode_index=0,
    )
    outcomes = {
        0: mixed,
        1: mixed,
        2: dict(base, precision="fine"),
        3: dict(base, precision="normal", eligible_frames_by_precision={"normal": 5}),
    }
    ds = NS(
        repo_id="test/pusht",
        num_episodes=4,
        meta=NS(
            episodes=dict(
                tasks=[[task_c.INSTRUCTION]] * 4,
                dataset_from_index=[0, 5, 10, 15],
                dataset_to_index=[5, 10, 15, 20],
            )
        ),
    )
    monkeypatch.setattr(lerobot_dataset, "LeRobotDataset", lambda *a, **kw: ds)
    monkeypatch.setattr(action_audit, "verify_telemetry", lambda *a: None)
    monkeypatch.setattr(training_selection, "xbox_outcomes", lambda _: outcomes)
    selection = task_c.capture_manifest([tmp_path])["sources"]["train"][0]
    assert [s["dataset_episode"] for s in selection["segments"]] == [0, 1, 2]
    assert selection["excluded"] == [dict(episode=3, outcome="success", precision="normal")]
    outcomes[0] = dict(mixed, position_id="start-02")
    with pytest.raises(ValueError, match="episode position"):
        task_c.capture_manifest([tmp_path])
    config["recording_position"] = "start-02"
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="start metadata"):
        task_c.capture_manifest([tmp_path])
