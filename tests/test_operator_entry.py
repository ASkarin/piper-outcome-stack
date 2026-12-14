import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import hashlib
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "infra/local-controller/operator"))
import provenance

spec = importlib.util.spec_from_file_location(
    "operator_entry", Path(__file__).parents[1] / "infra/local-controller/operator/operator.py"
)
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


def profile(tmp_path):
    p = tmp_path / "record.json"
    p.write_text(json.dumps({"robot": {}, "teleop": {}, "dataset": {}}))
    return dict(
        python="/runtime/bin/python",
        source="/source",
        runs=str(tmp_path / "runs"),
        record_config=str(p),
        ssd_mount="/mnt/ssd",
        ssd_uuid="measured",
        raw_parent=str(tmp_path / "raw"),
        dataset_parent=str(tmp_path / "datasets"),
    )


def test_record_uses_existing_cli_unique_paths_and_logs(tmp_path, monkeypatch):
    p = profile(tmp_path)
    calls = []
    monkeypatch.setattr(
        provenance, "capture", lambda profile, run: (run / "environment.json").write_text("{}")
    )
    monkeypatch.setattr(op.subprocess, "run", lambda *a, **k: NS(returncode=0, stdout="measured\n"))
    monkeypatch.setattr(op, "logged", lambda c, r: calls.append((c, r)) or 0)
    for _ in range(2):
        assert op.execute(NS(command="record"), p) == 0
    assert calls[0][1] != calls[1][1]
    for command, run in calls:
        assert command[:4] == ["sudo", "piper-socketcan", "exec", "--"]
        c = json.loads((run / "config.json").read_text())
        assert c["raw_root"] != c["dataset"]["root"]
        assert not c["resume"]


def test_status_fixed_query_and_convert_no_sudo(tmp_path, monkeypatch):
    p = profile(tmp_path)
    calls = []
    monkeypatch.setattr(op.subprocess, "call", lambda c: calls.append(c) or 0)
    op.execute(NS(command="status"), p)
    assert calls[-1] == ["sudo", "-n", "/usr/local/sbin/piper-query", "status"]
    session = tmp_path / "session"
    session.mkdir()
    (session / "config.json").write_text(
        json.dumps({"raw_root": "/raw a", "dataset": {"root": "/data a", "repo_id": "local/id"}})
    )
    op.execute(NS(command="convert", session=session), p)
    assert "sudo" not in calls[-1] and "/raw a" in calls[-1]


def test_recover_does_not_use_record_or_enable(tmp_path, monkeypatch):
    p = profile(tmp_path)
    calls = []
    monkeypatch.setattr(op, "logged", lambda c, r: calls.append(c) or 0)
    op.execute(NS(command="recover"), p)
    assert calls[0][5].endswith("/operator/recover.py")
    assert "enable" not in calls[0] and "record" not in calls[0]


def test_missing_ssd_stops_before_hardware(tmp_path, monkeypatch):
    import pytest

    p = profile(tmp_path)
    monkeypatch.setattr(op.subprocess, "run", lambda *a, **k: NS(returncode=1, stdout=""))
    monkeypatch.setattr(op, "logged", lambda *a: pytest.fail("must not connect"))
    with pytest.raises(ValueError, match="SSD未挂载"):
        op.execute(NS(command="record"), p)
    assert not Path(p["runs"]).exists()


def test_readonly_ssd_stops_before_hardware(tmp_path, monkeypatch):
    import pytest

    p = profile(tmp_path)
    monkeypatch.setattr(op.subprocess, "run", lambda *a, **k: NS(returncode=0, stdout="measured"))

    def denied(**kwargs):
        raise OSError("Read-only file system")

    monkeypatch.setattr(op.tempfile, "TemporaryFile", denied)
    monkeypatch.setattr(op, "logged", lambda *a: pytest.fail("must not connect"))
    with pytest.raises(ValueError, match="SSD不可写"):
        op.execute(NS(command="record"), p)


def test_b_uses_separate_config_and_data_directory(tmp_path, monkeypatch):
    p = profile(tmp_path)
    b = tmp_path / "record-b.json"
    b.write_text(json.dumps({"robot": {}, "dataset": {}, "recording_tasks": {"1": "green left"}}))
    p["record_b_config"] = str(b)
    monkeypatch.setattr(op.subprocess, "run", lambda *a, **k: NS(returncode=0, stdout="measured"))
    monkeypatch.setattr(provenance, "capture", lambda *a: None)
    calls = []
    monkeypatch.setattr(op, "logged", lambda c, r: calls.append(r) or 0)
    op.execute(NS(command="record", mode="b", layout="2", split="train"), p)
    cfg = json.loads((calls[0] / "config.json").read_text())
    assert cfg["recording_position"] == "B-layout2"
    assert cfg["recording_split"] == "train"
    assert cfg["dataset"]["num_episodes"] == 5
    assert cfg["recording_task_goal"] == 5
    assert cfg["recording_tasks"] == {"1": "green left"}
    assert "/task-b/" in cfg["raw_root"]
    assert "/task-b/" in cfg["dataset"]["root"]
    assert json.loads(Path(p["record_config"]).read_text())["dataset"] == {}


def test_b_prompts_before_hardware_and_development_budget(monkeypatch):
    answers = iter(["2", "1"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    cfg = {"robot": {}, "dataset": {}, "recording_tasks": {str(i): str(i) for i in range(1, 5)}}
    result = op.configure_b_session(cfg, NS())
    assert result["recording_split"] == "development"
    assert result["recording_position"] == "B-layout1"
    assert result["dataset"]["num_episodes"] == 4
    assert result["recording_task_goal"] == 1


def test_b_invalid_layout_does_not_guess():
    import pytest

    with pytest.raises(ValueError, match="未知布局"):
        op.configure_b_session({}, NS(layout="3", split="train"))


def test_act_routes_to_explicit_frozen_bundle_without_direct_hardware(tmp_path, monkeypatch):
    p = profile(tmp_path)
    p["act_bundle"] = str(tmp_path / "frozen-bundle")
    calls = []
    monkeypatch.setattr(op.subprocess, "call", lambda command: calls.append(command) or 0)
    op.execute(NS(command="act", skill="blue-left", layout="2", verify_only=True), p)
    assert calls == [
        [p["python"], str(tmp_path / "frozen-bundle/run.py"), "blue-left", "2", "--verify-only"]
    ]


def test_smolvla_routes_frozen_recipe_and_verify_only_does_not_load_models(tmp_path, monkeypatch):
    p = profile(tmp_path)
    bundle = tmp_path / "smolvla"
    bundle.mkdir()
    entry = bundle / "run-policy.py"
    entry.write_text("# frozen entry\n")
    (bundle / "freeze.json").write_text(
        json.dumps(
            {
                "models": {"original": {}, "flat": {}},
                "tasks": {"blue-left": "blue left"},
                "files": [
                    {
                        "path": entry.name,
                        "bytes": entry.stat().st_size,
                        "sha256": hashlib.sha256(entry.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    )
    p["smolvla_bundle"] = str(bundle)
    calls = []
    monkeypatch.setattr(op.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    args = NS(command="smolvla", model="flat", skill="blue-left", layout="2", verify_only=True)
    assert op.execute(args, p) == 0 and calls == []
    args.verify_only = False
    op.execute(args, p)
    assert calls == [[p["python"], str(entry), "run", "flat", "blue-left", "2"]]
    entry.write_text("# changed\n")
    with pytest.raises(ValueError, match="Frozen SmolVLA asset changed"):
        op.execute(args, p)
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("extra", "split", "goal_count"),
    [([], "train", 50), (["--split", "development"], "development", 6)],
)
def test_pusht_record_shortcut(tmp_path, monkeypatch, extra, split, goal_count):
    p = profile(tmp_path)
    reference, goal = tmp_path / "start-03.png", tmp_path / "target-G.png"
    policy_safety = tmp_path / "policy-safety.json"
    capture_safety = tmp_path / "capture-safety.json"
    policy_safety.write_text(json.dumps({"workspace_lower_m": [0.05, -0.46, 0.008]}))
    capture_safety.write_text(json.dumps({"workspace_lower_m": [0.05, -0.46, 0.010]}))
    for number in ("01", "02", "03"):
        (tmp_path / f"start-{number}.png").touch()
    goal.touch()
    cfg = {
        "robot": {
            "scene": {"scene_id": "synthetic-C"},
            "cameras": {"d435": {"use_rgb": True, "use_depth": False}},
            "safety_path": str(policy_safety),
        },
        "teleop": {},
        "dataset": {"fps": 50, "num_episodes": 2},
        "task_c": {
            "recording_safety_path": str(capture_safety),
            "start_reference": str(reference),
            "goal_reference": str(goal),
            "position_id": "start-03",
            "duration_s": 2,
        },
        "export_depth": False,
    }
    config_path = tmp_path / "record-c.json"
    config_path.write_text(json.dumps(cfg))
    p["record_c_config"] = str(config_path)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(p))
    monkeypatch.setattr(op.subprocess, "run", lambda *a, **k: NS(returncode=0, stdout="measured"))
    monkeypatch.setattr(provenance, "capture", lambda *a: None)
    calls = []
    monkeypatch.setattr(op, "logged", lambda command, run: calls.append((command, run)) or 0)
    op.main(["--profile", str(profile_path), "record", "c", *extra])
    cmd, run = calls[0]
    saved = json.loads((run / "config.json").read_text())
    assert Path(saved["robot"]["safety_path"]) == run / "safety.json"
    assert json.loads((run / "safety.json").read_text()) == json.loads(capture_safety.read_text())
    assert json.loads(config_path.read_text())["robot"]["safety_path"] == str(policy_safety)
    assert cmd[:4] == ["sudo", "piper-socketcan", "exec", "--"]
    assert (
        f"/task-c/{split}/" in saved["raw_root"] and f"/task-c/{split}/" in saved["dataset"]["root"]
    )
    assert saved["recording_split"] == split and saved["recording_position"] is None
    assert saved["recording_context"] is None
    assert saved["recording_tasks"] == dict.fromkeys(
        ("1", "2", "3"), saved["dataset"]["single_task"]
    )
    for key, context in saved["recording_task_contexts"].items():
        assert context["start_id"] == f"start-0{key}"
        assert context["start_reference"] == str(tmp_path / f"start-0{key}.png")
        assert context["goal_reference"] == str(goal)
    assert saved["recording_target_precision"] == "fine"
    assert saved["dataset"]["num_episodes"] == goal_count
    assert saved["robot"]["cameras"]["d435"] == {"use_rgb": True, "use_depth": False}
    assert not saved["export_depth"]


def test_new_c_raw_volume_does_not_redirect_the_dataset_or_other_tasks(tmp_path, monkeypatch):
    p = profile(tmp_path)
    storage_root = tmp_path / "nvme"
    storage_root.mkdir()
    p["record_c_storage"] = {
        "raw_parent": str(storage_root),
        "ssd_mount": "/",
        "ssd_uuid": "internal",
    }
    p["record_c_config"] = p["record_config"]
    from piper_outcome_stack import task_c

    monkeypatch.setattr(
        task_c,
        "configure_recording",
        lambda cfg, split: {
            **cfg,
            "recording_split": split,
            "dataset": {"num_episodes": 50},
        },
    )
    probes = []

    def findmnt(cmd, **kwargs):
        probes.append(cmd)
        return NS(
            returncode=0, stdout="internal" if cmd[3] in ("/", str(storage_root)) else "measured"
        )

    monkeypatch.setattr(op.subprocess, "run", findmnt)
    monkeypatch.setattr(provenance, "capture", lambda *args: None)
    captures = []
    monkeypatch.setattr(
        op,
        "logged",
        lambda cmd, run: captures.append(json.loads((run / "config.json").read_text())) or 0,
    )
    op.execute(NS(command="record", mode="c", split="train"), p)
    op.execute(NS(command="record", mode="a"), p)
    assert Path(captures[0]["raw_root"]).is_relative_to(storage_root)
    assert Path(captures[1]["raw_root"]).is_relative_to(p["raw_parent"])
    assert all(Path(c["dataset"]["root"]).is_relative_to(p["dataset_parent"]) for c in captures)
    assert [cmd[2:4] for cmd in probes] == [
        ["-M", "/"],
        ["-T", str(storage_root)],
        ["-M", p["ssd_mount"]],
    ]


def test_conversion_requires_the_external_dataset_destination_when_raw_is_internal(
    tmp_path, monkeypatch
):
    p = profile(tmp_path)
    p["ssd_mount"] = str(tmp_path / "external")
    session = tmp_path / "session"
    session.mkdir()
    (session / "config.json").write_text(
        json.dumps(
            {
                "raw_root": str(tmp_path / "nvme" / "raw"),
                "dataset": {"root": str(tmp_path / "external" / "data"), "repo_id": "local/test"},
            }
        )
    )
    monkeypatch.setattr(op.subprocess, "run", lambda *a, **kw: NS(returncode=1, stdout=""))
    monkeypatch.setattr(
        op.subprocess,
        "call",
        lambda *a: pytest.fail("conversion started without destination volume"),
    )
    with pytest.raises(ValueError, match="SSD未挂载"):
        op.execute(NS(command="convert", session=session), p)


def test_start_is_selected_in_the_preparation_menu():
    with pytest.raises(SystemExit):
        op.main(["record", "c", "--start", "01"])


def test_c_check_uses_active_config_without_privileges(tmp_path, monkeypatch):
    p = profile(tmp_path)
    p["record_c_config"] = str(tmp_path / "c.json")
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(p))
    calls = []
    monkeypatch.setattr(op.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    op.main(["--profile", str(path), "c", "check"])
    assert calls[0][:6] == [
        p["python"],
        "-m",
        "piper_outcome_stack.task_c",
        "check",
        "--config",
        p["record_c_config"],
    ]
    assert "sudo" not in calls[0]


def test_c_model_selector_binds_only_the_requested_candidate(tmp_path, monkeypatch):
    p = profile(tmp_path)
    p["record_c_config"] = str(tmp_path / "default.json")
    candidate = tmp_path / "act.json"
    candidate.write_text(json.dumps({"policy": {"variant": "act"}}))
    p["c_policy_configs"] = {"act": str(candidate)}
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(p))
    calls = []
    monkeypatch.setattr(op.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    assert op.main(["--profile", str(path), "c", "check", "act"]) == 0
    assert calls[0][calls[0].index("--config") + 1] == str(candidate)
    assert "sudo" not in calls[0]
    import pytest

    with pytest.raises(SystemExit):
        op.main(["--profile", str(path), "c", "check", "flat"])
    assert len(calls) == 1


@pytest.mark.parametrize("mode", ["check", "run"])
@pytest.mark.parametrize("variant", ["original", "act", "flat", "smolvla"])
def test_current_c_trial_safety_reaches_all_named_check_and_run_commands(
    tmp_path, monkeypatch, mode, variant
):
    p = profile(tmp_path)
    conf = tmp_path / "policy.json"
    conf.write_text(json.dumps({"policy": {"variant": variant}}))
    p.update(
        record_c_config=str(conf),
        c_policy_configs={variant: str(conf)},
        c_execution_safety_path=str(tmp_path / "test-7mm.json"),
    )
    calls = []
    monkeypatch.setattr(provenance, "capture", lambda *args: None)
    monkeypatch.setattr(op, "logged", lambda cmd, run: calls.append(cmd) or 0)
    monkeypatch.setattr(op.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    assert op.execute(NS(command="c", mode=mode, model=variant), p) == 0
    assert calls[0][calls[0].index("--config") + 1] == str(conf)
    assert calls[0][calls[0].index("--safety-path") + 1] == p["c_execution_safety_path"]
