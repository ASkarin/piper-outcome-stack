import json
from types import SimpleNamespace as NS

import pytest
import torch

from piper_outcome_stack import task_c_execution as execution
from test_task_c import c_config as c_config  # noqa: F401


def prepare_stub(monkeypatch):
    resets = []
    predictor = NS(reset_execution=lambda: resets.append(True))
    monkeypatch.setattr(
        execution,
        "prepare_policy",
        lambda *a: (
            NS(),
            NS(hold_settings=lambda: NS(), work_joint_rad=(0.0,) * 6, work_gripper_m=0.0011),
            NS(),
            NS(),
            predictor,
            {"reference_errors": []},
        ),
    )
    return resets


def test_check_never_constructs_devices_or_runs(c_config, tmp_path, monkeypatch):
    import lerobot_robot_outcome_piper as plugin

    resets = prepare_stub(monkeypatch)

    def forbidden(*a, **kw):
        pytest.fail("C check attempted device construction/run")

    monkeypatch.setattr(plugin, "OutcomePiper", forbidden)
    monkeypatch.setattr(plugin, "OutcomePiperXbox", forbidden)
    monkeypatch.setattr(execution, "run_segment", forbidden)
    path = tmp_path / "c.json"
    path.write_text(json.dumps(c_config))
    result = execution.execute(path, "check", tmp_path / "check.json")
    assert result["status"] == "software_check_completed" and not result["hardware_io"]
    assert resets and result["recipe"]["joint_lowpass"] is False
    assert result["recipe"]["inference_precision"] == "fp32"
    assert "task_outcome" not in result


@pytest.mark.parametrize("key,position", [("1", "start-01"), ("3", "start-03"), ("q", None)])
def test_two_start_candidate_records_operator_selection_before_motion(
    c_config, tmp_path, monkeypatch, key, position
):
    c_config["policy"].update(variant="act", type="act", start_ids=["start-01", "start-03"])
    prepare_stub(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt: key)
    seen = []

    def run(*args):
        selected, report, _ = args[-3:]
        seen.append(selected["position"])
        assert report["task_context"]["start_id"] == selected["position"]
        assert selected["context"]["start_reference"].endswith(selected["position"] + ".png")
        report["status"] = "synthetic"

    monkeypatch.setattr(execution, "run_segment", run)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c_config))
    result = execution.execute(path, "run", tmp_path / "trial.json")
    assert result["available_start_ids"] == ["start-01", "start-03"]
    assert seen == ([position] if position else [])
    if position:
        assert result["position"] == position
    else:
        assert result["status"] == "cancelled_before_connection" and not result["hardware_io"]


def test_trial_menu_refuses_untrained_start_and_offline_check_needs_no_input(
    c_config, tmp_path, monkeypatch
):
    c_config["policy"]["start_ids"] = ["start-01", "start-03"]
    monkeypatch.setattr("builtins.input", lambda prompt: "2")
    with pytest.raises(ValueError, match="请选择"):
        execution.trial_start(c_config, "run")
    monkeypatch.setattr(
        "builtins.input",
        lambda _: pytest.fail("offline check cannot prompt for a physical placement"),
    )
    starts, selected = execution.trial_start(c_config, "check")
    assert starts == ["start-01", "start-03"] and selected["position"] == starts[0]


@pytest.mark.parametrize(
    "failure",
    [None, "cancel_A", "unconfirmed_A", "pose", "motion", "robot_cleanup", "teleop_cleanup"],
)
def test_work_pose_precedes_policy_and_releases_resources(c_config, tmp_path, monkeypatch, failure):
    from contextlib import nullcontext
    import lerobot_robot_outcome_piper as plugin
    from lerobot_robot_outcome_piper.robot import PiperState
    from test_policy_motion import Input

    resets = prepare_stub(monkeypatch)
    events = []

    class Robot:
        state = PiperState.DISCONNECTED
        stop_outcome = "hold_confirmed"
        stop_error = None
        last_action_telemetry = {"result": "synthetic"}

        def configure_teleoperation(self, *args):
            events.append("configured")

        def connect(self):
            self.state = PiperState.ACTIVE
            events.append("connect")

        def enable(self):
            events.append("enable")

        def request_input_fault(self, error):
            self.state = PiperState.FAULT
            events.append("fault")

        def disconnect(self):
            events.append("robot_cleanup")
            if failure == "robot_cleanup":
                raise RuntimeError("robot cleanup failure")

    class Teleop(Input):
        def connect(self):
            events.append("teleop_connect")

        def poll_emergency_stop(self):
            return False

        def disconnect(self):
            events.append("teleop_cleanup")
            if failure == "teleop_cleanup":
                raise RuntimeError("teleop cleanup failure")

    def prepare(robot, teleop, control, config, rows):
        assert events[-1] == "enable"
        assert robot.camera_input_poll is not None and robot.emergency_stop_poll is not None
        events.append("prepare_A")
        if failure == "pose":
            raise RuntimeError("A preparation failure")
        return dict(
            status="cancelled_held" if failure == "cancel_A" else "arrived_held",
            hold_confirmed=failure != "unconfirmed_A",
        )

    def run(*args, **kwargs):
        assert events[-1] == "prepare_A"
        events.append("run")
        assert torch.get_float32_matmul_precision() == "highest"
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
        assert kwargs["max_run_s"] == 2 and kwargs["max_actions"] == 100
        assert kwargs["record_action_chunks"] and kwargs["gripper_reference_settings"] is not None
        if failure == "motion":
            raise RuntimeError("motion failure")
        return dict(status="segment_ended_held", hold_confirmed=True, policy_actions_sent=1)

    monkeypatch.setattr(plugin, "OutcomePiper", lambda cfg: Robot())
    monkeypatch.setattr(plugin, "OutcomePiperXbox", lambda cfg: Teleop())
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(
        "lerobot_robot_outcome_piper.input_safety.motion_input_safety_scope", nullcontext
    )
    monkeypatch.setattr("piper_outcome_stack.policy_motion.run_policy_trial", run)
    monkeypatch.setattr("piper_outcome_stack.policy_startup.prepare_work_pose", prepare)
    path, output = tmp_path / "c.json", tmp_path / "trial.json"
    path.write_text(json.dumps(c_config))
    if failure not in (None, "cancel_A"):
        with pytest.raises(RuntimeError, match="failure|without a confirmed hold"):
            execution.execute(path, "run", output)
    else:
        execution.execute(path, "run", output)
    report = json.loads(output.read_text())
    if failure == "cancel_A":
        assert report["status"] == "startup_cancelled_held" and report["policy_actions_sent"] == 0
        assert report["hold_confirmed"] and report["startup_A"]["hold_confirmed"]
    else:
        assert report["status"] == ("failed" if failure else "segment_ended_held")
    assert ("run" in events) == (failure not in ("cancel_A", "unconfirmed_A", "pose"))
    assert report["last_action_telemetry"] == Robot.last_action_telemetry
    assert events[-2:] == ["robot_cleanup", "teleop_cleanup"]
    assert ("fault" in events) == (failure in ("pose", "unconfirmed_A", "motion"))
    assert resets and report["rgb_recording"]["status"] == "completed"
    assert "task_outcome" not in report


def test_cancel_before_connection_has_no_device_io(c_config, tmp_path, monkeypatch):
    import lerobot_robot_outcome_piper as plugin

    prepare_stub(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda _: "cancel")
    monkeypatch.setattr(plugin, "OutcomePiper", lambda *a: pytest.fail("cancel constructed robot"))
    monkeypatch.setattr(
        plugin, "OutcomePiperXbox", lambda *a: pytest.fail("cancel constructed teleop")
    )
    path = tmp_path / "c.json"
    path.write_text(json.dumps(c_config))
    result = execution.execute(path, "run", tmp_path / "cancel.json")
    assert result["status"] == "cancelled_before_connection" and not result["hardware_io"]


def test_prepare_uses_reference_task_and_exact_closeout_recipe(c_config, tmp_path, monkeypatch):
    from dataclasses import asdict
    import draccus
    import numpy as np
    from lerobot.robots.config import RobotConfig
    from lerobot_robot_outcome_piper.timing import CaptureTiming
    from piper_policy.smolvla import SmolVLAChunkPredictor
    from piper_outcome_stack.task_c import select_task
    from test_plugin import config, xbox_config
    from test_policy_gripper_reference import SETTINGS

    robot = config(tmp_path, mode="motion")
    robot.capture_timing = CaptureTiming(0.2, 0.1, 0.05, 0.2)
    teleop = xbox_config(
        control_hz=50,
        gripper_reference=asdict(SETTINGS),
        work_pose_button=4,
        work_joint_rad=(0.0,) * 6,
        work_gripper_m=0.0011,
    )
    monkeypatch.setattr(
        draccus, "decode", lambda kind, raw: robot if kind is RobotConfig else teleop
    )
    checkpoint, vlm, reference = tmp_path / "checkpoint", tmp_path / "vlm", tmp_path / "refs.npz"
    checkpoint.mkdir()
    vlm.mkdir()
    selected = select_task(c_config)
    from piper_outcome_stack import task_c_reference

    first = np.zeros((50, 7), dtype=np.float32)
    committed = np.arange(350, dtype=np.float32).reshape(50, 7)
    second = np.full((50, 7), 0.01, dtype=np.float32)
    projected = second.copy()
    projected[:, 6] = 0
    fixture = dict(
        tasks=np.array([selected["task"]]),
        inference_precision=np.array("fp32"),
        images=np.zeros((1, 480, 640, 3), np.uint8),
        states=np.zeros((1, 7)),
        seeds=np.array([7]),
        rtc_seeds=np.array([9]),
        expected_absolute_chunks=first[None],
        expected_rtc_chunks=second[None],
        expected_rtc_execution_chunks=projected[None],
    )
    np.savez(reference, **fixture)
    c_config["policy"] = {
        "checkpoint": str(checkpoint),
        "vlm_assets": str(vlm),
        "reference_inputs": {"push_to_G": str(reference)},
    }
    calls, seeds = [], []
    model = torch.nn.Linear(1, 1).double()
    model.config = NS(use_amp=True)
    model.reset = lambda: None

    def predict(image, state, **kw):
        assert next(model.parameters()).dtype == torch.float32 and not model.config.use_amp
        assert kw["gripper_lower_bound"] == "zero"
        seeds.append(torch.initial_seed())
        if "previous_model_actions" not in kw:
            return NS(actions=first, committed_model_actions=committed)
        np.testing.assert_array_equal(kw["previous_model_actions"], committed[25:])
        assert kw["inference_delay"] == 20 and kw["overlap_steps"] == 25
        return NS(actions=second, execution_actions=projected)

    predictor = NS(
        model=model,
        action_dim=7,
        predict_chunk=predict,
        configure_rtc=lambda *a, **kw: calls.append(kw),
    )

    def load(path, *, task, vlm_assets):
        assert path == checkpoint and vlm_assets == vlm and task == selected["task"]
        return predictor

    monkeypatch.setattr(SmolVLAChunkPredictor, "from_checkpoint", load)
    monkeypatch.setattr(task_c_reference, "recorded_target_check", lambda *a: {"status": "passed"})
    with task_c_reference.fp32_runtime(), torch.random.fork_rng(devices=[]):
        *_, executor, report = execution.prepare_policy(c_config, selected, tmp_path)
        assert torch.initial_seed() == 42
    assert executor.joint_lowpass is False and executor.n_action_steps == 25
    assert calls[-1] == {"num_steps": 10, "guidance": "native_joint6"}
    assert seeds == [7, 9]
    row = report["reference_errors"][0]
    assert row["rtc_prefix_steps"] == 25 and row["rtc_commands_checked"] == 50
    assert row["rtc_error"]["joint_rad"] == 0 and row["rtc_execution_error"]["gripper_m"] == 0
    assert row["rtc_command_rejections"] == []

    # Failure in the second (prefixed) prediction must stop before the operator's motion entry.
    np.savez(reference, **(fixture | {"expected_rtc_chunks": second[None] + 0.01}))
    path = tmp_path / "c.json"
    path.write_text(json.dumps(c_config))
    monkeypatch.setattr(
        execution, "run_segment", lambda *a: pytest.fail("preflight allowed motion")
    )
    with pytest.raises(ValueError, match="reference mismatch: sample=0 RTC"):
        execution.execute(path, "run", tmp_path / "failed.json")
    assert not json.loads((tmp_path / "failed.json").read_text())["hardware_io"]

    assert report["startup_work_pose"] == dict(
        name="A", target_joints_rad=[0.0] * 6, target_gripper_m=0.0011
    )
    np.savez(reference, tasks=np.array(["wrong task"]))
    with pytest.raises(ValueError, match="reference instructions differ"):
        execution.prepare_policy(c_config, selected, tmp_path)
    np.savez(reference, tasks=fixture["tasks"])
    with pytest.raises(ValueError, match="FP32 RTC reference"):
        execution.prepare_policy(c_config, selected, tmp_path)

    teleop.work_joint_rad = None
    with pytest.raises(ValueError, match="configured A work pose"):
        execution.prepare_policy(c_config, selected, tmp_path)


def test_c_fp32_backend_settings_restore_after_failure():
    from piper_outcome_stack.task_c_reference import fp32_runtime

    def settings():
        return (
            torch.get_float32_matmul_precision(),
            torch.get_num_threads(),
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
        )

    before = settings()
    with pytest.raises(RuntimeError, match="interrupted"), fp32_runtime():
        assert settings() == ("highest", 4, False, False, True)
        assert not torch.backends.cuda.matmul.allow_tf32
        raise RuntimeError("interrupted")
    assert settings() == before


def test_act_reference_checks_absolute_ensemble_and_rejects_family_mix(tmp_path, monkeypatch):
    import numpy as np
    from piper_policy.policy_execution import ACTChunkPredictor
    from piper_outcome_stack import task_c_reference as ref

    task = "push"
    path = tmp_path / "act.npz"
    chunk = np.arange(50, dtype=np.float32)[:, None] * np.ones((1, 7), np.float32) / 100
    expected = np.stack((chunk[0], (chunk[1] + np.exp(-0.01) * chunk[0]) / (1 + np.exp(-0.01))))
    np.savez(
        path,
        policy_type=np.array("act"),
        inference_precision=np.array("fp32"),
        tasks=np.array([task]),
        images=np.zeros((1, 480, 640, 3), np.uint8),
        states=np.zeros((1, 7), np.float32),
        expected_absolute_chunks=chunk[None],
        expected_ensemble_targets=expected[None],
    )
    with pytest.raises(ValueError, match="family"):
        ref.read_reference(path, task, "smolvla")
    with pytest.raises(ValueError, match="reference start IDs"):
        ref.read_reference(path, task, "act", start_ids=["start-01", "start-03"])
    reference = ref.read_reference(path, task, "act")
    with np.load(path) as old:
        attrs = {k: old[k] for k in old.files}
    np.savez(path, **attrs, start_ids=np.array(["start-03"]))
    assert ref.read_reference(path, task, "act", start_ids=["start-03"])["start_ids"].tolist() == [
        "start-03"
    ]
    with pytest.raises(ValueError, match="reference start IDs"):
        ref.read_reference(path, task, "act", start_ids=["start-01", "start-03"])
    model = NS(config=NS(chunk_size=50), reset=lambda: None)
    policy = ACTChunkPredictor(model, None, None)
    policy.configure_action_steps(1)
    policy.configure_temporal_ensemble(0.01)
    monkeypatch.setattr(policy, "predict", lambda image, state: chunk.copy())
    monkeypatch.setattr(ref, "recorded_target_check", lambda *args: {"status": "passed"})
    row = ref.verify_act_reference(policy, reference, None)[0]
    assert row["ensemble_error"]["joint_rad"] < 1e-6 and policy.ensemble_updates == 0
    reference["expected_ensemble_targets"][0, 1, 0] += 0.1
    with pytest.raises(ValueError, match="reference mismatch: sample=0 TE"):
        ref.verify_act_reference(policy, reference, None)


@pytest.mark.parametrize("family", ["act", "smolvla"])
def test_six_axis_references_keep_full_feedback_for_workspace(monkeypatch, family):
    import numpy as np
    from types import SimpleNamespace as NS
    from piper_outcome_stack import task_c_reference as ref

    state = np.array([0.01] * 6 + [0.0010])
    chunk = np.repeat(state[None, :6], 50, axis=0)
    recorded = dict(
        images=np.zeros((1, 480, 640, 3), np.uint8),
        states=state[None],
        expected_absolute_chunks=chunk[None],
        expected_ensemble_targets=chunk[None, :2],
        seeds=np.array([1]),
        rtc_seeds=np.array([2]),
        expected_rtc_chunks=chunk[None],
        expected_rtc_execution_chunks=chunk[None],
    )
    checks = []

    def verify(q, target, safety):
        assert len(q) == 7 and q[6] == state[6] and target.shape == (6,)
        checks.append(1)
        return {"status": "passed"}

    monkeypatch.setattr(ref, "recorded_target_check", verify)
    if family == "act":

        def execute(image, q, index):
            np.testing.assert_array_equal(q, state[:6])
            return chunk, index, True

        policy = NS(
            execution_chunk=execute,
            reset_execution=lambda: None,
            select_target=lambda c, chunk_index, new_chunk: c[chunk_index],
        )
        ref.verify_act_reference(policy, recorded, None)
        assert len(checks) == 2
    else:

        def predict(image, q, **kw):
            np.testing.assert_array_equal(q, state[:6])
            if "previous_model_actions" in kw:
                assert kw["previous_model_actions"].shape == (25, 6)
            return NS(actions=chunk, committed_model_actions=chunk, execution_actions=chunk)

        ex = NS(predictor=NS(predict_chunk=predict), n_action_steps=25, rtc_initial_delay=20)
        ref.verify_rtc_reference(ex, recorded, None)
        assert len(checks) == 51


def test_fixed_opening_trial_confirms_even_a_single_verified_start(c_config, monkeypatch):
    from piper_outcome_stack import task_c_execution as execution

    c_config["policy"].update(start_ids=["start-01"], fixed_gripper_m=0.0011)
    monkeypatch.setattr("builtins.input", lambda prompt: "3")
    with pytest.raises(ValueError, match="起点"):
        execution.trial_start(c_config, "run")
    monkeypatch.setattr("builtins.input", lambda prompt: "1")
    starts, selection = execution.trial_start(c_config, "run")
    assert starts == ["start-01"] and selection["position"] == "start-01"
    monkeypatch.setattr("builtins.input", lambda prompt: "q")
    assert execution.trial_start(c_config, "run") == (["start-01"], None)


@pytest.mark.parametrize("mode", ["check", "run"])
def test_c_trial_uses_selected_safety_without_mutating_the_capture_or_checkpoint(
    c_config, tmp_path, monkeypatch, mode
):
    base = tmp_path / "deployed.json"
    old = tmp_path / "original-safety.json"
    chosen = tmp_path / "test-safety.json"
    chosen.write_text(json.dumps({"workspace_lower_m": [0.05, -0.46, 0.007]}))
    c_config["robot"]["safety_path"] = str(old)
    c_config["task_c"]["recording_safety_path"] = "capture-10mm.json"
    base.write_text(json.dumps(c_config))
    prepare_stub(monkeypatch)
    stub = execution.prepare_policy

    def inspect(cfg, *args):
        assert cfg["robot"]["safety_path"] == str(chosen)
        return stub(cfg, *args)

    monkeypatch.setattr(execution, "prepare_policy", inspect)
    monkeypatch.setattr(execution, "run_segment", lambda *args: None)
    report = tmp_path / "trial.json"
    execution.execute(base, mode, report, safety_path=chosen)
    effective = json.loads(report.read_text())["config"]
    assert effective["robot"]["safety_path"] == str(chosen)
    assert effective["task_c"]["recording_safety_path"] == "capture-10mm.json"
    assert json.loads(base.read_text())["robot"]["safety_path"] == str(old)
