"""C single-skill binding to the existing RTC and PiPER motion lifecycle."""

from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from .task_c import (
    ACT_EXECUTION_RECIPE,
    EXECUTION_RECIPE,
    POSITION,
    act_execution_settings,
    select_task,
    smolvla_compile_mode,
    smolvla_joint_lowpass,
    smolvla_noise_scale,
    smolvla_rtc_settings,
    smolvla_smoothing_settings,
    text_field,
)


def trial_start(config, mode):
    """Take the physical setup from the model's allowed starts, before connecting to devices."""
    policy = config.get("policy") or {}
    starts = policy.get("start_ids", [POSITION])
    if (
        not isinstance(starts, list)
        or not starts
        or not all(isinstance(s, str) for s in starts)
        or len(set(starts)) != len(starts)
    ):
        raise ValueError("C policy start_ids must list distinct trial starts")
    options = {}
    for position in starts:
        selected = select_task(config, position=position)
        options[str(int(position.removeprefix("start-")))] = selected
    if mode == "check" or (len(options) == 1 and policy.get("fixed_gripper_m") is None):
        return starts, next(iter(options.values()))
    print("本轮 T 块起点", flush=True)
    for key, selected in options.items():
        print(
            f"{key}  {selected['position']}  {selected['context']['start_reference']}", flush=True
        )
    choice = input(f"摆好 T 块后选 {' / '.join(options)}，q 退出：").strip()
    if choice == "q":
        return starts, None
    if choice not in options:
        raise ValueError(f"请选择已列出的起点 {' / '.join(options)}")
    return starts, options[choice]


def prepare_policy(config, selected, directory):
    """Load configuration/model and check recorded inputs; no device construction."""
    import draccus
    import torch
    from lerobot.robots.config import RobotConfig
    from lerobot.teleoperators.config import TeleoperatorConfig
    from lerobot_robot_outcome_piper.config import OutcomePiperConfig, OutcomePiperXboxConfig
    from lerobot_robot_outcome_piper.gripper_reference import GripperReferenceSettings
    from lerobot_robot_outcome_piper.safety import load_motion_safety
    from piper_policy.smolvla import SmolVLAChunkPredictor
    from piper_policy.smolvla_execution import AsyncSmolVLAExecutor
    from .task_c_reference import read_reference, verify_act_reference, verify_rtc_reference

    if not isinstance(config.get("robot"), dict) or not isinstance(config.get("teleop"), dict):
        raise ValueError("C requires actual robot and teleop configurations")
    robot_cfg = draccus.decode(RobotConfig, config["robot"])
    teleop_cfg = draccus.decode(TeleoperatorConfig, config["teleop"])
    if not isinstance(robot_cfg, OutcomePiperConfig) or robot_cfg.execution_mode != "motion":
        raise ValueError("C requires the explicit PiPER motion configuration")
    if not isinstance(teleop_cfg, OutcomePiperXboxConfig) or teleop_cfg.control_hz != 50:
        raise ValueError("C uses the existing measured Xbox configuration at50Hz")
    if robot_cfg.capture_timing is None or teleop_cfg.gripper_reference is None:
        raise ValueError("C requires capture timing and measured continuous gripper settings")
    if teleop_cfg.work_joint_rad is None or teleop_cfg.work_gripper_m is None:
        raise ValueError("C startup requires the configured A work pose and gripper opening")
    safety = load_motion_safety(robot_cfg.safety_path)
    gripper = GripperReferenceSettings(**teleop_cfg.gripper_reference)
    policy = config.get("policy") or {}
    key = selected["context"]["skill_id"]

    def asset(value, name):
        path = Path(text_field(value, name))
        path = path if path.is_absolute() else directory / path
        if not path.exists():
            raise FileNotFoundError(f"missing C {name}: {path}")
        return path

    family = policy.get("type", "smolvla")
    if family not in ("smolvla", "act"):
        raise ValueError(f"unknown C policy family: {family}")
    checkpoint = asset(policy.get("checkpoint"), "policy.checkpoint")
    reference = asset((policy.get("reference_inputs") or {}).get(key), f"reference_inputs.{key}")
    fixed = policy.get("fixed_gripper_m")
    fixed_wrist = policy.get("fixed_wrist_rad")
    if fixed_wrist is not None:
        if fixed is None:
            raise ValueError("fixed_wrist_rad requires fixed_gripper_m at the A work pose")
        if (
            not isinstance(fixed_wrist, list)
            or len(fixed_wrist) != 3
            or not all(type(v) in (int, float) and math.isfinite(v) for v in fixed_wrist)
        ):
            raise ValueError("fixed_wrist_rad must list three finite wrist angles in radians")
        for idx, (val, work_val, lo, hi) in enumerate(
            zip(
                fixed_wrist,
                teleop_cfg.work_joint_rad[3:6],
                safety.joint_lower[3:6],
                safety.joint_upper[3:6],
                strict=True,
            ),
            start=4,
        ):
            if not math.isclose(val, work_val, rel_tol=0, abs_tol=1e-12) or not lo <= val <= hi:
                raise ValueError(f"fixed_wrist_rad J{idx} must match configured A work pose")
        fixed_wrist = [float(v) for v in fixed_wrist]
    axes = 3 if fixed_wrist is not None else (6 if fixed is not None else 7)
    if fixed is not None and (
        type(fixed) not in (int, float)
        or not math.isclose(fixed, teleop_cfg.work_gripper_m, rel_tol=0, abs_tol=1e-12)
        or not safety.gripper_lower <= fixed <= safety.gripper_upper
    ):
        raise ValueError("fixed gripper must match the configured A work opening")
    recorded = read_reference(
        reference, selected["task"], family, start_ids=policy.get("start_ids"), action_dim=axes
    )
    print(f"正在加载 Push-T {family} FP32 模型并核对录制参考。", flush=True)
    if family == "act":
        from piper_policy.policy_execution import ACTChunkPredictor

        predictor = ACTChunkPredictor.from_checkpoint(checkpoint)
    else:
        vlm = asset(policy.get("vlm_assets"), "policy.vlm_assets")
        predictor = SmolVLAChunkPredictor.from_checkpoint(
            checkpoint, task=selected["task"], vlm_assets=vlm
        )
    if predictor.action_dim != axes:
        raise ValueError("checkpoint dimensions do not match the selected gripper/wrist mode")
    predictor.model.float()
    predictor.model.config.use_amp = False
    if family == "act":
        n_action_steps, te_coeff = act_execution_settings(policy)
        predictor.configure_action_steps(n_action_steps)
        predictor.configure_temporal_ensemble(te_coeff)
        executor = predictor
        checks = verify_act_reference(executor, recorded, safety, fixed_wrist_rad=fixed_wrist)
        scope = (
            "FP32 absolute ACT chunks and consecutive execution targets on recorded inputs"
        )
    else:
        stride, num_steps, initial_delay = smolvla_rtc_settings(policy)
        joint_lowpass = smolvla_joint_lowpass(policy)
        joint_smoothing, swap_blend_steps = smolvla_smoothing_settings(policy)
        noise_scale = smolvla_noise_scale(policy)
        compile_mode = smolvla_compile_mode(policy)
        if noise_scale != 1.0 or hasattr(predictor, "configure_noise_scale"):
            predictor.configure_noise_scale(noise_scale)
        if compile_mode is not None:
            print(f"正在启用严格 FP32 torch.compile({compile_mode}) 并预热。", flush=True)
            predictor.configure_compile(compile_mode)
        executor = AsyncSmolVLAExecutor(
            predictor,
            request_stride=stride,
            joint_lowpass=joint_lowpass,
            joint_smoothing=joint_smoothing,
            swap_blend_steps=swap_blend_steps,
            action_dim=axes,
            rtc_num_steps=num_steps,
            rtc_initial_delay=initial_delay,
        )
        checks = verify_rtc_reference(executor, recorded, safety, fixed_wrist_rad=fixed_wrist)
        scope = "FP32 first chunks, locally rebuilt RTC prefixes and projected targets on recorded inputs"
    if "start_ids" in recorded:
        for row, start in zip(checks, recorded["start_ids"].tolist(), strict=True):
            row["start_id"] = start
    torch.manual_seed(42)
    evidence = dict(
        checkpoint=str(checkpoint),
        startup_work_pose=dict(
            name="A",
            target_joints_rad=list(teleop_cfg.work_joint_rad),
            target_gripper_m=teleop_cfg.work_gripper_m,
        ),
        reference_inputs=str(reference),
        reference_errors=checks,
        reference_scope=scope,
        inference_settings=dict(
            use_amp=predictor.model.config.use_amp,
            matmul_precision=torch.get_float32_matmul_precision(),
            cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
        ),
        safety=asdict(safety),
        gripper_reference=asdict(gripper),
        policy_action_dim=axes,
        fixed_gripper_m=teleop_cfg.work_gripper_m if fixed is not None else None,
        fixed_wrist_rad=list(fixed_wrist) if fixed_wrist is not None else None,
    )
    return robot_cfg, teleop_cfg, safety, gripper, executor, evidence


def run_segment(robot_cfg, teleop_cfg, safety, gripper, predictor, selected, report, output):
    from lerobot_robot_outcome_piper import OutcomePiper, OutcomePiperXbox
    from lerobot_robot_outcome_piper.capture_gc import CaptureGC
    from lerobot_robot_outcome_piper.input_safety import motion_input_safety_scope
    from lerobot_robot_outcome_piper.robot import PiperState
    from lerobot_robot_outcome_piper.teleop_control import TeleopControl
    from .policy_motion import PolicyInput, run_policy_trial
    from .policy_rgb_recording import PolicyRGBRecorder

    from .policy_startup import confirm_work_pose, prepare_work_pose

    print(selected["context"]["start_condition"])
    print(f"Push-T｜{selected['position']}｜{selected['task']}  上限 {selected['duration_s']} 秒")
    if not confirm_work_pose(teleop_cfg, input_fn=input):
        report.update(status="cancelled_before_connection", policy_actions_sent=0)
        return
    with ExitStack() as resources:
        guard = CaptureGC()
        guard.prepare()
        guard.start()
        resources.callback(guard.stop)
        recorder = PolicyRGBRecorder(output.with_name(output.stem + "-rgb"))

        def close_recorder():
            report["rgb_recording"] = recorder.close()

        resources.callback(close_recorder)
        control = TeleopControl()
        robot, teleop = OutcomePiper(robot_cfg), OutcomePiperXbox(teleop_cfg)

        def close_teleop():
            try:
                teleop.disconnect()
            except Exception as exc:
                report["teleop_disconnect_error"] = str(exc)
                raise

        def close_robot():
            try:
                robot.disconnect()
            except Exception as exc:
                report["disconnect_error"] = str(exc)
                raise
            finally:
                report.update(
                    stop_outcome=robot.stop_outcome,
                    stop_error=robot.stop_error,
                    last_action_telemetry=robot.last_action_telemetry,
                )

        resources.callback(close_teleop)
        resources.callback(close_robot)
        robot.configure_teleoperation(control, teleop_cfg.hold_settings())
        with motion_input_safety_scope():
            try:
                report["hardware_io"] = True
                teleop.connect()
                inputs = PolicyInput(teleop, robot)
                inputs.poll()
                robot.camera_input_poll = inputs.poll
                robot.emergency_stop_poll = teleop.poll_emergency_stop
                robot.connect()
                robot.enable()
                startup = prepare_work_pose(robot, teleop, control, teleop_cfg, report["rows"])
                report["startup_A"] = startup
                if not startup["hold_confirmed"]:
                    raise RuntimeError("A work pose preparation ended without a confirmed hold")
                if startup["status"] == "cancelled_held":
                    report.update(
                        status="startup_cancelled_held", hold_confirmed=True, policy_actions_sent=0
                    )
                    return
                if startup["status"] != "arrived_held":
                    raise RuntimeError(f"unexpected A work pose result: {startup['status']}")
                report.update(
                    run_policy_trial(
                        robot,
                        teleop,
                        control,
                        predictor,
                        safety,
                        report["rows"],
                        max_actions=math.ceil(50 * selected["duration_s"]),
                        max_run_s=selected["duration_s"],
                        frame_recorder=recorder,
                        record_action_chunks=True,
                        gripper_reference_settings=gripper
                        if report.get("fixed_gripper_m") is None
                        else None,
                        fixed_gripper_m=report.get("fixed_gripper_m"),
                        fixed_wrist_rad=report.get("fixed_wrist_rad"),
                    )
                )
            except (Exception, KeyboardInterrupt) as exc:
                if robot.state is PiperState.ACTIVE:
                    robot.request_input_fault(exc)
                raise


def execute(config_path, mode, output, *, safety_path=None):
    if mode not in ("check", "run"):
        raise ValueError("C execution requires check or run")
    config_path, output = Path(config_path), Path(output)
    report = dict(
        status="preparing",
        task_family="C",
        mode=mode,
        hardware_io=False,
        recipe={**EXECUTION_RECIPE, "seed": 42},
        rows=[],
        created_utc=datetime.now(timezone.utc).isoformat(),
        outcome_scope="single skill; program/hold status is not a physical task outcome",
        source=str(Path(__file__).resolve()),
    )
    from .task_c_reference import fp32_runtime

    with output.open("x") as stream, ExitStack() as runtime:
        predictor = None
        try:
            runtime.enter_context(fp32_runtime())
            config = json.loads(config_path.read_text())
            if safety_path is not None:
                config["robot"]["safety_path"] = str(Path(safety_path).resolve(strict=True))
            policy = config.get("policy") or {}
            family = policy.get("type", "smolvla")
            if family == "act":
                n_action_steps, te_coeff = act_execution_settings(policy)
                recipe = {
                    **ACT_EXECUTION_RECIPE,
                    "n_action_steps": n_action_steps,
                    "temporal_ensemble_coeff": te_coeff,
                    "seed": 42,
                }
            else:
                stride, num_steps, initial_delay = smolvla_rtc_settings(policy)
                joint_smoothing, swap_blend_steps = smolvla_smoothing_settings(policy)
                noise_scale = smolvla_noise_scale(policy)
                compile_mode = smolvla_compile_mode(policy)
                recipe = {
                    **EXECUTION_RECIPE,
                    "request_stride": stride,
                    "denoising_steps": num_steps,
                    "initial_delay_ticks": initial_delay,
                    "joint_lowpass": joint_smoothing != "none",
                    "joint_smoothing": joint_smoothing,
                    "swap_blend_steps": swap_blend_steps,
                    "noise_scale": noise_scale,
                    "compile_mode": compile_mode,
                    "seed": 42,
                }
            report.update(
                policy_type=family,
                policy_variant=policy.get("variant", "original"),
                recipe=recipe,
                config=config,
            )
            if policy.get("fixed_gripper_m") is not None:
                report["recipe"]["gripper"] = "held_at_A"
                if policy.get("fixed_wrist_rad") is not None:
                    report["recipe"]["wrist"] = "held_at_A"
                if family == "smolvla":
                    pad_dims = 29 if policy.get("fixed_wrist_rad") is not None else 26
                    report["recipe"].update(
                        gripper_projection="none",
                        action_padding=f"t*initial_noise for {pad_dims} structural dimensions",
                    )
            starts, selected = trial_start(config, mode)
            report["available_start_ids"] = starts
            if selected is None:
                report.update(status="cancelled_before_connection", policy_actions_sent=0)
            else:
                report.update(
                    task=selected["task"],
                    task_context=selected["context"],
                    position=selected["position"],
                    max_run_s=selected["duration_s"],
                )
                robot_cfg, teleop_cfg, safety, gripper, predictor, evidence = prepare_policy(
                    config, selected, config_path.resolve().parent
                )
                report.update(evidence)
                if mode == "check":
                    report.update(status="software_check_completed")
                else:
                    run_segment(
                        robot_cfg, teleop_cfg, safety, gripper, predictor, selected, report, output
                    )
        except (Exception, KeyboardInterrupt) as exc:
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            try:
                if predictor is not None:
                    predictor.reset_execution()
            except Exception as exc:
                report.update(status="failed", executor_cleanup_error=str(exc))
                raise
            finally:
                json.dump(report, stream, indent=2, ensure_ascii=False)
                stream.write("\n")
    return {key: value for key, value in report.items() if key not in ("rows", "config")}
