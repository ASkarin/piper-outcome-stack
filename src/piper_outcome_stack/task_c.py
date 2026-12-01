"""Stage C Push-T capture, data selection and operator-started trials."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

SKILL = "push_to_G"
POSITION = "start-03"
STARTS = {"start-01": "第一种", "start-02": "第二种", POSITION: "第三种"}
SESSION_GOALS = {"train": 50, "development": 6}
INSTRUCTION = "在桌面推动 T 块，使位置和朝向与目标 G 对齐，再退出观察区。"

# Stage C uses the closeout RTC settings and the validated full-precision inference path.
EXECUTION_RECIPE = {
    "inference_precision": "fp32",
    "control_hz": 50,
    "request_stride": 25,
    "denoising_steps": 10,
    "initial_delay_ticks": 20,
    "guidance": "native_joint6",
    "joint_lowpass": False,
    "gripper_projection": "zero",
    "action_padding": "t*initial_noise for25structural dimensions",
}


ACT_EXECUTION_RECIPE = {
    "inference_precision": "fp32",
    "control_hz": 50,
    "n_action_steps": 1,
    "temporal_ensemble_coeff": 0.01,
    "chunk_size": 50,
    "joint_representation": "relative",
}


def act_execution_settings(policy):
    """Resolve explicit or default ACT cadence and temporal-ensemble settings."""
    policy = policy or {}
    steps = policy.get("n_action_steps", ACT_EXECUTION_RECIPE["n_action_steps"])
    if "temporal_ensemble_coeff" in policy:
        coeff = policy["temporal_ensemble_coeff"]
    else:
        coeff = ACT_EXECUTION_RECIPE["temporal_ensemble_coeff"]
    if type(steps) is not int or not 1 <= steps <= ACT_EXECUTION_RECIPE["chunk_size"]:
        raise ValueError("C ACT n_action_steps must be an integer within 1..50")
    if coeff is not None and (type(coeff) not in (int, float) or not math.isfinite(coeff)):
        raise ValueError("C ACT temporal_ensemble_coeff must be null or a finite number")
    return steps, (None if coeff is None else float(coeff))


def smolvla_rtc_settings(policy):
    """Resolve explicit or default SmolVLA RTC cadence, denoising steps and initial delay."""
    policy = policy or {}
    stride = policy.get("request_stride", EXECUTION_RECIPE["request_stride"])
    steps = policy.get("denoising_steps", EXECUTION_RECIPE["denoising_steps"])
    delay = policy.get("initial_delay_ticks", EXECUTION_RECIPE["initial_delay_ticks"])
    if type(stride) is not int or not 1 <= stride < 50:
        raise ValueError("C SmolVLA request_stride must be an integer within 1..49")
    if steps not in (5, 10):
        raise ValueError("C SmolVLA denoising_steps must be 5 or 10")
    if type(delay) is not int or not 0 <= delay <= 50 - stride:
        raise ValueError("C SmolVLA initial_delay_ticks must fit within 50 - request_stride")
    return stride, steps, delay


def smolvla_joint_lowpass(policy):
    """Resolve explicit or default causal 5Hz Butterworth joint low-pass filter flag."""
    value = (policy or {}).get("joint_lowpass", EXECUTION_RECIPE["joint_lowpass"])
    if type(value) is not bool:
        raise ValueError("C SmolVLA joint_lowpass must be a boolean")
    return value


def smolvla_smoothing_settings(policy):
    """Resolve joint smoothing mode ('none'|'zero_phase_5hz'|'causal_5hz') and C1 swap blend steps."""
    policy = policy or {}
    lowpass = smolvla_joint_lowpass(policy)
    smoothing = policy.get("joint_smoothing")
    if smoothing is None:
        smoothing = "causal_5hz" if lowpass else "none"
    if smoothing not in ("none", "zero_phase_5hz", "causal_5hz"):
        raise ValueError(
            "C SmolVLA joint_smoothing must be 'none', 'zero_phase_5hz', or 'causal_5hz'"
        )
    if lowpass and smoothing == "none":
        raise ValueError("C SmolVLA joint_lowpass=True conflicts with joint_smoothing='none'")
    blend = policy.get("swap_blend_steps", 0)
    if type(blend) is not int or not 0 <= blend <= 25:
        raise ValueError("C SmolVLA swap_blend_steps must be an integer within 0..25")
    if smoothing == "causal_5hz" and blend > 0:
        raise ValueError("C SmolVLA causal_5hz cannot be combined with swap_blend_steps")
    return smoothing, blend


def smolvla_noise_scale(policy):
    """Resolve flow-matching initial noise scale in [0.0, 1.0] (1.0=standard Gaussian, 0.0=ODE)."""
    value = (policy or {}).get("noise_scale", 1.0)
    if type(value) not in (int, float) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("C SmolVLA noise_scale must be a finite number within [0.0, 1.0]")
    return float(value)


def smolvla_compile_mode(policy):
    """Resolve optional torch.compile mode (null, 'default', or 'reduce-overhead')."""
    value = (policy or {}).get("compile_mode")
    if value not in (None, "default", "reduce-overhead"):
        raise ValueError(
            "C SmolVLA compile_mode must be null, 'default', or 'reduce-overhead'"
        )
    return value


def text_field(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"C configuration requires {name}")
    return value


def select_task(config, *, position=POSITION):
    meta = config.get("task_c") or {}
    scene = (config.get("robot") or {}).get("scene") or {}
    if position not in STARTS:
        raise ValueError(f"Unknown Push-T start: {position}")
    context = {
        "task_family": "C",
        "skill_id": SKILL,
        "start_id": position,
        "scene_id": text_field(scene.get("scene_id"), "robot.scene.scene_id"),
        "start_condition": f"按{STARTS[position]}参考图摆放 T 块，保留自然复位误差。",
        "success_description": "推动 T 块对齐 G 的三个角标，撤开夹爪后 T 块保持对齐。",
    }
    if meta.get("position_id") != POSITION:
        raise ValueError(f"C requires position_id={POSITION}")
    for key in ("start_reference", "goal_reference"):
        value = text_field(meta.get(key), f"task_c.{key}")
        if key == "start_reference" and position != POSITION:
            value = str(Path(value).with_name(f"{position}.png"))
        if not Path(value).is_file():
            raise FileNotFoundError(f"C {key}: {value}")
        context[key] = value
    duration = meta.get("duration_s")
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("C configuration requires positive task_c.duration_s")
    return dict(task=INSTRUCTION, context=context, duration_s=duration, position=position)


def configure_recording(config, split):
    if split not in SESSION_GOALS:
        raise ValueError("C recording requires train or development")
    choices = {
        str(int(position.removeprefix("start-"))): select_task(config, position=position)["context"]
        for position in STARTS
    }
    cfg = deepcopy(config)
    capture = cfg.pop("task_c")
    if "recording_safety_path" in capture:
        cfg["robot"]["safety_path"] = text_field(
            capture["recording_safety_path"], "task_c.recording_safety_path"
        )
    cfg.pop("policy", None)
    dataset = cfg["dataset"]
    if dataset.get("fps") != 50:
        raise ValueError("C recording requires the 50Hz dataset contract")
    dataset.update(
        single_task=INSTRUCTION,
        episode_time_s=config["task_c"]["duration_s"],
        num_episodes=SESSION_GOALS[split],
    )
    cfg.update(
        recording_tasks=dict.fromkeys(choices, INSTRUCTION),
        recording_position=None,
        recording_split=split,
        recording_task_goal=None,
        recording_target_precision="fine",
        recording_context=None,
        recording_task_contexts=choices,
        recording_layout_description="按对应参考图摆放 T 块，终点为桌面三个角标 G。",
    )
    return cfg


def _fixed_capture_context(config, root):
    """Match a fixed-start capture to its published, operator-confirmed Dataset labels."""
    context = config.get("recording_context")
    if context and config.get("recording_position", context.get("start_id")) != context.get(
        "start_id"
    ):
        raise ValueError("manifest requires consistent C skill and start metadata")
    path = root / "operator-start-correction.json"
    if path.is_file():
        correction = json.loads(path.read_text())
        if (
            not context
            or config.get("recording_task_contexts") is not None
            or correction["source_capture"] != config["raw_root"]
            or correction["intended_split"] != config["recording_split"]
            or correction["recorded_context"] != context
        ):
            raise ValueError("C start correction does not match its original capture")
        updated = correction["effective_start"]
        context = {
            **context,
            **{k: updated[k] for k in ("start_id", "start_reference", "start_condition")},
        }
    return context


def capture_manifest(sessions):
    """Export successful C segments with their original session and chain grouping."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot_robot_outcome_piper.action_audit import verify_telemetry
    from .training_selection import is_successful_demonstration, xbox_outcomes

    sources = {"train": [], "development": []}
    session_splits, chain_splits, roots = {}, {}, set()
    for session in sessions:
        config = json.loads((Path(session) / "config.json").read_text())
        root = Path(config["dataset"]["root"]).resolve()
        if root in roots:
            raise ValueError(f"duplicate C dataset: {root}")
        roots.add(root)
        dataset = LeRobotDataset(config["dataset"]["repo_id"], root=root)
        verify_telemetry(root, dataset)
        outcomes = xbox_outcomes(root)
        split = config["recording_split"]
        if split not in sources:
            raise ValueError("C capture manifest supports train/development sessions")
        menu_contexts = config.get("recording_task_contexts")
        fixed_context = _fixed_capture_context(config, root)
        positions = set()
        segments, excluded = [], []
        required_precision = config.get("recording_target_precision")
        for index in range(dataset.num_episodes):
            outcome = outcomes.get(index)
            if outcome is None:
                raise ValueError(f"C episode {index} is missing its outcome label")
            context = outcome.get("task_context") or {}
            position = context.get("start_id")
            if (
                context.get("task_family") != "C"
                or context.get("skill_id") != SKILL
                or position not in STARTS
            ):
                raise ValueError("manifest requires consistent C skill and start metadata")
            if menu_contexts is None:
                expected_context = fixed_context
            else:
                key = outcome.get("task_id")
                expected_context = menu_contexts.get(key)
                if (
                    key != str(int(position.removeprefix("start-")))
                    or outcome.get("position_id") != position
                ):
                    raise ValueError("C episode menu choice differs from its start")
            if context != expected_context:
                raise ValueError("C episode context differs from its capture configuration")
            if outcome.get("position_id", position) != position:
                raise ValueError("C episode position differs from its capture configuration")
            if outcome["intended_split"] != split:
                raise ValueError("C episode split differs from its capture configuration")
            positions.add(position)
            source_session = outcome.get("source_session", outcome["session"])
            for groups, key in (
                (session_splits, source_session),
                (chain_splits, context.get("chain_id")),
            ):
                if key is not None:
                    if key in groups and groups[key] != split:
                        raise ValueError(f"C session/chain crosses data splits: {key}")
                    groups[key] = split
            exclusion = dict(episode=index, outcome=outcome["task_outcome"])
            if menu_contexts is not None:
                exclusion["start_id"] = position
            if not is_successful_demonstration(outcome):
                excluded.append(exclusion)
                continue
            if required_precision is not None:
                # Older targeted captures used one gain throughout each episode.
                counts = outcome.get("eligible_frames_by_precision")
                has_target = (
                    counts.get(required_precision, 0) > 0
                    if counts is not None
                    else outcome["precision"] == required_precision
                )
                if not has_target:
                    excluded.append(dict(exclusion, precision=outcome["precision"]))
                    continue
            task = outcome["task"]
            if dataset.meta.episodes["tasks"][index] != [task]:
                raise ValueError("C task text differs from converted dataset")
            frames = int(dataset.meta.episodes["dataset_to_index"][index]) - int(
                dataset.meta.episodes["dataset_from_index"][index]
            )
            segments.append(
                dict(
                    dataset_episode=index,
                    first_frame=0,
                    end_frame_exclusive=frames,
                    provenance=dict(
                        source_session=source_session,
                        source_episode=outcome.get("source_episode_index", index),
                        task=task,
                        split=split,
                        task_context=context,
                    ),
                )
            )
        source = dict(
            root=str(root),
            repo_id=dataset.repo_id,
            start_ids=sorted(positions),
            segments=segments,
            excluded=excluded,
        )
        if len(positions) == 1:
            source["start_id"] = next(iter(positions))
        sources[split].append(source)
    return dict(
        task_family="C", split_unit="source_session_and_chain", sources=sources, hardware_io=False
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("check", "run"):
        command = commands.add_parser(mode)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--safety-path", type=Path)
    manifest = commands.add_parser("manifest")
    manifest.add_argument("--session", type=Path, action="append", required=True)
    manifest.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "manifest":
        result = capture_manifest(args.session)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    else:
        from .task_c_execution import execute

        result = execute(args.config, args.mode, args.output, safety_path=args.safety_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
