"""Small project CLI; LeRobot owns data, training, and checkpoint lifecycles."""

from __future__ import annotations

import argparse
import json
from pkgutil import resolve_name
import sys
from typing import Any

from .doctor import doctor_project
from .errors import OpsError, ValidationError
from .robot_doctor import robot_doctor


# Resolve only the selected handler so help and doctor work without optional dependencies.
# LeRobot workflows return library results. The other CLI handlers return exit codes.
_LEROBOT_WORKFLOWS = {
    "teleoperate": "lerobot_robot_outcome_piper.cli:teleoperate_main",
    "record": "lerobot_robot_outcome_piper.cli:record_main",
    "replay": "lerobot_robot_outcome_piper.cli:replay_main",
    "train": "piper_outcome_stack.training:train_main",
}

_CLI_TOOLS = {
    "prepare-training": "piper_outcome_stack.training_selection:main",
    "xbox-input": "piper_outcome_stack.ops.xbox_input:main",
    "xbox-preview": "piper_outcome_stack.ops.xbox_preview:main",
    "capture-timing": "piper_outcome_stack.ops.capture_timing:main",
    "teach-record": "lerobot_robot_outcome_piper.teach_record:main",
    "teach-collect": "lerobot_robot_outcome_piper.teach_record:collect_main",
    "teach-convert": "lerobot_robot_outcome_piper.teach_dataset:main",
    "xbox-convert": "lerobot_robot_outcome_piper.xbox_raw:main",
    "xbox-recover-sealed": "lerobot_robot_outcome_piper.xbox_recovery:main",
    "xbox-pauses": "lerobot_robot_outcome_piper.pause_review:main",
}


def _emit(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="piper-outcome-stack")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor")
    doctor.add_argument("--root", default=".")
    robot = commands.add_parser("robot")
    robot_actions = robot.add_subparsers(dest="robot_action", required=True)
    robot_actions.add_parser("doctor")
    audit = commands.add_parser("audit-dataset")
    audit.add_argument("--root", required=True)
    audit.add_argument("--repo-id", required=True)
    audit.add_argument("--raw-source", help="relocated source archive for a teach depth export")
    for name in (*_LEROBOT_WORKFLOWS, *_CLI_TOOLS):
        commands.add_parser(name, add_help=False)
    return parser


def _run(args: argparse.Namespace) -> Any:
    if args.command == "audit-dataset":
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot_robot_outcome_piper.action_audit import verify_telemetry

        dataset = LeRobotDataset(args.repo_id, root=args.root)
        if args.raw_source is not None:
            from lerobot_robot_outcome_piper.teach_dataset import audit_teach

            return audit_teach(args.root, dataset, raw_source=args.raw_source)
        return verify_telemetry(args.root, dataset)
    if args.command == "doctor":
        return doctor_project(args.root)
    if args.command == "robot" and args.robot_action == "doctor":
        return robot_doctor()
    raise ValidationError("unsupported command")


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args:
        name, *arguments = raw_args
        if name in _LEROBOT_WORKFLOWS:
            resolve_name(_LEROBOT_WORKFLOWS[name])(arguments)
            return 0
        if name in _CLI_TOOLS:
            return resolve_name(_CLI_TOOLS[name])(arguments)
    args = _parser().parse_args(raw_args)
    try:
        _emit(_run(args))
        return 0
    except OpsError as exc:
        print(
            json.dumps({"error": type(exc).__name__, "message": str(exc)}, sort_keys=True),
            file=sys.stderr,
        )
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
