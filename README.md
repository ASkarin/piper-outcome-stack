# PiPER OutcomeStack

PiPER OutcomeStack connects a standard AgileX PiPER arm to LeRobot for demonstration collection, ACT and SmolVLA training, deployment and evaluation. This repository contains the implementation and experiment configurations. The planning repository tracks the current evidence across real-robot learning and MuJoCo sim2real. [Project status and results](https://github.com/ASkarin/piper-outcome-stack-planning/blob/codex/stage2-closeout-20261017/PROJECT_STATUS.md)

## Entry points

| Task | Where to start |
|---|---|
| Set up a controller or training environment | [Controller setup and permissions](infra/local-controller/README.md) · [Training workflow and GPU jobs](infra/container/README.md) |
| Record with Xbox or convert a sealed session | [Operator commands](infra/local-controller/operator/README.md) · [Xbox controls](docs/operations/piper_xbox.md) · [Scene setup](docs/operations/piper_scene_collection.md) |
| Collect receive-only demonstrations | [Teach capture and next-frame action conversion](docs/operations/piper_teach_collection.md) |
| Run task C tabletop Push-T | [Push-T capture, per-episode start selection and policy checks](docs/operations/piper_task_c.md) |
| Reproduce A/B baselines | [Task A ACT runs](docs/reports/ACT实机全过程记录_20260929.md) · [Fixed B interfaces](docs/operations/stage2_interface_contract_20261017.md) · [SmolVLA training](experiments/smolvla_retrain_20261027/EXPERIMENT.md) · [RTC deployment](experiments/smolvla_50k_rtc_20261027/README.md) |
| Use MuJoCo | The independent `piper-simulation` repository owns the `piper-sim` CLI, scenes, replay, training and evaluation. [Locations and shared interfaces](docs/operations/piper_simulation.md) |
| Identify a run’s software and protocol | [Runtime configuration](configs/project.json) · [Preregistration snapshots](docs/preregistration/) · [Pinned upstream sources](THIRD_PARTY.md) |

## Collection and training

On the controller, `piper record` starts an Xbox session. For task C, use `piper record c` for training demonstrations and `piper record c --split development` for a separate development session. Select the physical start (01, 02 or 03) for each episode. C succeeds when the T aligns with all three marks at G and stays aligned after the gripper withdraws. Each policy exposes the starts verified for its checkpoint. [Stage C operator guide](docs/operations/piper_task_c.md)

New Xbox sessions record RGB at 640×480 and 60 fps with a 50 Hz control and Dataset rate. Saving seals the raw episode. `piper convert SESSION` builds an independently reloadable LeRobotDataset v3 offline, and `piper audit SESSION` checks its source telemetry. The real-CAN namespace uses `dataset.push_to_hub=false`. Upload a finalized dataset from the host namespace. Historical RGBD and 20 Hz data retain their original fields and timing. [Operator workflow](infra/local-controller/operator/README.md) · [Camera data and policy inputs](docs/operations/camera_rgbd.md)

`piper-outcome-stack prepare-training` selects successful, valid Xbox demonstrations. The project training entry selects policy inputs and delegates training and checkpoint resume to LeRobot. Keep the source revision, configuration, data version, environment and run identifier with the result. Raw data, videos and weights belong in the run or artifact store. [Training workflow](infra/container/README.md)

## PiPER plugin and hardware control

The in-tree package registers `outcome_piper` and `outcome_piper_xbox` with LeRobot. The public robot action has six joint positions in radians and the total gripper opening in metres. Camera fields follow the capture configuration. Each policy declares the fields it consumes. Fault codes, timestamps and receive frequencies are saved in telemetry. Shared model and execution code lives in [piper_policy](packages/piper_policy/README.md).

The default `read_only` mode observes the arm and rejects motion commands. In a motion session, `connect()` validates the connection and observes feedback. A separate `enable()` confirms fresh CAN/J mode and six driver flags before accepting motion. The plugin checks live firmware compatibility, workspace and step limits before dispatch. SDK commands use the configured speed and gripper force. The operator starts every hardware run. [Bring-up procedure](docs/operations/piper_bringup.md) · [Official SDK and hardware references](docs/operations/piper_integration_sources.md)

Releasing the Xbox shoulder requests a fixed-position hold. B requests a latched electronic stop. With healthy feedback and CAN, input loss or a stalled control loop requests a hold. Failure to establish the hold triggers an electronic stop. The arm has no brake and can descend. `disconnect()` releases resources without homing, resetting or disabling the arm. [Xbox hold and stop behavior](docs/operations/piper_xbox.md)

For direct plugin callers, `get_servo_status()` reports joint and gripper enable bits, driver faults and receipt times. Stale or disconnected joint feedback yields `UNKNOWN`. `disable(include_gripper=False)` removes joint torque while retaining gripper torque. Passing `True` also disables the gripper. Both require fresh confirmation. Administrator hardware debugging and authorized collection can use the validated editable checkout with the source diff, environment and configuration recorded. [Controller permissions and releases](infra/local-controller/README.md)

## Commands and verification

```bash
piper-outcome-stack --help
piper-outcome-stack doctor --root .
piper-outcome-stack audit-dataset --root "<dataset-root>" --repo-id "<exact-repo-id>"
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

`doctor` accepts a Git checkout or a completed Git-archive release with `.piper-release-complete`. For daily changes, run the affected offline checks. Stage merges, releases and substantial cross-module changes use the full checks. [Repository validation rules](AGENTS.md)
