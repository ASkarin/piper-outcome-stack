"""Warm-start fine-tune 3-joint Push-T P1-A ACT from ACT-P0 25k with frozen P0 normalizers."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time
from unittest.mock import patch

from accelerate import Accelerator
import numpy as np
from safetensors import safe_open
import torch
from torch.utils.data import Subset
from torchvision.transforms import v2

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
import lerobot.scripts.lerobot_train as upstream

from piper_outcome_stack.smolvla_training import make_views, write_json
from piper_outcome_stack.training import select_policy_inputs
from piper_outcome_stack.training_windows import pusht_clean_tail_weights, sampler_class
from piper_policy.policy_execution import ACTChunkPredictor
from piper_policy.smolvla import IMAGE_FEATURE
from piper_policy.training import act_processors, register_act_factory
from z_hygiene import compute_z_hygiene_multipliers


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def build_image_transform(cfg):
    if not cfg or not cfg.get("enable", False):
        return None
    return v2.ColorJitter(
        brightness=float(cfg.get("brightness", 0.1)),
        contrast=float(cfg.get("contrast", 0.1)),
        saturation=float(cfg.get("saturation", 0.1)),
    )


def verify_initial_weights(model, source):
    actual = model.state_dict()
    matched = 0
    with safe_open(
        str(Path(source) / "model.safetensors"), framework="pt", device="cpu"
    ) as tensors:
        for name in tensors.keys():
            require(name in actual, f"warm-start ACT tensor not loaded: {name}")
            expected = tensors.get_tensor(name)
            require(
                torch.equal(actual[name].detach().cpu(), expected.to(actual[name].dtype)),
                f"initial ACT tensor differs from warm-start checkpoint: {name}",
            )
            matched += 1
    require(matched > 0, "empty warm-start ACT checkpoint")
    return matched


def run(spec):
    root, output = Path(spec["run_root"]), Path(spec["output_dir"])
    warm_start_from = Path(spec["warm_start_from"]).resolve(strict=True)
    if output.exists() or (root / "training-status.json").exists():
        raise FileExistsError(output)
    jitter = build_image_transform(spec.get("photometric_jitter"))
    raw, development = make_views(spec, image_transform=jitter)
    counts = spec["demonstrations"]
    tail_cfg = spec.get("clean_tail_sampling", {})
    z_mult, z_summary = compute_z_hygiene_multipliers(raw, spec.get("z_hygiene"))
    weights, sampling_summary = pusht_clean_tail_weights(
        raw,
        counts["train"],
        counts["task_layout_cells"],
        middle_tail_frames=int(tail_cfg.get("middle_tail_frames", 49)),
        middle_tail_min_motion_deg=float(tail_cfg.get("middle_tail_min_motion_deg", 0.5)),
        motion_horizon=int(tail_cfg.get("motion_horizon", 10)),
        final_withdrawal_boost=float(tail_cfg.get("final_withdrawal_boost", 2.5)),
        final_tail_min_motion_deg=float(tail_cfg.get("final_tail_min_motion_deg", 0.2)),
        final_still_weight=float(tail_cfg.get("final_still_weight", 0.25)),
        boost_sessions=tail_cfg.get("boost_sessions"),
        boost_cell_fraction=tail_cfg.get("boost_cell_fraction"),
        frame_multipliers=z_mult,
    )
    if z_summary is not None:
        sampling_summary["z_hygiene"] = z_summary
    dev_ids = {(r["source_session"], r["source_episode"]) for r in development.lineage}
    require(
        len(dev_ids) == counts["development"], "original development demonstration count differs"
    )
    horizon = spec["input_contract"]["chunk_size"]
    axes = raw.actions.shape[-1]
    require(axes == 3, f"P1-A ACT expects 3-axis action_dim, got {axes}")

    opt, budget = spec["optimization"], spec["budget"]
    pcfg = ACTConfig(
        device="cuda",
        push_to_hub=False,
        use_amp=False,
        chunk_size=horizon,
        n_action_steps=horizon,
        input_features=select_policy_inputs(raw.meta.features, [IMAGE_FEATURE]),
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(axes,))},
        vision_backbone="resnet18",
        pretrained_backbone_weights=spec["initialization"]["backbone_weights"],
        optimizer_lr=opt["learning_rate"],
        optimizer_lr_backbone=opt["backbone_lr"],
    )
    pcfg.pretrained_path = warm_start_from
    pcfg.drop_n_last_frames = 0
    subset = Subset(
        development, development.evaluation_indices(spec["evaluation"]["samples_per_episode"])
    )
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=raw.repo_id,
            root=Path(spec["train_sources"][0]["root"]),
            eval_split=development.num_episodes / (raw.num_episodes + development.num_episodes),
        ),
        policy=pcfg,
        output_dir=output,
        job_name=spec["run_id"],
        seed=opt["seed"],
        batch_size=opt["batch_size"],
        num_workers=opt["num_workers"],
        steps=budget["max_steps"],
        log_freq=50,
        save_freq=budget["save_interval_steps"],
        eval_steps=budget["eval_interval_steps"],
        env_eval_freq=0,
    )
    cfg.resume = False
    cfg.dataset.image_transforms.enable = False
    cfg.wandb.enable = False
    root.mkdir(parents=True, exist_ok=True)
    representation_meta = dict(
        joint_representation="relative",
        horizon=horizon,
        active_axes=axes,
        internal_action=f"absolute {axes}-axis target at t+k minus observed state at t",
        physical_output="decoded full absolute rad chunk at the same generation anchor",
        warm_start_from=str(warm_start_from),
        frozen_processors_from=str(warm_start_from),
        state_std_floor_rad=spec.get("joint_state_std_floor_rad"),
        wrist="held at A outside policy",
        gripper="held at A outside policy",
    )
    write_json(
        root / "dataset-view.json",
        dict(
            train=sampling_summary,
            train_state_statistics=raw.meta.stats["observation.state"],
            frozen_processors_from=str(warm_start_from),
            photometric_jitter=spec.get("photometric_jitter"),
            development_demos=len(dev_ids),
            development_segments=development.num_episodes,
            data_manifest_sha256=spec["data_manifest_sha256"],
        ),
    )
    started = time.monotonic()
    status = dict(
        status="starting",
        updates=0,
        start_step=0,
        target_step=cfg.steps,
        hardware_io=False,
        fresh_optimizer=True,
        warm_start_from=str(warm_start_from),
        frozen_processors_from=str(warm_start_from),
        training_windows=len(raw),
        nonzero_anchors=sampling_summary["nonzero_anchors"],
        run_id=spec["run_id"],
        action_dim=axes,
        sampling=sampling_summary,
    )

    def save_status():
        status["wall_seconds"] = time.monotonic() - started
        write_json(root / "training-status.json", status)

    def processors(policy_cfg, **kwargs):
        return act_processors(policy_cfg, checkpoint=warm_start_from)

    official_update = upstream.update_policy
    official_make_policy = upstream.make_policy
    official_save = upstream.save_checkpoint
    created = []
    snapshots = {}

    def make_policy(*args, **kwargs):
        model = official_make_policy(*args, **kwargs)
        count = verify_initial_weights(model, warm_start_from)
        created.append(model)
        snapshots["backbone_conv1"] = model.model.backbone.conv1.weight.detach().cpu().clone()
        snapshots["action_head"] = model.model.action_head.weight.detach().cpu().clone()
        write_json(
            root / "initialization.json",
            dict(
                step=0,
                warm_start_from=str(warm_start_from),
                frozen_processors_from=str(warm_start_from),
                pretrained_tensors_equal=count,
                learning_rate=opt["learning_rate"],
                backbone_lr=opt["backbone_lr"],
                trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
            ),
        )
        return model

    def update(*args, **kwargs):
        if time.monotonic() - started > budget["max_wallclock_seconds"]:
            raise TimeoutError("ACT P1-A training exceeded wall-clock ceiling")
        _, batch, optimizer = args[1:4]
        if not status["updates"]:
            require(not optimizer.state, "warm-start ACT requires a fresh optimizer")
            status["first_batch_indices"] = batch["index"].detach().cpu().tolist()
            status["first_batch_valid_action_steps"] = (
                (~batch["action_is_pad"]).sum(dim=1).cpu().tolist()
            )
        updated = official_update(*args, **kwargs)
        require(
            all(np.isfinite(v) for v in updated[1].values() if isinstance(v, (float, int))),
            "nonfinite ACT objective",
        )
        status["updates"] += 1
        if status["updates"] == 1 or status["updates"] % 50 == 0 or status["updates"] == cfg.steps:
            with (root / "objective.jsonl").open("a") as f:
                f.write(json.dumps(dict(step=status["updates"], **updated[1])) + "\n")
            status.update(
                status="running",
                last_step=status["updates"],
                learning_rates=[g["lr"] for g in optimizer.param_groups],
                max_allocated_cuda_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
            )
            save_status()
        return updated

    def save(*args, **kwargs):
        official_save(*args, **kwargs)
        directory = Path(kwargs["checkpoint_dir"] if "checkpoint_dir" in kwargs else args[0])
        write_json(directory / "piper-spec.json", spec)
        pretrained = directory / "pretrained_model"
        if pretrained.exists():
            write_json(pretrained / "representation.json", representation_meta)

    save_status()
    try:
        torch.set_num_threads(4)
        with ExitStack() as stack:
            stack.enter_context(register_act_factory())
            for name, fn in [
                ("make_train_eval_datasets", lambda cfg: (raw, subset)),
                ("make_pre_post_processors", processors),
                ("EpisodeAwareSampler", sampler_class(raw, weights=weights)),
                ("make_policy", make_policy),
                ("update_policy", update),
                ("save_checkpoint", save),
            ]:
                stack.enter_context(patch.object(upstream, name, fn))
            upstream.train(
                cfg,
                accelerator=Accelerator(mixed_precision="no", step_scheduler_with_optimizer=False),
            )
        require(status["updates"] == cfg.steps, "ACT update count differs from requested budget")
        model = created[-1]
        deltas = dict(
            backbone_conv1=float(
                (model.model.backbone.conv1.weight.detach().cpu() - snapshots["backbone_conv1"])
                .abs()
                .max()
            ),
            action_head=float(
                (model.model.action_head.weight.detach().cpu() - snapshots["action_head"])
                .abs()
                .max()
            ),
        )
        status["parameter_update_max_abs"] = deltas
        require(
            deltas["backbone_conv1"] > 0.0 and deltas["action_head"] > 0.0, "ACT did not update"
        )
        cp = output / "checkpoints" / f"{cfg.steps:06d}" / "pretrained_model"
        write_json(cp / "representation.json", representation_meta)
        if spec.get("witness", False):
            item = development[0]
            rgb = item[IMAGE_FEATURE].permute(1, 2, 0).numpy()
            state = item["observation.state"].numpy()
            reloaded = ACTChunkPredictor.from_checkpoint(cp)
            pred = reloaded.predict(rgb, state)
            require(
                pred.shape == (horizon, axes) and np.isfinite(pred).all(),
                "ACT witness reloaded prediction invalid",
            )
            status["witness_reload"] = dict(
                shape=list(pred.shape),
                max_allocated_cuda_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
            )
        status.update(
            status="complete",
            last_step=cfg.steps,
            final_checkpoint=str(cp),
            max_allocated_cuda_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
        )
    except BaseException as err:
        status.update(status="failed", error=repr(err))
        raise
    finally:
        save_status()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.spec.read_text()))
