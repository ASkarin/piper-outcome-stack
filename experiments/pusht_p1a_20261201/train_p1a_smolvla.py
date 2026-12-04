"""Warm-start fine-tune 3-joint Push-T P1-A SmolVLA from P0b 30k with frozen P0 normalizers."""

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

from lerobot.policies.factory import make_pre_post_processors as upstream_make_processors
import lerobot.scripts.lerobot_train as upstream
from piper_outcome_stack.smolvla_training import (
    make_views,
    parameter_report,
    training_config,
    write_json,
)
from piper_outcome_stack.training_windows import pusht_clean_tail_weights, sampler_class
from piper_policy.policy_execution import validate_action_processors
from piper_policy.smolvla import (
    IMAGE_FEATURE,
    SmolVLAChunkPredictor,
    configure_vision_unfreeze,
)
from z_hygiene import (
    apply_action_z_floor,
    apply_session_action_z_bump,
    compute_hover_descent_multipliers,
    compute_z_hygiene_multipliers,
    reproject_sessions_to_a_wrist,
)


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
            require(name in actual, f"warm-start tensor not loaded: {name}")
            expected = tensors.get_tensor(name)
            require(
                torch.equal(actual[name].detach().cpu(), expected.to(actual[name].dtype)),
                f"initial tensor differs from warm-start checkpoint: {name}",
            )
            matched += 1
    require(matched > 0, "empty warm-start checkpoint")
    return matched


def witness_reload_and_rtc(checkpoint, development, live_model, pre, post, vlm_assets):
    item = development[0]
    image = item[IMAGE_FEATURE].permute(1, 2, 0).numpy()
    state = item["observation.state"].numpy()
    task = item["task"]
    epsilon = np.random.default_rng(123).standard_normal((1, 50, 32)).astype(np.float32)

    live_model.eval()
    live = SmolVLAChunkPredictor(live_model, pre, post, task)
    live_chunk = live.predict_chunk(image, state, noise=epsilon).actions

    reloaded = SmolVLAChunkPredictor.from_checkpoint(checkpoint, task=task, vlm_assets=vlm_assets)
    reloaded.model.eval()
    flow = reloaded.model.model
    original = flow.denoise_step
    checks = []

    def checked(prefix_pad_masks, past_key_values, x_t, timestep):
        axes = reloaded.action_dim
        expected = timestep[:, None, None] * torch.as_tensor(epsilon, device=x_t.device)[..., axes:]
        err = float((x_t[..., axes:] - expected).abs().max())
        require(err == 0.0, f"inference padding left t*epsilon path: {err}")
        checks.append(err)
        return original(prefix_pad_masks, past_key_values, x_t, timestep)

    flow.denoise_step = checked
    try:
        first_pack = reloaded.predict_chunk(image, state, noise=epsilon)
    finally:
        flow.denoise_step = original

    reload_diff = float(np.abs(first_pack.actions - live_chunk).max())
    require(
        first_pack.actions.shape == (50, reloaded.action_dim)
        and np.isfinite(first_pack.actions).all()
        and reload_diff <= 1e-4
        and len(checks) == reloaded.model.config.num_steps == 10,
        f"reload check failed: shape={first_pack.actions.shape}, diff={reload_diff}, steps={len(checks)}",
    )

    reloaded.configure_rtc(True, num_steps=10, guidance="native_joint6")
    shifted_state = state.copy()
    shifted_state[0] += 0.05
    prefix = reloaded.encode_execution_actions(
        first_pack.execution_actions[10:], anchor_state=shifted_state
    )
    rtc_pack = reloaded.predict_chunk(
        image,
        shifted_state,
        noise=epsilon,
        previous_model_actions=prefix,
        inference_delay=7,
        overlap_steps=len(prefix),
        gripper_lower_bound="zero",
    )
    require(
        rtc_pack.actions.shape == (50, reloaded.action_dim)
        and np.isfinite(rtc_pack.actions).all(),
        "RTC witness prediction invalid",
    )
    return dict(
        shape=list(first_pack.actions.shape),
        is_relative_action=reloaded.is_relative_action,
        padding_steps_checked=len(checks),
        padding_max_error=max(checks),
        reload_max_abs_diff=reload_diff,
        rtc_reanchored_finite=True,
    )


def run(spec):
    root, output = Path(spec["run_root"]), Path(spec["output_dir"])
    warm_start_from = Path(spec["warm_start_from"]).resolve(strict=True)
    require(
        not output.exists() and not (root / "training-status.json").exists(),
        f"run already started: {root}",
    )
    require(
        Path(spec["source_checkpoint"]).resolve(strict=True) == warm_start_from,
        "warm-start spec must set source_checkpoint == warm_start_from",
    )
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    jitter = build_image_transform(spec.get("photometric_jitter"))
    raw, development = make_views(spec, image_transform=jitter)
    reproj_summary = reproject_sessions_to_a_wrist(raw, spec.get("reproject_to_a_wrist"))
    counts = spec["demonstrations"]
    tail_cfg = spec.get("clean_tail_sampling", {})
    z_mult, z_summary = compute_z_hygiene_multipliers(raw, spec.get("z_hygiene"))
    hd_mult, hd_summary = compute_hover_descent_multipliers(raw, spec.get("hover_descent_reweight"))
    if z_mult is not None and hd_mult is not None:
        combined_mult = z_mult * hd_mult
    else:
        combined_mult = z_mult if z_mult is not None else hd_mult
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
        session_group_fractions=tail_cfg.get("session_group_fractions"),
        frame_multipliers=combined_mult,
    )
    if reproj_summary is not None:
        sampling_summary["reproject_to_a_wrist"] = reproj_summary
    if z_summary is not None:
        sampling_summary["z_hygiene"] = z_summary
    if hd_summary is not None:
        sampling_summary["hover_descent_reweight"] = hd_summary
    action_bump_summary = apply_session_action_z_bump(raw, spec.get("action_z_bump"))
    if action_bump_summary is not None:
        sampling_summary["action_z_bump"] = action_bump_summary
    action_floor_summary = apply_action_z_floor(raw, spec.get("action_z_floor"))
    if action_floor_summary is not None:
        sampling_summary["action_z_floor"] = action_floor_summary
    require(
        len({(x["source_session"], x["source_episode"]) for x in development.lineage})
        == counts["development"],
        "development original-demo count differs",
    )
    encoding = spec.get("action_encoding", "relative")
    require(encoding == "relative", f"P1-A SmolVLA expects relative action encoding, got {encoding}")
    axes = raw.actions.shape[-1]
    require(axes == 3, f"P1-A SmolVLA expects 3-axis action_dim, got {axes}")

    subset = Subset(
        development, development.evaluation_indices(spec["evaluation"]["samples_per_episode"])
    )
    cfg = training_config(spec, raw, development)
    cfg.resume = False
    if "decay_lr" in spec["optimization"]:
        cfg.policy.scheduler_decay_lr = float(spec["optimization"]["decay_lr"])
    cfg.policy.drop_n_last_frames = 0
    cfg.policy.num_steps = 10
    require(
        cfg.policy.max_state_dim == cfg.policy.max_action_dim == 32
        and tuple(cfg.policy.action_feature.shape) == (axes,),
        "physical/padded dimensions differ",
    )

    unfreeze_vision = bool(spec["optimization"].get("unfreeze_vision", True))
    vision_lr = spec["optimization"].get("vision_lr")
    grad_accum = int(spec["optimization"].get("gradient_accumulation_steps", 1))
    require(grad_accum >= 1, "gradient_accumulation_steps must be >= 1")

    representation_meta = dict(
        joint_representation=encoding,
        horizon=spec["input_contract"]["chunk_size"],
        active_axes=axes,
        unfreeze_vision=unfreeze_vision,
        vision_lr=vision_lr,
        warm_start_from=str(warm_start_from),
        frozen_processors_from=str(warm_start_from),
        wrist="held at A outside policy",
        gripper="held at A outside policy",
    )
    result = dict(
        status="starting",
        arm=spec["arm"],
        action_encoding=encoding,
        action_dim=axes,
        unfreeze_vision=unfreeze_vision,
        vision_lr=vision_lr,
        gradient_accumulation_steps=grad_accum,
        start_step=0,
        target_step=cfg.steps,
        updates=0,
        warm_start_from=str(warm_start_from),
        frozen_processors_from=str(warm_start_from),
        fresh_optimizer=True,
        hardware_io=False,
        sampling=sampling_summary,
    )
    write_json(
        root / "dataset-view.json",
        dict(
            train=sampling_summary,
            train_state_statistics=raw.meta.stats["observation.state"],
            train_action_statistics=raw.meta.stats["action"],
            frozen_processors_from=str(warm_start_from),
            photometric_jitter=spec.get("photometric_jitter"),
            development_demos=counts["development"],
            development_segments=development.num_episodes,
            data_manifest_sha256=spec["data_manifest_sha256"],
        ),
    )

    started = time.monotonic()
    created_models = []
    created_processors = []
    snapshots = {}

    def save_status():
        result["wall_seconds"] = time.monotonic() - started
        write_json(root / "training-status.json", result)

    original_policy, original_update, original_save = (
        upstream.make_policy,
        upstream.update_policy,
        upstream.save_checkpoint,
    )

    def make_policy(*args, **kwargs):
        model = original_policy(*args, **kwargs)
        count = verify_initial_weights(model, warm_start_from)
        if unfreeze_vision:
            configure_vision_unfreeze(model, vision_lr=vision_lr)
        created_models.append(model)
        vlm_model = model.model.vlm_with_expert.get_vlm_model()
        snapshots["vision"] = next(vlm_model.vision_model.parameters()).detach().cpu().clone()
        snapshots["connector"] = next(vlm_model.connector.parameters()).detach().cpu().clone()
        snapshots["text"] = next(vlm_model.text_model.parameters()).detach().cpu().clone()
        snapshots["state_proj"] = model.model.state_proj.weight.detach().cpu().clone()
        write_json(
            root / "initialization.json",
            dict(
                pretrained_tensors_equal=count,
                step=0,
                warm_start_from=str(warm_start_from),
                frozen_processors_from=str(warm_start_from),
                unfreeze_vision=unfreeze_vision,
                vision_lr=vision_lr,
                learning_rate=cfg.policy.optimizer_lr,
                decay_lr=cfg.policy.scheduler_decay_lr,
                parameters=parameter_report(model),
            ),
        )
        return model

    def processors(policy_cfg, **kwargs):
        overrides = {
            "device_processor": {"device": policy_cfg.device},
            "tokenizer_processor": {
                "tokenizer_name": str(Path(spec["vlm_assets"]).resolve(strict=True))
            },
        }
        pre, post = upstream_make_processors(
            policy_cfg,
            pretrained_path=warm_start_from,
            preprocessor_overrides=overrides,
        )
        validate_action_processors(pre, post, encoding, action_dim=axes)
        created_processors.append((pre, post))
        return pre, post

    def update(*args, **kwargs):
        if time.monotonic() - started > spec["budget"]["max_wallclock_seconds"]:
            raise TimeoutError("fixed training wall-clock ceiling reached")
        model, batch, optimizer = args[1], args[2], args[3]
        if result["updates"] == 0:
            require(not optimizer.state, "warm-start fine-tune must use a fresh optimizer")
            expected_groups = 2 if unfreeze_vision else 1
            require(
                len(optimizer.param_groups) == expected_groups,
                f"expected {expected_groups} optimizer groups, got {len(optimizer.param_groups)}",
            )
            actions, state = model.prepare_action(batch), model.prepare_state(batch)
            require(
                actions.shape[-1] == state.shape[-1] == 32
                and torch.count_nonzero(actions[..., axes:])
                == torch.count_nonzero(state[..., axes:])
                == 0,
                "nonzero structural state/action padding",
            )
            result["first_batch_indices"] = batch["index"].detach().cpu().tolist()
            result["first_batch_valid_action_steps"] = (
                (~batch["action_is_pad"]).sum(dim=1).cpu().tolist()
            )
            if spec.get("witness", False):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = model.forward(batch)
                    tail_grad = torch.autograd.grad(loss, model.model.action_out_proj.weight)[0]
                    require(
                        torch.count_nonzero(tail_grad[axes:]) == 0,
                        "native flow loss supervises structural output padding",
                    )
                del loss, tail_grad
                torch.cuda.empty_cache()
                result["tail_gradient_zero"] = True
        updated = original_update(*args, **kwargs)
        result["updates"] += 1
        step_now = result["updates"]
        require(
            all(np.isfinite(float(v)) for v in updated[1].values() if isinstance(v, (int, float))),
            "nonfinite training metric",
        )
        if step_now == 1 or step_now % 50 == 0 or step_now == cfg.steps:
            with (root / "objective.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(step=step_now, **updated[1])) + "\n")
            result.update(
                status="running",
                last_step=step_now,
                learning_rates=[g["lr"] for g in optimizer.param_groups],
                max_allocated_cuda_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
            )
            save_status()
        return updated

    def save(*args, **kwargs):
        original_save(*args, **kwargs)
        directory = Path(kwargs["checkpoint_dir"] if "checkpoint_dir" in kwargs else args[0])
        write_json(directory / "piper-spec.json", spec)
        pretrained = directory / "pretrained_model"
        if pretrained.exists():
            write_json(pretrained / "representation.json", representation_meta)

    save_status()
    try:
        with ExitStack() as stack:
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
                accelerator=Accelerator(
                    mixed_precision=spec["optimization"].get("mixed_precision", "bf16"),
                    gradient_accumulation_steps=grad_accum,
                    step_scheduler_with_optimizer=False,
                ),
            )
        require(
            result["updates"] == cfg.steps,
            f"SmolVLA step count differs from budget: {result['updates']} != {cfg.steps}",
        )
        cp = output / "checkpoints" / f"{cfg.steps:06d}" / "pretrained_model"
        model = created_models[-1]
        vlm_model = model.model.vlm_with_expert.get_vlm_model()
        deltas = dict(
            vision=float(
                (next(vlm_model.vision_model.parameters()).detach().cpu() - snapshots["vision"])
                .abs()
                .max()
            ),
            connector=float(
                (next(vlm_model.connector.parameters()).detach().cpu() - snapshots["connector"])
                .abs()
                .max()
            ),
            text=float(
                (next(vlm_model.text_model.parameters()).detach().cpu() - snapshots["text"])
                .abs()
                .max()
            ),
            state_proj=float(
                (model.model.state_proj.weight.detach().cpu() - snapshots["state_proj"])
                .abs()
                .max()
            ),
        )
        result["parameter_update_max_abs"] = deltas
        require(deltas["state_proj"] > 0.0, "state_proj did not update")
        require(deltas["text"] == 0.0, f"frozen text_model changed: {deltas['text']}")
        if unfreeze_vision:
            require(deltas["vision"] > 0.0, "unfrozen vision_model did not update")
            require(deltas["connector"] > 0.0, "unfrozen connector did not update")
        else:
            require(deltas["vision"] == 0.0 and deltas["connector"] == 0.0, "frozen vision changed")

        write_json(cp / "representation.json", representation_meta)
        if spec.get("witness", False):
            pre, post = created_processors[-1]
            result["witness_reload"] = witness_reload_and_rtc(
                cp, development, model, pre, post, spec["vlm_assets"]
            )
        result.update(
            status="complete",
            last_step=cfg.steps,
            final_checkpoint=str(cp),
            max_allocated_cuda_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
        )
    except BaseException as err:
        result.update(status="failed", error=repr(err))
        raise
    finally:
        save_status()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.spec.read_text()))
