"""PiPER arm and arm-with-gripper contracts for a single RGB SmolVLA policy."""

import math
from pathlib import Path

import numpy as np
import torch

from .async_chunks import ActionChunk

IMAGE_FEATURE = "observation.images.d435"
TASK_A = "Grasp the green block, lift, place and release."
ACTION_NAMES = [f"joint_{i}.pos" for i in range(1, 7)] + ["gripper.pos"]


def check_contract(config):
    if config.type != "smolvla":
        raise ValueError("expected an official SmolVLA checkpoint")
    if set(config.input_features) != {"observation.state", IMAGE_FEATURE}:
        raise ValueError("PiPER SmolVLA requires exactly state and d435 RGB")
    shape = tuple(config.input_features["observation.state"].shape)
    if shape not in ((3,), (6,), (7,)):
        raise ValueError("PiPER state must contain three or six joints with an optional gripper")
    if tuple(config.input_features[IMAGE_FEATURE].shape) != (3, 480, 640):
        raise ValueError("PiPER RGB must be 640x480")
    if set(config.output_features) != {"action"} or tuple(config.action_feature.shape) != shape:
        raise ValueError("PiPER action and state axes must match")
    if config.adapt_to_pi_aloha or config.use_delta_joint_actions_aloha or config.empty_cameras:
        raise ValueError("PiPER does not use Aloha conversions or empty camera inputs")
    if config.n_obs_steps != 1 or config.chunk_size != 50:
        raise ValueError("this SmolVLA integration requires one observation and a 50-action chunk")


def finetune_config(source_checkpoint, vlm_assets, *, action_dim=7, unfreeze_vision=False):
    from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: F401

    config = PreTrainedConfig.from_pretrained(source_checkpoint)
    config.input_features = {
        "observation.state": PolicyFeature(FeatureType.STATE, (action_dim,)),
        IMAGE_FEATURE: PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
    }
    config.output_features = {"action": PolicyFeature(FeatureType.ACTION, (action_dim,))}
    config.pretrained_path = Path(source_checkpoint)
    config.vlm_model_name = str(Path(vlm_assets).resolve())
    # The complete robot checkpoint supplies both VLM and action-expert weights.
    # Avoid a second VLM-only weight initialization/download before that load.
    config.load_vlm_weights = False
    config.device = "cuda"
    config.push_to_hub = False
    config.empty_cameras = 0
    config.adapt_to_pi_aloha = False
    config.use_delta_joint_actions_aloha = False
    config.freeze_vision_encoder = not unfreeze_vision
    config.train_expert_only = not unfreeze_vision
    config.train_state_proj = True
    config.n_action_steps = 10
    config.use_amp = True
    check_contract(config)
    return config


def configure_vision_unfreeze(model, *, vision_lr=None, vision_gradient_checkpointing=True):
    """Unfreeze VLM vision_model + connector while keeping text_model frozen."""
    vlm_expert = model.model.vlm_with_expert
    vlm = vlm_expert.vlm
    vlm_model = vlm_expert.get_vlm_model()
    for param in vlm.parameters():
        param.requires_grad = False
    for param in vlm_model.vision_model.parameters():
        param.requires_grad = True
    for param in vlm_model.connector.parameters():
        param.requires_grad = True
    if vision_gradient_checkpointing and hasattr(
        vlm_model.vision_model, "gradient_checkpointing_enable"
    ):
        vlm_model.vision_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    vlm_model.text_model.eval()
    original_train = vlm_expert.train

    def train_keeping_text_eval(mode=True):
        original_train(mode)
        vlm_model.text_model.eval()
        return vlm_expert

    vlm_expert.train = train_keeping_text_eval
    if vision_lr is not None:
        vision_ids = {id(p) for p in vlm_model.vision_model.parameters()}
        vision_params = [p for p in model.parameters() if p.requires_grad and id(p) in vision_ids]
        other_params = [
            p for p in model.parameters() if p.requires_grad and id(p) not in vision_ids
        ]
        if not vision_params or not other_params:
            raise ValueError("vision unfreeze requires nonempty vision and non-vision groups")
        model.get_optim_params = lambda: [
            {"params": vision_params, "lr": float(vision_lr)},
            {"params": other_params},
        ]
    return model


class SmolVLAChunkPredictor:
    """Official absolute-action inference with explicit task and chunk cadence."""

    noise_scale = 1.0
    compile_mode = None
    _compiled_originals = None

    def __init__(self, model, preprocessor, postprocessor, task):
        check_contract(model.config)
        if not isinstance(task, str) or not task.strip():
            raise ValueError("SmolVLA requires a nonempty task instruction")
        self.model, self.preprocessor, self.postprocessor = model, preprocessor, postprocessor
        self.task = task
        self.noise_scale = 1.0
        self.compile_mode = None
        self._compiled_originals = None
        self.configure_action_steps(model.config.n_action_steps)

    @property
    def action_dim(self):
        return self.model.config.action_feature.shape[0]

    @classmethod
    def from_checkpoint(cls, checkpoint, *, task, vlm_assets=None):
        # Register the action representation stored in checkpoint processors.
        from . import smolvla_gripper  # noqa: F401
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: F401
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors

        config = PreTrainedConfig.from_pretrained(checkpoint)
        check_contract(config)
        config.device = "cuda"
        overrides = {"device_processor": {"device": "cuda"}}
        if vlm_assets is not None:
            assets = str(Path(vlm_assets).resolve(strict=True))
            config.vlm_model_name = assets
            overrides["tokenizer_processor"] = {"tokenizer_name": assets}
        config.load_vlm_weights = False
        model = SmolVLAPolicy.from_pretrained(checkpoint, config=config, strict=True).eval()
        model.requires_grad_(False)
        pre, post = make_pre_post_processors(
            config,
            pretrained_path=checkpoint,
            preprocessor_overrides=overrides,
        )
        return cls(model, pre, post, task)

    def configure_action_steps(self, steps):
        if type(steps) is not int or not 1 <= steps <= self.model.config.chunk_size:
            raise ValueError("action steps must be within the predicted chunk")
        self.n_action_steps = steps
        self._chunk = None
        self._next_index = 0
        self.model.reset()

    def configure_temporal_ensemble(self, coefficient):
        if coefficient is not None:
            raise ValueError("SmolVLA currently executes queued chunks without temporal ensemble")

    def configure_noise_scale(self, scale):
        if type(scale) not in (int, float) or not math.isfinite(scale) or not 0.0 <= scale <= 1.0:
            raise ValueError("SmolVLA noise_scale must be a finite number within [0.0, 1.0]")
        self.noise_scale = float(scale)

    def configure_compile(self, mode=None):
        if mode not in (None, "default", "reduce-overhead"):
            raise ValueError("SmolVLA compile_mode must be null, 'default', or 'reduce-overhead'")
        flow = self.model.model
        if self._compiled_originals is None:
            self._compiled_originals = (flow.embed_prefix, flow.denoise_step)
        orig_embed, orig_denoise = self._compiled_originals
        if mode is None:
            flow.embed_prefix = orig_embed
            flow.denoise_step = orig_denoise
        else:
            flow.embed_prefix = torch.compile(orig_embed, mode=mode)
            flow.denoise_step = torch.compile(orig_denoise, mode=mode)
        self.compile_mode = mode

    def configure_rtc(self, enabled=True, *, num_steps=10, guidance="native"):
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        from lerobot.configs import RTCAttentionSchedule
        from .rtc import PaperRTCProcessor

        if num_steps not in (5, 10):
            raise ValueError("this RTC validation supports five or ten denoising steps")
        self.model.config.num_steps = num_steps
        self.rtc_guidance = guidance
        if guidance in ("native", "native_joint6"):
            from lerobot.policies.rtc.modeling_rtc import RTCProcessor
            from .native_joint_rtc import NativeJointRTCProcessor

            config = RTCConfig(enabled=True, execution_horizon=25) if enabled else None
            self.model.config.rtc_config = config
            processor_type = RTCProcessor if guidance == "native" else NativeJointRTCProcessor
            processor = processor_type(config) if enabled else None
            self.model.rtc_processor = self.model.model.rtc_processor = processor
            return
        self.model.config.rtc_config = (
            RTCConfig(
                enabled=True,
                max_guidance_weight=5,
                execution_horizon=25,
                prefix_attention_schedule=RTCAttentionSchedule.EXP,
            )
            if enabled
            else None
        )
        processor = PaperRTCProcessor(guidance=guidance) if enabled else None
        self.model.rtc_processor = self.model.model.rtc_processor = processor

    @property
    def is_relative_action(self):
        from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep

        return any(
            isinstance(step, RelativeActionsProcessorStep) and step.enabled
            for step in self.preprocessor.steps
        )

    def encode_execution_actions(self, physical, *, anchor_state=None):
        from lerobot.processor import NormalizerProcessorStep

        if any(
            getattr(step, "_registry_name", None) == "piper_sqrt_gripper"
            for step in self.preprocessor.steps
        ):
            raise ValueError(
                "execution projection currently requires the original absolute-action checkpoint"
            )
        normalizers = [
            step for step in self.preprocessor.steps if isinstance(step, NormalizerProcessorStep)
        ]
        if len(normalizers) != 1:
            raise ValueError("expected one saved action normalizer")
        values = torch.as_tensor(physical, dtype=torch.float32, device=self.model.config.device)
        if self.is_relative_action:
            if anchor_state is None:
                raise ValueError("relative SmolVLA action encoding requires anchor_state")
            anchor = torch.as_tensor(
                anchor_state, dtype=torch.float32, device=self.model.config.device
            )
            if anchor.shape != (self.action_dim,) or not torch.isfinite(anchor).all():
                raise ValueError(
                    "relative SmolVLA anchor_state must match action_dim and be finite"
                )
            values = values - anchor.unsqueeze(0)
        with torch.no_grad():
            encoded = normalizers[0]({"action": values})["action"]
        return encoded.detach().float().cpu().numpy().copy()

    def predict(self, image, state):
        return self.predict_chunk(image, state).actions

    def _predict_with_action_padding(self, batch, noise, **options):
        """Keep structural zero-action dimensions on their training noise path."""
        flow = self.model.model
        original = flow.denoise_step
        action_dim = self.model.config.action_feature.shape[0]

        def denoise_step(prefix_pad_masks, past_key_values, x_t, timestep):
            constrained = torch.cat(
                (x_t[..., :action_dim], timestep[:, None, None] * noise[..., action_dim:]),
                dim=-1,
            )
            velocity = original(prefix_pad_masks, past_key_values, constrained, timestep)
            return torch.cat(
                (velocity[..., :action_dim], noise[..., action_dim:].to(velocity.dtype)), dim=-1
            )

        # The predictor's single inference worker owns this model. Keep the upstream
        # sampler and RTC callback; restore the method even when inference fails.
        flow.denoise_step = denoise_step
        try:
            return self.model.predict_action_chunk(batch, noise=noise, **options)
        finally:
            flow.denoise_step = original

    def predict_chunk(
        self,
        image,
        state,
        *,
        noise=None,
        previous_model_actions=None,
        inference_delay=0,
        overlap_steps=None,
        gripper_lower_bound="strict",
    ):
        if image.dtype != np.uint8 or image.shape != (480, 640, 3):
            raise ValueError("SmolVLA requires 640x480 RGB uint8")
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.action_dim,) or not np.isfinite(state).all():
            raise ValueError("SmolVLA state must match the checkpoint and be finite")
        batch = {
            IMAGE_FEATURE: torch.from_numpy(image).permute(2, 0, 1).contiguous().float() / 255.0,
            "observation.state": torch.from_numpy(state.copy()),
            "task": self.task,
        }
        with (
            torch.no_grad(),
            torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=self.model.config.use_amp
            ),
        ):
            options = {}
            if noise is not None:
                noise = torch.as_tensor(noise, dtype=torch.float32, device=self.model.config.device)
                if noise.shape != (1, 50, self.model.config.max_action_dim):
                    raise ValueError("invalid explicit SmolVLA noise shape")
                initial_noise = noise
            elif self.noise_scale == 0.0:
                initial_noise = torch.zeros(
                    (1, 50, self.model.config.max_action_dim),
                    dtype=torch.float32,
                    device=self.model.config.device,
                )
            else:
                initial_noise = self.model.model.sample_noise(
                    (1, 50, self.model.config.max_action_dim), self.model.config.device
                )
                if self.noise_scale != 1.0:
                    initial_noise = initial_noise * self.noise_scale
            if previous_model_actions is not None:
                if self.model.config.rtc_config is None or not self.model.config.rtc_config.enabled:
                    raise ValueError("a previous chunk requires RTC to be enabled")
                options.update(
                    prev_chunk_left_over=(
                        torch.as_tensor(
                            previous_model_actions,
                            device=self.model.config.device,
                            dtype=torch.float32,
                        )
                        if getattr(self, "rtc_guidance", None) in ("native", "native_joint6")
                        else previous_model_actions
                    ),
                    inference_delay=inference_delay,
                    execution_horizon=overlap_steps,
                )
            normalized = self._predict_with_action_padding(
                self.preprocessor(batch), initial_noise, **options
            )
            model_actions = normalized[0].detach().float().cpu().numpy().copy()
            absolute = self.postprocessor(normalized.clone())
        result = absolute[0].detach().float().cpu().numpy().copy()
        if result.shape != (50, self.action_dim) or not np.isfinite(result).all():
            raise ValueError("invalid decoded SmolVLA action chunk")
        from .execution_constraints import project_gripper

        execution = project_gripper(result, gripper_lower_bound)
        committed = (
            self.encode_execution_actions(execution, anchor_state=state)
            if self.action_dim == 7 and gripper_lower_bound == "zero"
            else model_actions.copy()
        )
        return ActionChunk(
            result,
            model_actions,
            None if noise is None else noise.detach().cpu().numpy().copy(),
            execution,
            committed,
        )

    def execution_chunk(self, image, state, sequence):
        inferred = self._chunk is None or self._next_index >= self.n_action_steps
        if inferred:
            self._chunk = self.predict(image, state)
            self._next_index = 0
        index = self._next_index
        self._next_index += 1
        return self._chunk, index, inferred

    def select_target(self, absolute_chunk, *, chunk_index=0, new_chunk=True):
        return absolute_chunk[chunk_index].copy()
