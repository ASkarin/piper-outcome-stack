"""Native RTC with the explicit filtered or frozen unfiltered execution recipe."""

from functools import partial
import math
import time
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt
from .async_chunks import RTCTimeline, ChunkWorker
from .execution_constraints import project_gripper


class JointLowPassPlan:
    """Forecast the causal 50Hz filter; preserve its state across published chunks."""

    cutoff_hz = 5.0

    def __init__(self, initial_state):
        self.axes = min(6, len(initial_state))
        self.sos = butter(2, self.cutoff_hz, fs=50, output="sos")
        self.initial_zi = sosfilt_zi(self.sos)[:, :, None] * initial_state[None, None, : self.axes]
        self.origin = self.start_index = self.states = self.actions = None

    def publish(self, raw, origin_tick, publication_tick):
        start = publication_tick - origin_tick
        if not 0 <= start < len(raw):
            raise TimeoutError("low-pass plan has no remaining actions")
        if self.origin is None:
            zi = self.initial_zi.copy()
        else:
            previous_index = publication_tick - self.origin
            if not self.start_index <= previous_index <= len(self.actions):
                raise TimeoutError("low-pass continuity exceeds the previous action horizon")
            zi = self.states[previous_index].copy()
        actions = (
            raw.astype(np.float64, copy=True)
            if raw.shape[-1] in (3, 6)
            else project_gripper(raw, "zero").astype(np.float64)
        )
        states = np.repeat(zi[None], len(raw) + 1, axis=0)
        for index in range(start, len(raw)):
            actions[index : index + 1, : self.axes], zi = sosfilt(
                self.sos, raw[index : index + 1, : self.axes], axis=0, zi=zi
            )
            states[index + 1] = zi
        self.origin, self.start_index = origin_tick, start
        self.actions, self.states = actions, states
        return actions


class ChunkSmootherPlan:
    """Zero-phase 5Hz chunk smoothing and/or C1 smoothstep swap blending; zero phase lag."""

    cutoff_hz = 5.0

    def __init__(self, initial_state, *, zero_phase=False, blend_steps=4):
        self.axes = min(6, len(initial_state))
        if type(zero_phase) is not bool:
            raise ValueError("zero_phase must be a boolean")
        if type(blend_steps) is not int or not 0 <= blend_steps <= 25:
            raise ValueError("swap blend_steps must be an integer within 0..25")
        self.zero_phase = zero_phase
        self.blend_steps = blend_steps
        self.sos = butter(2, self.cutoff_hz, fs=50, output="sos") if zero_phase else None
        self.origin = self.start_index = self.actions = None

    def publish(self, raw, origin_tick, publication_tick):
        start = publication_tick - origin_tick
        if not 0 <= start < len(raw):
            raise TimeoutError("chunk smoother plan has no remaining actions")
        actions = (
            raw.astype(np.float64, copy=True)
            if raw.shape[-1] in (3, 6)
            else project_gripper(raw, "zero").astype(np.float64)
        )
        if self.zero_phase:
            actions[:, : self.axes] = sosfiltfilt(self.sos, actions[:, : self.axes], axis=0)
        if self.origin is not None and self.blend_steps > 0:
            previous_start = publication_tick - self.origin
            if not self.start_index <= previous_start <= len(self.actions):
                raise TimeoutError("chunk smoother continuity exceeds the previous action horizon")
            k = min(self.blend_steps, len(actions) - start, len(self.actions) - previous_start)
            if k > 0:
                u = (np.arange(k, dtype=np.float64) + 1.0) / (k + 1.0)
                alpha = (3.0 * u * u - 2.0 * u * u * u)[:, None]
                actions[start : start + k, : self.axes] = (
                    (1.0 - alpha) * self.actions[previous_start : previous_start + k, : self.axes]
                    + alpha * actions[start : start + k, : self.axes]
                )
        self.origin, self.start_index = origin_tick, start
        self.actions = actions
        return actions


class AsyncSmolVLAExecutor:
    """Retain original timestamps and raw targets; validate before SDK dispatch."""

    temporal_ensemble_coeff = None
    temporal_ensembler = None
    ensemble_updates = 0
    last_contributors = 1
    rtc_guidance = "native_joint6"
    rtc_num_steps = 10
    rtc_initial_delay = 20

    def __init__(
        self,
        predictor,
        *,
        request_stride=25,
        joint_lowpass=True,
        joint_smoothing=None,
        swap_blend_steps=0,
        clock=time.monotonic,
        action_dim=7,
        rtc_num_steps=10,
        rtc_initial_delay=20,
    ):
        self.action_dim = action_dim
        if type(joint_lowpass) is not bool:
            raise ValueError("joint_lowpass must explicitly select a boolean recipe")
        if joint_smoothing is None:
            joint_smoothing = "causal_5hz" if joint_lowpass else "none"
        if joint_smoothing not in ("none", "zero_phase_5hz", "causal_5hz"):
            raise ValueError(
                "joint_smoothing must be 'none', 'zero_phase_5hz', or 'causal_5hz'"
            )
        if joint_lowpass and joint_smoothing == "none":
            raise ValueError("joint_lowpass=True conflicts with joint_smoothing='none'")
        if type(swap_blend_steps) is not int or not 0 <= swap_blend_steps <= 25:
            raise ValueError("swap_blend_steps must be an integer within 0..25")
        if joint_smoothing == "causal_5hz" and swap_blend_steps > 0:
            raise ValueError("causal_5hz filtering cannot be combined with swap_blend_steps")
        self.predictor = predictor
        self.joint_smoothing = joint_smoothing
        self.swap_blend_steps = swap_blend_steps
        self.joint_lowpass = joint_smoothing != "none"
        self.clock = clock
        self.worker = None
        self.n_action_steps = request_stride
        self.rtc_num_steps = rtc_num_steps
        self.rtc_initial_delay = rtc_initial_delay
        self.reset_execution()

    def reset_execution(self):
        if self.worker is not None:
            self.worker.close()
        self.worker = None
        self.timeline = RTCTimeline(
            initial_delay=self.rtc_initial_delay,
            request_stride=self.n_action_steps,
            action_dim=self.action_dim,
        )
        self.origin = self.initial_state = None
        self.generation_state = self.generation_sequence = None
        self.origins = {}
        self.published = None
        self.joint_filter = None
        self.execution_details = {}
        self.predictor.model.reset()
        self.predictor.configure_rtc(True, num_steps=self.rtc_num_steps, guidance=self.rtc_guidance)

    def execution_chunk(self, image, state, sequence, *, observed_monotonic_s):
        now = self.clock()
        if not math.isfinite(observed_monotonic_s) or not observed_monotonic_s <= now:
            raise ValueError("invalid asynchronous observation time")
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.action_dim,) or not np.isfinite(state).all():
            raise ValueError("asynchronous state must match the policy axes and be finite")
        if self.origin is None:
            self.origin = observed_monotonic_s
            self.initial_state = state.copy()
            if self.joint_smoothing == "causal_5hz":
                self.joint_filter = JointLowPassPlan(self.initial_state)
            elif self.joint_smoothing == "zero_phase_5hz" or self.swap_blend_steps > 0:
                self.joint_filter = ChunkSmootherPlan(
                    self.initial_state,
                    zero_phase=self.joint_smoothing == "zero_phase_5hz",
                    blend_steps=self.swap_blend_steps,
                )
            self.generation_state, self.generation_sequence = state.tolist(), sequence
            self.worker = ChunkWorker(
                partial(self.predictor.predict_chunk, gripper_lower_bound="zero")
            )
        observation_tick = math.floor((observed_monotonic_s - self.origin) / self.timeline.period)
        if observation_tick < 0:
            raise ValueError("asynchronous observation time moved backwards")
        result = self.worker.collect()
        if result is not None:
            record = self.origins[result.observation_tick]
            record["inference_seconds"] = result.inference_seconds
            result.inference_seconds = self.clock() - record["observed_monotonic_s"]
            self.timeline.schedule(result)
        tick = math.floor((self.clock() - self.origin) / self.timeline.period)
        target, timing = self.timeline.target(tick)
        if target is None and tick >= 50:
            raise TimeoutError("first inference exceeded its action horizon")
        active = self.timeline.active
        changed = active is not None and self.published != active.observation_tick
        if changed:
            active.execution_actions = (
                self.joint_filter.publish(active.actions, active.observation_tick, tick)
                if self.joint_filter is not None
                else project_gripper(active.actions, "zero")
            )
            if self.action_dim in (3, 6) and self.joint_filter is None:
                active.committed_model_actions = active.model_actions.copy()
            elif getattr(self.predictor, "is_relative_action", False):
                active.committed_model_actions = self.predictor.encode_execution_actions(
                    active.execution_actions,
                    anchor_state=self.origins[active.observation_tick]["state"],
                )
            else:
                active.committed_model_actions = self.predictor.encode_execution_actions(
                    active.execution_actions
                )
        if self.worker.future is None and self.timeline.needs_request(observation_tick):
            if self.origins and observation_tick <= max(self.origins):
                raise ValueError("new asynchronous request needs a newer observation")
            snapshot, observed, options = self.timeline.capture_request(
                image, state, observation_tick
            )
            previous = self.timeline.active
            consumed = (
                observation_tick - previous.observation_tick if previous is not None else None
            )
            if previous is not None and getattr(self.predictor, "is_relative_action", False):
                options["previous_model_actions"] = self.predictor.encode_execution_actions(
                    previous.execution_actions[consumed:], anchor_state=state
                )
            prefix = options["previous_model_actions"]
            request = {
                "guidance": self.rtc_guidance,
                "delay_steps": options["inference_delay"],
                "overlap_steps": options["overlap_steps"],
                "previous_plan_origin_tick": previous.observation_tick
                if previous is not None
                else None,
                "consumed_steps": consumed,
                "prefix_model_actions": prefix.tolist() if prefix is not None else None,
                "prefix_execution_actions": previous.execution_actions[consumed:].tolist()
                if previous is not None
                else None,
                "guided_action_indices": list(range(min(6, self.action_dim))),
                "gripper_prefix_role": "held at A outside policy"
                if self.action_dim in (3, 6)
                else "unguided model goal; live reference is committed by robot",
            }
            self.origins[observation_tick] = {
                "state": state.tolist(),
                "sequence": sequence,
                "observed_monotonic_s": observed_monotonic_s,
                "rtc_request": request,
            }
            self.worker.submit(snapshot, observed, observation_tick, **options)
        if target is None:
            self.execution_details = {"phase": "initial_hold", "control_tick": tick}
            return np.repeat(self.initial_state[None], 50, axis=0), 0, False
        self.published = active.observation_tick
        record = self.origins[active.observation_tick]
        self.generation_state, self.generation_sequence = record["state"], record["sequence"]
        self.execution_details = {
            **timing,
            "control_tick": tick,
            "generation_observed_monotonic_s": record["observed_monotonic_s"],
            "inference_seconds": record["inference_seconds"],
            "rtc": {
                k: v
                for k, v in record["rtc_request"].items()
                if k not in ("prefix_model_actions", "prefix_execution_actions")
            },
            "target_transform": self.target_transform,
            "joint_smoothing": self.joint_smoothing,
            "swap_blend_steps": self.swap_blend_steps,
            "joint_filter_cutoff_hz": 5.0
            if self.joint_smoothing in ("causal_5hz", "zero_phase_5hz")
            else None,
        }
        if changed:
            self.execution_details["rtc_request"] = record["rtc_request"]
            self.execution_details[
                "filtered_execution_actions_rad_m"
                if self.joint_filter is not None
                else "execution_actions_rad_m"
            ] = active.execution_actions.tolist()
            if self.joint_filter is not None:
                self.execution_details["filter_start_index"] = self.joint_filter.start_index
        self.origins = {k: v for k, v in self.origins.items() if k >= active.observation_tick}
        return active.actions, timing["chunk_index"], changed

    def select_target(self, chunk, *, chunk_index=0, new_chunk=True):
        raw = chunk[chunk_index].copy()
        target = (
            self.timeline.active.execution_actions[chunk_index].copy()
            if self.timeline.active is not None
            else project_gripper(raw, "zero")
        )
        smoothing = getattr(
            self, "joint_smoothing", "causal_5hz" if self.joint_lowpass else "none"
        )
        self.execution_details = {
            **self.execution_details,
            "raw_target_rad_m": raw.tolist(),
            **({"gripper_correction_m": float(target[6] - raw[6])} if self.action_dim == 7 else {}),
            "target_transform": self.target_transform,
            "joint_filter_cutoff_hz": 5.0
            if smoothing in ("causal_5hz", "zero_phase_5hz")
            else None,
            "gripper_projection": "zero" if self.action_dim == 7 else "fixed_at_A",
        }
        return target

    @property
    def target_transform(self):
        smoothing = getattr(
            self, "joint_smoothing", "causal_5hz" if self.joint_lowpass else "none"
        )
        blend = getattr(self, "swap_blend_steps", 0)
        if smoothing == "causal_5hz":
            base = "butterworth2_5hz_joints"
        elif smoothing == "zero_phase_5hz":
            base = (
                f"zero_phase_5hz_c1_blend_{blend}_joints" if blend > 0 else "zero_phase_5hz_joints"
            )
        elif blend > 0:
            base = f"c1_blend_{blend}_joints"
        else:
            base = "raw_joints"
        if self.action_dim in (3, 6):
            return base
        return f"{base}_and_gripper_max_zero"
