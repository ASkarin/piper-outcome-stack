from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from piper_outcome_stack import policy_execution as live_exec
from piper_outcome_stack import task_c, task_c_reference
from piper_outcome_stack.training_windows import pusht_clean_tail_weights
from piper_policy.async_chunks import ActionChunk
from piper_policy.execution_constraints import project_gripper
from piper_policy.smolvla import SmolVLAChunkPredictor, configure_vision_unfreeze
from piper_policy.smolvla_execution import AsyncSmolVLAExecutor
from piper_policy.statistics import apply_joint_state_std_floor, numeric_stats


def test_act_and_smolvla_execution_setting_overrides():
    assert task_c.act_execution_settings({}) == (1, 0.01)
    assert task_c.act_execution_settings(
        {"n_action_steps": 10, "temporal_ensemble_coeff": None}
    ) == (
        10,
        None,
    )
    assert task_c.act_execution_settings(
        {"n_action_steps": 1, "temporal_ensemble_coeff": -0.15}
    ) == (
        1,
        -0.15,
    )
    with pytest.raises(ValueError):
        task_c.act_execution_settings({"n_action_steps": 0})
    with pytest.raises(ValueError):
        task_c.act_execution_settings({"temporal_ensemble_coeff": float("nan")})

    assert task_c.smolvla_rtc_settings({}) == (25, 10, 20)
    assert task_c.smolvla_rtc_settings(
        {"request_stride": 15, "denoising_steps": 5, "initial_delay_ticks": 12}
    ) == (15, 5, 12)
    with pytest.raises(ValueError):
        task_c.smolvla_rtc_settings({"denoising_steps": 7})
    with pytest.raises(ValueError):
        task_c.smolvla_rtc_settings({"request_stride": 40, "initial_delay_ticks": 20})


def test_three_axis_statistics_and_project_gripper():
    data = np.array([[0.1, 0.2, -0.3], [0.2, 0.4, -0.1]], dtype=np.float32)
    st = numeric_stats(data)
    assert st["mean"].shape == (3,)
    stats = {"observation.state": {"std": np.array([0.5, 0.0001, 0.0002], dtype=np.float32)}}
    apply_joint_state_std_floor(stats, 0.002)
    assert np.allclose(stats["observation.state"]["std"], [0.5, 0.002, 0.002])
    out = project_gripper(np.array([[0.1, -0.2, 0.3]], dtype=np.float32), "zero")
    assert out.shape == (1, 3) and np.allclose(out, [[0.1, -0.2, 0.3]])


def test_pusht_clean_tail_weights_drops_middle_pause_and_boosts_final():
    # One cell, two demos; each demo has 1 middle segment (60 frames) and 1 final segment (60 frames).
    starts, ends, lineage = [], [], []
    states, actions = [], []
    offset = 0
    for ep in range(2):
        # Middle segment: first 30 frames move 1 deg/step, last 30 frames are stationary pause tail.
        s_mid = np.zeros((60, 3), dtype=np.float32)
        a_mid = np.zeros((60, 3), dtype=np.float32)
        for i in range(30):
            s_mid[i, 0] = np.radians(i * 0.5)
            a_mid[i, 0] = np.radians((i + 1) * 0.5)
        s_mid[30:, 0] = np.radians(15.0)
        a_mid[30:, 0] = np.radians(15.0)
        starts.append(offset)
        offset += 60
        ends.append(offset)
        lineage.append(dict(source_session="s1", source_episode=ep, task="push", layout="start-01"))
        states.append(s_mid)
        actions.append(a_mid)

        # Final segment: first 40 frames withdraw actively, last 20 frames sit still at top.
        s_fin = np.zeros((60, 3), dtype=np.float32)
        a_fin = np.zeros((60, 3), dtype=np.float32)
        for i in range(40):
            s_fin[i, 1] = np.radians(i * 1.0)
            a_fin[i, 1] = np.radians((i + 1) * 1.0)
        s_fin[40:, 1] = np.radians(40.0)
        a_fin[40:, 1] = np.radians(40.0)
        starts.append(offset)
        offset += 60
        ends.append(offset)
        lineage.append(dict(source_session="s1", source_episode=ep, task="push", layout="start-01"))
        states.append(s_fin)
        actions.append(a_fin)

    raw_obj = type("Raw", (), {"__len__": lambda self: len(self.actions)})()
    raw_obj.starts, raw_obj.ends, raw_obj.lineage = starts, ends, lineage
    raw_obj.states, raw_obj.actions = np.concatenate(states), np.concatenate(actions)

    weights, summary = pusht_clean_tail_weights(raw_obj, expected_demos=2, expected_cells=1)
    assert abs(float(weights.sum()) - 1.0) < 1e-10
    # Demo 0 middle pause tail (indices 30..59) must be dropped to 0.
    assert float(weights[30:60].sum()) == 0.0
    # Demo 0 final active withdrawal (indices 60..99) must have >2x per-frame weight vs middle active.
    assert float(weights[65]) > 2.0 * float(weights[5])
    # Demo 0 final still tail (indices 100..119) downweighted vs active withdrawal.
    assert 0.0 < float(weights[110]) < float(weights[5])
    # Each demo gets exact 0.5 probability.
    assert abs(float(weights[:120].sum()) - 0.5) < 1e-10
    assert abs(float(weights[120:].sum()) - 0.5) < 1e-10
    assert summary["dropped_middle_pause_tail_frames"] == 60
    assert summary["fallback_demos"] == 0


def test_predict_candidate_expands_three_joint_target_with_fixed_wrist(monkeypatch):
    import lerobot_robot_outcome_piper.execution_constraints as ec

    checked_targets = []
    monkeypatch.setattr(
        ec,
        "check_execution_target",
        lambda state, target, safety, **kw: checked_targets.append((list(state), list(target))),
    )

    class FakePredictor:
        generation_sequence = 7
        generation_state = [0.1, 0.2, -0.3]
        n_action_steps = 10
        temporal_ensemble_coeff = None
        temporal_ensembler = None
        last_contributors = 1

        def execution_chunk(self, image, state, seq, *, observed_monotonic_s=None):
            assert len(state) == 3
            chunk = np.repeat(np.array([[0.11, 0.22, -0.29]], dtype=np.float32), 50, axis=0)
            return chunk, 0, True

        def select_target(self, chunk, *, chunk_index=0, new_chunk=True):
            return chunk[chunk_index].copy()

    obs = {
        "joint_1.pos": 0.1,
        "joint_2.pos": 0.2,
        "joint_3.pos": -0.3,
        "joint_4.pos": -0.04,
        "joint_5.pos": 0.59,
        "joint_6.pos": 0.03,
        "gripper.pos": 0.0011,
        "d435": np.zeros((480, 640, 3), dtype=np.uint8),
    }
    telemetry = {
        "quality": "checked",
        "sequence": 7,
        "oldest_received_monotonic_s": 10.0,
        "observed_monotonic_s": 10.0,
    }
    timing = NS(observation_max_age_s=0.1)
    wrist = [-0.0379, 0.5904, 0.0299]
    cmd, details = live_exec.predict_candidate(
        FakePredictor(),
        obs,
        telemetry,
        timing,
        NS(),
        clock=lambda: 10.01,
        record_action_chunk=True,
        fixed_gripper_m=0.0011,
        fixed_wrist_rad=wrist,
    )
    assert len(checked_targets) == 1
    assert len(checked_targets[0][1]) == 6
    assert np.allclose(checked_targets[0][1][3:], wrist)
    assert cmd["joint_4.pos"] == pytest.approx(wrist[0])
    assert cmd["joint_5.pos"] == pytest.approx(wrist[1])
    assert cmd["joint_6.pos"] == pytest.approx(wrist[2])
    assert cmd["gripper.pos"] == pytest.approx(0.0011)
    assert len(details["expanded_arm_target_rad"]) == 6


def test_async_smolvla_executor_reanchors_relative_prefix():
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.processor.normalize_processor import NormalizerProcessorStep
    from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep

    rel_step = RelativeActionsProcessorStep(
        enabled=True, exclude_joints=[], action_names=["joint_1.pos", "joint_2.pos", "joint_3.pos"]
    )
    norm_step = NormalizerProcessorStep(
        features={"action": PolicyFeature(FeatureType.ACTION, (3,))},
        norm_map={FeatureType.ACTION: NormalizationMode.MEAN_STD},
        stats={
            "action": {
                "mean": np.zeros(3, dtype=np.float32),
                "std": np.full(3, 0.1, dtype=np.float32),
            }
        },
        device="cpu",
    )

    seen_prefixes = []

    class FakeRelativePredictor:
        action_dim = 3
        model = NS(config=NS(device="cpu"), reset=lambda: None)
        preprocessor = NS(steps=[rel_step, norm_step])
        is_relative_action = True

        def configure_rtc(self, *args, **kwargs):
            pass

        def encode_execution_actions(self, physical, *, anchor_state=None):
            return SmolVLAChunkPredictor.encode_execution_actions(
                self, physical, anchor_state=anchor_state
            )

        def predict_chunk(self, image, state, **kwargs):
            seen_prefixes.append((state.copy(), kwargs.get("previous_model_actions")))
            # Return constant absolute target [0.5, 0.6, -0.4]
            abs_actions = np.repeat(np.array([[0.5, 0.6, -0.4]], dtype=np.float32), 50, axis=0)
            rel_norm = (abs_actions - state[None, :]) / 0.1
            return ActionChunk(abs_actions, rel_norm, None, abs_actions.copy(), rel_norm.copy())

    now = [0.0]
    exec_ = AsyncSmolVLAExecutor(
        FakeRelativePredictor(),
        request_stride=15,
        joint_lowpass=False,
        clock=lambda: now[0],
        action_dim=3,
        rtc_num_steps=5,
        rtc_initial_delay=10,
    )
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    state0 = np.array([0.1, 0.2, -0.3], dtype=np.float32)
    exec_.execution_chunk(img, state0, 1, observed_monotonic_s=0.0)
    exec_.worker.future.result()  # wait for first inference
    now[0] = 0.02 * 10
    exec_.execution_chunk(img, state0, 2, observed_monotonic_s=now[0])
    # Trigger second RTC request at tick 15 with shifted state1
    now[0] = 0.02 * 15
    state1 = np.array([0.2, 0.3, -0.2], dtype=np.float32)
    exec_.execution_chunk(img, state1, 3, observed_monotonic_s=now[0])
    exec_.worker.future.result()
    exec_.reset_execution()

    assert len(seen_prefixes) == 2
    assert seen_prefixes[0][1] is None
    expected_prefix = (np.array([0.5, 0.6, -0.4]) - state1) / 0.1
    assert seen_prefixes[1][1].shape == (35, 3)
    assert np.allclose(seen_prefixes[1][1][0], expected_prefix, atol=1e-5)


def test_configure_vision_unfreeze_freezes_text_and_keeps_vision_connector_trainable():
    class FakeVLMModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = torch.nn.Linear(4, 4)
            self.connector = torch.nn.Linear(4, 4)
            self.text_model = torch.nn.Linear(4, 4)

    class FakeVLMExpert(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vlm = NS(model=FakeVLMModel())
            self.vlm_mod = self.vlm.model
            self.add_module("vlm_real", self.vlm_mod)
            self.vlm = self.vlm_mod

        def get_vlm_model(self):
            return self.vlm_mod

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = NS(vlm_with_expert=FakeVLMExpert())
            self.add_module("vlm_with_expert", self.model.vlm_with_expert)
            self.expert = torch.nn.Linear(4, 4)

    m = FakeModel()
    configure_vision_unfreeze(m, vision_lr=1e-5)
    vlm_m = m.model.vlm_with_expert.get_vlm_model()
    assert all(p.requires_grad for p in vlm_m.vision_model.parameters())
    assert all(p.requires_grad for p in vlm_m.connector.parameters())
    assert all(not p.requires_grad for p in vlm_m.text_model.parameters())
    assert all(p.requires_grad for p in m.expert.parameters())
    m.model.vlm_with_expert.train(True)
    assert (
        vlm_m.vision_model.training and vlm_m.connector.training and not vlm_m.text_model.training
    )
    groups = m.get_optim_params()
    assert len(groups) == 2 and groups[0]["lr"] == 1e-5


def test_compare_reference_chunk_accepts_three_axes():
    a = np.zeros((50, 3), dtype=np.float32)
    b = np.full((50, 3), 1e-6, dtype=np.float32)
    res = live_exec.compare_reference_chunk(a, b, 0)
    assert res["joint_rad"] < 1e-4 and "gripper_m" not in res
    assert task_c_reference._expand_target(np.array([1.0, 2.0, 3.0]), [4.0, 5.0, 6.0]).tolist() == [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
    ]


def test_balanced_sampler_sample_exact_resume():
    from piper_outcome_stack.training_windows import sampler_class

    class SizedTrain:
        episodes = [0]
        meta = NS(episodes={"dataset_from_index": [0], "dataset_to_index": [20]})
        weights = torch.full((20,), 1.0 / 20.0, dtype=torch.float64)

        def __len__(self):
            return 20

    train = SizedTrain()
    SamplerCls = sampler_class(train)
    s_full = SamplerCls(
        [0],
        [20],
        episode_indices_to_use=[0],
        drop_n_last_frames=0,
        shuffle=True,
        seed=42,
        absolute_to_relative_idx=None,
    )
    ep0 = list(s_full)
    ep1 = list(s_full)
    ep2 = list(s_full)

    s_resumed = SamplerCls(
        [0],
        [20],
        episode_indices_to_use=[0],
        drop_n_last_frames=0,
        shuffle=True,
        seed=42,
        absolute_to_relative_idx=None,
    )
    s_resumed.load_state_dict({"epoch": 1, "start_index": 7})
    assert list(s_resumed) == ep1[7:]
    assert list(s_resumed) == ep2
    assert len(ep0) == 20


def test_three_joint_lowpass_reduces_high_freq_jitter_and_preserves_continuity():
    from piper_policy.smolvla_execution import JointLowPassPlan
    from piper_outcome_stack.task_c import smolvla_joint_lowpass

    assert smolvla_joint_lowpass({}) is False
    assert smolvla_joint_lowpass({"joint_lowpass": True}) is True
    with pytest.raises(ValueError):
        smolvla_joint_lowpass({"joint_lowpass": "yes"})

    t = np.arange(50, dtype=np.float64)
    # Smooth ramp + 25Hz +/-0.01 rad jitter
    raw1 = np.stack([0.002 * t + 0.01 * ((-1.0) ** t)] * 3, axis=-1)
    plan = JointLowPassPlan(np.zeros(3, dtype=np.float64))
    filt1 = plan.publish(raw1, origin_tick=0, publication_tick=0)
    assert filt1.shape == (50, 3)
    raw_d2 = float(np.sqrt(np.mean(np.diff(raw1, n=2, axis=0) ** 2)))
    filt_d2 = float(np.sqrt(np.mean(np.diff(filt1, n=2, axis=0) ** 2)))
    assert filt_d2 < raw_d2 * 0.15

    # Publish overlapping chunk at tick 15 with identical signal and verify zero discontinuity
    raw2 = np.stack([0.002 * (t + 15) + 0.01 * ((-1.0) ** (t + 15))] * 3, axis=-1)
    filt2 = plan.publish(raw2, origin_tick=15, publication_tick=25)
    assert np.allclose(filt2[10:35], filt1[25:50], atol=1e-10)


def test_async_relative_smolvla_with_three_joint_lowpass():
    class FakeRelativePredictor:
        is_relative_action = True

        def __init__(self):
            self.model = NS(reset=lambda: None)

        def configure_rtc(self, *args, **kwargs):
            pass

        def encode_execution_actions(self, actions, *, anchor_state=None):
            assert anchor_state is not None
            return np.asarray(actions, dtype=np.float32) - np.asarray(
                anchor_state, dtype=np.float32
            )

        def predict_chunk(self, image, state, **kwargs):
            t = np.arange(50, dtype=np.float32)
            act = np.asarray(state, dtype=np.float32)[None, :] + 0.005 * ((-1.0) ** t)[:, None]
            return ActionChunk(act, act - state, None, act.copy(), act - state)

    now = [0.0]
    exec_ = AsyncSmolVLAExecutor(
        FakeRelativePredictor(),
        request_stride=15,
        joint_lowpass=True,
        clock=lambda: now[0],
        action_dim=3,
        rtc_num_steps=5,
        rtc_initial_delay=10,
    )
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    s0 = np.array([0.1, 1.2, -0.9], dtype=np.float32)
    exec_.execution_chunk(img, s0, 1, observed_monotonic_s=0.0)
    exec_.worker.future.result()
    now[0] = 0.02 * 10
    chunk, idx, changed = exec_.execution_chunk(img, s0, 2, observed_monotonic_s=now[0])
    assert changed and idx == 10
    target = exec_.select_target(chunk, chunk_index=idx, new_chunk=changed)
    assert target.shape == (3,) and exec_.target_transform == "butterworth2_5hz_joints"
    assert exec_.timeline.active.committed_model_actions.shape == (50, 3)
    exec_.reset_execution()


def test_smolvla_smoothing_noise_and_compile_settings_validation():
    assert task_c.smolvla_smoothing_settings({}) == ("none", 0)
    assert task_c.smolvla_smoothing_settings({"joint_lowpass": True}) == ("causal_5hz", 0)
    assert task_c.smolvla_smoothing_settings(
        {"joint_smoothing": "zero_phase_5hz", "swap_blend_steps": 4}
    ) == ("zero_phase_5hz", 4)
    assert task_c.smolvla_smoothing_settings({"swap_blend_steps": 4}) == ("none", 4)
    with pytest.raises(ValueError):
        task_c.smolvla_smoothing_settings({"joint_lowpass": True, "joint_smoothing": "none"})
    with pytest.raises(ValueError):
        task_c.smolvla_smoothing_settings({"joint_smoothing": "causal_5hz", "swap_blend_steps": 4})
    with pytest.raises(ValueError):
        task_c.smolvla_smoothing_settings({"joint_smoothing": "unknown"})
    with pytest.raises(ValueError):
        task_c.smolvla_smoothing_settings({"swap_blend_steps": -1})

    assert task_c.smolvla_noise_scale({}) == 1.0
    assert task_c.smolvla_noise_scale({"noise_scale": 0}) == 0.0
    assert task_c.smolvla_noise_scale({"noise_scale": 0.25}) == 0.25
    for bad in (-0.1, 1.1, float("nan"), "0.0"):
        with pytest.raises(ValueError):
            task_c.smolvla_noise_scale({"noise_scale": bad})

    assert task_c.smolvla_compile_mode({}) is None
    assert task_c.smolvla_compile_mode({"compile_mode": "default"}) == "default"
    assert task_c.smolvla_compile_mode({"compile_mode": "reduce-overhead"}) == "reduce-overhead"
    with pytest.raises(ValueError):
        task_c.smolvla_compile_mode({"compile_mode": "max-autotune"})


def test_chunk_smoother_zero_phase_has_zero_ramp_lag_and_c1_blend_is_monotonic():
    from piper_policy.smolvla_execution import ChunkSmootherPlan

    t = np.arange(50, dtype=np.float64)
    ramp = np.stack([0.01 * t, -0.005 * t, 0.008 * t], axis=-1)
    jitter = 0.01 * ((-1.0) ** t)[:, None]

    # Zero-phase 5Hz preserves a linear ramp with zero lag and crushes high-frequency jitter
    plan_zp = ChunkSmootherPlan(np.zeros(3), zero_phase=True, blend_steps=4)
    out_ramp = plan_zp.publish(ramp, origin_tick=0, publication_tick=6)
    assert np.allclose(out_ramp[6:44], ramp[6:44], atol=1e-4)
    plan_jit = ChunkSmootherPlan(np.zeros(3), zero_phase=True, blend_steps=0)
    out_jit = plan_jit.publish(ramp + jitter, origin_tick=0, publication_tick=0)
    raw_d2 = float(np.sqrt(np.mean(np.diff(ramp + jitter, n=2, axis=0) ** 2)))
    out_d2 = float(np.sqrt(np.mean(np.diff(out_jit, n=2, axis=0) ** 2)))
    assert out_d2 < raw_d2 * 0.1

    # C1 smoothstep blend smoothly bridges a step jump across exactly blend_steps=4 ticks
    plan_c1 = ChunkSmootherPlan(np.zeros(3), zero_phase=False, blend_steps=4)
    c1 = np.zeros((50, 3), dtype=np.float64)
    c2 = np.ones((50, 3), dtype=np.float64)
    plan_c1.publish(c1, origin_tick=0, publication_tick=6)
    blended = plan_c1.publish(c2, origin_tick=8, publication_tick=14)
    # start = 14 - 8 = 6; indices 6..9 follow smoothstep 3u^2 - 2u^3 for u=0.2,0.4,0.6,0.8
    expected_weights = [3 * (u**2) - 2 * (u**3) for u in (0.2, 0.4, 0.6, 0.8)]
    np.testing.assert_allclose(blended[6:10, 0], expected_weights, atol=1e-12)
    np.testing.assert_allclose(blended[10:, 0], 1.0, atol=1e-12)


@pytest.mark.parametrize(
    "smoothing,blend,expected_transform",
    [
        ("none", 4, "c1_blend_4_joints"),
        ("zero_phase_5hz", 4, "zero_phase_5hz_c1_blend_4_joints"),
    ],
)
def test_async_relative_smolvla_combo_a_and_b_zero_lag_prefix(smoothing, blend, expected_transform):
    class FakeRelativePredictor:
        is_relative_action = True

        def __init__(self):
            self.model = NS(reset=lambda: None)
            self.seen_prefixes = []

        def configure_rtc(self, *args, **kwargs):
            pass

        def encode_execution_actions(self, actions, *, anchor_state=None):
            assert anchor_state is not None
            return np.asarray(actions, dtype=np.float32) - np.asarray(
                anchor_state, dtype=np.float32
            )

        def predict_chunk(self, image, state, **kwargs):
            if kwargs.get("previous_model_actions") is not None:
                self.seen_prefixes.append(kwargs["previous_model_actions"].copy())
            t = np.arange(50, dtype=np.float32)
            act = np.asarray(state, dtype=np.float32)[None, :] + 0.004 * t[:, None]
            return ActionChunk(act, act - state, None, act.copy(), act - state)

    pred = FakeRelativePredictor()
    now = [0.0]
    exec_ = AsyncSmolVLAExecutor(
        pred,
        request_stride=8,
        joint_lowpass=False,
        joint_smoothing=smoothing,
        swap_blend_steps=blend,
        clock=lambda: now[0],
        action_dim=3,
        rtc_num_steps=5,
        rtc_initial_delay=7,
    )
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    s0 = np.array([0.1, 1.2, -0.9], dtype=np.float32)
    exec_.execution_chunk(img, s0, 1, observed_monotonic_s=0.0)
    exec_.worker.future.result()
    now[0] = 0.02 * 6
    chunk, idx, changed = exec_.execution_chunk(img, s0, 2, observed_monotonic_s=now[0])
    assert changed and idx == 6
    target = exec_.select_target(chunk, chunk_index=idx, new_chunk=changed)
    assert exec_.target_transform == expected_transform
    # Zero lag on a linear ramp: target matches raw chunk[6] accurately
    np.testing.assert_allclose(target, chunk[6], atol=1e-6)
    # Trigger next request at tick 8 and confirm unlagged prefix length = 42
    now[0] = 0.02 * 8
    s1 = s0 + 0.004 * 8
    exec_.execution_chunk(img, s1, 3, observed_monotonic_s=now[0])
    exec_.worker.future.result()
    assert len(pred.seen_prefixes) == 1 and pred.seen_prefixes[0].shape == (42, 3)
    np.testing.assert_allclose(pred.seen_prefixes[0][0], np.zeros(3), atol=1e-5)
    exec_.reset_execution()


def test_predictor_configure_noise_scale_and_compile_validation():
    from piper_policy.smolvla import SmolVLAChunkPredictor

    p = SmolVLAChunkPredictor.__new__(SmolVLAChunkPredictor)
    p.noise_scale = 1.0
    p.compile_mode = None
    p._compiled_originals = None
    p.model = NS(model=NS(embed_prefix=lambda *a: a, denoise_step=lambda *a: a))
    p.configure_noise_scale(0.0)
    assert p.noise_scale == 0.0
    p.configure_noise_scale(0.5)
    assert p.noise_scale == 0.5
    with pytest.raises(ValueError):
        p.configure_noise_scale(-0.1)
    with pytest.raises(ValueError):
        p.configure_compile("max-autotune")
    p.configure_compile(None)
    assert p.compile_mode is None


def test_pusht_clean_tail_weights_session_group_boosting():
    starts, ends, lineage, states, actions = [], [], [], [], []
    offset = 0
    next_ep = {"base": 0, "rec": 0}
    for layout in ("start-01", "start-02"):
        for session, n_demos in (("base", 4), ("rec", 1)):
            for _ in range(n_demos):
                ep = next_ep[session]
                next_ep[session] += 1
                s = np.zeros((30, 3), dtype=np.float32)
                a = np.zeros((30, 3), dtype=np.float32)
                for i in range(30):
                    s[i, 0] = np.radians(i * 0.5)
                    a[i, 0] = np.radians((i + 1) * 0.5)
                starts.append(offset)
                offset += 30
                ends.append(offset)
                lineage.append(
                    dict(source_session=session, source_episode=ep, task="push", layout=layout)
                )
                states.append(s)
                actions.append(a)
    raw_obj = type("Raw", (), {"__len__": lambda self: len(self.actions)})()
    raw_obj.starts, raw_obj.ends, raw_obj.lineage = starts, ends, lineage
    raw_obj.states, raw_obj.actions = np.concatenate(states), np.concatenate(actions)

    weights, summary = pusht_clean_tail_weights(
        raw_obj,
        expected_demos=10,
        expected_cells=2,
        boost_sessions=["rec"],
        boost_cell_fraction=0.35,
    )
    assert abs(float(weights.sum()) - 1.0) < 1e-10
    rec_mass = sum(
        float(weights[st:en].sum())
        for st, en, src in zip(starts, ends, lineage)
        if src["source_session"] == "rec"
    )
    assert abs(rec_mass - 0.35) < 1e-10
    assert summary["cells"][0]["boost_demos"] == 1 and summary["cells"][0]["base_demos"] == 4
    fm = np.ones(len(raw_obj), dtype=np.float64)
    fm[:10] = 0.0
    w2, _ = pusht_clean_tail_weights(
        raw_obj,
        expected_demos=10,
        expected_cells=2,
        boost_sessions=["rec"],
        boost_cell_fraction=0.35,
        frame_multipliers=fm,
    )
    assert float(w2[:10].sum()) == 0.0 and abs(float(w2.sum()) - 1.0) < 1e-10
    with pytest.raises(RuntimeError):
        pusht_clean_tail_weights(
            raw_obj,
            expected_demos=10,
            expected_cells=2,
            boost_sessions=["missing"],
            boost_cell_fraction=0.35,
        )


def test_predict_chunk_passes_anchor_state_for_7d_relative_zero_bound():
    from types import SimpleNamespace

    import torch

    from piper_policy.smolvla import SmolVLAChunkPredictor

    predictor = object.__new__(SmolVLAChunkPredictor)
    predictor.task = "push T"
    predictor.noise_scale = 0.0
    predictor.model = SimpleNamespace(
        config=SimpleNamespace(
            device="cpu",
            use_amp=False,
            max_action_dim=7,
            action_feature=SimpleNamespace(shape=(7,)),
            rtc_config=None,
        )
    )
    predictor.preprocessor = lambda batch: batch
    predictor.postprocessor = lambda x: x
    predictor._predict_with_action_padding = lambda batch, noise, **kw: torch.zeros((1, 50, 7))
    captured = {}

    def fake_encode(execution, *, anchor_state=None):
        captured["anchor_state"] = anchor_state
        return np.zeros((50, 7), dtype=np.float32)

    predictor.encode_execution_actions = fake_encode
    state = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.01], dtype=np.float32)
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    predictor.predict_chunk(image, state, gripper_lower_bound="zero")
    assert captured["anchor_state"] is not None
    assert np.allclose(captured["anchor_state"], state)
