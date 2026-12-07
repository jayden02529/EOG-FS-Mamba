import json
import os
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import PropertyMock, patch

import numpy as np
from scipy.io import savemat
import torch
import torch.nn.functional as F

from data.dataset import (
    EOGWindowDataset, SubjectRecord, causal_highpass_butter, causal_lowpass, causal_online_scale_norm_huber,
    compute_late_transition_mask, compute_steady_mask, load_subject_record, soft_blink_compress,
)
from models.fs_mamba_v1 import FSMambaV1, MultiScaleFastTCN
from models.fs_mamba_v2 import ComplementaryStateSpaceHead, FSMambaV2
from models.fs_mamba_v3 import FSMambaV3, GatedDepthwiseFastTCN, ObserverMambaBlock
from models.mamba_v0 import CausalMambaBlock, MambaV0
from train_loso import (
    collect_source_feature_stats, compute_loss, main, predict_stream_online_tta, predict_stream_zeroshot,
    velocity_magnitude,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


def setUpModule():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_num_threads, previous_threads)
    unittest.addModuleCleanup(torch.random.set_rng_state, torch.random.get_rng_state())


def write_subject(directory, eog, targets, control):
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {
        "EOG": eog,
        "Target_GA_stream": targets,
        "ControlSignal": control,
        "PD": 0.065,
        "Dist_screen": 0.6,
    }
    for name, array in arrays.items():
        savemat(directory / f"{name}.mat", {name: array})


def synthetic_record(features):
    length = len(features)
    return SubjectRecord(
        subject_id="S1",
        features=features,
        targets=np.zeros((length, 2), dtype=np.float32),
        control_signal=np.ones(length, dtype=np.int64),
        steady_mask=np.ones(length, dtype=bool),
        fs=64.0,
        pd=0.065,
        dist_screen=0.6,
    )


class CausalModelTests(unittest.TestCase):
    def test_evaluation_from_truncated_and_changed_prefix(self):
        rng = torch.Generator().manual_seed(42)
        raw = torch.randn(1, 96, 6, generator=rng)
        modified = raw.clone()
        modified[:, 40:] = 3 * torch.randn(1, 56, 6, generator=rng)
        for model_type in (MambaV0, FSMambaV1, FSMambaV2):
            with self.subTest(model=model_type.__name__), torch.no_grad():
                model = model_type(in_channels=6, d_model=32, force_pytorch=True).eval()
                expected = model(raw)[0][:, :40]
                torch.testing.assert_close(model(raw[:, :40])[0], expected)
                torch.testing.assert_close(model(modified)[0][:, :40], expected)

    def test_streaming_default_matches_the_legacy_four_second_forward(self):
        rng = np.random.default_rng(43)
        record = synthetic_record(rng.normal(size=(640, 6)).astype(np.float32))
        model = FSMambaV2(d_model=16, n_slow_layers=1, d_state=4, force_pytorch=True).eval()
        chunk_frames = 64
        overlap_frames = 256
        expected = []
        with torch.no_grad():
            stream = torch.from_numpy(record.features).unsqueeze(0)
            for start in range(0, len(record.features), chunk_frames):
                context = max(0, start - overlap_frames)
                prefix, _ = model(stream[:, context:start + chunk_frames])
                expected.append(prefix[0, start - context:].numpy())
        expected = np.concatenate(expected)

        implicit, _ = predict_stream_zeroshot(model, record, CPU, chunk_sec=1.0)
        explicit, _ = predict_stream_online_tta(
            model, record, CPU, tta_mode="stat", chunk_sec=1.0, overlap_sec=4.0,
        )
        np.testing.assert_array_equal(implicit, expected)
        np.testing.assert_array_equal(explicit, expected)

    def test_streaming_four_and_eight_second_history_is_prefix_causal_and_label_independent(self):
        rng = np.random.default_rng(44)
        features = rng.normal(size=(800, 6)).astype(np.float32)
        record = synthetic_record(features)
        cut = 678  # Inside a chunk, after both history lengths have been exercised
        truncated = replace(
            record, features=features[:cut], targets=record.targets[:cut],
            control_signal=record.control_signal[:cut], steady_mask=record.steady_mask[:cut],
        )
        corrupted = features.copy()
        corrupted[cut:] = rng.normal(0.0, 10.0, size=corrupted[cut:].shape)
        perturbed = replace(record, features=corrupted)
        relabeled = replace(
            record, targets=rng.normal(size=record.targets.shape).astype(np.float32),
            control_signal=np.full_like(record.control_signal, 3),
            steady_mask=np.zeros_like(record.steady_mask),
        )
        model = FSMambaV2(d_model=16, n_slow_layers=1, d_state=4, force_pytorch=True)
        for overlap in (4.0, 8.0):
            with self.subTest(overlap=overlap):
                options = {"chunk_sec": 2.0, "overlap_sec": overlap}
                expected, _ = predict_stream_zeroshot(model, record, CPU, **options)
                short, _ = predict_stream_zeroshot(model, truncated, CPU, **options)
                changed, _ = predict_stream_zeroshot(model, perturbed, CPU, **options)
                labels, _ = predict_stream_online_tta(model, relabeled, CPU, tta_mode="stat", **options)
                np.testing.assert_allclose(short, expected[:cut], atol=1e-6, rtol=1e-5)
                np.testing.assert_array_equal(changed[:cut], expected[:cut])
                np.testing.assert_array_equal(labels, expected)

    def test_full_stream_is_one_pass_prefix_causal_and_label_independent(self):
        rng = np.random.default_rng(77)
        features = rng.normal(size=(320, 6)).astype(np.float32)
        record = synthetic_record(features)
        cut = 211
        truncated = replace(
            record, features=features[:cut], targets=record.targets[:cut],
            control_signal=record.control_signal[:cut], steady_mask=record.steady_mask[:cut],
        )
        corrupted = features.copy()
        corrupted[cut:] = rng.normal(0.0, 10.0, size=corrupted[cut:].shape)
        perturbed = replace(record, features=corrupted)
        relabeled = replace(
            record, targets=rng.normal(size=record.targets.shape).astype(np.float32),
            control_signal=np.full_like(record.control_signal, 3),
            steady_mask=np.zeros_like(record.steady_mask),
        )
        model = FSMambaV2(d_model=16, n_slow_layers=1, d_state=4, force_pytorch=True).eval()
        options = {"chunk_sec": 1.0, "overlap_sec": 0.5, "full_stream": True}

        with patch.object(model, "forward", wraps=model.forward) as forward:
            expected, _ = predict_stream_zeroshot(model, record, CPU, **options)
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(forward.call_args.args[0].shape[1], len(features))
        short, _ = predict_stream_zeroshot(model, truncated, CPU, **options)
        changed, _ = predict_stream_zeroshot(model, perturbed, CPU, **options)
        np.testing.assert_allclose(short, expected[:cut], atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(changed[:cut], expected[:cut])
        for mode in ("none", "stat"):
            with self.subTest(mode=mode):
                labels, _ = predict_stream_online_tta(model, relabeled, CPU, tta_mode=mode, **options)
                np.testing.assert_array_equal(labels, expected)
        with self.assertRaisesRegex(ValueError, "full_stream"):
            predict_stream_online_tta(model, record, CPU, tta_mode="full", **options)

    def test_v2_parameter_counts(self):
        model = FSMambaV2(force_pytorch=True)
        self.assertEqual(sum(param.numel() for param in model.parameters()), 26_156)
        self.assertEqual(sum(param.numel() for param in model.get_tta_parameters()), 2_598)

    @torch.no_grad()
    def test_v2_can_disable_subtraction_while_retaining_the_drift_head(self):
        enabled = FSMambaV2(force_pytorch=True).eval()
        disabled = FSMambaV2(force_pytorch=True, drift_subtraction=False).eval()
        enabled.drift_to_angle.weight.copy_(torch.eye(2))
        disabled.load_state_dict(enabled.state_dict())
        features = torch.randn(1, 24, 6)

        corrected, aux = enabled(features)
        uncorrected, aux_disabled = disabled(features)
        torch.testing.assert_close(uncorrected, aux["raw_gaze"])
        torch.testing.assert_close(corrected, uncorrected - aux["drift_hat"])
        torch.testing.assert_close(aux_disabled["drift_hat"], aux["drift_hat"])
        self.assertFalse(any(p is disabled.drift_to_angle.weight for p in disabled.get_tta_parameters()))

    def test_fixed_ema_uses_constant_step_with_huber_clipping(self):
        samples = np.array([[50.0], [1_000.0]], dtype=np.float32)
        alpha = 1 / (60 * 64)
        first_variance = (1 - alpha) * 150**2 + alpha * 50**2
        second_variance = (1 - alpha) * first_variance + alpha * 2.5**2 * first_variance
        expected = samples / np.sqrt([[first_variance], [second_variance]])
        fixed_ema = causal_online_scale_norm_huber(samples, fs=64, variable_step=False)
        adaptive = causal_online_scale_norm_huber(samples, fs=64, variable_step=True)
        np.testing.assert_allclose(fixed_ema, expected)
        self.assertGreater(float(adaptive[0, 0]), float(fixed_ema[0, 0]))

    def test_preprocessing_is_prefix_causal_and_label_independent(self):
        rng = np.random.default_rng(17)
        raw = rng.normal(0, 80, (4, 257))
        targets = np.zeros((2, 257))
        control = np.ones(257)
        control[-1] = 30
        with TemporaryDirectory() as temporary:
            folder = Path(temporary) / "S1"
            write_subject(folder, raw, targets, control)
            expected = load_subject_record(folder, "S1", online_scale_norm=True)

            modified = raw.copy()
            modified[:, 128:] += rng.normal(0, 2_000, (4, 129))
            write_subject(folder, modified, targets, control)
            suffix_changed = load_subject_record(folder, "S1", online_scale_norm=True)
            np.testing.assert_array_equal(suffix_changed.features[:32], expected.features[:32])

            write_subject(folder, raw[:, :128], targets[:, :128], control[:128])
            truncated = load_subject_record(folder, "S1", online_scale_norm=True)
            np.testing.assert_array_equal(truncated.features, expected.features[:32])

            altered_targets = rng.normal(0, 15, targets.shape)
            altered_control = np.where(control == 30, 30, 3)
            write_subject(folder, raw, altered_targets, altered_control)
            relabeled = load_subject_record(folder, "S1", online_scale_norm=True)
            self.assertFalse(np.array_equal(relabeled.steady_mask, expected.steady_mask))
            np.testing.assert_array_equal(relabeled.features, expected.features)

    def test_dso_frontends_are_bit_exact_under_prefix_truncation_and_future_artifacts(self):
        downsample = 4
        retained_frames = 513
        raw_cut = retained_frames * downsample
        rng = np.random.default_rng(203)
        t = np.arange(4097) / 256.0
        raw = rng.normal(0.0, 0.8, (4, len(t)))
        raw[0] += 155.0 * t + 1200.0 * np.exp(-((t - 7.8) / 0.07) ** 2)
        raw[3] += 220.0 * np.sin(2.0 * np.pi * 0.12 * t) - 90.0 * t
        plane = np.vstack([2.0 * t, -1.0 * t, np.sin(t)])
        targets = np.vstack([np.floor(t) % 10.0, np.floor(t / 2.0)])
        control = np.ones(len(t))
        control[-1] = 30
        corrupted = raw.copy()
        corrupted[0, raw_cut:] += 1e6 + rng.normal(0.0, 2e5, len(t) - raw_cut)
        corrupted[3, raw_cut:] -= 1e6
        truncated_control = control[: raw_cut + 1].copy()
        truncated_control[-1] = 30

        with TemporaryDirectory() as temporary:
            folder = Path(temporary) / "S1"
            for frontend, scales in (("dso_6ch", 2), ("dso_8ch", 3), ("dso_asym_8ch", 3)):
                with self.subTest(frontend=frontend):
                    write_subject(folder, raw, targets, control)
                    savemat(folder / "Head_Pose.mat", {"Head_Pose": plane})
                    features = load_subject_record(folder, "S1", frontend=frontend, scale_mode="adaptive")
                    self.assertEqual(features.n_qdc_scales, scales)
                    self.assertEqual(features.features.shape, (1024, 2 * scales + 2))

                    opts = dict(frontend=frontend, scale_mode="adaptive", use_head_pose=True)
                    full = load_subject_record(folder, "S1", **opts)
                    vel_start = 2 * scales
                    self.assertEqual(full.vel_slice, (vel_start, vel_start + 2))
                    self.assertEqual(full.features.shape, (1024, vel_start + 8))
                    np.testing.assert_array_equal(full.features[:, : vel_start + 2], features.features)

                    write_subject(folder, corrupted, targets, control)
                    modified = load_subject_record(folder, "S1", **opts)
                    future_difference = modified.features[retained_frames:] - full.features[retained_frames:]
                    self.assertGreater(np.max(np.abs(future_difference)), 0.1)

                    write_subject(folder, raw[:, : raw_cut + 1], targets[:, : raw_cut + 1], truncated_control)
                    savemat(folder / "Head_Pose.mat", {"Head_Pose": plane[:, : raw_cut + 1]})
                    truncated = load_subject_record(folder, "S1", **opts)

                    prefix = full.features[:retained_frames]
                    self.assertEqual(np.max(np.abs(truncated.features - prefix)), 0.0)
                    self.assertEqual(np.max(np.abs(modified.features[:retained_frames] - prefix)), 0.0)
                    np.testing.assert_array_equal(truncated.features.view(np.uint32), prefix.view(np.uint32))
                    np.testing.assert_array_equal(
                        modified.features[:retained_frames].view(np.uint32), prefix.view(np.uint32)
                    )
                    self.assertTrue(np.isfinite(full.features).all())

                    expected = np.zeros_like(full.features[:, full.vel_slice[0] : full.vel_slice[1]])
                    fastest = full.features[:, vel_start - 2 : vel_start]
                    expected[1:] = np.clip(np.diff(fastest, axis=0) * (full.fs / 10.0), -10.0, 10.0)
                    np.testing.assert_array_equal(full.features[:, vel_start : vel_start + 2], expected)
                    np.testing.assert_array_equal(
                        full.features[:, vel_start + 2 : vel_start + 5],
                        plane[:, :-1:downsample].T.astype(np.float32) / 20.0,
                    )


class FeatureLayoutTests(unittest.TestCase):
    def test_asymmetric_dso_axis_recipe_and_weighted_training_window_layout(self):
        from data.dso import causal_online_scale_huber, velocity_gated_dso

        fs = 64.0
        rng = np.random.default_rng(48)
        raw = rng.normal(0.0, 18.0, (4, 96)).astype(np.float32)
        raw[0] += np.linspace(0.0, 280.0, 96, dtype=np.float32)
        targets = np.zeros((2, 96), dtype=np.float32)
        targets[1, 16:] = 8.0
        with TemporaryDirectory() as temporary:
            folder = Path(temporary) / "S1"
            write_subject(folder, raw, targets, np.ones(96))
            rec = load_subject_record(
                folder, "S1", raw_fs=fs, downsample=1, lowpass_hz=None,
                frontend="dso_asym_8ch", scale_mode="adaptive",
            )

        h = (raw[3] - raw[2])[:, None]
        v = (raw[0] - raw[1])[:, None]
        streams = []
        for f_h, f_v in ((0.004, 0.008), (0.012, 0.025), (0.035, 0.060)):
            pair = np.column_stack((velocity_gated_dso(h, fs, f_h, 3.5), velocity_gated_dso(v, fs, f_v, 3.5)))
            streams.append(soft_blink_compress(causal_online_scale_huber(pair, fs, variable_step=True), limit=6.0))
        velocity = np.zeros_like(streams[-1])
        velocity[1:] = np.clip(np.diff(streams[-1], axis=0) * (fs / 10.0), -10.0, 10.0)
        expected = np.concatenate((*streams, velocity), axis=-1)
        np.testing.assert_array_equal(rec.features.view(np.uint32), expected.view(np.uint32))
        self.assertEqual(rec.n_qdc_scales, 3)
        self.assertEqual(rec.vel_slice, (6, 8))

        late = compute_late_transition_mask(rec.targets, rec.fs)
        ds = EOGWindowDataset(
            [rec], win_sec=1.0, augment=True, mask_aug=False, late_transition_masks=[late],
        )
        offset = np.array([[0.2, -0.1]], dtype=np.float32)
        zero = np.zeros_like(offset)
        with (
            patch("data.dataset.np.random.uniform", side_effect=[0.0, zero]),
            patch("data.dataset.np.random.normal", side_effect=[offset, zero, zero]),
        ):
            x, _, _, _, _, late_window = ds[0]
        augmented = expected[:64].copy()
        for start, gain in ((0, 1.0), (2, 0.45), (4, 0.15)):
            augmented[:, start:start + 2] += gain * offset
        np.testing.assert_array_equal(x.numpy(), augmented)
        expected_speed = torch.linalg.vector_norm(torch.from_numpy(velocity[:64]), dim=-1)
        torch.testing.assert_close(velocity_magnitude(x, rec.vel_slice), expected_speed, rtol=0, atol=0)
        np.testing.assert_array_equal(late_window.numpy().nonzero()[0], np.arange(24, 32))

    @torch.no_grad()
    def test_explicit_velocity_slice_reaches_gate_with_or_without_pose(self):
        for width in (8, 14):
            with self.subTest(width=width):
                features = torch.full((1, 16, width), 80.0)
                features[..., 6:8] = torch.tensor([3.0, 4.0])
                record = replace(synthetic_record(features[0].numpy()), n_qdc_scales=3)
                self.assertEqual(record.vel_slice, (6, 8))
                expected = torch.full((1, 16), 5.0)
                torch.testing.assert_close(velocity_magnitude(features, record.vel_slice), expected)

                model = FSMambaV2(in_channels=width, vel_slice=record.vel_slice, force_pytorch=True).eval()
                captured = []
                hook = model.gate_proj.register_forward_pre_hook(
                    lambda _module, inputs: captured.append(inputs[0][..., -1])
                )
                try:
                    predictions, _ = model(features)
                finally:
                    hook.remove()
                self.assertEqual(predictions.shape, (1, 16, 2))
                self.assertEqual(len(captured), 1)
                torch.testing.assert_close(captured[0], expected)

    def test_v2_rejects_invalid_velocity_slices(self):
        for vel_slice in ((6, 9), (7, 9), (-1, 1)):
            with self.subTest(vel_slice=vel_slice):
                with self.assertRaisesRegex(ValueError, "exactly two velocity channels"):
                    FSMambaV2(in_channels=8, vel_slice=vel_slice, force_pytorch=True)

    def test_augmentation_rotates_each_eog_pair_and_scales_drift_without_touching_pose(self):
        dataset = EOGWindowDataset([], mask_aug=False)
        drift = np.array([[0.20, -0.10]], dtype=np.float32)
        zero = np.zeros((1, 2), dtype=np.float32)
        for width in (8, 14):
            with self.subTest(width=width):
                features = np.broadcast_to(np.arange(1, width + 1, dtype=np.float32) / 100, (32, width)).copy()
                with (
                    patch("data.dataset.np.random.uniform", side_effect=[90.0, zero]),
                    patch("data.dataset.np.random.normal", side_effect=[drift, zero, zero]),
                ):
                    augmented, injected = dataset._apply_augmentation(features, 64.0, n_qdc_scales=3)
                np.testing.assert_array_equal(injected, np.broadcast_to(drift, (32, 2)))
                expected = features.copy()
                expected[:, 0:8:2] = -features[:, 1:8:2]
                expected[:, 1:8:2] = features[:, 0:8:2]
                for idx, gain in enumerate((1.0, 0.45, 0.15)):
                    expected[:, 2 * idx : 2 * idx + 2] += gain * drift
                np.testing.assert_allclose(augmented, expected, atol=1e-7, rtol=0)
                np.testing.assert_array_equal(augmented[:, 8:], features[:, 8:])

    def test_zero_rot_deg_disables_cross_axis_rotation(self):
        dataset = EOGWindowDataset([], mask_aug=False, drift_std=0.0, rot_deg=0.0)
        features = np.broadcast_to(np.arange(1, 9, dtype=np.float32) / 100, (32, 8)).copy()
        augmented, injected = dataset._apply_augmentation(features, 64.0, n_qdc_scales=3)
        np.testing.assert_array_equal(injected, np.zeros((32, 2), dtype=np.float32))
        np.testing.assert_array_equal(augmented, features)

    def test_augmentation_can_drop_last_qdc_pair_and_uses_correct_blink_channels(self):
        dataset = EOGWindowDataset([], mask_aug=True)
        zero = np.zeros((1, 2), dtype=np.float32)
        for width in (8, 14):
            with self.subTest(width=width):
                features = np.broadcast_to(np.arange(1, width + 1, dtype=np.float32) / 100, (32, width)).copy()
                with (
                    patch("data.dataset.np.random.rand", side_effect=[0.95, 0.0, 0.95, 0.0]),
                    patch("data.dataset.np.random.uniform", side_effect=[0.0, zero, 0.2, 16.0, 2.0]),
                    patch("data.dataset.np.random.normal", return_value=zero),
                    patch("data.dataset.np.random.choice", return_value=1.0),
                ):
                    augmented, _ = dataset._apply_augmentation(features, 64.0, n_qdc_scales=3)
                expected = features.copy()
                expected[:, 4:6] = 0
                pulse = 2.0 * np.exp(-0.5 * ((np.arange(32, dtype=np.float32) - 16.0) / 3.2) ** 2)
                expected[:, 1:6:2] += pulse[:, None]
                expected[1:, 7] += np.diff(pulse) * 6.4
                np.testing.assert_array_equal(augmented, expected)


class VerticalCommonModeTests(unittest.TestCase):
    def test_vcm_controls_add_the_same_channel_without_moving_velocity_or_pose(self):
        rng = np.random.default_rng(430)
        t = np.arange(1025) / 256.0
        raw = rng.normal(0.0, 8.0, (4, len(t))).astype(np.float32)
        raw[:2] += 130.0 * np.sin(2.0 * np.pi * 2.0 * t)
        targets = np.vstack([t, -t])
        control = np.ones(len(t))
        control[-1] = 30
        pose = np.vstack([2.0 * t, -t, np.cos(t)])
        raw_common_mode = (0.5 * (raw[0, :-1].astype(np.float64) + raw[1, :-1])).astype(np.float32)[:, None]
        filtered = causal_lowpass(raw_common_mode, fs=256, cutoff_hz=15)[::4]
        expected_vcm = causal_highpass_butter(filtered, fs=64, cutoff_hz=0.5) / 150.0

        with TemporaryDirectory() as temporary:
            folder = Path(temporary) / "S1"
            write_subject(folder, raw, targets, control)
            savemat(folder / "Head_Pose.mat", {"Head_Pose": pose})
            for use_head_pose in (False, True):
                with self.subTest(use_head_pose=use_head_pose):
                    options = dict(
                        frontend="dso_asym_8ch", scale_mode="fixed", blink_suppress=False, use_head_pose=use_head_pose,
                    )
                    none, zero, causal = (
                        load_subject_record(folder, "S1", vcm_mode=mode, **options)
                        for mode in ("none", "zero", "causal")
                    )
                    self.assertEqual(none.features.shape, (256, 14 if use_head_pose else 8))
                    self.assertEqual(zero.features.shape, (256, none.features.shape[-1] + 1))
                    self.assertEqual(causal.features.shape, zero.features.shape)
                    self.assertEqual((none.vel_slice, zero.vel_slice, causal.vel_slice), ((6, 8),) * 3)
                    for record in (zero, causal):
                        np.testing.assert_array_equal(record.features[:, :8], none.features[:, :8])
                        np.testing.assert_array_equal(record.features[:, 9:], none.features[:, 8:])
                    np.testing.assert_array_equal(zero.features[:, 8], np.zeros(256, dtype=np.float32))
                    np.testing.assert_array_equal(causal.features[:, 8:9], expected_vcm)
                    self.assertGreater(np.max(np.abs(expected_vcm)), 0.1)
                    counts = []
                    for record in (zero, causal):
                        model = FSMambaV2(
                            in_channels=record.features.shape[-1], vel_slice=record.vel_slice, force_pytorch=True,
                        )
                        counts.append(sum(param.numel() for param in model.parameters()))
                    self.assertEqual(counts[0], counts[1])

    def test_vcm_features_and_predictions_are_prefix_causal_and_label_independent(self):
        rng = np.random.default_rng(431)
        cut_frames = 320  # Complete 0.5-second output chunks, past the 4-second overlap.
        cut_raw = 4 * cut_frames
        t = np.arange(1537) / 256.0
        raw = rng.normal(0.0, 10.0, (4, len(t))).astype(np.float32)
        raw[:2] += 110.0 * np.sin(2.0 * np.pi * 1.7 * t)
        targets = np.vstack([np.floor(t), np.floor(t / 2)])
        control = np.ones(len(t))
        control[-1] = 30
        truncated_control = control[:cut_raw + 1].copy()
        truncated_control[-1] = 30
        corrupted = raw.copy()
        corrupted[:2, cut_raw:] += 1e6
        changed_targets = rng.normal(0.0, 15.0, targets.shape)
        changed_control = np.where(control == 30, 30, 3)

        with TemporaryDirectory() as temporary:
            folder = Path(temporary) / "S1"
            options = dict(frontend="dso_asym_8ch", scale_mode="adaptive", vcm_mode="causal")
            write_subject(folder, raw, targets, control)
            original = load_subject_record(folder, "S1", **options)
            write_subject(folder, raw[:, :cut_raw + 1], targets[:, :cut_raw + 1], truncated_control)
            truncated = load_subject_record(folder, "S1", **options)
            write_subject(folder, corrupted, targets, control)
            perturbed = load_subject_record(folder, "S1", **options)
            write_subject(folder, raw, changed_targets, changed_control)
            relabeled = load_subject_record(folder, "S1", **options)

        prefix = original.features[:cut_frames].view(np.uint32)
        np.testing.assert_array_equal(truncated.features.view(np.uint32), prefix)
        np.testing.assert_array_equal(perturbed.features[:cut_frames].view(np.uint32), prefix)
        np.testing.assert_array_equal(relabeled.features.view(np.uint32), original.features.view(np.uint32))
        self.assertGreater(np.max(np.abs(perturbed.features[cut_frames:, 8] - original.features[cut_frames:, 8])), 0.1)
        self.assertFalse(np.array_equal(relabeled.steady_mask, original.steady_mask))

        model = FSMambaV2(
            in_channels=9, d_model=16, n_slow_layers=1, d_state=8, vel_slice=original.vel_slice, force_pytorch=True,
        ).eval()
        for full_stream in (False, True):
            with self.subTest(full_stream=full_stream):
                options = {"tta_mode": "stat", "chunk_sec": 0.5, "overlap_sec": 4.0, "full_stream": full_stream}
                expected, _ = predict_stream_online_tta(model, original, CPU, **options)
                short, _ = predict_stream_online_tta(model, truncated, CPU, **options)
                changed, _ = predict_stream_online_tta(model, perturbed, CPU, **options)
                labels, _ = predict_stream_online_tta(model, relabeled, CPU, **options)
                self.assertTrue(np.isfinite(expected).all())
                if full_stream:
                    # The shorter full scan can select a different kernel reduction order.
                    np.testing.assert_allclose(short, expected[:cut_frames], rtol=1e-5, atol=1e-6)
                else:
                    np.testing.assert_array_equal(short.view(np.uint32), expected[:cut_frames].view(np.uint32))
                np.testing.assert_array_equal(changed[:cut_frames].view(np.uint32), expected[:cut_frames].view(np.uint32))
                np.testing.assert_array_equal(labels.view(np.uint32), expected.view(np.uint32))


class GainAugmentationTests(unittest.TestCase):
    def test_zero_gain_preserves_legacy_random_sequence_and_output(self):
        x = np.broadcast_to(np.arange(1, 9, dtype=np.float32) / 100, (32, 8)).copy()
        seed = 432
        legacy_rng = np.random.RandomState(seed)
        legacy_rng.uniform(-8.0, 8.0)
        legacy_rng.normal(0.0, 0.25, size=(1, 2))  # Drift offset
        legacy_rng.normal(0.0, 0.25, size=(1, 2))  # Drift slope
        legacy_rng.normal(0.0, 0.125, size=(1, 2))  # Drift sinusoid
        legacy_rng.uniform(0.0, 2.0 * np.pi, size=(1, 2))
        next_legacy_draw = legacy_rng.random_sample(8)

        state = np.random.get_state()
        outputs = []
        try:
            for options in ({}, {"gain_aug": 0.0}):
                np.random.seed(seed)
                dataset = EOGWindowDataset([], mask_aug=False, **options)
                augmented, drift = dataset._apply_augmentation(x, 64.0, n_qdc_scales=3)
                outputs.append((augmented, drift))
                np.testing.assert_array_equal(np.random.random_sample(8), next_legacy_draw)
        finally:
            np.random.set_state(state)
        for implicit, explicit in zip(*outputs, strict=True):
            np.testing.assert_array_equal(implicit.view(np.uint32), explicit.view(np.uint32))

    def test_gain_scales_each_axis_and_causal_vcm_preserving_pose_and_labels(self):
        x = np.broadcast_to(np.arange(1, 16, dtype=np.float32) / 100, (32, 15)).copy()
        targets = np.arange(64, dtype=np.float32).reshape(32, 2)
        control = np.tile(np.array([1, 2, 3, 1]), 8)
        steady = control == 1
        record = replace(
            synthetic_record(x), targets=targets, control_signal=control, steady_mask=steady,
            n_qdc_scales=3, vcm_mode="causal",
        )
        dataset = EOGWindowDataset([record], win_sec=0.5, augment=True, mask_aug=False, rot_deg=0.0, gain_aug=0.2)
        gains = np.array([0.85, 1.15], dtype=np.float32)
        offset = np.array([[0.2, -0.1]], dtype=np.float32)
        zero = np.zeros_like(offset)
        with (
            patch("data.dataset.np.random.uniform", side_effect=[gains, zero]) as uniform,
            patch("data.dataset.np.random.normal", side_effect=[offset, zero, zero]),
        ):
            augmented, actual_targets, actual_control, drift, actual_steady = dataset[0]
        self.assertEqual(uniform.call_args_list[0].args, (0.8, 1.2))
        self.assertEqual(uniform.call_args_list[0].kwargs, {"size": 2})

        expected = x.copy()
        expected[:, 0:8:2] *= gains[0]
        expected[:, 1:8:2] *= gains[1]
        expected[:, 8] *= gains[1]
        for start, drift_gain in ((0, 1.0), (2, 0.45), (4, 0.15)):
            expected[:, start:start + 2] += drift_gain * offset
        np.testing.assert_array_equal(augmented.numpy(), expected)
        np.testing.assert_array_equal(actual_targets.numpy(), targets)
        np.testing.assert_array_equal(actual_control.numpy(), control)
        np.testing.assert_array_equal(actual_steady.numpy(), steady.astype(np.float32))
        np.testing.assert_array_equal(drift.numpy(), np.broadcast_to(offset, (32, 2)))

    def test_zero_vcm_stays_zero_during_span_noise_and_blink_augmentation(self):
        x = np.full((32, 9), 0.1, dtype=np.float32)
        x[:, 8] = 0.0
        zero = np.zeros((1, 2), dtype=np.float32)
        noise = np.full((16, 9), 0.05, dtype=np.float32)
        for mode in ("zero", "causal"):
            with (
                self.subTest(mode=mode),
                patch("data.dataset.np.random.rand", side_effect=[0.0, 0.95, 0.0]),
                patch("data.dataset.np.random.randint", side_effect=[1, 4]),
                patch("data.dataset.np.random.uniform", side_effect=[zero, 0.25, 0.2, 24.0, 2.0]),
                patch("data.dataset.np.random.normal", side_effect=[zero, zero, zero, noise]),
                patch("data.dataset.np.random.choice", return_value=1.0),
            ):
                dataset = EOGWindowDataset([], mask_aug=True, rot_deg=0.0)
                augmented, _ = dataset._apply_augmentation(x, 64.0, n_qdc_scales=3, vcm_mode=mode)
                np.testing.assert_array_equal(augmented[4:20, 0], noise[:, 0])
                self.assertAlmostEqual(float(augmented[24, 1]), 2.1, places=6)
                if mode == "zero":
                    np.testing.assert_array_equal(augmented[:, 8], np.zeros(32, dtype=np.float32))
                else:
                    self.assertAlmostEqual(float(augmented[24, 8]), 1.6, places=6)
                    self.assertGreater(float(augmented[4, 8]), 0.0)


class V3ArchitectureTests(unittest.TestCase):
    @torch.no_grad()
    def test_full_and_chunked_v3_are_prefix_causal_and_label_independent(self):
        rng = np.random.default_rng(309)
        features = rng.normal(size=(576, 8)).astype(np.float32)
        record = replace(synthetic_record(features), n_qdc_scales=3)
        cut = 329
        truncated = replace(
            record, features=features[:cut], targets=record.targets[:cut],
            control_signal=record.control_signal[:cut], steady_mask=record.steady_mask[:cut],
        )
        corrupted = features.copy()
        corrupted[cut:, 1] += 1e6
        perturbed = replace(record, features=corrupted)
        relabeled = replace(
            record, targets=rng.normal(size=record.targets.shape).astype(np.float32),
            control_signal=np.full_like(record.control_signal, 3),
            steady_mask=np.zeros_like(record.steady_mask),
        )
        model = FSMambaV3(
            in_channels=8, d_model=16, n_slow_layers=1, force_pytorch=True, vel_slice=record.vel_slice,
        ).eval()
        # Exercise the learned gate with a nonconstant output as well as the causal branches.
        final_linear = [layer for layer in model.reliability_gate if isinstance(layer, torch.nn.Linear)][-1]
        final_linear.weight.fill_(0.125)
        for full_stream in (False, True):
            with self.subTest(full_stream=full_stream):
                options = {"chunk_sec": 1.0, "overlap_sec": 4.0, "full_stream": full_stream}
                expected, _ = predict_stream_zeroshot(model, record, CPU, **options)
                short, _ = predict_stream_zeroshot(model, truncated, CPU, **options)
                changed, _ = predict_stream_zeroshot(model, perturbed, CPU, **options)
                labels, _ = predict_stream_online_tta(model, relabeled, CPU, tta_mode="stat", **options)
                self.assertTrue(np.isfinite(expected).all())
                np.testing.assert_allclose(short, expected[:cut], rtol=1e-5, atol=1e-6)
                np.testing.assert_array_equal(changed[:cut], expected[:cut])
                np.testing.assert_array_equal(labels, expected)

    @torch.no_grad()
    def test_v3_poles_and_parameter_budget(self):
        model = FSMambaV3(in_channels=8, vel_slice=(6, 8), force_pytorch=True)
        params = sum(parameter.numel() for parameter in model.parameters())
        self.assertLessEqual(25_000, params)
        self.assertLessEqual(params, 38_000)
        self.assertIsInstance(model.fast_branch, GatedDepthwiseFastTCN)
        for block in model.slow_blocks:
            self.assertIsInstance(block, ObserverMambaBlock)
            self.assertFalse(block.mamba.use_official)
            for near_bounds in (False, True):
                if near_bounds:
                    block.mamba.A_fast_log.fill_(-80.0)
                    block.mamba.A_slow_logit.fill_(80.0)
                fast, slow = block.state_poles()
                self.assertEqual(fast.shape[-1], 12)
                self.assertEqual(slow.shape[-1], 4)
                self.assertTrue(torch.isfinite(fast).all() and torch.isfinite(slow).all())
                self.assertTrue((fast < 0).all() and (slow < 0).all())
                self.assertLess(slow.abs().max().item(), fast.abs().min().item())

    @torch.no_grad()
    def test_v3_reliability_and_fusion_use_the_record_velocity_slice(self):
        for width in (8, 14):
            with self.subTest(width=width):
                x = torch.full((2, 17, width), 80.0)
                x[..., 6:8] = torch.tensor([3.0, 4.0])
                model = FSMambaV3(
                    in_channels=width, d_model=16, n_slow_layers=1, force_pytorch=True, vel_slice=(6, 8),
                ).eval()
                with (
                    patch.object(model.reliability_gate, "forward", wraps=model.reliability_gate.forward) as reliability,
                    patch.object(model.gate_proj, "forward", wraps=model.gate_proj.forward) as fusion,
                ):
                    pred, aux = model(x)
                self.assertEqual(pred.shape, (2, 17, 2))
                reliability_input = reliability.call_args.args[0]
                torch.testing.assert_close(reliability_input[..., :-1], x, rtol=0, atol=0)
                expected_speed = x.new_full((2, 17), 5.0)
                for gate_input in (reliability_input, fusion.call_args.args[0]):
                    torch.testing.assert_close(gate_input[..., -1], expected_speed, rtol=0, atol=0)
                self.assertEqual(aux["rel_gate"].shape, (2, 17, 1))
                self.assertTrue(((aux["rel_gate"] > 0) & (aux["rel_gate"] < 1)).all())
                for logit in (-1_000, 1_000):
                    model.reliability_gate[-1].bias.fill_(logit)
                    rel_gate = model(x)[1]["rel_gate"]
                    self.assertTrue(((rel_gate > 0) & (rel_gate < 1)).all())

    def test_observer_paths_share_selective_scan_arguments_and_gradients(self):
        def serial_scan(x, dt, a, b, c, skip, z, *, delta_softplus):
            self.assertFalse(delta_softplus)
            self.assertTrue(all(value.is_contiguous() for value in (x, dt, b, c, z)))
            state = x.new_zeros((*x.shape[:2], a.shape[-1]))
            outputs = []
            for t in range(x.shape[-1]):
                elapsed = dt[..., t, None]
                signal = x[..., t]
                state = (elapsed * a).exp() * state + elapsed * signal[..., None] * b[:, None, :, t]
                readout = (state * c[:, None, :, t]).sum(dim=-1) + skip * signal
                outputs.append(readout * F.silu(z[..., t]))
            return torch.stack(outputs, dim=-1)

        mixer = ObserverMambaBlock(d_model=8, d_state=8, force_pytorch=True).mamba
        rng = torch.Generator().manual_seed(311)
        x = torch.randn(2, 17, 8, generator=rng, requires_grad=True)
        reliability = torch.linspace(0, 1, 17).view(1, 17, 1).repeat(2, 1, 1).requires_grad_()
        expected = mixer(x, reliability)
        with (
            patch.object(type(mixer), "use_official", new_callable=PropertyMock, return_value=True),
            patch("models.fs_mamba_v3._selective_scan_fn", side_effect=serial_scan) as scan,
        ):
            actual = mixer(x, reliability)
        self.assertEqual(scan.call_count, 1)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        grad_inputs = (x, reliability, mixer.A_fast_log, mixer.A_slow_logit, mixer.slow_b_logit)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), grad_inputs),
            torch.autograd.grad(expected.square().sum(), grad_inputs),
            atol=1e-6, rtol=1e-5,
        )

    @torch.no_grad()
    def test_v3_ablations_keep_other_branches_and_legacy_initialization(self):
        options = {"in_channels": 8, "d_model": 16, "n_slow_layers": 1, "force_pytorch": True, "vel_slice": (6, 8)}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(308)
            legacy = FSMambaV2(**options).eval()
            variants = {}
            for gated_fast, observer_slow in ((True, True), (False, True), (True, False), (False, False)):
                torch.manual_seed(308)
                variants[gated_fast, observer_slow] = FSMambaV3(
                    **options, use_gated_fast=gated_fast, use_observer_slow=observer_slow,
                ).eval()
            x = torch.randn(2, 17, 8)

        full, old_fast, old_slow, old_both = variants.values()
        self.assertIsInstance(old_fast.fast_branch, MultiScaleFastTCN)
        self.assertIsInstance(old_slow.slow_blocks[0], CausalMambaBlock)
        self.assertIsInstance(old_fast.slow_blocks[0], ObserverMambaBlock)
        self.assertIsInstance(old_slow.fast_branch, GatedDepthwiseFastTCN)
        torch.testing.assert_close(old_fast.slow_blocks.state_dict(), full.slow_blocks.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(old_slow.fast_branch.state_dict(), full.fast_branch.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(old_both.state_dict(), legacy.state_dict(), rtol=0, atol=0)
        pred, aux = old_both(x)
        torch.testing.assert_close(pred, legacy(x)[0], rtol=0, atol=0)
        self.assertEqual(aux["rel_gate"].shape, (2, 17, 1))
        self.assertTrue(((aux["rel_gate"] > 0) & (aux["rel_gate"] < 1)).all())


class LateTransitionTests(unittest.TestCase):
    def test_late_mask_resets_on_jumps_and_slices_at_window_boundaries(self):
        fs = 64.0
        for jumps, expected_late in (
            ([31], [range(39, 47)]),  # Last frame of the first window
            ([32], [range(40, 48)]),  # First frame of the next window
            ([20, 30], [range(28, 30), range(38, 46)]),  # Reset when a second jump arrives
            ([86], [range(94, 96)]),  # Clip the late window at the recording end
            ([], []),
        ):
            with self.subTest(jumps=jumps):
                targets = np.zeros((96, 2), dtype=np.float32)
                targets[60:, 1] = 0.4  # Sub-threshold step
                for jump in jumps:
                    targets[jump:, 0] += 10.0
                steady = compute_steady_mask(targets, fs)
                late = compute_late_transition_mask(targets, fs)
                expected = np.zeros(len(targets), dtype=bool)
                for indices in expected_late:
                    expected[list(indices)] = True
                np.testing.assert_array_equal(late, expected)
                self.assertFalse(np.any(steady & late))

                rec = replace(synthetic_record(np.zeros((96, 6), dtype=np.float32)), targets=targets, steady_mask=steady)
                ds = EOGWindowDataset([rec], win_sec=0.5, stride_sec=0.5, late_transition_masks=[late])
                for i, (_, start, end) in enumerate(ds.samples):
                    _, y, _, _, steady_window, late_window = ds[i]
                    np.testing.assert_array_equal(y.numpy(), targets[start:end])
                    np.testing.assert_array_equal(steady_window.numpy(), steady[start:end])
                    np.testing.assert_array_equal(late_window.numpy(), expected[start:end])

    def test_default_loss_and_gradients_are_bit_exact_and_only_gaze_is_reweighted(self):
        rng = torch.Generator().manual_seed(123)
        pred = torch.randn(2, 32, 2, generator=rng).requires_grad_()
        target = torch.randn(2, 32, 2, generator=rng)
        drift_hat = torch.randn(2, 32, 2, generator=rng).requires_grad_()
        syn_drift = torch.randn(2, 32, 2, generator=rng)
        steady = torch.ones(2, 32)
        steady[:, 8:24] = 0.0
        late = torch.zeros_like(steady)
        late[:, 16:24] = 1.0
        control = torch.ones_like(steady, dtype=torch.int64)
        control[:, 20:28] = 3

        # The 4e23eff loss, including the reduction order and denominators.
        w = steady + (1.0 - steady) * 0.15
        per_gaze = F.smooth_l1_loss(pred, target, beta=1.0, reduction="none").mean(dim=-1)
        w_vel = w[:, 1:] * w[:, :-1]
        dp, dt = pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1]
        per_vel = F.smooth_l1_loss(dp, dt, beta=0.5, reduction="none").mean(dim=-1)
        vel = (per_vel * w_vel).sum() / (w_vel.sum() + 1e-6)
        drift_sup = F.smooth_l1_loss(drift_hat, syn_drift, beta=0.2)
        drift_smooth = torch.mean((drift_hat[:, 1:] - drift_hat[:, :-1]) ** 2)
        aux = {"drift_hat": drift_hat}
        for weight in (None, 0.30):
            with self.subTest(weight=weight):
                w_gaze = w if weight is None else torch.where(late.bool(), weight, w)
                gaze = (per_gaze * w_gaze).sum() / (w_gaze.sum() + 1e-6)
                expected = gaze + 0.15 * vel + 0.1 * (drift_sup + 5.0 * drift_smooth)
                expected_grad = torch.autograd.grad(expected, (pred, drift_hat), retain_graph=True)
                for cs_options in ({}, {"control_signal": control, "cs3_weight": 1.0}, {"cs3_weight": 0.5}):
                    actual = compute_loss(
                        pred, target, aux, syn_drift, steady,
                        late_transition_mask=late, late_transition_weight=weight, **cs_options,
                    )
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    actual_grad = torch.autograd.grad(actual, (pred, drift_hat))
                    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_cs3_weight_applies_after_ltw_only_to_gaze(self):
        pred = torch.tensor([[[0.4, -0.6], [1.8, 0.2], [0.1, 0.7], [-0.7, 2.1], [1.4, -1.8], [0.8, -0.9]]],
                            dtype=torch.float64, requires_grad=True)
        target = torch.tensor([[[0.2, 0.1], [0.3, -0.4], [0.5, -0.3], [0.2, 0.7], [0.8, 1.1], [1.0, 2.0]]],
                              dtype=torch.float64)
        drift_hat = (0.2 * pred.detach()).requires_grad_()
        syn_drift = torch.full_like(drift_hat, 0.1)
        steady = pred.new_tensor([[1, 0, 0, 0, 1, 0]])
        late = pred.new_tensor([[0, 1, 0, 1, 0, 1]])
        control = torch.tensor([[1, 1, 3, 3, 3, 2]])

        # Hand-calculated gaze weights include ordinary, late, and steady CS3 frames.
        gaze_weights = pred.new_tensor([[1, 0.30, 0.075, 0.15, 0.50, 0.30]])
        velocity_weights = pred.new_tensor([[0.15, 0.15**2, 0.15**2, 0.15, 0.15]])
        gaze = F.smooth_l1_loss(pred, target, beta=1.0, reduction="none").mean(dim=-1)
        vel = F.smooth_l1_loss(pred.diff(dim=1), target.diff(dim=1), beta=0.5, reduction="none").mean(dim=-1)
        drift = F.smooth_l1_loss(drift_hat, syn_drift, beta=0.2) + 5.0 * drift_hat.diff(dim=1).square().mean()
        expected = (
            (gaze * gaze_weights).sum() / (gaze_weights.sum() + 1e-6)
            + 0.15 * ((vel * velocity_weights).sum() / (velocity_weights.sum() + 1e-6))
            + 0.1 * drift
        )
        actual = compute_loss(
            pred, target, {"drift_hat": drift_hat}, syn_drift, steady,
            late_transition_mask=late, late_transition_weight=0.30, control_signal=control, cs3_weight=0.5,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (pred, drift_hat)),
            torch.autograd.grad(expected, (pred, drift_hat)),
            rtol=0, atol=0,
        )

    def test_axis_weighted_gaze_modes_and_gradients_match_manual_formulas(self):
        pred = torch.tensor([[[1.2, -0.5], [0.4, 2.3], [-1.1, 0.9]]], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([[[0.2, 0.5], [0.1, 0.3], [-0.1, -0.6]]], dtype=torch.float64)
        drift_hat = (0.2 * pred.detach()).requires_grad_()
        syn_drift = torch.zeros_like(pred)
        steady = pred.new_tensor([[1, 0, 0]])
        late = pred.new_tensor([[0, 1, 1]])
        control = torch.tensor([[3, 1, 3]])

        axis_weights = pred.new_tensor([0.8, 1.2])
        gaze_weights = pred.new_tensor([[0.5, 0.30, 0.15]])
        velocity_weights = pred.new_tensor([[0.15, 0.15**2]])
        squared = (pred - target).square()

        def smooth(beta):
            pointwise = F.smooth_l1_loss(pred, target, beta=beta, reduction="none")
            return (pointwise * axis_weights).mean(dim=-1)

        per_frame = {
            "smooth_l1": smooth(1.0),
            "rmse_mix": 0.5 * (smooth(0.25) + (squared * axis_weights).mean(dim=-1)),
            "euc_mix": 0.5 * (smooth(0.5) + torch.sqrt((squared * axis_weights).sum(dim=-1) + 1e-4)),
        }
        vel = F.smooth_l1_loss(pred.diff(dim=1), target.diff(dim=1), beta=0.5, reduction="none").mean(dim=-1)
        velocity_loss = (vel * velocity_weights).sum() / (velocity_weights.sum() + 1e-6)
        drift_loss = F.smooth_l1_loss(drift_hat, syn_drift, beta=0.2) + 5.0 * drift_hat.diff(dim=1).square().mean()

        for mode, gaze in per_frame.items():
            with self.subTest(mode=mode):
                gaze_loss = (gaze * gaze_weights).sum() / (gaze_weights.sum() + 1e-6)
                expected = gaze_loss + 0.15 * velocity_loss + 0.1 * drift_loss
                actual = compute_loss(
                    pred, target, {"drift_hat": drift_hat}, syn_drift, steady,
                    late_transition_mask=late, late_transition_weight=0.30, control_signal=control, cs3_weight=0.5,
                    gaze_loss=mode, v_axis_weight=1.5,
                )
                torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, (pred, drift_hat)),
                    torch.autograd.grad(expected, (pred, drift_hat), retain_graph=True),
                    rtol=1e-14, atol=1e-14,
                )

    def test_gaze_gradients_are_finite_at_exact_match_and_extreme_axis_weights(self):
        pred = torch.tensor([[[0.0, 0.0], [0.5, -1.0]]], requires_grad=True)
        target = torch.zeros_like(pred)
        steady = pred.new_ones((1, 2))
        for mode in ("smooth_l1", "rmse_mix", "euc_mix"):
            for ratio in (1.0, 1e308):
                with self.subTest(mode=mode, ratio=ratio):
                    loss = compute_loss(
                        pred, target, {}, target, steady, lambda_vel=0.0, gaze_loss=mode, v_axis_weight=ratio,
                    )
                    grad, = torch.autograd.grad(loss, pred)
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(torch.isfinite(grad).all())
                    torch.testing.assert_close(grad[0, 0], torch.zeros_like(grad[0, 0]), rtol=0, atol=0)
                    self.assertLess(grad[0, 1, 1].item(), 0.0)

    def test_euclidean_loss_handles_large_finite_norms(self):
        pred = torch.tensor([[[0.0, 0.0], [3e20, 4e20]]], requires_grad=True)
        target = torch.zeros_like(pred)
        loss = compute_loss(pred, target, {}, target, torch.ones_like(pred[..., 0]), lambda_vel=0.0, gaze_loss="euc_mix")
        expected = pred.new_tensor((0.5 * 3.5e20 + 0.5 * 5e20) / (2.0 + 1e-6))
        torch.testing.assert_close(loss, expected)
        grad, = torch.autograd.grad(loss, pred)
        self.assertTrue(torch.isfinite(grad).all())


class OnlineTTATests(unittest.TestCase):
    def test_three_scale_tta_perturbs_only_qdc_pairs(self):
        captured = []

        class PerturbationProbe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(2))

            def get_tta_parameters(self):
                return [self.bias]

            def forward(self, features):
                captured.append(features.detach().clone())
                return features[..., :2] + self.bias, {}

        features = np.full((16, 14), 0.1, dtype=np.float32)
        record = replace(synthetic_record(features), n_qdc_scales=3)
        predict_stream_online_tta(PerturbationProbe(), record, CPU, warmup_chunks=0)
        self.assertEqual(len(captured), 3)
        clean, perturbed = captured[1:]
        delta = perturbed - clean
        self.assertGreater(delta[..., :2].abs().max().item(), 0.0)
        torch.testing.assert_close(delta[..., 2:4], 0.45 * delta[..., :2], atol=1e-7, rtol=0)
        torch.testing.assert_close(delta[..., 4:6], 0.15 * delta[..., :2], atol=1e-7, rtol=0)
        torch.testing.assert_close(perturbed[..., 6:], clean[..., 6:], atol=0, rtol=0)

    def test_source_moments_use_only_low_velocity_and_ignore_labels(self):
        class FeatureProbe(torch.nn.Module):
            def forward(self, features):
                values = features[:, :, :2]
                return values, {"feat": values}

        features = np.zeros((24, 6), dtype=np.float32)
        features[:16, :2] = np.arange(32).reshape(16, 2)
        features[16:, :2] = 10_000
        features[16:, 4] = 1.2
        record = replace(
            synthetic_record(features),
            control_signal=np.full(24, 3, dtype=np.int64),
            steady_mask=np.zeros(24, dtype=bool),
        )
        mean, std = collect_source_feature_stats(FeatureProbe(), [record], CPU)
        np.testing.assert_allclose(mean.numpy(), features[:16, :2].mean(axis=0))
        np.testing.assert_allclose(std.numpy(), features[:16, :2].std(axis=0))

    def test_predict_first_warmup_and_label_independence(self):
        torch.manual_seed(29)
        rng = np.random.default_rng(29)
        chunk_length = 32
        features = rng.normal(0, 0.2, (7 * chunk_length + 7, 6)).astype(np.float32)
        record = synthetic_record(features)
        model = FSMambaV2(d_model=16, n_slow_layers=1, d_state=4, force_pytorch=True).eval()
        prior = collect_source_feature_stats(model, [record], CPU)
        options = {"chunk_sec": 0.5, "overlap_sec": 0.25}
        baseline, _ = predict_stream_online_tta(model, record, CPU, tta_mode="stat", **options)

        checkpoint = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        optimizer_updates = []
        original_step = torch.optim.Adam.step

        def count_optimizer_step(optimizer, *args, **kwargs):
            optimizer_updates.append(1)
            return original_step(optimizer, *args, **kwargs)

        options.update(source_stats=prior, warmup_chunks=4, tta_seed=29, tta_lr=1e-3)
        rng_state = torch.random.get_rng_state()
        with patch.object(torch.optim.Adam, "step", count_optimizer_step):
            adapted, _ = predict_stream_online_tta(model, record, CPU, **options)
        torch.testing.assert_close(torch.random.get_rng_state(), rng_state)
        self.assertEqual(adapted.shape, (len(features), 2))
        self.assertEqual(len(optimizer_updates), 3)

        first_changed_frame = 5 * chunk_length
        np.testing.assert_array_equal(adapted[:first_changed_frame], baseline[:first_changed_frame])
        self.assertGreater(np.max(np.abs(adapted[first_changed_frame:] - baseline[first_changed_frame:])), 1e-6)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, checkpoint[name], rtol=0, atol=0)

        relabeled = replace(
            record,
            targets=rng.normal(0, 30, record.targets.shape).astype(np.float32),
            control_signal=np.full(len(features), 3, dtype=np.int64),
            steady_mask=np.zeros(len(features), dtype=bool),
        )
        replay, _ = predict_stream_online_tta(model, relabeled, CPU, **options)
        np.testing.assert_array_equal(replay, adapted)

        # Cut inside a block after two earlier parameter updates have completed.
        cut = 6 * chunk_length + 11
        suffix_changed = features.copy()
        suffix_changed[cut:] = rng.normal(0, 3.0, suffix_changed[cut:].shape)
        future_changed, _ = predict_stream_online_tta(
            model, replace(record, features=suffix_changed), CPU, **options
        )
        truncated, _ = predict_stream_online_tta(model, synthetic_record(features[:cut]), CPU, **options)
        np.testing.assert_array_equal(future_changed[:cut], adapted[:cut])
        np.testing.assert_allclose(truncated, adapted[:cut], rtol=1e-5, atol=1e-6)

    def test_sparse_calm_skips_moment_matching_but_keeps_other_updates(self):
        torch.manual_seed(41)
        rng = np.random.default_rng(41)
        features = rng.normal(0, 0.2, (96, 6)).astype(np.float32)
        features[:, 4:6] = 2.0
        record = synthetic_record(features)
        model = FSMambaV2(d_model=16, n_slow_layers=1, d_state=4, force_pytorch=True).eval()
        timing = {"chunk_sec": 0.5, "overlap_sec": 0.25}
        adaptation = {"warmup_chunks": 0, "tta_seed": 41, "tta_lr": 1e-3}
        baseline, _ = predict_stream_online_tta(model, record, CPU, tta_mode="stat", **timing)

        source_std = torch.ones(16)
        adapted, _ = predict_stream_online_tta(
            model, record, CPU, source_stats=(torch.zeros(16), source_std), **timing, **adaptation
        )
        other_prior, _ = predict_stream_online_tta(
            model, record, CPU, source_stats=(torch.full((16,), 50.0), source_std), **timing, **adaptation
        )
        np.testing.assert_array_equal(adapted, other_prior)
        self.assertGreater(np.max(np.abs(adapted[32:] - baseline[32:])), 1e-6)


class CLIReplayTests(unittest.TestCase):
    def tiny_loso_args(self, root, *, frames=128):
        data_root = root / "Dataset_Stationary"
        raw_index = np.arange(4 * frames + 1)
        target = np.vstack([np.sin((raw_index // 64) * 0.8), np.cos((raw_index // 64) * 0.8)]) * 7
        control = np.where(raw_index % 128 < 96, 1, 3)
        control[-1] = 30
        for subject in range(1, 4):
            rng = np.random.default_rng(subject)
            eog = rng.normal(0, 8, (4, len(raw_index)))
            eog[[0, 3]] += 45 * np.vstack([np.cos(raw_index / 44), np.sin(raw_index / 44)])
            write_subject(data_root / f"S{subject}", eog, target, control)

        return [
            "--data_root", str(data_root), "--model", "fs_mamba_v2", "--device", "cpu",
            "--force_pytorch", "--downsample", "4", "--d_model", "16", "--d_state", "4",
            "--n_layers", "1", "--epochs", "1", "--batch_size", "4", "--win_sec", "0.5",
            "--stride_sec", "0.5", "--tta_chunk_sec", "0.5", "--warmup_chunks", "1",
        ]

    def test_stat_and_full_replay_share_source_checkpoints(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_args = self.tiny_loso_args(root)
            checkpoint_dir = root / "source"
            stat_dir = root / "stat"
            full_dir = root / "full"
            fixed_dir = root / "fixed"
            self.run_cli(base_args, "--tta_mode", "stat", "--save_dir", str(checkpoint_dir))

            checkpoint_names = [f"fs_mamba_v2_fold-S{subject}.pt" for subject in range(1, 4)]
            checkpoints_before = {name: (checkpoint_dir / name).read_bytes() for name in checkpoint_names}
            source_manifest_path = checkpoint_dir / "manifest.json"
            source_manifest = json.loads(source_manifest_path.read_text())
            self.assertEqual(source_manifest["config"].pop("frontend"), "hpf")
            self.assertIsNone(source_manifest["config"].pop("late_transition_weight"))
            self.assertEqual(source_manifest["config"].pop("overlap_sec"), 4.0)
            self.assertEqual(source_manifest["config"].pop("cs3_weight"), 1.0)
            self.assertIs(source_manifest["config"].pop("full_stream"), False)
            self.assertEqual(source_manifest["config"].pop("gaze_loss"), "smooth_l1")
            self.assertEqual(source_manifest["config"].pop("v_axis_weight"), 1.0)
            self.assertEqual(source_manifest["config"].pop("gain_aug"), 0.0)
            self.assertEqual(source_manifest["config"].pop("vcm_mode"), "none")
            self.assertEqual(source_manifest["config"].pop("head_pose_mode"), "raw")
            self.assertEqual(source_manifest["config"].pop("hp_fusion"), "early")
            self.assertIs(source_manifest["config"].pop("cnsso_head"), False)
            self.assertEqual(source_manifest["config"].pop("cnsso_alpha_min"), 0.01)
            source_manifest_path.write_text(json.dumps(source_manifest))

            for mode, directory, extra_args in (
                ("stat", stat_dir, ["--frontend", "hpf"]),
                ("full", full_dir, []),
                ("none", fixed_dir, ["--eval_scale_mode", "fixed"]),
            ):
                self.run_cli(
                    base_args, "--tta_mode", mode, "--save_dir", str(directory),
                    "--eval_only", "--ckpt_dir", str(checkpoint_dir), *extra_args,
                )
                manifest = json.loads((directory / "manifest.json").read_text())
                self.assertTrue(manifest["complete"])
                self.assertEqual(manifest["replay_of"], str(checkpoint_dir.resolve()))
                self.assertEqual(manifest["config"]["frontend"], "hpf")
                self.assertEqual(manifest["config"]["overlap_sec"], 4.0)
                self.assertEqual(manifest["config"]["cs3_weight"], 1.0)
                self.assertIs(manifest["config"]["full_stream"], False)
                self.assertEqual(manifest["config"]["gaze_loss"], "smooth_l1")
                self.assertEqual(manifest["config"]["v_axis_weight"], 1.0)
                self.assertEqual(manifest["config"]["gain_aug"], 0.0)
                self.assertEqual(manifest["config"]["vcm_mode"], "none")
                self.assertEqual(manifest["config"]["head_pose_mode"], "raw")
                self.assertEqual(manifest["config"]["hp_fusion"], "early")
                self.assertIs(manifest["config"]["cnsso_head"], False)
                self.assertEqual(manifest["config"]["cnsso_alpha_min"], 0.01)
                self.assertEqual(manifest["metrics_csv"], f"loso_fs_mamba_v2_tta-{mode}.csv")
                self.assertEqual(manifest["source_scale_mode"], "adaptive")
                self.assertEqual(manifest["eval_scale_mode"], "fixed" if mode == "none" else "adaptive")
                for sid, fold in source_manifest["folds"].items():
                    replay_fold = manifest["folds"][sid]
                    self.assertEqual(replay_fold["checkpoint"]["sha256"], fold["checkpoint"]["sha256"])
                    if mode == "full":
                        self.assertTrue(replay_fold["source_stats"]["from_training_run"])
                        self.assertEqual(replay_fold["source_stats"]["sha256"], fold["source_stats"]["sha256"])

            post_warmup_differences = []
            eval_scale_differences = []
            for subject in range(1, 4):
                filename = f"fs_mamba_v2_fold-S{subject}_predictions.npz"
                with (
                    np.load(checkpoint_dir / filename) as original,
                    np.load(stat_dir / filename) as stat,
                    np.load(full_dir / filename) as full,
                    np.load(fixed_dir / filename) as fixed,
                ):
                    self.assertEqual(full["pred"].shape, (128, 2))
                    np.testing.assert_array_equal(stat["pred"], original["pred"])
                    np.testing.assert_array_equal(full["pred"][:64], stat["pred"][:64])
                    self.assertTrue(np.isfinite(full["pred"]).all())
                    post_warmup_differences.append(np.max(np.abs(full["pred"][64:] - stat["pred"][64:])))
                    eval_scale_differences.append(np.max(np.abs(fixed["pred"] - stat["pred"])))
            self.assertGreater(max(post_warmup_differences), 1e-6)
            self.assertGreater(max(eval_scale_differences), 1e-6)
            for filename, data in checkpoints_before.items():
                self.assertEqual((checkpoint_dir / filename).read_bytes(), data)

            error = self.run_cli(
                base_args, "--tta_mode", "stat", "--eval_only", "--ckpt_dir", str(checkpoint_dir),
                "--cs3_weight", "0.5", "--save_dir", str(root / "wrong_legacy_weight"), expected_status=2,
            )
            self.assertIn("--cs3_weight", error)

            source_manifest["config"]["frontend"] = "dso_8ch"
            source_manifest_path.write_text(json.dumps(source_manifest))
            error = self.run_cli(
                base_args, "--tta_mode", "stat", "--eval_only", "--ckpt_dir", str(checkpoint_dir),
                "--save_dir", str(root / "mismatched"), expected_status=2,
            )
            self.assertIn("Replay arguments differ from the source training run: frontend", error)

    def test_replay_can_change_overlap_but_requires_the_source_cs3_weight(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_args = self.tiny_loso_args(root, frames=352)
            source_dir, replay_dir = root / "source", root / "replay"
            recipe = ("--tta_mode", "stat", "--late_transition_weight", "0.30", "--rt_ms", "125")
            self.run_cli(base_args, *recipe, "--cs3_weight", "0.5", "--save_dir", str(source_dir))
            source = json.loads((source_dir / "manifest.json").read_text())
            replay = ("--eval_only", "--ckpt_dir", str(source_dir), "--overlap_sec", "8.0")
            argv = ["train_loso.py", *base_args, *recipe, *replay, "--save_dir", str(replay_dir)]
            with (
                patch.object(sys, "argv", argv),
                patch("train_loso.predict_stream_online_tta", wraps=predict_stream_online_tta) as predict,
                redirect_stdout(StringIO()),
            ):
                main()
            self.assertEqual([call.kwargs["overlap_sec"] for call in predict.call_args_list], [8.0] * 3)
            replayed = json.loads((replay_dir / "manifest.json").read_text())

            for directory, manifest, overlap, suffix in (
                (source_dir, source, 4.0, "_cs3-0.5.csv"),
                (replay_dir, replayed, 8.0, "_ov-8_cs3-0.5.csv"),
            ):
                self.assertTrue(manifest["complete"])
                self.assertEqual(manifest["config"]["overlap_sec"], overlap)
                self.assertEqual(manifest["config"]["cs3_weight"], 0.5)
                self.assertEqual(manifest["metrics_csv"], f"loso_fs_mamba_v2_tta-stat_ltw-0.3{suffix}")
                self.assertTrue((directory / manifest["metrics_csv"]).is_file())

            self.assertEqual(replayed["replay_of"], str(source_dir.resolve()))
            for sid, fold in source["folds"].items():
                replay_fold = replayed["folds"][sid]
                self.assertEqual(replay_fold["checkpoint"], fold["checkpoint"])
                with (
                    np.load(source_dir / fold["predictions"]) as four,
                    np.load(replay_dir / replay_fold["predictions"]) as eight,
                ):
                    # Both configurations have exactly the same history through the chunk starting at 4 s.
                    common_frames = int(4.5 * four["fs"].item())
                    np.testing.assert_array_equal(four["pred"][:common_frames], eight["pred"][:common_frames])
                    self.assertTrue(np.isfinite(eight["pred"]).all())

            error = self.run_cli(
                base_args, *recipe, *replay, "--cs3_weight", "1.0",
                "--save_dir", str(root / "wrong_weight"), expected_status=2,
            )
            self.assertIn("--cs3_weight", error)

    def test_full_stream_replay_inherits_loss_and_can_restore_chunked_inference(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_args = self.tiny_loso_args(root)
            train_dir, inherit_dir, chunk_dir = root / "train", root / "inherited", root / "chunked"
            recipe = ("--rt_ms", "125", "--tta_mode", "stat")
            training = ("--full_stream", "--gaze_loss", "rmse_mix", "--v_axis_weight", "1.5")
            self.run_cli(base_args, *recipe, *training, "--save_dir", str(train_dir))
            replay = ("--eval_only", "--ckpt_dir", str(train_dir))
            self.run_cli(base_args, *recipe, *replay, "--save_dir", str(inherit_dir))
            self.run_cli(
                base_args, *recipe, *replay, "--no-full_stream", "--overlap_sec", "8.0", "--save_dir", str(chunk_dir),
            )

            manifests = []
            for directory, full_stream, tag in (
                (train_dir, True, "fullstream"), (inherit_dir, True, "fullstream"), (chunk_dir, False, "ov-8"),
            ):
                manifest = json.loads((directory / "manifest.json").read_text())
                manifests.append(manifest)
                self.assertTrue(manifest["complete"])
                self.assertIs(manifest["config"]["full_stream"], full_stream)
                self.assertEqual(manifest["config"]["gaze_loss"], "rmse_mix")
                self.assertEqual(manifest["config"]["v_axis_weight"], 1.5)
                self.assertEqual(manifest["metrics_csv"], f"loso_fs_mamba_v2_tta-stat_{tag}_loss-rmse_mix_vw-1.5.csv")
                self.assertTrue((directory / manifest["metrics_csv"]).is_file())

            source, inherited, chunked = manifests
            for sid, fold in source["folds"].items():
                self.assertEqual(inherited["folds"][sid]["checkpoint"], fold["checkpoint"])
                self.assertEqual(chunked["folds"][sid]["checkpoint"], fold["checkpoint"])
                with (
                    np.load(train_dir / fold["predictions"]) as original,
                    np.load(inherit_dir / fold["predictions"]) as replayed,
                ):
                    np.testing.assert_array_equal(replayed["pred"], original["pred"])

            for option, value, rejected in (
                ("--gaze_loss", "smooth_l1", "--gaze_loss"),
                ("--v_axis_weight", "1.0", "--v_axis_weight"),
                ("--tta_mode", "full", "--full_stream"),
            ):
                with self.subTest(option=option):
                    error = self.run_cli(
                        base_args, *recipe, *replay, option, value,
                        "--save_dir", str(root / "invalid"), expected_status=2,
                    )
                    self.assertIn(rejected, error)

    def test_dso_eight_channel_replay_checks_resolved_recipe(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_args = self.tiny_loso_args(root)
            stat_dir = root / "dso_stat"
            full_dir = root / "dso_full"
            recipe = ["--frontend", "dso_8ch", "--dso_f_slow", "0.003", "--dso_f_fast", "0.04"]
            self.run_cli(base_args, *recipe, "--dso_theta", "2.5", "--tta_mode", "stat", "--save_dir", str(stat_dir))
            stat = json.loads((stat_dir / "manifest.json").read_text())
            self.assertEqual(stat["dso_settings"], {"leak_frequencies_hz": [0.003, 0.012, 0.04], "theta": 2.5})
            self.assertEqual(stat["metrics_csv"], "loso_fs_mamba_v2_tta-stat_dso_8ch.csv")
            self.assertTrue((stat_dir / stat["metrics_csv"]).is_file())

            replay = ["--tta_mode", "full", "--eval_only", "--ckpt_dir", str(stat_dir)]
            self.run_cli(base_args, *recipe, "--dso_theta", "2.5", *replay, "--save_dir", str(full_dir))
            full = json.loads((full_dir / "manifest.json").read_text())
            self.assertEqual(full["dso_settings"], stat["dso_settings"])
            self.assertEqual(full["metrics_csv"], "loso_fs_mamba_v2_tta-full_dso_8ch.csv")
            for sid, metadata in full["folds"].items():
                with (
                    np.load(full_dir / metadata["predictions"]) as adapted,
                    np.load(stat_dir / stat["folds"][sid]["predictions"]) as original,
                ):
                    self.assertEqual(metadata["checkpoint"]["sha256"], stat["folds"][sid]["checkpoint"]["sha256"])
                    np.testing.assert_array_equal(adapted["pred"][:64], original["pred"][:64])
                    self.assertTrue(np.isfinite(adapted["pred"]).all())

            error = self.run_cli(
                base_args, *recipe, "--dso_theta", "3.5", *replay,
                "--save_dir", str(root / "wrong_recipe"), expected_status=2,
            )
            self.assertIn("Replay DSO settings differ from the source training run", error)

    def test_replay_retains_the_source_late_transition_weight(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_args = self.tiny_loso_args(root)
            stat_dir = root / "stat"
            replay_dir = root / "replay"
            self.run_cli(
                base_args, "--tta_mode", "stat", "--late_transition_weight", "0.30", "--save_dir", str(stat_dir),
            )
            replay = ["--eval_only", "--ckpt_dir", str(stat_dir), "--tta_mode", "stat"]
            self.run_cli(base_args, *replay, "--save_dir", str(replay_dir))
            stat = json.loads((stat_dir / "manifest.json").read_text())
            replayed = json.loads((replay_dir / "manifest.json").read_text())
            for manifest in (stat, replayed):
                self.assertTrue(manifest["complete"])
                self.assertEqual(manifest["config"]["late_transition_weight"], 0.30)
                self.assertTrue(manifest["metrics_csv"].endswith("_ltw-0.3.csv"))
            for sid, fold in stat["folds"].items():
                replay_fold = replayed["folds"][sid]
                self.assertEqual(replay_fold["checkpoint"], fold["checkpoint"])
                with (
                    np.load(stat_dir / fold["predictions"]) as original,
                    np.load(replay_dir / replay_fold["predictions"]) as replayed_predictions,
                ):
                    np.testing.assert_array_equal(original["pred"], replayed_predictions["pred"])
            error = self.run_cli(
                base_args, *replay, "--late_transition_weight", "0.4",
                "--save_dir", str(root / "wrong_weight"), expected_status=2,
            )
            self.assertIn("must match the checkpoint's training weight", error)

    def test_asymmetric_dso_weighted_training_and_replay_validate_both_axes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_args = self.tiny_loso_args(root)
            train_dir, replay_dir = root / "train", root / "replay"
            frontend = ["--frontend", "dso_asym_8ch", "--tta_mode", "stat"]
            self.run_cli(
                base_args, *frontend, "--late_transition_weight", "0.30", "--overlap_sec", "8.0",
                "--save_dir", str(train_dir),
            )
            replay = ["--eval_only", "--ckpt_dir", str(train_dir)]
            self.run_cli(base_args, *frontend, *replay, "--save_dir", str(replay_dir))
            manifest_path = train_dir / "manifest.json"
            stat = json.loads(manifest_path.read_text())
            replayed = json.loads((replay_dir / "manifest.json").read_text())
            frequencies = {"h": [0.004, 0.012, 0.035], "v": [0.008, 0.025, 0.060]}
            for manifest in (stat, replayed):
                self.assertTrue(manifest["complete"])
                self.assertEqual(manifest["config"]["leak_frequencies_hz"], frequencies)
                self.assertEqual(manifest["config"]["late_transition_weight"], 0.30)
                self.assertEqual(manifest["config"]["overlap_sec"], 8.0)
                self.assertEqual(manifest["dso_settings"], {"leak_frequencies_hz": frequencies, "theta": 3.5})
                self.assertEqual(manifest["metrics_csv"], "loso_fs_mamba_v2_tta-stat_dso_asym_8ch_ltw-0.3_ov-8.csv")
            for sid, fold in stat["folds"].items():
                with (
                    np.load(train_dir / fold["predictions"]) as original,
                    np.load(replay_dir / replayed["folds"][sid]["predictions"]) as predictions,
                ):
                    np.testing.assert_array_equal(original["pred"], predictions["pred"])
                    self.assertTrue(np.isfinite(predictions["pred"]).all())

            for key, axis, message in (
                ("config", "v", "Replay arguments differ from the source training run: leak_frequencies_hz"),
                ("dso_settings", "h", "Replay DSO settings differ from the source training run"),
            ):
                with self.subTest(key=key):
                    changed = json.loads(json.dumps(stat))
                    changed[key]["leak_frequencies_hz"][axis][-1] += 0.001
                    manifest_path.write_text(json.dumps(changed))
                    error = self.run_cli(
                        base_args, *frontend, *replay, "--save_dir", str(root / "wrong_recipe"), expected_status=2,
                    )
                    self.assertIn(message, error)

            error = self.run_cli(
                base_args, *frontend, "--dso_f_fast", "0.06", "--save_dir", str(root / "ambiguous"), expected_status=2,
            )
            self.assertIn("apply to symmetric DSO only", error)

    def test_v3_ablations_train_and_replay_same_folds_with_full_stream(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_args = self.tiny_loso_args(root)
            recipe = (
                "--model", "fs_mamba_v3", "--frontend", "dso_asym_8ch", "--d_state", "16",
                "--tta_mode", "stat", "--rt_ms", "125", "--late_transition_weight", "0.30", "--rot_deg", "0",
            )
            ablations = (("v3_no_gated_fast", "no-gated-fast"), ("v3_no_observer_slow", "no-observer-slow"))
            fold_protocols = []
            for flag, tag in ablations:
                with self.subTest(flag=flag):
                    train_dir, replay_dir = root / tag, root / f"{tag}-replay"
                    self.run_cli(base_args, *recipe, f"--{flag}", "--save_dir", str(train_dir))
                    replay = ("--eval_only", "--ckpt_dir", str(train_dir), "--full_stream")
                    self.run_cli(base_args, *recipe, f"--{flag}", *replay, "--save_dir", str(replay_dir))
                    source = json.loads((train_dir / "manifest.json").read_text())
                    replayed = json.loads((replay_dir / "manifest.json").read_text())
                    self.assertEqual(replayed["replay_of"], str(train_dir.resolve()))
                    for directory, manifest, full_stream in ((train_dir, source, False), (replay_dir, replayed, True)):
                        self.assertTrue(manifest["complete"])
                        self.assertEqual(manifest["config"]["model"], "fs_mamba_v3")
                        self.assertIs(manifest["config"]["full_stream"], full_stream)
                        for other_flag, _ in ablations:
                            self.assertIs(manifest["config"][other_flag], other_flag == flag)
                        self.assertTrue(manifest["metrics_csv"].endswith(f"_{tag}.csv"))
                        self.assertEqual("_fullstream" in manifest["metrics_csv"], full_stream)
                        self.assertTrue((directory / manifest["metrics_csv"]).is_file())
                    self.assertEqual(replayed["backend"], source["backend"])
                    fold_protocols.append({sid: (fold["split"], fold["seed"]) for sid, fold in source["folds"].items()})
                    for sid, fold in source["folds"].items():
                        replay_fold = replayed["folds"][sid]
                        for field in ("checkpoint", "split", "seed"):
                            self.assertEqual(replay_fold[field], fold[field])
                        with np.load(replay_dir / replay_fold["predictions"]) as output:
                            self.assertEqual(output["pred"].shape, (128, 2))
                            self.assertTrue(np.isfinite(output["pred"]).all())

                    error = self.run_cli(
                        base_args, *recipe, *replay, "--save_dir", str(root / "mismatch"), expected_status=2,
                    )
                    self.assertIn(flag, error)
            self.assertEqual(fold_protocols[0], fold_protocols[1])

    def test_gain_and_vcm_replay_inherit_source_settings_and_reject_mismatches(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_args = self.tiny_loso_args(root)
            train_dir, replay_dir = root / "train", root / "replay"
            recipe = (
                "--frontend", "dso_asym_8ch", "--tta_mode", "stat",
                "--rt_ms", "125", "--win_sec", "0.75", "--stride_sec", "0.5",
            )
            self.run_cli(
                base_args, *recipe, "--gain_aug", "0.2", "--vcm_mode", "causal", "--save_dir", str(train_dir),
            )
            replay = ("--eval_only", "--ckpt_dir", str(train_dir))
            self.run_cli(base_args, *recipe, *replay, "--save_dir", str(replay_dir))
            source = json.loads((train_dir / "manifest.json").read_text())
            replayed = json.loads((replay_dir / "manifest.json").read_text())
            self.assertEqual(source["config"]["win_sec"], 0.75)
            self.assertEqual(source["config"]["stride_sec"], 0.5)
            self.assertEqual(replayed["replay_of"], str(train_dir.resolve()))
            for directory, manifest in ((train_dir, source), (replay_dir, replayed)):
                self.assertTrue(manifest["complete"])
                self.assertEqual(manifest["config"]["gain_aug"], 0.2)
                self.assertEqual(manifest["config"]["vcm_mode"], "causal")
                self.assertEqual(manifest["metrics_csv"], "loso_fs_mamba_v2_tta-stat_dso_asym_8ch_gaug-0.2_vcm-causal.csv")
                self.assertTrue((directory / manifest["metrics_csv"]).is_file())
            for sid, fold in source["folds"].items():
                replay_fold = replayed["folds"][sid]
                self.assertEqual(replay_fold["checkpoint"], fold["checkpoint"])
                with (
                    np.load(train_dir / fold["predictions"]) as original,
                    np.load(replay_dir / replay_fold["predictions"]) as restored,
                ):
                    np.testing.assert_array_equal(restored["pred"].view(np.uint32), original["pred"].view(np.uint32))

            for option, mismatch in (("--gain_aug", "0"), ("--vcm_mode", "zero")):
                with self.subTest(option=option):
                    error = self.run_cli(
                        base_args, *recipe, *replay, option, mismatch, "--save_dir", str(root / "invalid"),
                        expected_status=2,
                    )
                    self.assertIn(f"{option} must match the checkpoint", error)

    def test_cnsso_head_cli_training_replay_and_validation(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_args = self.tiny_loso_args(root)
            train_dir, replay_dir = root / "cnsso_train", root / "cnsso_replay"
            recipe = ("--frontend", "dso_asym_8ch", "--tta_mode", "stat", "--full_stream", "--rt_ms", "125")
            self.run_cli(
                base_args, *recipe, "--cnsso_head", "--cnsso_alpha_min", "0.02", "--save_dir", str(train_dir),
            )
            replay = ("--eval_only", "--ckpt_dir", str(train_dir))
            self.run_cli(base_args, *recipe, *replay, "--save_dir", str(replay_dir))
            source = json.loads((train_dir / "manifest.json").read_text())
            replayed = json.loads((replay_dir / "manifest.json").read_text())
            for directory, manifest in ((train_dir, source), (replay_dir, replayed)):
                self.assertTrue(manifest["complete"])
                self.assertIs(manifest["config"]["cnsso_head"], True)
                self.assertEqual(manifest["config"]["cnsso_alpha_min"], 0.02)
                self.assertEqual(
                    manifest["metrics_csv"],
                    "loso_fs_mamba_v2_tta-stat_dso_asym_8ch_fullstream_cnsso-a0.02.csv",
                )
                self.assertTrue((directory / manifest["metrics_csv"]).is_file())
            for sid, fold in source["folds"].items():
                with (
                    np.load(train_dir / fold["predictions"]) as original,
                    np.load(replay_dir / replayed["folds"][sid]["predictions"]) as restored,
                ):
                    np.testing.assert_array_equal(restored["pred"].view(np.uint32), original["pred"].view(np.uint32))
                    self.assertTrue(np.isfinite(restored["pred"]).all())

            for bad_args, expected_msg in (
                (["--no-cnsso_head"], "--cnsso_head must match"),
                (["--cnsso_alpha_min", "0.01"], "--cnsso_alpha_min must match"),
            ):
                with self.subTest(bad_args=bad_args):
                    error = self.run_cli(
                        base_args, *recipe, *replay, *bad_args, "--save_dir", str(root / "mismatch"),
                        expected_status=2,
                    )
                    self.assertIn(expected_msg, error)

            error = self.run_cli(
                base_args, "--model", "mamba_v0", "--cnsso_head", "--save_dir", str(root / "wrong_model"),
                expected_status=2,
            )
            self.assertIn("--cnsso_head requires --model fs_mamba_v2", error)

    def run_cli(self, base_args, *extra_args, expected_status=0):
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        run = subprocess.run(
            [sys.executable, "train_loso.py", *base_args, *extra_args],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=90,
        )
        self.assertEqual(run.returncode, expected_status, run.stdout)
        return run.stdout


class CNSSOHeadTests(unittest.TestCase):
    def test_parallel_scan_matches_serial_recurrence_and_gradients(self):
        rng = torch.Generator().manual_seed(501)
        head = ComplementaryStateSpaceHead(d_model=8, alpha_min=0.02, delta_max=10.0).double()
        with torch.no_grad():
            head.alpha_proj.weight.copy_(torch.randn(2, 9, generator=rng, dtype=torch.float64) * 0.3)
            head.delta_proj.weight.copy_(torch.randn(2, 9, generator=rng, dtype=torch.float64) * 0.5)
            head.delta_proj.bias.copy_(torch.tensor([0.1, -0.2], dtype=torch.float64))

        for length in (1, 37):
            with self.subTest(length=length):
                g_abs = torch.randn(2, length, 2, generator=rng, dtype=torch.float64, requires_grad=True)
                feat = torch.randn(2, length, 8, generator=rng, dtype=torch.float64, requires_grad=True)
                vel_mag = torch.rand(2, length, 1, generator=rng, dtype=torch.float64, requires_grad=True)

                actual, alpha, delta_g = head(g_abs, feat, vel_mag)
                states = [g_abs[:, 0]]
                for t in range(1, length):
                    states.append((1.0 - alpha[:, t]) * (states[-1] + delta_g[:, t]) + alpha[:, t] * g_abs[:, t])
                expected = torch.stack(states, dim=1)

                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                grad_targets = (
                    (g_abs,)
                    if length == 1
                    else (g_abs, feat, vel_mag, head.alpha_proj.weight, head.delta_proj.weight)
                )
                torch.testing.assert_close(
                    torch.autograd.grad(actual.square().sum(), grad_targets, retain_graph=True),
                    torch.autograd.grad(expected.square().sum(), grad_targets),
                    rtol=1e-11,
                    atol=1e-11,
                )

    @torch.no_grad()
    def test_cnsso_preserves_backbone_init_and_rng_with_exact_param_budget(self):
        options = {"in_channels": 8, "d_model": 32, "n_slow_layers": 2, "vel_slice": (6, 8), "force_pytorch": True}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(502)
            base = FSMambaV2(**options, use_cnsso_head=False)
            base_next = torch.randn(8)

            torch.manual_seed(502)
            cnsso = FSMambaV2(**options, use_cnsso_head=True, cnsso_alpha_min=0.01)
            cnsso_next = torch.randn(8)

        torch.testing.assert_close(cnsso_next, base_next, rtol=0, atol=0)
        base_params = sum(p.numel() for p in base.parameters())
        cnsso_params = sum(p.numel() for p in cnsso.parameters())
        self.assertEqual(base_params, 26_636)
        self.assertEqual(cnsso_params - base_params, 136)
        for key, tensor in base.state_dict().items():
            torch.testing.assert_close(cnsso.state_dict()[key], tensor, rtol=0, atol=0)

    @torch.no_grad()
    def test_cnsso_bibo_bounds_and_prefix_causality_chunked_and_full_stream(self):
        rng = np.random.default_rng(503)
        features = rng.normal(size=(384, 8)).astype(np.float32)
        record = replace(synthetic_record(features), n_qdc_scales=3)
        cut = 259
        truncated = replace(
            record, features=features[:cut], targets=record.targets[:cut],
            control_signal=record.control_signal[:cut], steady_mask=record.steady_mask[:cut],
        )
        corrupted = features.copy()
        corrupted[cut:] += 1e4
        perturbed = replace(record, features=corrupted)
        relabeled = replace(
            record, targets=rng.normal(size=record.targets.shape).astype(np.float32),
            control_signal=np.full_like(record.control_signal, 3),
            steady_mask=np.zeros_like(record.steady_mask),
        )

        model = FSMambaV2(
            in_channels=8, d_model=16, n_slow_layers=1, d_state=4, vel_slice=(6, 8),
            force_pytorch=True, use_cnsso_head=True, cnsso_alpha_min=0.01,
        ).eval()
        # Activate non-trivial alpha and delta paths
        model.cnsso_head.alpha_proj.weight.fill_(0.2)
        model.cnsso_head.delta_proj.weight.fill_(0.15)
        for full_stream in (False, True):
            with self.subTest(full_stream=full_stream):
                options = {"tta_mode": "stat", "chunk_sec": 1.0, "overlap_sec": 2.0, "full_stream": full_stream}
                expected, _ = predict_stream_online_tta(model, record, CPU, **options)
                short, _ = predict_stream_online_tta(model, truncated, CPU, **options)
                changed, _ = predict_stream_online_tta(model, perturbed, CPU, **options)
                labels, _ = predict_stream_online_tta(model, relabeled, CPU, **options)
                self.assertTrue(np.isfinite(expected).all())
                np.testing.assert_allclose(short, expected[:cut], rtol=1e-5, atol=1e-5)
                np.testing.assert_array_equal(changed[:cut].view(np.uint32), expected[:cut].view(np.uint32))
                np.testing.assert_array_equal(labels.view(np.uint32), expected.view(np.uint32))

        # Extreme logits stay strictly within BIBO bounds
        x = torch.from_numpy(features).unsqueeze(0)
        for logit in (-1_000.0, 1_000.0):
            model.cnsso_head.alpha_proj.bias.fill_(logit)
            model.cnsso_head.delta_proj.bias.fill_(logit)
            pred, aux = model(x)
            self.assertTrue(torch.isfinite(pred).all())
            self.assertGreaterEqual(aux["cnsso_alpha"].min().item(), float(np.float32(0.01)))
            self.assertLessEqual(aux["cnsso_alpha"].max().item(), 1.0)
            self.assertLessEqual(aux["cnsso_delta"].abs().max().item(), 10.0)


class HeadPoseAlignmentTests(unittest.TestCase):
    def test_causal_hpf_and_vel_only_remove_static_offset_and_preserve_prefix_causality(self):
        rng = np.random.default_rng(601)
        cut_frames = 128
        cut_raw = 4 * cut_frames
        t = np.arange(1025) / 256.0
        raw = rng.normal(0.0, 10.0, (4, len(t))).astype(np.float32)
        pose = np.vstack([15.0 + 8.0 * np.sin(2.0 * np.pi * 0.4 * t), -10.0 + 5.0 * np.cos(2.0 * np.pi * 0.3 * t), 4.0 * np.sin(t)])
        pose_shifted = pose + np.array([[25.0], [-12.0], [7.0]])
        targets = np.vstack([t, -t])
        control = np.ones(len(t))
        control[-1] = 30
        corrupted_pose = pose.copy()
        corrupted_pose[:, cut_raw:] += 500.0
        truncated_control = control[: cut_raw + 1].copy()
        truncated_control[-1] = 30

        with TemporaryDirectory() as temporary:
            folder = Path(temporary) / "S1"
            for mode, expected_cols in (("causal_hpf", 14), ("vel_only", 11)):
                with self.subTest(mode=mode):
                    write_subject(folder, raw, targets, control)
                    savemat(folder / "Head_Pose.mat", {"Head_Pose": pose})
                    full = load_subject_record(
                        folder, "S1", frontend="dso_asym_8ch", scale_mode="adaptive",
                        use_head_pose=True, head_pose_mode=mode,
                    )
                    self.assertEqual(full.features.shape, (256, expected_cols))

                    # Constant initial wearing offset is completely removed
                    savemat(folder / "Head_Pose.mat", {"Head_Pose": pose_shifted})
                    shifted = load_subject_record(
                        folder, "S1", frontend="dso_asym_8ch", scale_mode="adaptive",
                        use_head_pose=True, head_pose_mode=mode,
                    )
                    np.testing.assert_allclose(shifted.features, full.features, rtol=1e-5, atol=1e-5)

                    # Future head-pose corruption and truncation do not affect prefix
                    savemat(folder / "Head_Pose.mat", {"Head_Pose": corrupted_pose})
                    perturbed = load_subject_record(
                        folder, "S1", frontend="dso_asym_8ch", scale_mode="adaptive",
                        use_head_pose=True, head_pose_mode=mode,
                    )
                    np.testing.assert_array_equal(
                        perturbed.features[:cut_frames].view(np.uint32),
                        full.features[:cut_frames].view(np.uint32),
                    )

                    write_subject(folder, raw[:, : cut_raw + 1], targets[:, : cut_raw + 1], truncated_control)
                    savemat(folder / "Head_Pose.mat", {"Head_Pose": pose[:, : cut_raw + 1]})
                    truncated = load_subject_record(
                        folder, "S1", frontend="dso_asym_8ch", scale_mode="adaptive",
                        use_head_pose=True, head_pose_mode=mode,
                    )
                    np.testing.assert_array_equal(
                        truncated.features.view(np.uint32),
                        full.features[:cut_frames].view(np.uint32),
                    )

    @torch.no_grad()
    def test_causal_decoupled_head_pose_is_prefix_causal_offset_invariant_and_compensates_dc(self):
        from train_loso import _with_training_targets

        rng = np.random.default_rng(602)
        cut_frames = 128
        cut_raw = 4 * cut_frames
        t = np.arange(1025) / 256.0
        raw = rng.normal(0.0, 10.0, (4, len(t))).astype(np.float32)
        # Slow slump on yaw & pitch plus fast saccadic head motion
        pose = np.vstack([
            -6.0 * (t / t[-1]) + 3.0 * np.sin(2.0 * np.pi * 0.5 * t),
            -4.0 * (t / t[-1]) + 2.0 * np.cos(2.0 * np.pi * 0.4 * t),
            1.5 * np.sin(t),
        ])
        pose_shifted = pose + np.array([[18.0], [-9.0], [5.0]])
        corrupted_pose = pose.copy()
        corrupted_pose[:, cut_raw:] += 200.0
        targets = np.vstack([6.0 * (t / t[-1]), 4.0 * (t / t[-1])])
        control = np.ones(len(t))
        control[-1] = 30
        truncated_control = control[: cut_raw + 1].copy()
        truncated_control[-1] = 30

        with TemporaryDirectory() as temporary:
            folder = Path(temporary) / "S1"
            write_subject(folder, raw, targets, control)
            savemat(folder / "Head_Pose.mat", {"Head_Pose": pose})
            hpf_rec = load_subject_record(
                folder, "S1", frontend="dso_asym_8ch", scale_mode="adaptive",
                use_head_pose=True, head_pose_mode="causal_hpf",
            )
            dec_rec = load_subject_record(
                folder, "S1", frontend="dso_asym_8ch", scale_mode="adaptive",
                use_head_pose=True, head_pose_mode="causal_decoupled",
            )
            self.assertIsNone(hpf_rec.head_pose_dc)
            self.assertIsNotNone(dec_rec.head_pose_dc)
            self.assertEqual(dec_rec.head_pose_dc.shape, (256, 2))
            np.testing.assert_array_equal(dec_rec.features.view(np.uint32), hpf_rec.features.view(np.uint32))

            # Constant initial mounting offset does not affect either features or head_pose_dc
            savemat(folder / "Head_Pose.mat", {"Head_Pose": pose_shifted})
            shifted = load_subject_record(
                folder, "S1", frontend="dso_asym_8ch", scale_mode="adaptive",
                use_head_pose=True, head_pose_mode="causal_decoupled",
            )
            np.testing.assert_allclose(shifted.features, dec_rec.features, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(shifted.head_pose_dc, dec_rec.head_pose_dc, rtol=1e-5, atol=1e-5)

            # Future pose corruption & truncation preserve bit-exact prefix of head_pose_dc
            savemat(folder / "Head_Pose.mat", {"Head_Pose": corrupted_pose})
            perturbed = load_subject_record(
                folder, "S1", frontend="dso_asym_8ch", scale_mode="adaptive",
                use_head_pose=True, head_pose_mode="causal_decoupled",
            )
            np.testing.assert_array_equal(
                perturbed.head_pose_dc[:cut_frames].view(np.uint32),
                dec_rec.head_pose_dc[:cut_frames].view(np.uint32),
            )

            write_subject(folder, raw[:, : cut_raw + 1], targets[:, : cut_raw + 1], truncated_control)
            savemat(folder / "Head_Pose.mat", {"Head_Pose": pose[:, : cut_raw + 1]})
            truncated = load_subject_record(
                folder, "S1", frontend="dso_asym_8ch", scale_mode="adaptive",
                use_head_pose=True, head_pose_mode="causal_decoupled",
            )
            np.testing.assert_array_equal(
                truncated.head_pose_dc.view(np.uint32),
                dec_rec.head_pose_dc[:cut_frames].view(np.uint32),
            )

        # Training targets add head_pose_dc; streaming inference subtracts head_pose_dc
        comp_rec = _with_training_targets([dec_rec], geom_norm=False)[0]
        np.testing.assert_allclose(comp_rec.targets, dec_rec.targets + dec_rec.head_pose_dc, rtol=0, atol=1e-6)
        model = FSMambaV2(
            in_channels=14, d_model=16, n_slow_layers=1, d_state=4, vel_slice=(6, 8), force_pytorch=True,
        ).eval()
        for full_stream in (False, True):
            with self.subTest(full_stream=full_stream):
                opts = {"chunk_sec": 1.0, "overlap_sec": 2.0, "full_stream": full_stream}
                pred_hpf, _ = predict_stream_zeroshot(model, hpf_rec, CPU, **opts)
                pred_dec, _ = predict_stream_zeroshot(model, dec_rec, CPU, **opts)
                np.testing.assert_allclose(pred_dec, pred_hpf - dec_rec.head_pose_dc, rtol=1e-6, atol=1e-6)

    def test_dual_stream_head_pose_fusion_is_prefix_causal_modal_isolated_and_zero_init_identity(self):
        # 1. Verify SubjectRecord.head_pose_slice across modes
        rng = np.random.default_rng(603)
        t = np.arange(513) / 256.0
        raw = rng.normal(0.0, 10.0, (4, len(t))).astype(np.float32)
        pose = np.vstack([3.0 * np.sin(t), 2.0 * np.cos(t), np.sin(2.0 * t)])
        targets = np.zeros((2, len(t)), dtype=np.float32)
        control = np.ones(len(t))
        control[-1] = 30
        with TemporaryDirectory() as temporary:
            folder = Path(temporary) / "S1"
            write_subject(folder, raw, targets, control)
            savemat(folder / "Head_Pose.mat", {"Head_Pose": pose})
            no_hp = load_subject_record(folder, "S1", frontend="dso_asym_8ch", scale_mode="adaptive")
            dec_hp = load_subject_record(
                folder, "S1", frontend="dso_asym_8ch", scale_mode="adaptive",
                use_head_pose=True, head_pose_mode="causal_decoupled",
            )
            vel_hp = load_subject_record(
                folder, "S1", frontend="dso_asym_8ch", scale_mode="adaptive",
                use_head_pose=True, head_pose_mode="vel_only",
            )
            self.assertIsNone(no_hp.head_pose_slice)
            self.assertEqual(dec_hp.head_pose_slice, (8, 14))
            self.assertEqual(vel_hp.head_pose_slice, (8, 11))

        # 2. Verify backbone RNG/init preservation, param budget, and zero-init pure-EOG identity
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(604)
            pure_eog = FSMambaV2(in_channels=8, d_model=32, vel_slice=(6, 8), force_pytorch=True).eval()
            pure_next = torch.randn(4)
            torch.manual_seed(604)
            dual = FSMambaV2(
                in_channels=14, d_model=32, vel_slice=(6, 8), head_pose_slice=(8, 14), force_pytorch=True,
            ).eval()
            dual_next = torch.randn(4)
        torch.testing.assert_close(dual_next, pure_next, rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in pure_eog.parameters()), 26_636)
        self.assertEqual(sum(p.numel() for p in dual.parameters()), 30_956)

        x_full = torch.randn(1, 64, 14, generator=torch.Generator().manual_seed(605))
        with torch.no_grad():
            pred_eog, aux_eog = pure_eog(x_full[:, :, :8])
            pred_dual_init, aux_dual_init = dual(x_full)
            torch.testing.assert_close(pred_dual_init, pred_eog, rtol=0, atol=1e-6)
            torch.testing.assert_close(aux_dual_init["drift_hat"], aux_eog["drift_hat"], rtol=0, atol=1e-6)
            self.assertEqual(aux_dual_init["hp_gate"].shape, (1, 64, 32))

        # 3. Activate hp_film and verify modal isolation, L=1 safety, gradient flow, and prefix causality
        with torch.no_grad():
            dual.hp_stream.hp_film.weight.fill_(0.15)
            dual.hp_stream.hp_film.bias.fill_(0.05)
        dual_train = dual.train()
        for length in (1, 32):
            out, _ = dual_train(x_full[:, :length])
            loss = out.square().sum()
            loss.backward()
            self.assertIsNotNone(dual_train.hp_stream.hp_film.weight.grad)
            self.assertGreater(dual_train.hp_stream.hp_film.weight.grad.abs().sum().item(), 0.0)
            self.assertGreater(dual_train.hp_stream.conv1.conv.weight.grad.abs().sum().item(), 0.0)
            dual_train.zero_grad()

        dual.eval()
        with torch.no_grad():
            hp_perturbed = x_full.clone()
            hp_perturbed[:, :, 8:] += 5.0
            pred_base, aux_base = dual(x_full)
            pred_hp, aux_hp = dual(hp_perturbed)
            # EOG drift head is strictly isolated from Head_Pose
            torch.testing.assert_close(aux_hp["drift_hat"], aux_base["drift_hat"], rtol=0, atol=0)
            # Output responds to Head_Pose after activation
            self.assertGreater((pred_hp - pred_base).abs().max().item(), 1e-3)

            # Strict prefix causality under future corruption & truncation
            cut = 37
            future_corrupted = x_full.clone()
            future_corrupted[:, cut:, :] += 50.0
            torch.testing.assert_close(dual(future_corrupted)[0][:, :cut], pred_base[:, :cut], rtol=0, atol=0)
            torch.testing.assert_close(dual(x_full[:, :cut])[0], pred_base[:, :cut], rtol=1e-5, atol=1e-6)

    def test_dual_stream_cli_training_replay_and_validation(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_root = root / "Dataset_NonStationary"
            frames = 128
            raw_index = np.arange(4 * frames + 1)
            target = np.vstack([np.sin((raw_index // 64) * 0.8), np.cos((raw_index // 64) * 0.8)]) * 7
            control = np.where(raw_index % 128 < 96, 1, 3)
            control[-1] = 30
            for subject in range(1, 4):
                rng = np.random.default_rng(700 + subject)
                eog = rng.normal(0, 8, (4, len(raw_index)))
                eog[[0, 3]] += 45 * np.vstack([np.cos(raw_index / 44), np.sin(raw_index / 44)])
                pose = np.vstack([2.0 * np.sin(raw_index / 80), -1.5 * np.cos(raw_index / 90), 0.5 * np.sin(raw_index / 50)])
                sdir = data_root / f"S{subject}"
                write_subject(sdir, eog, target, control)
                savemat(sdir / "Head_Pose.mat", {"Head_Pose": pose})

            base_args = [
                "--data_root", str(data_root), "--model", "fs_mamba_v2", "--device", "cpu",
                "--force_pytorch", "--downsample", "4", "--d_model", "16", "--d_state", "4",
                "--n_layers", "1", "--epochs", "1", "--batch_size", "4", "--win_sec", "0.5",
                "--stride_sec", "0.5", "--tta_chunk_sec", "0.5", "--warmup_chunks", "1",
                "--frontend", "dso_asym_8ch", "--tta_mode", "stat", "--full_stream", "--rt_ms", "125",
                "--use_head_pose", "--head_pose_mode", "causal_decoupled",
            ]
            train_dir, replay_dir = root / "dual_train", root / "dual_replay"
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            for extra, expected_rc in (
                (["--hp_fusion", "dual_stream", "--save_dir", str(train_dir)], 0),
                (["--eval_only", "--ckpt_dir", str(train_dir), "--save_dir", str(replay_dir)], 0),
                (["--eval_only", "--ckpt_dir", str(train_dir), "--hp_fusion", "early", "--save_dir", str(root / "bad")], 2),
            ):
                run = subprocess.run(
                    [sys.executable, "train_loso.py", *base_args, *extra],
                    cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90,
                )
                self.assertEqual(run.returncode, expected_rc, run.stdout)
            source = json.loads((train_dir / "manifest.json").read_text())
            replayed = json.loads((replay_dir / "manifest.json").read_text())
            self.assertEqual(source["config"]["hp_fusion"], "dual_stream")
            self.assertEqual(replayed["config"]["hp_fusion"], "dual_stream")
            self.assertIn("_hpfus-dual_stream.csv", source["metrics_csv"])
            for sid, fold in source["folds"].items():
                with (
                    np.load(train_dir / fold["predictions"]) as orig,
                    np.load(replay_dir / replayed["folds"][sid]["predictions"]) as rep,
                ):
                    np.testing.assert_array_equal(rep["pred"].view(np.uint32), orig["pred"].view(np.uint32))

    def test_shared_fast_frozen_scale_is_bit_exact_prefix_causal_freezes_blinks_and_shares_fast_std(self):
        from data.dso import causal_blink_cooldown_mask, causal_online_scale_std_frozen

        rng = np.random.default_rng(801)
        cut_frames = 256
        cut_raw = 4 * cut_frames
        t = np.arange(2049) / 256.0
        raw = rng.normal(0.0, 5.0, (4, len(t))).astype(np.float32)
        # Slow drift on VEOG + periodic gaze steps + strong blink spikes after frame 100
        raw[0] += 80.0 * t + 120.0 * np.sin(2.0 * np.pi * 0.25 * t)
        for blink_t in (2.0, 3.5, 5.0, 6.5):
            raw[0] += 1800.0 * np.exp(-0.5 * ((t - blink_t) / 0.03) ** 2)
        raw[3] += 100.0 * np.sin(2.0 * np.pi * 0.2 * t)
        targets = np.vstack([np.sin(t), np.cos(t)]) * 10.0
        control = np.ones(len(t))
        control[-1] = 30
        corrupted = raw.copy()
        corrupted[:, cut_raw:] += 5e5
        truncated_control = control[: cut_raw + 1].copy()
        truncated_control[-1] = 30

        with TemporaryDirectory() as temporary:
            folder = Path(temporary) / "S1"
            write_subject(folder, raw, targets, control)
            opts = dict(frontend="dso_asym_8ch", scale_mode="shared_fast_frozen", blink_suppress=False)
            full = load_subject_record(folder, "S1", **opts)
            self.assertEqual(full.features.shape, (512, 8))
            self.assertTrue(np.isfinite(full.features).all())

            # Bit-exact prefix causality under future corruption and truncation
            write_subject(folder, corrupted, targets, control)
            perturbed = load_subject_record(folder, "S1", **opts)
            np.testing.assert_array_equal(
                perturbed.features[:cut_frames].view(np.uint32),
                full.features[:cut_frames].view(np.uint32),
            )
            write_subject(folder, raw[:, : cut_raw + 1], targets[:, : cut_raw + 1], truncated_control)
            truncated = load_subject_record(folder, "S1", **opts)
            np.testing.assert_array_equal(
                truncated.features.view(np.uint32),
                full.features[:cut_frames].view(np.uint32),
            )

            # Label independence
            write_subject(folder, raw, rng.normal(0.0, 20.0, targets.shape), np.where(control == 30, 30, 3))
            relabeled = load_subject_record(folder, "S1", **opts)
            np.testing.assert_array_equal(relabeled.features.view(np.uint32), full.features.view(np.uint32))

            # Verify freeze_mask triggers on blinks and holds std strictly constant on frozen frames
            bipolar = np.stack([raw[3, :-1] - raw[2, :-1], raw[0, :-1] - raw[1, :-1]], axis=-1).astype(np.float32)
            bipolar = causal_lowpass(bipolar, fs=256.0, cutoff_hz=15.0, order=2)[::4]
            freeze_mask = causal_blink_cooldown_mask(bipolar, fs=64.0, theta=3.5)
            self.assertTrue(freeze_mask[:, 1].any())
            stds = causal_online_scale_std_frozen(bipolar, fs=64.0, freeze_mask=freeze_mask, variable_step=True)
            frozen_v = np.flatnonzero(freeze_mask[1:, 1]) + 1
            np.testing.assert_array_equal(stds[frozen_v, 1], stds[frozen_v - 1, 1])

            # Verify slow and fast QDC streams share the exact same fast-channel scale factor
            write_subject(folder, raw, targets, control)
            fixed = load_subject_record(
                folder, "S1", frontend="dso_asym_8ch", scale_mode="fixed", blink_suppress=False,
            )
            # fixed[:, c] = qdc[:, c] / 150.0, full[:, c] = qdc[:, c] / shared_std
            # => (fixed[:, 0] / full[:, 0]) == (fixed[:, 4] / full[:, 4]) on non-zero H frames
            valid_h = (np.abs(full.features[:, 0]) > 1e-2) & (np.abs(full.features[:, 4]) > 1e-2)
            ratio_slow = fixed.features[valid_h, 0] / full.features[valid_h, 0]
            ratio_fast = fixed.features[valid_h, 4] / full.features[valid_h, 4]
            np.testing.assert_allclose(ratio_slow, ratio_fast, rtol=1e-5, atol=1e-5)

    def test_shared_fast_frozen_cli_training_and_replay(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_root = root / "Dataset_Stationary"
            frames = 128
            raw_index = np.arange(4 * frames + 1)
            target = np.vstack([np.sin((raw_index // 64) * 0.8), np.cos((raw_index // 64) * 0.8)]) * 7
            control = np.where(raw_index % 128 < 96, 1, 3)
            control[-1] = 30
            for subject in range(1, 4):
                rng = np.random.default_rng(810 + subject)
                eog = rng.normal(0, 8, (4, len(raw_index)))
                eog[[0, 3]] += 45 * np.vstack([np.cos(raw_index / 44), np.sin(raw_index / 44)])
                write_subject(data_root / f"S{subject}", eog, target, control)

            base_args = [
                "--data_root", str(data_root), "--model", "fs_mamba_v2", "--device", "cpu",
                "--force_pytorch", "--downsample", "4", "--d_model", "16", "--d_state", "4",
                "--n_layers", "1", "--epochs", "1", "--batch_size", "4", "--win_sec", "0.5",
                "--stride_sec", "0.5", "--tta_chunk_sec", "0.5", "--warmup_chunks", "1",
                "--frontend", "dso_asym_8ch", "--tta_mode", "stat", "--full_stream", "--rt_ms", "125",
            ]
            train_dir, replay_dir = root / "sff_train", root / "sff_replay"
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            for extra in (
                ["--scale_mode", "shared_fast_frozen", "--save_dir", str(train_dir)],
                ["--eval_only", "--ckpt_dir", str(train_dir), "--save_dir", str(replay_dir)],
            ):
                run = subprocess.run(
                    [sys.executable, "train_loso.py", *base_args, *extra],
                    cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90,
                )
                self.assertEqual(run.returncode, 0, run.stdout)
            source = json.loads((train_dir / "manifest.json").read_text())
            replayed = json.loads((replay_dir / "manifest.json").read_text())
            self.assertEqual(source["source_scale_mode"], "shared_fast_frozen")
            self.assertEqual(replayed["eval_scale_mode"], "shared_fast_frozen")
            self.assertIn("_sc-sff", source["metrics_csv"])
            for sid, fold in source["folds"].items():
                with (
                    np.load(train_dir / fold["predictions"]) as orig,
                    np.load(replay_dir / replayed["folds"][sid]["predictions"]) as rep,
                ):
                    np.testing.assert_array_equal(rep["pred"].view(np.uint32), orig["pred"].view(np.uint32))

