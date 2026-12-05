import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat
import torch

from data.dataset import SubjectRecord, causal_online_scale_norm_huber, load_subject_record
from models.fs_mamba_v1 import FSMambaV1
from models.fs_mamba_v2 import FSMambaV2
from models.mamba_v0 import MambaV0
from train_loso import collect_source_feature_stats, predict_stream_online_tta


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


class OnlineTTATests(unittest.TestCase):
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
    def test_stat_and_full_replay_share_source_checkpoints(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_root = root / "Dataset_Stationary"
            raw_index = np.arange(513)
            target = np.vstack([np.sin((raw_index // 64) * 0.8), np.cos((raw_index // 64) * 0.8)]) * 7
            control = np.where(raw_index % 128 < 96, 1, 3)
            control[-1] = 30
            for subject in range(1, 4):
                rng = np.random.default_rng(subject)
                eog = rng.normal(0, 8, (4, len(raw_index)))
                eog[[0, 3]] += 45 * np.vstack([np.cos(raw_index / 44), np.sin(raw_index / 44)])
                write_subject(data_root / f"S{subject}", eog, target, control)

            base_args = [
                "--data_root", str(data_root), "--model", "fs_mamba_v2", "--device", "cpu",
                "--force_pytorch", "--downsample", "4", "--d_model", "16", "--d_state", "4",
                "--n_layers", "1", "--epochs", "1", "--batch_size", "4", "--win_sec", "0.5",
                "--stride_sec", "0.5", "--tta_chunk_sec", "0.5", "--warmup_chunks", "1",
            ]
            checkpoint_dir = root / "source"
            stat_dir = root / "stat"
            full_dir = root / "full"
            fixed_dir = root / "fixed"
            self.run_cli(base_args, "--tta_mode", "stat", "--save_dir", str(checkpoint_dir))

            checkpoint_names = [f"fs_mamba_v2_fold-S{subject}.pt" for subject in range(1, 4)]
            checkpoints_before = {name: (checkpoint_dir / name).read_bytes() for name in checkpoint_names}
            source_manifest = json.loads((checkpoint_dir / "manifest.json").read_text())

            for mode, directory, scale_args in (
                ("stat", stat_dir, []),
                ("full", full_dir, []),
                ("none", fixed_dir, ["--eval_scale_mode", "fixed"]),
            ):
                self.run_cli(
                    base_args, "--tta_mode", mode, "--save_dir", str(directory),
                    "--eval_only", "--ckpt_dir", str(checkpoint_dir), *scale_args,
                )
                manifest = json.loads((directory / "manifest.json").read_text())
                self.assertTrue(manifest["complete"])
                self.assertEqual(manifest["replay_of"], str(checkpoint_dir.resolve()))
                self.assertEqual(manifest["source_scale_mode"], "adaptive")
                self.assertEqual(manifest["eval_scale_mode"], "fixed" if scale_args else "adaptive")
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

    def run_cli(self, base_args, *extra_args):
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
        self.assertEqual(run.returncode, 0, run.stdout)
