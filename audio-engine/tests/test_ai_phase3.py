"""Verification tests for Phase 3 hardware detection, chunking/Dry-Wet, DeepFilterNet 3, and Resemble Enhance."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

from scipy import signal

from pipeline.dsp_chain import DspParams
from pipeline.engines.base import AiRestoreParams, AudioEnhancer, mix_dry_wet_phase_aligned
from pipeline.engines.deepfilter import DeepFilterNet3Enhancer
from pipeline.engines.resemble import ResembleEnhanceEnhancer, _soft_cap_outliers
from pipeline.hardware import detect_hardware
from pipeline.models_registry import ensure_model_downloaded, list_ai_models
from pipeline.orchestrator import run_dsp_pipeline
import server


class _GainChunkEnhancer(AudioEnhancer):
    model_id = "mock_gain"
    display_name = "Mock Gain Enhancer"

    def process_chunk(
        self, chunk_2d: np.ndarray, sample_rate: int, params: AiRestoreParams
    ) -> np.ndarray:
        return (chunk_2d * np.float32(0.5)).astype(np.float32)


class _IncoherentPhaseEnhancer(AudioEnhancer):
    """Simulates a generative vocoder where consecutive chunks have orthogonal (uncorrelated) phases."""

    model_id = "mock_incoherent"
    display_name = "Mock Incoherent Vocoder"

    def __init__(self) -> None:
        self.calls = 0

    def preserves_phase_for(self, params: AiRestoreParams) -> bool:
        return False

    def process_chunk(
        self, chunk_2d: np.ndarray, sample_rate: int, params: AiRestoreParams
    ) -> np.ndarray:
        self.calls += 1
        if self.calls % 2 == 0:
            shifted = np.imag(signal.hilbert(chunk_2d, axis=0)).astype(np.float32)
            return np.ascontiguousarray(shifted, dtype=np.float32)
        return np.ascontiguousarray(chunk_2d, dtype=np.float32)


class Phase3AiTests(unittest.TestCase):
    def test_hardware_detection_and_ai_endpoints(self) -> None:
        hw = detect_hardware()
        self.assertIn(hw.backend, ("cuda", "rocm", "cpu"))
        self.assertGreaterEqual(hw.cpu_threads, 1)
        self.assertGreater(hw.system_ram_total_mb, 0)

        with TestClient(server.app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            body = health.json()
            self.assertIn("hardware", body)
            self.assertEqual(body["hardware"]["backend"], hw.backend)

            models_res = client.get("/ai/models")
            self.assertEqual(models_res.status_code, 200)
            ids = {m["id"] for m in models_res.json()}
            self.assertEqual(
                ids,
                {
                    "deepfilter3",
                    "fastenhancer_48k",
                    "mossformer2_48k",
                    "lavasr_bwe",
                    "resemble_enhance",
                },
            )

    def test_overlap_add_chunking_is_seamless_and_shape_preserving(self) -> None:
        sr = 48_000
        dur_s = 36.0
        t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
        sine = (0.4 * np.sin(2.0 * np.pi * 440.0 * t))[:, np.newaxis]

        enhancer = _GainChunkEnhancer()
        stages: list[tuple[int, str, str]] = []
        out = enhancer.enhance_audio(
            sine,
            sr,
            AiRestoreParams(
                model="deepfilter3",
                dry_wet=1.0,
                chunk_seconds=15.0,
                overlap_seconds=1.0,
            ),
            progress_cb=lambda p, s, l: stages.append((p, s, l)),
        )
        self.assertEqual(out.shape, sine.shape)
        self.assertEqual(out.dtype, np.float32)

        # Constant amplitude everywhere (expected = 0.5 * sine => rms ~ 0.2 * sqrt(0.5))
        expected = sine * 0.5
        max_err = float(np.max(np.abs(out - expected)))
        self.assertLess(max_err, 1e-4)
        self.assertGreaterEqual(len([s for s in stages if s[1] == "ai_restore"]), 2)

    def test_dry_wet_phase_alignment_compensates_small_lag(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
        dry = (0.3 * np.sin(2.0 * np.pi * 600.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1900.0 * t))[
            :, np.newaxis
        ].astype(np.float32)

        # Delay wet by 60 samples (1.25 ms); alignment should restore zero lag before 50/50 blend.
        lag = 60
        wet_delayed = np.concatenate([np.zeros((lag, 1), dtype=np.float32), dry[:-lag]], axis=0)
        mixed = mix_dry_wet_phase_aligned(dry, wet_delayed, dry_wet=0.5, sample_rate=sr)

        mid_err = float(np.max(np.abs(mixed[sr // 4 : (3 * sr) // 4] - dry[sr // 4 : (3 * sr) // 4])))
        self.assertLess(mid_err, 1e-4)

    def test_deepfilter3_downloads_and_reduces_stationary_noise_into_e2e_pipeline(self) -> None:
        dl_events: list[tuple[int, str]] = []
        ensure_model_downloaded(
            "deepfilter3", progress_cb=lambda pct, st, _lbl: dl_events.append((pct, st))
        )
        models = {m.id: m for m in list_ai_models()}
        self.assertTrue(models["deepfilter3"].downloaded)

        sr = 48_000
        t = np.linspace(0.0, 4.0, 4 * sr, endpoint=False, dtype=np.float32)
        # Speech-like voiced burst (2s silence/noise + 2s harmonic voice)
        speech_env = np.where((t >= 1.2) & (t <= 3.0), 1.0, 0.0).astype(np.float32)
        voice = speech_env * (
            0.12 * np.sin(2.0 * np.pi * 165.0 * t)
            + 0.06 * np.sin(2.0 * np.pi * 330.0 * t)
            + 0.03 * np.sin(2.0 * np.pi * 1800.0 * t)
        )
        rng = np.random.default_rng(7)
        noise = (0.015 * rng.standard_normal(t.shape)).astype(np.float32)
        raw = (voice + noise)[:, np.newaxis]

        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "noisy_speech.wav"
            out_path = Path(tmp) / "restored.wav"
            sf.write(in_path, raw, sr, subtype="FLOAT")

            resp = run_dsp_pipeline(
                input_path=in_path,
                output_path=out_path,
                params=DspParams(target_lufs=-16.0, true_peak_ceiling_dbtp=-1.0),
                ai_params=AiRestoreParams(
                    model="deepfilter3", dry_wet=0.85, intensity=0.90
                ),
            )

            self.assertAlmostEqual(resp.after.integrated_lufs, -16.0, delta=0.2)
            self.assertLessEqual(resp.after.true_peak_dbtp, -1.0)

            out_audio, _ = sf.read(out_path, dtype="float32")
            # Compare pause SNR: quiet window [0.2s..1.0s] vs speech window [1.5s..2.8s]
            raw_q = float(np.sqrt(np.mean(raw[int(0.2 * sr) : int(1.0 * sr)] ** 2)))
            raw_s = float(np.sqrt(np.mean(raw[int(1.5 * sr) : int(2.8 * sr)] ** 2)))
            out_q = float(np.sqrt(np.mean(out_audio[int(0.2 * sr) : int(1.0 * sr)] ** 2)))
            out_s = float(np.sqrt(np.mean(out_audio[int(1.5 * sr) : int(2.8 * sr)] ** 2)))

            snr_before = 20.0 * np.log10(raw_s / max(raw_q, 1e-9))
            snr_after = 20.0 * np.log10(out_s / max(out_q, 1e-9))
            self.assertGreater(snr_after, snr_before + 10.0)
            self.assertFalse(resp.applied_params.denoise_enabled)
            self.assertTrue(resp.applied_ai.pre_condition_ai)
            self.assertTrue(resp.applied_ai.post_ai_expander)
            self.assertTrue(resp.applied_ai.deepfilter_post_filter)

            # Respect disabling post_ai_expander while preserving Phase-2 gate setting
            resp_no_exp = run_dsp_pipeline(
                input_path=in_path,
                output_path=Path(tmp) / "restored_no_exp.wav",
                params=DspParams(
                    gate_enabled=True, target_lufs=-16.0, true_peak_ceiling_dbtp=-1.0
                ),
                ai_params=AiRestoreParams(
                    model="deepfilter3",
                    dry_wet=0.95,
                    intensity=0.92,
                    pre_condition_ai=False,
                    post_ai_expander=False,
                    deepfilter_post_filter=False,
                ),
            )
            self.assertFalse(resp_no_exp.applied_ai.pre_condition_ai)
            self.assertFalse(resp_no_exp.applied_ai.post_ai_expander)
            self.assertFalse(resp_no_exp.applied_ai.deepfilter_post_filter)
            self.assertTrue(resp_no_exp.applied_params.gate_enabled)

    def test_equal_power_incoherent_chunking_prevents_boundary_dip(self) -> None:
        sr = 48_000
        duration = 36.0
        t = np.linspace(0.0, duration, int(duration * sr), endpoint=False, dtype=np.float32)
        sig = (
            0.20 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.10 * np.sin(2.0 * np.pi * 660.0 * t)
        )[:, np.newaxis].astype(np.float32)

        enhancer = _IncoherentPhaseEnhancer()
        params = AiRestoreParams(
            model="resemble_enhance",
            dry_wet=1.0,
            chunk_seconds=15.0,
            overlap_seconds=1.0,
        )
        out = enhancer.enhance_audio(sig, sr, params)
        self.assertEqual(out.shape, sig.shape)

        # Steady RMS mid-chunk [5s..10s] vs chunk transitions around 14s..15s and 28s..29s
        mid_rms = float(np.sqrt(np.mean(out[5 * sr : 10 * sr] ** 2)))
        win = int(0.1 * sr)
        for sec in (13.8, 14.0, 14.3, 14.5, 14.8, 15.0, 27.8, 28.5, 29.0):
            s = int(sec * sr)
            seg_rms = float(np.sqrt(np.mean(out[s : s + win] ** 2)))
            diff_db = abs(20.0 * np.log10(max(seg_rms, 1e-9) / max(mid_rms, 1e-9)))
            self.assertLess(diff_db, 0.8, f"Boundary dip at {sec}s: {diff_db:.2f} dB")

    def test_stft_dry_wet_blend_avoids_comb_filtering_on_incoherent_wet(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 3.0, 3 * sr, endpoint=False, dtype=np.float32)
        speech_env = np.where((t >= 1.0) & (t <= 2.5), 1.0, 0.0).astype(np.float32)
        clean = speech_env * (
            0.22 * np.sin(2.0 * np.pi * 180.0 * t)
            + 0.10 * np.sin(2.0 * np.pi * 720.0 * t)
        )
        rng = np.random.default_rng(11)
        hiss = (0.025 * rng.standard_normal(t.shape)).astype(np.float32)
        dry = (clean + hiss)[:, np.newaxis]

        # Shift wet phase by 90 deg (Hilbert) -> zero correlation with dry, worst-case for linear sum
        wet = np.imag(signal.hilbert(clean))[:, np.newaxis].astype(np.float32)
        mixed = mix_dry_wet_phase_aligned(
            dry, wet, dry_wet=0.80, sample_rate=sr, preserves_phase=False
        )
        self.assertEqual(mixed.shape, dry.shape)

        dry_s = float(np.sqrt(np.mean(dry[int(1.2 * sr) : int(2.2 * sr)] ** 2)))
        mix_s = float(np.sqrt(np.mean(mixed[int(1.2 * sr) : int(2.2 * sr)] ** 2)))
        level_diff_db = abs(20.0 * np.log10(max(mix_s, 1e-9) / max(dry_s, 1e-9)))
        self.assertLess(level_diff_db, 1.0)

        dry_q = float(np.sqrt(np.mean(dry[int(0.1 * sr) : int(0.8 * sr)] ** 2)))
        mix_q = float(np.sqrt(np.mean(mixed[int(0.1 * sr) : int(0.8 * sr)] ** 2)))
        noise_drop_db = 20.0 * np.log10(max(dry_q, 1e-9) / max(mix_q, 1e-9))
        self.assertGreater(noise_drop_db, 10.0)

    def test_resemble_phase_mode_and_outlier_soft_cap(self) -> None:
        enhancer = ResembleEnhanceEnhancer()
        self.assertTrue(
            enhancer.preserves_phase_for(AiRestoreParams(resemble_denoise_only=True))
        )
        self.assertFalse(
            enhancer.preserves_phase_for(AiRestoreParams(resemble_denoise_only=False))
        )

        sr = 48_000
        t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
        wave = (0.04 * np.sin(2.0 * np.pi * 210.0 * t)).astype(np.float32)
        with_spike = wave.copy()
        with_spike[sr] = 0.95  # Isolated single-sample transient click

        capped = _soft_cap_outliers(with_spike)
        self.assertLess(float(np.max(np.abs(capped))), 0.20)
        corr = float(np.corrcoef(wave[: sr - 10], capped[: sr - 10])[0, 1])
        self.assertGreater(corr, 0.9999)


if __name__ == "__main__":
    unittest.main()
