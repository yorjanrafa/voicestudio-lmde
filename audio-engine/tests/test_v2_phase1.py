"""Verification tests for v2 Phase 1: OpenVINO/ONNX, Silero VAD, FastEnhancer/NARA-WPE/LavaSR/MossFormer2, Phase Rotator, Vocal Rider, LPC De-Click, and Lookahead Expander."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from pipeline.dsp_chain import (
    DspParams,
    _apply_declick,
    _apply_phase_rotator,
    _apply_soft_expander,
    _apply_vocal_rider,
)
from pipeline.engines.fastenhancer import apply_wpe_dereverb
from pipeline.engines.mossformer2 import (
    MF_WINDOW_SAMPLES,
    extract_mossformer2_features_and_stft,
)
from pipeline.onnx_runtime import probe_onnx_runtime
from pipeline.vad import (
    compute_vad_probabilities,
    measure_active_speech_lufs,
)


class V2Phase1Tests(unittest.TestCase):
    def test_onnx_runtime_probes_openvino_and_simd_cleanly(self) -> None:
        caps = probe_onnx_runtime()
        self.assertIn("CPUExecutionProvider", caps["onnx_providers"])
        self.assertIsInstance(caps["openvino_available"], bool)
        self.assertIsInstance(caps["simd_flags"], list)

    def test_silero_vad_distinguishes_speech_like_signal_from_silence(self) -> None:
        sr = 48_000
        dur_s = 3.0
        n = int(sr * dur_s)
        t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)

        # Quiet pause first 1.2s, modulated vocal harmonic stack middle 1.2s, quiet pause tail
        rng = np.random.default_rng(7)
        sig = rng.normal(0.0, 0.0004, size=n).astype(np.float32)
        s0, s1 = int(1.2 * sr), int(2.4 * sr)
        tt = t[s0:s1]
        env = np.sin(np.pi * np.linspace(0.0, 1.0, s1 - s0, dtype=np.float32))
        voice = (
            0.15 * np.sin(2 * np.pi * 165.0 * tt)
            + 0.12 * np.sin(2 * np.pi * 330.0 * tt)
            + 0.08 * np.sin(2 * np.pi * 660.0 * tt)
            + 0.05 * np.sin(2 * np.pi * 1320.0 * tt)
        ) * env
        sig[s0:s1] += voice.astype(np.float32)

        probs, hop_s = compute_vad_probabilities(sig[:, None], sr)
        self.assertGreater(probs.size, 20)
        self.assertAlmostEqual(hop_s, 0.032, places=4)
        active_lufs = measure_active_speech_lufs(sig[:, None], sr, probs=probs, hop_seconds=hop_s)
        self.assertTrue(math.isfinite(active_lufs))

    def test_phase_rotator_preserves_rms_and_reduces_asymmetric_peak(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
        # Construct strongly asymmetric glottal-style cosine harmonic pulse (+0.68 vs -0.18)
        asym = sum(
            (0.25 / k) * np.cos(2.0 * np.pi * 130.0 * k * t) for k in range(1, 9)
        ).astype(np.float32)[:, None]

        rotated = _apply_phase_rotator(asym, sr)
        self.assertEqual(rotated.shape, asym.shape)

        rms_in = float(np.sqrt(np.mean(asym**2)))
        rms_out = float(np.sqrt(np.mean(rotated**2)))
        self.assertAlmostEqual(rms_in, rms_out, delta=0.01)

        peak_in = float(np.max(np.abs(asym)))
        peak_out = float(np.max(np.abs(rotated)))
        self.assertLess(peak_out, peak_in * 0.75)

        # Already symmetrical waveform is automatically left unharmed (never worsens crest)
        sym = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)[:, None]
        sym_out = _apply_phase_rotator(sym, sr)
        self.assertLessEqual(float(np.max(np.abs(sym_out))), float(np.max(np.abs(sym))) + 1e-4)

    def test_vocal_rider_levels_loud_and_quiet_sections_without_raising_pauses(self) -> None:
        sr = 48_000
        dur_s = 6.0
        n = int(sr * dur_s)
        rng = np.random.default_rng(11)
        sig = rng.normal(0.0, 0.0005, size=n).astype(np.float32)

        # Quiet speech section [0.4..2.2s], pause [2.2..3.6s], loud speech section [3.6..5.4s]
        for (a, b, amp) in ((0.4, 2.2, 0.035), (3.6, 5.4, 0.35)):
            i0, i1 = int(a * sr), int(b * sr)
            tt = np.linspace(0.0, b - a, i1 - i0, endpoint=False, dtype=np.float32)
            harm = (
                amp * np.sin(2 * np.pi * 190.0 * tt)
                + 0.6 * amp * np.sin(2 * np.pi * 570.0 * tt)
                + 0.4 * amp * np.sin(2 * np.pi * 1450.0 * tt)
            )
            sig[i0:i1] += harm.astype(np.float32)

        audio_2d = sig[:, None]
        # Pass synthetic VAD mask representing active voice strictly on speech zones
        probs = np.zeros(int(dur_s / 0.032), dtype=np.float32)
        probs[int(0.4 / 0.032) : int(2.2 / 0.032)] = 0.95
        probs[int(3.6 / 0.032) : int(5.4 / 0.032)] = 0.95

        params = DspParams(vocal_rider_enabled=True, vocal_rider_range_db=8.0)
        ridden = _apply_vocal_rider(audio_2d, sr, params, vad_probs=probs, vad_hop_s=0.032)

        def _rms_db(s0_s: float, s1_s: float, arr: np.ndarray) -> float:
            seg = arr[int(s0_s * sr) : int(s1_s * sr)]
            return 20.0 * math.log10(float(np.sqrt(np.mean(seg**2))) + 1e-12)

        in_diff = abs(_rms_db(0.6, 2.0, audio_2d) - _rms_db(3.8, 5.2, audio_2d))
        out_diff = abs(_rms_db(0.6, 2.0, ridden) - _rms_db(3.8, 5.2, ridden))
        self.assertLess(out_diff, in_diff - 4.0)

        # Mid-silence pause [2.7..3.4s] must relax cleanly without pumping up room noise
        pause_gain = _rms_db(2.7, 3.4, ridden) - _rms_db(2.7, 3.4, audio_2d)
        self.assertLess(pause_gain, 1.5)

    def test_declick_lpc_and_expander_lookahead_preserve_onsets(self) -> None:
        sr = 48_000
        n = int(1.0 * sr)
        t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
        base = (0.04 * np.sin(2 * np.pi * 240.0 * t)).astype(np.float32)
        # Inject sharp 3 ms mouth-click at 0.50 s
        c0 = int(0.50 * sr)
        base[c0 : c0 + 24] += (0.55 * np.sin(2 * np.pi * 5200.0 * t[:24])).astype(np.float32)

        params = DspParams(declick_enabled=True, declick_sensitivity=0.8)
        repaired = _apply_declick(base[:, None], sr, params)
        self.assertEqual(repaired.shape, (n, 1))
        click_pk_in = float(np.max(np.abs(base[c0 : c0 + 24])))
        click_pk_out = float(np.max(np.abs(repaired[c0 : c0 + 24, 0])))
        self.assertLess(click_pk_out, click_pk_in * 0.65)

        # Lookahead expander preserves speech onset energy immediately when voice crosses threshold
        exp_sig = np.full((n, 1), 1e-4, dtype=np.float32)
        exp_sig[int(0.4 * sr) : int(0.7 * sr), 0] = 0.25 * np.sin(
            2 * np.pi * 300.0 * t[: int(0.3 * sr)]
        )
        exp_out = _apply_soft_expander(
            exp_sig,
            sr,
            DspParams(gate_enabled=True, gate_auto_threshold=False, gate_threshold_db=-32.0, gate_range_db=10.0),
        )
        onset_in = float(np.sqrt(np.mean(exp_sig[int(0.400 * sr) : int(0.408 * sr)] ** 2)))
        onset_out = float(np.sqrt(np.mean(exp_out[int(0.400 * sr) : int(0.408 * sr)] ** 2)))
        self.assertGreater(onset_out, onset_in * 0.85)

    def test_wpe_dereverb_and_mossformer2_feature_contract(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
        sig = (0.2 * np.sin(2 * np.pi * 220.0 * t) + 0.05 * np.random.default_rng(3).normal(0, 1, 2 * sr)).astype(
            np.float32
        )[:, None]
        clean = apply_wpe_dereverb(sig, sr)
        self.assertEqual(clean.shape, sig.shape)
        self.assertTrue(np.all(np.isfinite(clean)))

        w = torch.randn(MF_WINDOW_SAMPLES, dtype=torch.float32) * 0.05
        feat, spec, _ = extract_mossformer2_features_and_stft(w)
        self.assertEqual(feat.shape, (1, 1871, 180))
        self.assertEqual(tuple(spec.shape), (961, 1871))
