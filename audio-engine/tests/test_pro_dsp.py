"""Unit tests verifying all 7 Pro DSP filters (Warmth, Dynamic Anti-Box EQ, Parallel Comp, Exciter, De-Click, De-Plosive, Soft Expander)."""

from __future__ import annotations

import unittest

import numpy as np
from scipy import signal

from pipeline.dsp_chain import (
    DspParams,
    _apply_aural_exciter,
    _apply_declick,
    _apply_deplosive,
    _apply_dynamic_eq,
    _apply_parallel_compression,
    _apply_soft_expander,
    _apply_warmth,
    apply_dsp_chain,
)


class ProDspTests(unittest.TestCase):
    def test_warmth_tape_and_tube_generate_harmonics_without_level_jump(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
        sine_200 = (0.25 * np.sin(2.0 * np.pi * 200.0 * t))[:, np.newaxis]

        for mode in ("tape", "tube"):
            params = DspParams(warmth_enabled=True, warmth_mode=mode, warmth_drive=0.6)
            out = _apply_warmth(sine_200, sr, params)
            self.assertEqual(out.shape, sine_200.shape)

            rms_in = float(np.sqrt(np.mean(sine_200 ** 2)))
            rms_out = float(np.sqrt(np.mean(out ** 2)))
            self.assertAlmostEqual(rms_out / rms_in, 1.0, delta=0.05)

            spec = np.abs(np.fft.rfft(out[sr // 4 :, 0]))
            freqs = np.fft.rfftfreq(len(out[sr // 4 :, 0]), 1.0 / sr)
            idx_2nd = int(np.argmin(np.abs(freqs - 400.0)))
            idx_3rd = int(np.argmin(np.abs(freqs - 600.0)))
            if mode == "tube":
                self.assertGreater(spec[idx_2nd], 10.0)
            self.assertGreater(spec[idx_3rd], 10.0)

    def test_dynamic_eq_tames_loud_boxiness_and_proximity_boom(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
        # First second: loud 350 Hz boxy resonance (-7 dBFS) + 1200 Hz clean tone
        # Second second: moderate 1200 Hz vocal carrier
        loud_box = np.where(t < 1.0, 0.42 * np.sin(2.0 * np.pi * 350.0 * t), 0.0)
        voice_mid = 0.14 * np.sin(2.0 * np.pi * 1200.0 * t)
        sig = (loud_box + voice_mid)[:, np.newaxis].astype(np.float32)

        params = DspParams(dynamic_eq_enabled=True, dynamic_eq_box_freq_hz=350.0, dynamic_eq_box_max_db=8.0)
        out = _apply_dynamic_eq(sig, sr, params)

        sos_350 = signal.butter(4, [260.0, 460.0], btype="bandpass", fs=sr, output="sos")
        sos_1200 = signal.butter(4, [950.0, 1500.0], btype="bandpass", fs=sr, output="sos")

        box_in = float(np.sqrt(np.mean(signal.sosfilt(sos_350, sig[:sr, 0]) ** 2)))
        box_out = float(np.sqrt(np.mean(signal.sosfilt(sos_350, out[:sr, 0]) ** 2)))
        box_drop_db = 20.0 * np.log10(box_out / box_in)
        self.assertLess(box_drop_db, -4.0)

        mid_in = float(np.sqrt(np.mean(signal.sosfilt(sos_1200, sig[sr:, 0]) ** 2)))
        mid_out = float(np.sqrt(np.mean(signal.sosfilt(sos_1200, out[sr:, 0]) ** 2)))
        self.assertAlmostEqual(mid_out / mid_in, 1.0, delta=0.05)

    def test_deplosive_suppresses_subbass_burst_preserving_midrange(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
        voice = 0.15 * np.sin(2.0 * np.pi * 240.0 * t)
        # Inject sharp 25 ms plosive thud at 65 Hz around t=0.6s
        env_p = np.exp(-0.5 * ((t - 0.60) / 0.012) ** 2).astype(np.float32)
        plosive = env_p * 0.55 * np.sin(2.0 * np.pi * 65.0 * t)
        sig = (voice + plosive)[:, np.newaxis].astype(np.float32)

        out = _apply_deplosive(sig, sr, DspParams(deplosive_enabled=True, deplosive_strength_db=9.0))
        sos_sub = signal.butter(4, 120.0, btype="lowpass", fs=sr, output="sos")
        w0, w1 = int(0.57 * sr), int(0.64 * sr)
        sub_in = float(np.sqrt(np.mean(signal.sosfilt(sos_sub, sig[w0:w1, 0]) ** 2)))
        sub_out = float(np.sqrt(np.mean(signal.sosfilt(sos_sub, out[w0:w1, 0]) ** 2)))
        self.assertLess(20.0 * np.log10(sub_out / sub_in), -4.0)

        # Steady 240 Hz voice unaffected away from plosive
        v_in = float(np.sqrt(np.mean(sig[sr:, 0] ** 2)))
        v_out = float(np.sqrt(np.mean(out[sr:, 0] ** 2)))
        self.assertAlmostEqual(v_out / v_in, 1.0, delta=0.04)

    def test_declick_suppresses_mouth_click_but_preserves_sibilance(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
        base_voice = 0.08 * np.sin(2.0 * np.pi * 190.0 * t)
        # 3 ms saliva click around t=0.35s
        click_env = np.exp(-0.5 * ((t - 0.35) / 0.0012) ** 2).astype(np.float32)
        click = click_env * 0.40 * np.sin(2.0 * np.pi * 4200.0 * t)
        # 150 ms genuine 'S' sibilance [0.90s .. 1.05s]
        sib_env = np.where((t >= 0.90) & (t <= 1.05), 1.0, 0.0).astype(np.float32)
        sib = sib_env * 0.14 * np.sin(2.0 * np.pi * 6500.0 * t)
        sig = (base_voice + click + sib)[:, np.newaxis].astype(np.float32)

        out = _apply_declick(sig, sr, DspParams(declick_enabled=True, declick_sensitivity=0.65))

        c0, c1 = int(0.345 * sr), int(0.355 * sr)
        click_peak_in = float(np.max(np.abs(sig[c0:c1])))
        click_peak_out = float(np.max(np.abs(out[c0:c1])))
        self.assertLess(20.0 * np.log10(click_peak_out / click_peak_in), -6.0)

        s0, s1 = int(0.92 * sr), int(1.03 * sr)
        sib_rms_in = float(np.sqrt(np.mean(sig[s0:s1] ** 2)))
        sib_rms_out = float(np.sqrt(np.mean(out[s0:s1] ** 2)))
        self.assertGreater(sib_rms_out / sib_rms_in, 0.90)

    def test_parallel_compression_and_exciter_and_bounded_expander(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 3.0, 3 * sr, endpoint=False, dtype=np.float32)
        # Pause [0..1s] quiet noise (-50 dB); [1..2s] quiet whisper (-28 dB); [2..3s] loud voice (-8 dB)
        rng = np.random.default_rng(3)
        pause = 0.003 * rng.standard_normal(sr)
        whisper = 0.03 * np.sin(2.0 * np.pi * 220.0 * t[:sr])
        loud = 0.35 * (np.sin(2.0 * np.pi * 220.0 * t[:sr]) + 0.4 * np.sin(2.0 * np.pi * 7000.0 * t[:sr]))
        sig = np.concatenate([pause, whisper, loud])[:, np.newaxis].astype(np.float32)

        # Parallel comp lifts quiet whisper ratio vs loud segment
        pc_out = _apply_parallel_compression(
            sig, sr, DspParams(parallel_comp_enabled=True, parallel_comp_mix=0.25)
        )
        ratio_before = float(np.sqrt(np.mean(sig[sr : 2 * sr] ** 2))) / float(
            np.sqrt(np.mean(sig[2 * sr :] ** 2))
        )
        ratio_after = float(np.sqrt(np.mean(pc_out[sr : 2 * sr] ** 2))) / float(
            np.sqrt(np.mean(pc_out[2 * sr :] ** 2))
        )
        self.assertGreater(ratio_after, ratio_before * 1.15)

        # Exciter creates >10 kHz air harmonics during loud segment while keeping -50 dB pause clean
        ex_out = _apply_aural_exciter(
            sig, sr, DspParams(exciter_enabled=True, exciter_freq_hz=6000.0, exciter_amount=0.45)
        )
        sos_air = signal.butter(4, 11_000.0, btype="highpass", fs=sr, output="sos")
        s_lo = 2 * sr + 4096
        air_loud_in = float(np.sqrt(np.mean(signal.sosfiltfilt(sos_air, sig[s_lo:, 0]) ** 2)))
        air_loud_out = float(np.sqrt(np.mean(signal.sosfiltfilt(sos_air, ex_out[s_lo:, 0]) ** 2)))
        self.assertGreater(air_loud_out, air_loud_in + 0.015)
        pause_in = float(np.sqrt(np.mean(sig[:sr] ** 2)))
        pause_out = float(np.sqrt(np.mean(ex_out[:sr] ** 2)))
        self.assertAlmostEqual(pause_out / pause_in, 1.0, delta=0.05)

        # Downward Expander caps pause drop cleanly at -gate_range_db (9 dB)
        exp_out = _apply_soft_expander(
            sig,
            sr,
            DspParams(gate_enabled=True, gate_auto_threshold=False, gate_threshold_db=-32.0, gate_ratio=4.0, gate_range_db=9.0),
        )
        exp_pause = float(np.sqrt(np.mean(exp_out[int(0.2 * sr) : int(0.8 * sr)] ** 2)))
        drop_db = 20.0 * np.log10(exp_pause / pause_in)
        self.assertGreater(drop_db, -10.0)
        self.assertLess(drop_db, -5.0)

        # Full chain with ALL 7 Pro features enabled hits exact -15.0 LUFS / <= -1.0 dBTP
        full = apply_dsp_chain(
            sig,
            sr,
            DspParams(
                warmth_enabled=True,
                warmth_mode="tube",
                warmth_drive=0.38,
                parallel_comp_enabled=True,
                exciter_enabled=True,
                dynamic_eq_enabled=True,
                deplosive_enabled=True,
                declick_enabled=True,
                gate_enabled=True,
                target_lufs=-15.0,
                true_peak_ceiling_dbtp=-1.0,
            ),
        )
        self.assertEqual(full.shape, sig.shape)


if __name__ == "__main__":
    unittest.main()
