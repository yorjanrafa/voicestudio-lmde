"""Verification tests for Phase 2 DSP chain, EBU R128 analysis, and FastAPI/WS endpoints."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

from pipeline.analysis import analyze_audio_array, analyze_wav_file
from pipeline.dsp_chain import DspParams, _apply_dynamic_deesser, _apply_hpf
from pipeline.orchestrator import run_dsp_pipeline
import server


def make_synthetic_voice(sr: int = 48_000, seconds: float = 5.0) -> np.ndarray:
    """Create a synthetic voice-like signal with 30 Hz rumble, mud, speech formants, sibilance, and dynamics."""
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)

    # 30 Hz low-end mic handling rumble
    rumble = 0.04 * np.sin(2.0 * np.pi * 30.0 * t)
    # 160 Hz + 250 Hz + 2.8 kHz vocal harmonics modulated by speech cadence
    envelope = 0.25 + 0.75 * np.maximum(0.0, np.sin(2.0 * np.pi * 1.4 * t))
    voice = envelope * (
        0.05 * np.sin(2.0 * np.pi * 160.0 * t)
        + 0.03 * np.sin(2.0 * np.pi * 250.0 * t)
        + 0.015 * np.sin(2.0 * np.pi * 2800.0 * t)
    )
    # Periodic 7 kHz sibilance bursts
    sib_gate = (np.sin(2.0 * np.pi * 1.1 * t) > 0.85).astype(np.float32)
    sibilance = sib_gate * 0.12 * np.sin(2.0 * np.pi * 7000.0 * t)

    mono = (rumble + voice + sibilance).astype(np.float32)
    return mono[:, np.newaxis]


class Phase2DspTests(unittest.TestCase):
    def test_hpf_attenuates_subbass_rumble(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
        low_30hz = (0.5 * np.sin(2.0 * np.pi * 30.0 * t))[:, np.newaxis]
        mid_250hz = (0.5 * np.sin(2.0 * np.pi * 250.0 * t))[:, np.newaxis]

        params = DspParams(hpf_freq_hz=80.0, hpf_slope_db=24)
        filtered_low = _apply_hpf(low_30hz, sr, params)
        filtered_mid = _apply_hpf(mid_250hz, sr, params)

        rms_low_in = float(np.sqrt(np.mean(low_30hz[sr // 4 :] ** 2)))
        rms_low_out = float(np.sqrt(np.mean(filtered_low[sr // 4 :] ** 2)))
        atten_db = 20.0 * np.log10(rms_low_out / rms_low_in)
        self.assertLess(atten_db, -25.0)

        rms_mid_in = float(np.sqrt(np.mean(mid_250hz[sr // 4 :] ** 2)))
        rms_mid_out = float(np.sqrt(np.mean(filtered_mid[sr // 4 :] ** 2)))
        self.assertGreater(rms_mid_out / rms_mid_in, 0.95)

    def test_deesser_reduces_7khz_sibilance_without_crushing_fundamental(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
        fundamental = (0.2 * np.sin(2.0 * np.pi * 200.0 * t))[:, np.newaxis]
        sib = (0.3 * np.sin(2.0 * np.pi * 7000.0 * t))[:, np.newaxis]
        combined = (fundamental + sib).astype(np.float32)

        params = DspParams(deesser_threshold_db=-24.0, deesser_ratio=4.0)
        deessed = _apply_dynamic_deesser(combined, sr, params)

        # Check 7 kHz attenuation vs 200 Hz preservation via FFT bins
        tail = deessed[sr // 4 :, 0]
        orig = combined[sr // 4 :, 0]
        freqs = np.fft.rfftfreq(len(tail), 1.0 / sr)
        spec_in = np.abs(np.fft.rfft(orig))
        spec_out = np.abs(np.fft.rfft(tail))

        idx_200 = int(np.argmin(np.abs(freqs - 200.0)))
        idx_7k = int(np.argmin(np.abs(freqs - 7000.0)))

        self.assertGreater(spec_out[idx_200] / spec_in[idx_200], 0.95)
        self.assertLess(spec_out[idx_7k] / spec_in[idx_7k], 0.65)

    def test_silence_and_short_audio_analysis_stay_finite(self) -> None:
        sr = 48_000
        silence = np.zeros((4800, 1), dtype=np.float32)
        res = analyze_audio_array(silence, sr)
        self.assertEqual(len(res.waveform_peaks), 2400)
        self.assertTrue(np.isfinite(res.integrated_lufs))
        self.assertTrue(np.isfinite(res.true_peak_dbtp))
        self.assertEqual(res.silence_ratio, 1.0)

    def test_full_pipeline_hits_minus16_lufs_and_true_peak_ceiling(self) -> None:
        sr = 48_000
        noise_free = make_synthetic_voice(sr=sr, seconds=4.0)
        # Add stationary hiss (-38 dB) so denoiser + expander improvement is tested
        rng = np.random.default_rng(42)
        noisy = noise_free + (0.012 * rng.standard_normal(noise_free.shape)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "raw_voice.wav"
            out_path = Path(tmp) / "proc_voice.wav"
            sf.write(in_path, noisy, sr, subtype="FLOAT")

            stages: list[tuple[int, str]] = []
            resp = run_dsp_pipeline(
                input_path=in_path,
                output_path=out_path,
                params=DspParams(
                    denoise_enabled=True,
                    denoise_strength_db=8.0,
                    gate_enabled=True,
                    target_lufs=-16.0,
                    true_peak_ceiling_dbtp=-1.0,
                ),
                progress_cb=lambda pct, stage, _lbl: stages.append((pct, stage)),
            )

            self.assertAlmostEqual(resp.after.integrated_lufs, -16.0, delta=0.2)
            self.assertLessEqual(resp.after.true_peak_dbtp, -1.0)
            self.assertEqual(len(resp.after.waveform_peaks), 2400)
            self.assertGreaterEqual(len(stages), 8)
            self.assertTrue(any(s[1] == "denoise" for s in stages))
            self.assertEqual(stages[-1][0], 100)

            # Verify ffprobe confirms float32 48 kHz output
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=codec_name,sample_rate",
                    "-of",
                    "default=noprint_wrappers=1",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("codec_name=pcm_f32le", probe.stdout)
            self.assertIn("sample_rate=48000", probe.stdout)

    def test_target_minus14_and_minus19_lufs_targets(self) -> None:
        sr = 48_000
        raw = make_synthetic_voice(sr=sr, seconds=4.0)
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "raw_voice.wav"
            sf.write(in_path, raw, sr, subtype="FLOAT")
            for target in (-14.0, -19.0):
                out_path = Path(tmp) / f"proc_{abs(int(target))}.wav"
                resp = run_dsp_pipeline(
                    input_path=in_path,
                    output_path=out_path,
                    params=DspParams(target_lufs=target, true_peak_ceiling_dbtp=-1.0),
                )
                self.assertAlmostEqual(resp.after.integrated_lufs, target, delta=0.2)
                self.assertLessEqual(resp.after.true_peak_dbtp, -1.0)

    def test_fastapi_analyze_process_and_ws_progress(self) -> None:
        sr = 48_000
        raw = make_synthetic_voice(sr=sr, seconds=4.0)
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "raw_api.wav"
            out_path = Path(tmp) / "proc_api.wav"
            sf.write(in_path, raw, sr, subtype="FLOAT")

            with TestClient(server.app) as client:
                presets_res = client.get("/presets")
                self.assertEqual(presets_res.status_code, 200)
                presets = presets_res.json()
                self.assertGreaterEqual(len(presets), 4)
                for p in presets:
                    # Ensure every factory preset validates cleanly against DspParams
                    DspParams(**p["params"])

                ws_messages: list[dict] = []
                with client.websocket_connect("/ws/progress") as ws:
                    ready = ws.receive_json()
                    self.assertEqual(ready["type"], "ready")

                    analyze_res = client.post(
                        "/analyze", json={"input_path": str(in_path), "num_points": 2000}
                    )
                    self.assertEqual(analyze_res.status_code, 200)
                    self.assertEqual(len(analyze_res.json()["waveform_peaks"]), 2000)

                    proc_res = client.post(
                        "/process",
                        json={
                            "input_path": str(in_path),
                            "output_path": str(out_path),
                            "job_id": "test-job-1",
                            "params": {"target_lufs": -16.0, "true_peak_ceiling_dbtp": -1.0},
                        },
                    )
                    self.assertEqual(proc_res.status_code, 200)
                    body = proc_res.json()
                    self.assertAlmostEqual(body["after"]["integrated_lufs"], -16.0, delta=0.2)
                    self.assertLessEqual(body["after"]["true_peak_dbtp"], -1.0)

                    while True:
                        msg = ws.receive_json()
                        ws_messages.append(msg)
                        if msg.get("percent") == 100 and msg.get("stage") == "completed":
                            break

                self.assertTrue(any(m.get("stage") == "hpf" for m in ws_messages))
                self.assertTrue(any(m.get("stage") == "deesser" for m in ws_messages))
                self.assertTrue(any(m.get("stage") == "eq" for m in ws_messages))
                self.assertTrue(any(m.get("stage") == "compressor" for m in ws_messages))
                self.assertTrue(any(m.get("stage") == "loudness" for m in ws_messages))


if __name__ == "__main__":
    unittest.main()
