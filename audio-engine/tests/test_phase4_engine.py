"""Verification tests for Phase 4 fragment slicing and log-frequency spectrogram endpoint."""

from __future__ import annotations

import base64
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

from pipeline.analysis import compute_log_spectrogram
from pipeline.dsp_chain import DspParams
from pipeline.engines.base import AiRestoreParams
from pipeline.orchestrator import run_dsp_pipeline
import server


class Phase4VisualizationTests(unittest.TestCase):
    def test_log_spectrogram_dimensions_and_frequency_discrimination(self) -> None:
        sr = 48_000
        dur = 2.0
        t = np.linspace(0.0, dur, int(dur * sr), endpoint=False, dtype=np.float32)
        # First second: 150 Hz low tone; second second: 6000 Hz high tone
        sig = np.where(
            t < 1.0,
            0.35 * np.sin(2.0 * np.pi * 150.0 * t),
            0.35 * np.sin(2.0 * np.pi * 6000.0 * t),
        )[:, np.newaxis].astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "tone_sweep.wav"
            sf.write(wav_path, sig, sr, subtype="FLOAT")

            spec = compute_log_spectrogram(wav_path, width=200, height=128)
            self.assertEqual(spec.width, 200)
            self.assertEqual(spec.height, 128)
            self.assertAlmostEqual(spec.min_freq_hz, 20.0)
            self.assertGreater(spec.max_freq_hz, 19_000.0)

            raw_bytes = base64.b64decode(spec.bins_b64)
            self.assertEqual(len(raw_bytes), 200 * 128)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(128, 200)

            # In first half (t < 1s), 150 Hz band peak (~row 37) strongly dominates high frequencies (>90)
            low_peak_t0 = float(np.max(arr[30:45, 20:80]))
            high_peak_t0 = float(np.max(arr[90:120, 20:80]))
            self.assertGreater(low_peak_t0, 180.0)
            self.assertGreater(low_peak_t0, high_peak_t0 + 100.0)

            # In second half (t > 1s), 6000 Hz band peak (~row 105) strongly dominates low frequencies (<50)
            low_peak_t1 = float(np.max(arr[15:50, 120:180]))
            high_peak_t1 = float(np.max(arr[95:118, 120:180]))
            self.assertGreater(high_peak_t1, 180.0)
            self.assertGreater(high_peak_t1, low_peak_t1 + 100.0)

            with TestClient(server.app) as client:
                res = client.post(
                    "/spectrogram",
                    json={
                        "input_path": str(wav_path),
                        "start_seconds": 0.5,
                        "end_seconds": 1.5,
                        "width": 160,
                        "height": 96,
                    },
                )
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertEqual(body["width"], 160)
                self.assertEqual(body["height"], 96)
                self.assertAlmostEqual(body["start_seconds"], 0.5, delta=0.02)
                self.assertAlmostEqual(body["end_seconds"], 1.5, delta=0.02)

    def test_fragment_processing_persists_aligned_raw_and_processed_slices(self) -> None:
        sr = 48_000
        dur = 16.0
        t = np.linspace(0.0, dur, int(dur * sr), endpoint=False, dtype=np.float32)
        sig = (
            0.18 * np.sin(2.0 * np.pi * 210.0 * t)
            + 0.08 * np.sin(2.0 * np.pi * 840.0 * t)
        )[:, np.newaxis].astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "long_clip.wav"
            out_path = Path(tmp) / "slice_proc.wav"
            sf.write(in_path, sig, sr, subtype="FLOAT")

            resp = run_dsp_pipeline(
                input_path=in_path,
                params=DspParams(target_lufs=-16.0, true_peak_ceiling_dbtp=-1.0),
                output_path=out_path,
                ai_params=AiRestoreParams(model="none"),
                start_seconds=3.0,
                end_seconds=13.0,
            )

            self.assertNotEqual(resp.input_path, str(in_path))
            self.assertTrue(Path(resp.input_path).is_file())
            self.assertAlmostEqual(resp.before.duration_seconds, 10.0, delta=0.05)
            self.assertAlmostEqual(resp.after.duration_seconds, 10.0, delta=0.05)
            self.assertAlmostEqual(resp.after.integrated_lufs, -16.0, delta=0.25)
            Path(resp.input_path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
