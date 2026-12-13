"""Verification tests for P0/P1/P2/Phase 5 fixes: preset schema parity, zero-phase De-Esser, post-HPF stability, cooperative cancel, and multi-format export."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest

from fastapi.testclient import TestClient
import numpy as np
from scipy import signal
import soundfile as sf

from pipeline.dsp_chain import DspParams, _apply_dynamic_deesser, apply_dsp_chain
from pipeline.engines.base import JobCancelledError
from pipeline.orchestrator import run_dsp_pipeline
import server

PRESETS_FILE = Path(__file__).resolve().parent.parent / "presets" / "dsp_presets.json"


class Phase5AuditFixesTests(unittest.TestCase):
    def test_presets_json_matches_all_five_presets_and_every_dsp_field(self) -> None:
        raw_presets = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
        ids = {p["id"] for p in raw_presets}
        self.assertEqual(
            ids,
            {
                "podcast_studio",
                "radio_warmth",
                "clean_voice_room",
                "broadcast_youtube",
                "natural_mono",
            },
        )
        expected_fields = set(DspParams.model_fields.keys())
        for p in raw_presets:
            self.assertEqual(
                set(p["params"].keys()),
                expected_fields,
                f"Preset '{p['id']}' missing/extra DspParams fields",
            )
            DspParams(**p["params"])

    def test_deesser_zero_phase_preserves_midband_waveform_phase(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
        # Complex sum at 4 kHz (near 5.5 kHz crossover) + 7 kHz sibilant
        carrier_4k = (0.18 * np.sin(2.0 * np.pi * 4000.0 * t))[:, np.newaxis]
        sib_7k = (0.28 * np.sin(2.0 * np.pi * 7000.0 * t))[:, np.newaxis]
        out = _apply_dynamic_deesser(
            (carrier_4k + sib_7k).astype(np.float32),
            sr,
            DspParams(deesser_threshold_db=-24.0, deesser_ratio=4.0),
        )
        # Isolate 4 kHz region after filtering: must maintain high zero-lag correlation (zero phase smear)
        sos_4k = signal.butter(4, [3200.0, 4800.0], btype="bandpass", fs=sr, output="sos")
        c_in = signal.sosfiltfilt(sos_4k, carrier_4k[sr // 4 :, 0])
        c_out = signal.sosfiltfilt(sos_4k, out[sr // 4 :, 0])
        corr = float(np.corrcoef(c_in, c_out)[0, 1])
        self.assertGreater(corr, 0.995)

    def test_warmth_and_parallel_comp_do_not_reinject_subbass_below_hpf(self) -> None:
        sr = 48_000
        dur = 3.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        # Voice + pauses [0..0.8s], [2.2..3.0s] with rumble & bass energy
        active = np.where((t >= 0.8) & (t <= 2.2), 1.0, 0.0).astype(np.float32)
        voice = active * (
            0.16 * np.sin(2.0 * np.pi * 140.0 * t)
            + 0.14 * np.sin(2.0 * np.pi * 320.0 * t)
            + 0.10 * np.sin(2.0 * np.pi * 1200.0 * t)
        )
        rumble = 0.06 * np.sin(2.0 * np.pi * 35.0 * t)
        rng = np.random.default_rng(19)
        noise = (0.004 * rng.standard_normal(t.shape)).astype(np.float32)
        sig = (voice + rumble + noise)[:, np.newaxis]

        out = apply_dsp_chain(
            sig,
            sr,
            DspParams(
                hpf_enabled=True,
                hpf_freq_hz=90.0,
                warmth_enabled=True,
                warmth_mode="tube",
                warmth_drive=0.45,
                parallel_comp_enabled=True,
                parallel_comp_mix=0.22,
                gate_enabled=True,
                target_lufs=-15.0,
            ),
        )
        f, p_out = signal.welch(out[:, 0], fs=sr, nperseg=4096)
        e_sub = float(np.sum(p_out[(f >= 20.0) & (f < 75.0)]))
        e_mid = float(np.sum(p_out[(f >= 250.0) & (f < 1500.0)]))
        sub_vs_mid_db = 10.0 * np.log10((e_sub + 1e-16) / (e_mid + 1e-16))
        self.assertLess(sub_vs_mid_db, -20.0)

    def test_cooperative_cancellation_stops_pipeline_cleanly(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
        sig = (0.2 * np.sin(2.0 * np.pi * 220.0 * t))[:, np.newaxis]
        ev = threading.Event()
        ev.set()
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "c.wav"
            sf.write(in_path, sig, sr, subtype="FLOAT")
            with self.assertRaises(JobCancelledError):
                run_dsp_pipeline(
                    in_path,
                    DspParams(),
                    output_path=Path(tmp) / "out.wav",
                    job_id="cancel-me",
                    cancel_event=ev,
                )

    def test_multiformat_export_and_session_cleanup_endpoints(self) -> None:
        sr = 48_000
        t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
        sig = (0.45 * np.sin(2.0 * np.pi * 330.0 * t))[:, np.newaxis]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_wav = tmp_dir / "master.wav"
            sf.write(in_wav, sig, sr, subtype="FLOAT")

            with TestClient(server.app) as client:
                cancel_res = client.post("/cancel/unknown-job")
                self.assertEqual(cancel_res.status_code, 200)
                self.assertFalse(cancel_res.json()["cancelled"])

                for fmt, ext in [
                    ("wav_24", "wav"),
                    ("wav_16", "wav"),
                    ("flac", "flac"),
                    ("mp3_320", "mp3"),
                    ("opus_160", "opus"),
                ]:
                    out_file = tmp_dir / f"export_{fmt}.{ext}"
                    res = client.post(
                        "/export",
                        json={
                            "input_path": str(in_wav),
                            "output_path": str(out_file),
                            "format": fmt,
                            "lossy_safe_headroom": True,
                            "metadata": {
                                "title": "Episodio Test",
                                "artist": "VoiceStudio",
                                "album": "Podcast QA",
                                "comment": "Masterizado",
                            },
                        },
                    )
                    self.assertEqual(res.status_code, 200, res.text)
                    body = res.json()
                    self.assertGreater(body["file_size_bytes"], 1000)
                    self.assertTrue(out_file.is_file())

                    probe = subprocess.run(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-show_entries",
                            "format_tags=title,artist:stream_tags=title,artist",
                            "-of",
                            "default=noprint_wrappers=1",
                            str(out_file),
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    if fmt in ("flac", "mp3_320", "opus_160"):
                        self.assertIn("Episodio Test", probe.stdout)


if __name__ == "__main__":
    unittest.main()
