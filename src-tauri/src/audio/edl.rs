use super::peaks::parse_wav_layout;
use super::{ensure_session_dir, inspect_wav_clip, now_epoch_ms, AudioClipInfo, TARGET_BITS_PER_SAMPLE, TARGET_SAMPLE_RATE};
use hound::{SampleFormat, WavSpec, WavWriter};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EdlOperation {
    Trim {
        start_seconds: f64,
        end_seconds: f64,
    },
    MuteSelection {
        start_seconds: f64,
        end_seconds: f64,
    },
    FadeIn {
        start_seconds: f64,
        end_seconds: f64,
    },
    FadeOut {
        start_seconds: f64,
        end_seconds: f64,
    },
    TruncateSilence {
        threshold_db: f64,
        min_silence_sec: f64,
        keep_silence_sec: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdlApplyResult {
    pub clip: AudioClipInfo,
    pub removed_seconds: f64,
}

fn copy_frame_pair(layout: &super::peaks::WavLayout, mmap: &[u8], f: u64, dst_ch: u16) -> [f32; 2] {
    let ch = layout.channels as usize;
    if dst_ch == 1 || ch <= 1 {
        let s = layout.read_channel_mmap(mmap, f, 0);
        [s, s]
    } else {
        [
            layout.read_channel_mmap(mmap, f, 0),
            layout.read_channel_mmap(mmap, f, 1),
        ]
    }
}

fn write_stereo_or_mono<W: std::io::Write + std::io::Seek>(
    writer: &mut WavWriter<W>,
    pair: [f32; 2],
    channels: u16,
) -> Result<(), String> {
    writer
        .write_sample(pair[0])
        .map_err(|e| format!("Error escribiendo muestra WAV: {e}"))?;
    if channels >= 2 {
        writer
            .write_sample(pair[1])
            .map_err(|e| format!("Error escribiendo canal derecho WAV: {e}"))?;
    }
    Ok(())
}

/// Applies non-destructive timeline editing operations via streaming mmap into a new 48 kHz f32 WAV clip.
pub fn apply_edl_operation(
    source_wav_path: &Path,
    display_name: &str,
    op: EdlOperation,
) -> Result<EdlApplyResult, String> {
    if !source_wav_path.is_file() {
        return Err(format!("Archivo de audio no encontrado: {}", source_wav_path.display()));
    }

    let layout = parse_wav_layout(source_wav_path)?;
    if layout.total_frames == 0 || layout.sample_rate == 0 {
        return Err("El archivo WAV está vacío o tiene cabecera inválida.".to_string());
    }
    let sr = layout.sample_rate as f64;
    let total_frames = layout.total_frames;
    let dur = (total_frames as f64) / sr;
    let out_ch = if layout.channels <= 1 { 1u16 } else { 2u16 };

    let file = File::open(source_wav_path)
        .map_err(|e| format!("No se pudo abrir '{}': {e}", source_wav_path.display()))?;
    let mmap = unsafe {
        Mmap::map(&file).map_err(|e| format!("Error mmap en '{}': {e}", source_wav_path.display()))?
    };

    let session_dir = ensure_session_dir()?;
    let stamp = now_epoch_ms();
    let dest_path = session_dir.join(format!("edl_{stamp}.wav"));
    let dest_file = File::create(&dest_path)
        .map_err(|e| format!("No se pudo crear archivo EDL '{}': {e}", dest_path.display()))?;
    let mut writer = WavWriter::new(
        BufWriter::with_capacity(64 * 1024, dest_file),
        WavSpec {
            channels: out_ch,
            sample_rate: if layout.sample_rate > 0 {
                layout.sample_rate
            } else {
                TARGET_SAMPLE_RATE
            },
            bits_per_sample: TARGET_BITS_PER_SAMPLE,
            sample_format: SampleFormat::Float,
        },
    )
    .map_err(|e| format!("Error creando WavWriter EDL: {e}"))?;

    let mut written_frames = 0u64;
    let ramp_frames = ((0.008 * sr).round() as u64).max(16);

    match op {
        EdlOperation::Trim {
            start_seconds,
            end_seconds,
        } => {
            let s_f = ((start_seconds.clamp(0.0, dur) * sr).round() as u64).min(total_frames - 1);
            let e_f = ((end_seconds.clamp(0.0, dur) * sr).round() as u64)
                .max(s_f + 1)
                .min(total_frames);
            let span = e_f - s_f;
            let fade = ramp_frames.min(span / 4);
            for idx in 0..span {
                let mut pair = copy_frame_pair(&layout, &mmap, s_f + idx, out_ch);
                let env = if fade > 0 && idx < fade {
                    0.5 - 0.5 * ((std::f64::consts::PI * (idx as f64)) / (fade as f64)).cos()
                } else if fade > 0 && idx >= span - fade {
                    let tail = span - 1 - idx;
                    0.5 - 0.5 * ((std::f64::consts::PI * (tail as f64)) / (fade as f64)).cos()
                } else {
                    1.0
                } as f32;
                pair[0] *= env;
                pair[1] *= env;
                write_stereo_or_mono(&mut writer, pair, out_ch)?;
                written_frames += 1;
            }
        }
        EdlOperation::MuteSelection {
            start_seconds,
            end_seconds,
        } => {
            let s_f = ((start_seconds.clamp(0.0, dur) * sr).round() as u64).min(total_frames);
            let e_f = ((end_seconds.clamp(0.0, dur) * sr).round() as u64)
                .max(s_f)
                .min(total_frames);
            let fade = ((0.015 * sr).round() as u64).min((e_f - s_f) / 2).max(1);
            for f in 0..total_frames {
                let mut pair = copy_frame_pair(&layout, &mmap, f, out_ch);
                if f >= s_f && f < e_f {
                    let gain = if f - s_f < fade {
                        let t = (f - s_f) as f64 / (fade as f64);
                        0.5 + 0.5 * (std::f64::consts::PI * t).cos()
                    } else if e_f - f <= fade {
                        let t = (e_f - f) as f64 / (fade as f64);
                        0.5 + 0.5 * (std::f64::consts::PI * t).cos()
                    } else {
                        0.0
                    } as f32;
                    pair[0] *= gain;
                    pair[1] *= gain;
                }
                write_stereo_or_mono(&mut writer, pair, out_ch)?;
                written_frames += 1;
            }
        }
        EdlOperation::FadeIn {
            start_seconds,
            end_seconds,
        } => {
            let s_f = ((start_seconds.clamp(0.0, dur) * sr).round() as u64).min(total_frames);
            let e_f = ((end_seconds.clamp(0.0, dur) * sr).round() as u64)
                .max(s_f + 1)
                .min(total_frames);
            let span = (e_f - s_f).max(1) as f64;
            for f in 0..total_frames {
                let mut pair = copy_frame_pair(&layout, &mmap, f, out_ch);
                if f < s_f {
                    pair = [0.0, 0.0];
                } else if f < e_f {
                    let t = (f - s_f) as f64 / span;
                    let g = (0.5 - 0.5 * (std::f64::consts::PI * t).cos()) as f32;
                    pair[0] *= g;
                    pair[1] *= g;
                }
                write_stereo_or_mono(&mut writer, pair, out_ch)?;
                written_frames += 1;
            }
        }
        EdlOperation::FadeOut {
            start_seconds,
            end_seconds,
        } => {
            let s_f = ((start_seconds.clamp(0.0, dur) * sr).round() as u64).min(total_frames);
            let e_f = ((end_seconds.clamp(0.0, dur) * sr).round() as u64)
                .max(s_f + 1)
                .min(total_frames);
            let span = (e_f - s_f).max(1) as f64;
            for f in 0..total_frames {
                let mut pair = copy_frame_pair(&layout, &mmap, f, out_ch);
                if f >= e_f {
                    pair = [0.0, 0.0];
                } else if f >= s_f {
                    let t = (f - s_f) as f64 / span;
                    let g = (0.5 + 0.5 * (std::f64::consts::PI * t).cos()) as f32;
                    pair[0] *= g;
                    pair[1] *= g;
                }
                write_stereo_or_mono(&mut writer, pair, out_ch)?;
                written_frames += 1;
            }
        }
        EdlOperation::TruncateSilence {
            threshold_db,
            min_silence_sec,
            keep_silence_sec,
        } => {
            let thr_lin = 10.0f32.powf((threshold_db.clamp(-80.0, -12.0) as f32) / 20.0);
            let win_frames = ((0.02 * sr).round() as u64).max(128);
            let min_sil_frames = ((min_silence_sec.clamp(0.08, 10.0) * sr).round() as u64).max(win_frames * 2);
            let keep_frames = ((keep_silence_sec.clamp(0.02, 2.0) * sr).round() as u64).min(min_sil_frames / 2);

            let num_windows = total_frames.div_ceil(win_frames) as usize;
            let mut silent_win = vec![false; num_windows];
            for w in 0..num_windows {
                let wf0 = (w as u64) * win_frames;
                let wf1 = (wf0 + win_frames).min(total_frames);
                let mut pk = 0.0f32;
                for f in wf0..wf1 {
                    let pair = copy_frame_pair(&layout, &mmap, f, out_ch);
                    pk = pk.max(pair[0].abs()).max(pair[1].abs());
                }
                silent_win[w] = pk < thr_lin;
            }

            // Build kept frame spans [f0, f1) merging short non-triggered silence cleanly.
            let mut keep_spans: Vec<(u64, u64)> = Vec::new();
            let mut w = 0usize;
            let mut span_start = 0u64;
            while w < num_windows {
                if !silent_win[w] {
                    w += 1;
                    continue;
                }
                let run_start_w = w;
                while w < num_windows && silent_win[w] {
                    w += 1;
                }
                let run_f0 = (run_start_w as u64) * win_frames;
                let run_f1 = ((w as u64) * win_frames).min(total_frames);
                if run_f1.saturating_sub(run_f0) >= min_sil_frames {
                    let half_keep = keep_frames / 2;
                    let cut_start = run_f0 + half_keep;
                    let cut_end = run_f1.saturating_sub(keep_frames - half_keep);
                    if cut_start > span_start && cut_end > cut_start {
                        keep_spans.push((span_start, cut_start));
                        span_start = cut_end;
                    }
                }
            }
            if span_start < total_frames {
                keep_spans.push((span_start, total_frames));
            }
            if keep_spans.is_empty() {
                keep_spans.push((0, total_frames));
            }

            let splice_xfade = ((0.008 * sr).round() as u64).max(16);
            for (idx_span, &(sf0, sf1)) in keep_spans.iter().enumerate() {
                let len = sf1 - sf0;
                let lead_xf = if idx_span > 0 { splice_xfade.min(len / 3) } else { 0 };
                let tail_xf = if idx_span + 1 < keep_spans.len() {
                    splice_xfade.min(len / 3)
                } else {
                    0
                };
                for off in 0..len {
                    let mut pair = copy_frame_pair(&layout, &mmap, sf0 + off, out_ch);
                    if lead_xf > 0 && off < lead_xf {
                        let g = (off as f32) / (lead_xf as f32);
                        pair[0] *= g;
                        pair[1] *= g;
                    } else if tail_xf > 0 && off >= len - tail_xf {
                        let g = ((len - 1 - off) as f32) / (tail_xf as f32);
                        pair[0] *= g;
                        pair[1] *= g;
                    }
                    write_stereo_or_mono(&mut writer, pair, out_ch)?;
                    written_frames += 1;
                }
            }
        }
    }

    writer
        .finalize()
        .map_err(|e| format!("Error cerrando WAV EDL: {e}"))?;

    if written_frames == 0 {
        let _ = std::fs::remove_file(&dest_path);
        return Err("La operación de edición no produjo audio válido.".to_string());
    }

    let removed_frames = total_frames.saturating_sub(written_frames);
    let mut clip = inspect_wav_clip(&dest_path, "edited", source_wav_path, false)?;
    clip.name = format!("{display_name} [Edit]");

    Ok(EdlApplyResult {
        clip,
        removed_seconds: (removed_frames as f64) / sr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edl_trim_and_truncate_silence_produce_valid_shorter_wavs() {
        let tmp = std::env::temp_dir().join("vs_edl_test.wav");
        {
            let spec = WavSpec {
                channels: 1,
                sample_rate: 48_000,
                bits_per_sample: 32,
                sample_format: SampleFormat::Float,
            };
            let mut w = WavWriter::create(&tmp, spec).unwrap();
            // 0.5s tone + 0.8s silence + 0.5s tone = 1.8s
            for i in 0..24_000 {
                w.write_sample((2.0 * std::f32::consts::PI * 300.0 * (i as f32) / 48_000.0).sin() * 0.4)
                    .unwrap();
            }
            for _ in 0..38_400 {
                w.write_sample(0.0).unwrap();
            }
            for i in 0..24_000 {
                w.write_sample((2.0 * std::f32::consts::PI * 300.0 * (i as f32) / 48_000.0).sin() * 0.4)
                    .unwrap();
            }
            w.finalize().unwrap();
        }

        let trimmed = apply_edl_operation(
            &tmp,
            "voice.wav",
            EdlOperation::Trim {
                start_seconds: 0.1,
                end_seconds: 0.5,
            },
        )
        .expect("trim ok");
        assert!((trimmed.clip.duration_seconds - 0.4).abs() < 0.02);

        let trunc = apply_edl_operation(
            &tmp,
            "voice.wav",
            EdlOperation::TruncateSilence {
                threshold_db: -42.0,
                min_silence_sec: 0.4,
                keep_silence_sec: 0.12,
            },
        )
        .expect("truncate ok");
        assert!(trunc.removed_seconds > 0.55);
        assert!(trunc.clip.duration_seconds < 1.3);

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(&trimmed.clip.session_wav_path);
        let _ = std::fs::remove_file(&trunc.clip.session_wav_path);
    }
}
