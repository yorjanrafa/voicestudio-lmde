use super::{
    ensure_session_dir, inspect_wav_clip, now_epoch_ms, AudioClipInfo, TARGET_BITS_PER_SAMPLE,
    TARGET_SAMPLE_RATE,
};
use audioadapter_buffers::direct::InterleavedSlice;
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use rubato::{
    Async, FixedAsync, Indexing, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::process::Command;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

const SUPPORTED_EXTENSIONS: &[&str] = &[
    "wav", "mp3", "m4a", "flac", "ogg", "aac", "mp4", "mkv", "mov", "webm", "opus", "aiff",
];
const RESAMPLE_CHUNK_FRAMES: usize = 1024;

pub fn is_supported_audio_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            let lower = ext.to_ascii_lowercase();
            SUPPORTED_EXTENSIONS.contains(&lower.as_str())
        })
        .unwrap_or(false)
}

fn sanitize_stem(path: &Path) -> String {
    let raw = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("clip");
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        "clip".to_string()
    } else {
        trimmed.chars().take(48).collect()
    }
}

fn is_target_48k_f32_wav(path: &Path) -> bool {
    let Ok(reader) = WavReader::open(path) else {
        return false;
    };
    let spec = reader.spec();
    spec.sample_rate == TARGET_SAMPLE_RATE
        && spec.bits_per_sample == TARGET_BITS_PER_SAMPLE
        && spec.sample_format == SampleFormat::Float
        && (spec.channels == 1 || spec.channels == 2)
}

fn downmix_interleaved_to_target(
    src: &[f32],
    src_ch: usize,
    dst_ch: usize,
    out: &mut Vec<f32>,
) {
    out.clear();
    if src_ch == 0 || dst_ch == 0 {
        return;
    }
    if src_ch == dst_ch {
        out.extend_from_slice(src);
        return;
    }
    let frames = src.len() / src_ch;
    out.reserve(frames * dst_ch);
    for f in 0..frames {
        let base = f * src_ch;
        if dst_ch == 1 {
            let sum: f32 = src[base..base + src_ch].iter().copied().sum();
            out.push(sum / (src_ch as f32));
        } else if src_ch == 1 {
            let v = src[base];
            out.push(v);
            out.push(v);
        } else {
            let mut l = src[base];
            let mut r = src[base + 1];
            if src_ch > 2 {
                // Fold center/surround excess gently into L/R without clipping headroom.
                let mut extra = 0.0f32;
                for c in 2..src_ch {
                    extra += src[base + c];
                }
                let center_blend = 0.7071 * extra / ((src_ch - 2) as f32);
                l = (l + center_blend).clamp(-1.0, 1.0);
                r = (r + center_blend).clamp(-1.0, 1.0);
            }
            out.push(l);
            out.push(r);
        }
    }
}

struct StreamingWavResampler {
    writer: WavWriter<BufWriter<File>>,
    resampler: Option<Async<f32>>,
    src_sr: u32,
    channels: usize,
    total_in_frames: u64,
    frames_to_drop: usize,
    written_frames: u64,
    in_buf: Vec<f32>,
    out_scratch: Vec<f32>,
}

impl StreamingWavResampler {
    fn new(dest_wav: &Path, src_sr: u32, channels: u16) -> Result<Self, String> {
        let ch = channels as usize;
        if src_sr == 0 || ch == 0 {
            return Err(format!(
                "Parámetros de audio inválidos: {src_sr} Hz, {channels} canales."
            ));
        }

        let file = File::create(dest_wav).map_err(|e| {
            format!(
                "No se pudo crear el archivo de destino '{}': {e}",
                dest_wav.display()
            )
        })?;
        let writer = WavWriter::new(
            BufWriter::new(file),
            WavSpec {
                channels,
                sample_rate: TARGET_SAMPLE_RATE,
                bits_per_sample: TARGET_BITS_PER_SAMPLE,
                sample_format: SampleFormat::Float,
            },
        )
        .map_err(|e| format!("Error inicializando WavWriter: {e}"))?;

        let (resampler, frames_to_drop, out_scratch) = if src_sr == TARGET_SAMPLE_RATE {
            (None, 0, Vec::new())
        } else {
            let params = SincInterpolationParameters::new(128, WindowFunction::BlackmanHarris2)
                .f_cutoff(0.945)
                .oversampling_factor(256)
                .interpolation(SincInterpolationType::Cubic);
            let ratio = TARGET_SAMPLE_RATE as f64 / src_sr as f64;
            let r = Async::<f32>::new_sinc(
                ratio,
                1.1,
                &params,
                RESAMPLE_CHUNK_FRAMES,
                ch,
                FixedAsync::Input,
            )
            .map_err(|e| format!("No se pudo inicializar rubato ({src_sr} -> 48000): {e}"))?;
            let delay = r.output_delay();
            let out_max = r.output_frames_max().max(RESAMPLE_CHUNK_FRAMES * 4);
            (Some(r), delay, vec![0.0f32; out_max * ch])
        };

        Ok(Self {
            writer,
            resampler,
            src_sr,
            channels: ch,
            total_in_frames: 0,
            frames_to_drop,
            written_frames: 0,
            in_buf: Vec::with_capacity(RESAMPLE_CHUNK_FRAMES * ch * 2),
            out_scratch,
        })
    }

    fn emit_output_frames(&mut self, n_frames: usize, max_total_frames: Option<u64>) -> Result<(), String> {
        let mut start_frame = 0usize;
        if self.frames_to_drop > 0 {
            if n_frames <= self.frames_to_drop {
                self.frames_to_drop -= n_frames;
                return Ok(());
            }
            start_frame = self.frames_to_drop;
            self.frames_to_drop = 0;
        }

        let mut emit_frames = n_frames - start_frame;
        if let Some(limit) = max_total_frames {
            let remaining = limit.saturating_sub(self.written_frames);
            emit_frames = emit_frames.min(remaining as usize);
        }

        if emit_frames == 0 {
            return Ok(());
        }

        let start_idx = start_frame * self.channels;
        let end_idx = (start_frame + emit_frames) * self.channels;
        for &s in &self.out_scratch[start_idx..end_idx] {
            self.writer
                .write_sample(s)
                .map_err(|e| format!("Error escribiendo muestras WAV: {e}"))?;
        }
        self.written_frames += emit_frames as u64;
        Ok(())
    }

    fn push_interleaved(&mut self, samples: &[f32]) -> Result<(), String> {
        if samples.is_empty() {
            return Ok(());
        }
        let ch = self.channels;
        self.total_in_frames += (samples.len() / ch) as u64;

        let Some(mut resampler) = self.resampler.take() else {
            for &s in samples {
                self.writer
                    .write_sample(s)
                    .map_err(|e| format!("Error escribiendo muestras WAV: {e}"))?;
            }
            self.written_frames += (samples.len() / ch) as u64;
            return Ok(());
        };

        self.in_buf.extend_from_slice(samples);
        let loop_res = (|| -> Result<(), String> {
            loop {
                let needed = resampler.input_frames_next();
                let avail_frames = self.in_buf.len() / ch;
                if avail_frames < needed {
                    break;
                }
                let in_slice = &self.in_buf[..needed * ch];
                let in_adapter = InterleavedSlice::new(in_slice, ch, needed)
                    .map_err(|e| format!("Adapter entrada rubato inválido: {e}"))?;
                let out_cap = self.out_scratch.len() / ch;
                let mut out_adapter = InterleavedSlice::new_mut(&mut self.out_scratch, ch, out_cap)
                    .map_err(|e| format!("Adapter salida rubato inválido: {e}"))?;

                let (nbr_in, nbr_out) = resampler
                    .process_into_buffer(&in_adapter, &mut out_adapter, None)
                    .map_err(|e| format!("Error resampleando bloque de audio: {e}"))?;
                self.in_buf.drain(..nbr_in * ch);
                self.emit_output_frames(nbr_out, None)?;
            }
            Ok(())
        })();
        self.resampler = Some(resampler);
        loop_res
    }

    fn finish(mut self) -> Result<u64, String> {
        let expected_out_frames = if self.src_sr == TARGET_SAMPLE_RATE {
            self.total_in_frames
        } else {
            ((self.total_in_frames as f64) * (TARGET_SAMPLE_RATE as f64) / (self.src_sr as f64))
                .round() as u64
        };

        if let Some(mut resampler) = self.resampler.take() {
            let ch = self.channels;
            let needed = resampler.input_frames_next();
            let rem_frames = self.in_buf.len() / ch;

            if rem_frames > 0 {
                self.in_buf.resize(needed * ch, 0.0);
                let indexing = Indexing {
                    input_offset: 0,
                    output_offset: 0,
                    partial_len: Some(rem_frames),
                    #[allow(unreachable_patterns)]
                    active_channels_mask: None,
                };
                let in_adapter = InterleavedSlice::new(&self.in_buf[..needed * ch], ch, needed)
                    .map_err(|e| format!("Adapter cola rubato inválido: {e}"))?;
                let out_cap = self.out_scratch.len() / ch;
                let mut out_adapter = InterleavedSlice::new_mut(&mut self.out_scratch, ch, out_cap)
                    .map_err(|e| format!("Adapter salida rubato inválido: {e}"))?;
                let (_nbr_in, nbr_out) = resampler
                    .process_into_buffer(&in_adapter, &mut out_adapter, Some(&indexing))
                    .map_err(|e| format!("Error finalizando resampleo parcial: {e}"))?;
                self.emit_output_frames(nbr_out, Some(expected_out_frames))?;
            }

            let zeros = vec![0.0f32; needed.max(RESAMPLE_CHUNK_FRAMES) * ch];
            while self.written_frames < expected_out_frames {
                let chunk_in = resampler.input_frames_next();
                let in_adapter = InterleavedSlice::new(&zeros[..chunk_in * ch], ch, chunk_in)
                    .map_err(|e| format!("Adapter flush rubato inválido: {e}"))?;
                let out_cap = self.out_scratch.len() / ch;
                let mut out_adapter = InterleavedSlice::new_mut(&mut self.out_scratch, ch, out_cap)
                    .map_err(|e| format!("Adapter salida flush rubato inválido: {e}"))?;
                let (_nbr_in, nbr_out) = resampler
                    .process_into_buffer(&in_adapter, &mut out_adapter, None)
                    .map_err(|e| format!("Error vaciando retardo de rubato: {e}"))?;
                if nbr_out == 0 {
                    break;
                }
                self.emit_output_frames(nbr_out, Some(expected_out_frames))?;
            }
        }

        let total = self.written_frames;
        self.writer
            .finalize()
            .map_err(|e| format!("Error cerrando cabecera WAV: {e}"))?;
        Ok(total)
    }
}

fn decode_with_symphonia(source_path: &Path, dest_wav: &Path) -> Result<bool, String> {
    let file = File::open(source_path)
        .map_err(|e| format!("No se pudo abrir '{}': {e}", source_path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = source_path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = match symphonia::default::get_probe().format(
        &hint,
        mss,
        &FormatOptions {
            enable_gapless: true,
            ..Default::default()
        },
        &MetadataOptions::default(),
    ) {
        Ok(p) => p,
        Err(SymphoniaError::Unsupported(_)) => return Ok(false),
        Err(e) => return Err(format!("Error leyendo contenedor con Symphonia: {e}")),
    };

    let mut format = probed.format;
    let Some(track) = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
    else {
        return Ok(false);
    };

    let track_id = track.id;
    let src_sr = track.codec_params.sample_rate.unwrap_or(TARGET_SAMPLE_RATE);
    let src_ch = track
        .codec_params
        .channels
        .map(|c| c.count())
        .unwrap_or(1)
        .max(1);
    let dst_ch: u16 = if src_ch == 1 { 1 } else { 2 };

    let mut decoder = match symphonia::default::get_codecs().make(
        &track.codec_params,
        &DecoderOptions::default(),
    ) {
        Ok(d) => d,
        Err(SymphoniaError::Unsupported(_)) => return Ok(false),
        Err(e) => return Err(format!("No se pudo crear decodificador Symphonia: {e}")),
    };

    let mut streamer = StreamingWavResampler::new(dest_wav, src_sr, dst_ch)?;
    let mut sample_buf: Option<SampleBuffer<f32>> = None;
    let mut mixed_buf = Vec::<f32>::new();

    loop {
        let packet = match format.next_packet() {
            Ok(pkt) => pkt,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(format!("Error leyendo paquete Symphonia: {e}")),
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                if decoded.frames() == 0 {
                    continue;
                }
                let spec = *decoded.spec();
                let detected_src_ch = spec.channels.count().max(1);
                let needed_cap = decoded.capacity() as u64;
                let buf = match sample_buf {
                    Some(ref mut b) if b.capacity() as u64 >= needed_cap => b,
                    _ => {
                        sample_buf = Some(SampleBuffer::<f32>::new(needed_cap, spec));
                        sample_buf.as_mut().unwrap()
                    }
                };
                buf.copy_interleaved_ref(decoded);
                downmix_interleaved_to_target(
                    buf.samples(),
                    detected_src_ch,
                    dst_ch as usize,
                    &mut mixed_buf,
                );
                streamer.push_interleaved(&mixed_buf)?;
            }
            Err(SymphoniaError::DecodeError(_)) => {
                // Non-fatal corrupted packet frame: continue decoding stream.
                continue;
            }
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => return Err(format!("Error decodificando paquete Symphonia: {e}")),
        }
    }

    let written = streamer.finish()?;
    if written == 0 {
        return Ok(false);
    }
    Ok(true)
}

fn resample_wav_with_hound_blocking(source_path: &Path, dest_wav: &Path) -> Result<(), String> {
    let mut reader = WavReader::open(source_path)
        .map_err(|e| format!("No se pudo abrir WAV '{}': {e}", source_path.display()))?;
    let spec = reader.spec();
    let dst_ch = if spec.channels <= 1 { 1 } else { 2 };
    let mut streamer = StreamingWavResampler::new(dest_wav, spec.sample_rate, dst_ch)?;

    const BLOCK_SAMPLES: usize = 4096;
    let mut raw_buf = Vec::<f32>::with_capacity(BLOCK_SAMPLES);
    let mut mixed_buf = Vec::<f32>::new();

    match spec.sample_format {
        SampleFormat::Float => {
            for s in reader.samples::<f32>() {
                let val = s.map_err(|e| format!("Error leyendo muestras f32 WAV: {e}"))?;
                raw_buf.push(val);
                if raw_buf.len() >= BLOCK_SAMPLES * (spec.channels as usize) {
                    downmix_interleaved_to_target(
                        &raw_buf,
                        spec.channels as usize,
                        dst_ch as usize,
                        &mut mixed_buf,
                    );
                    streamer.push_interleaved(&mixed_buf)?;
                    raw_buf.clear();
                }
            }
        }
        SampleFormat::Int => {
            let max_val = ((1i64 << (spec.bits_per_sample.saturating_sub(1))) as f32).max(1.0);
            for s in reader.samples::<i32>() {
                let val = s.map_err(|e| format!("Error leyendo muestras PCM WAV: {e}"))?;
                raw_buf.push((val as f32) / max_val);
                if raw_buf.len() >= BLOCK_SAMPLES * (spec.channels as usize) {
                    downmix_interleaved_to_target(
                        &raw_buf,
                        spec.channels as usize,
                        dst_ch as usize,
                        &mut mixed_buf,
                    );
                    streamer.push_interleaved(&mixed_buf)?;
                    raw_buf.clear();
                }
            }
        }
    }

    if !raw_buf.is_empty() {
        downmix_interleaved_to_target(
            &raw_buf,
            spec.channels as usize,
            dst_ch as usize,
            &mut mixed_buf,
        );
        streamer.push_interleaved(&mixed_buf)?;
    }

    streamer.finish()?;
    Ok(())
}

fn fallback_ffmpeg_normalize_blocking(source_path: &Path, dest_wav: &Path) -> Result<(), String> {
    let output = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &source_path.to_string_lossy(),
            "-vn",
            "-ar",
            &TARGET_SAMPLE_RATE.to_string(),
            "-acodec",
            "pcm_f32le",
            "-f",
            "wav",
            &dest_wav.to_string_lossy(),
        ])
        .output()
        .map_err(|e| format!("No se pudo decodificar nativamente y falta 'ffmpeg': {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "FFmpeg falló normalizando '{}': {}",
            source_path.display(),
            stderr.trim()
        ));
    }

    if !dest_wav.is_file() {
        return Err(format!(
            "FFmpeg no generó el archivo de salida esperado '{}'.",
            dest_wav.display()
        ));
    }

    Ok(())
}

pub fn normalize_to_48k_f32_wav_blocking(
    source_path: &Path,
    dest_wav: &Path,
) -> Result<(), String> {
    if source_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
    {
        if resample_wav_with_hound_blocking(source_path, dest_wav).is_ok() {
            return Ok(());
        }
    }

    if decode_with_symphonia(source_path, dest_wav).unwrap_or(false) {
        return Ok(());
    }

    fallback_ffmpeg_normalize_blocking(source_path, dest_wav)
}

pub async fn import_audio_file(source: &Path) -> Result<AudioClipInfo, String> {
    let source_path = source.to_path_buf();
    if !source_path.is_file() {
        return Err(format!(
            "El archivo seleccionado no existe: '{}'",
            source_path.display()
        ));
    }

    if !is_supported_audio_file(&source_path) {
        let ext = source_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("(sin extensión)");
        return Err(format!(
            "Formato '.{ext}' no soportado. Usa .wav, .mp3, .m4a, .flac, .ogg, .aac, .mp4, .mkv, .mov o .webm."
        ));
    }

    let session_dir = ensure_session_dir()?;
    let created_ms = now_epoch_ms();
    let stem = sanitize_stem(&source_path);
    let dest_wav = session_dir.join(format!("import_{created_ms}_{stem}.wav"));

    let ext = source_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let source_clone = source_path.clone();
    let dest_clone = dest_wav.clone();

    let normalized_by_ffmpeg = tokio::task::spawn_blocking(move || -> Result<bool, String> {
        if ext == "wav" && is_target_48k_f32_wav(&source_clone) {
            std::fs::copy(&source_clone, &dest_clone).map_err(|e| {
                format!(
                    "No se pudo copiar WAV 48 kHz nativo a sesión '{}': {e}",
                    dest_clone.display()
                )
            })?;
            return Ok(false);
        }

        if decode_with_symphonia(&source_clone, &dest_clone).unwrap_or(false) {
            return Ok(false);
        }

        let _ = std::fs::remove_file(&dest_clone);
        fallback_ffmpeg_normalize_blocking(&source_clone, &dest_clone)?;
        Ok(true)
    })
    .await
    .map_err(|e| format!("La tarea de decodificación falló: {e}"))??;

    inspect_wav_clip(&dest_wav, "imported", &source_path, normalized_by_ffmpeg)
}
