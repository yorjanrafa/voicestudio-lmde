use crate::commands::SpectrogramDataDto;
use memmap2::Mmap;
use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

const PEAKS_MAGIC: &[u8; 4] = b"VSPK";
const PEAKS_VERSION: u32 = 1;
const MIPMAP_BLOCKS: [usize; 3] = [64, 512, 4096];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeakSliceResponse {
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub duration_seconds: f64,
    /// Per-column `[min, max]` normalized amplitudes in `[-1.0, 1.0]`.
    pub bins: Vec<[f32; 2]>,
    pub resolution_level: usize,
}

#[derive(Debug, Clone)]
pub struct WavLayout {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub is_float: bool,
    pub data_offset: u64,
    #[allow(dead_code)]
    pub data_bytes: u64,
    pub total_frames: u64,
    pub file_size: u64,
    pub mtime_ms: u64,
}

impl WavLayout {
    pub fn duration_seconds(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.total_frames as f64 / self.sample_rate as f64
        }
    }

    /// Reads stereo/mono mixdown `[min, max]` over a contiguous frame range directly from an mmap slice.
    #[inline]
    pub fn read_frame_mono_mmap(&self, mmap: &[u8], frame_idx: u64) -> f32 {
        let ch = (self.channels as usize).max(1);
        let bytes_per_sample = ((self.bits_per_sample as usize) / 8).max(1);
        let frame_bytes = ch * bytes_per_sample;
        let byte_pos = (self.data_offset as usize).saturating_add((frame_idx as usize) * frame_bytes);
        if byte_pos + frame_bytes > mmap.len() {
            return 0.0;
        }
        let mut sum = 0.0f32;
        for c in 0..ch {
            let off = byte_pos + c * bytes_per_sample;
            let sample = if self.is_float && self.bits_per_sample == 32 {
                f32::from_le_bytes([mmap[off], mmap[off + 1], mmap[off + 2], mmap[off + 3]])
            } else if !self.is_float && self.bits_per_sample == 16 {
                let raw = i16::from_le_bytes([mmap[off], mmap[off + 1]]);
                raw as f32 / 32_768.0
            } else if !self.is_float && self.bits_per_sample == 24 {
                let b0 = mmap[off] as i32;
                let b1 = mmap[off + 1] as i32;
                let b2 = mmap[off + 2] as i8 as i32;
                let signed = (b2 << 16) | (b1 << 8) | b0;
                signed as f32 / 8_388_608.0
            } else if !self.is_float && self.bits_per_sample == 32 {
                let raw = i32::from_le_bytes([mmap[off], mmap[off + 1], mmap[off + 2], mmap[off + 3]]);
                (raw as f64 / 2_147_483_648.0) as f32
            } else {
                0.0
            };
            sum += sample;
        }
        sum / (ch as f32)
    }

    /// Reads `frame_idx` multi-channel interleaved sample `chan` (0..channels) zero-copy from mmap.
    #[inline]
    pub fn read_channel_mmap(&self, mmap: &[u8], frame_idx: u64, chan: usize) -> f32 {
        let ch = (self.channels as usize).max(1);
        let c = chan.min(ch - 1);
        let bps = ((self.bits_per_sample as usize) / 8).max(1);
        let off = (self.data_offset as usize)
            .saturating_add((frame_idx as usize) * ch * bps)
            .saturating_add(c * bps);
        if off + bps > mmap.len() {
            return 0.0;
        }
        if self.is_float && self.bits_per_sample == 32 {
            f32::from_le_bytes([mmap[off], mmap[off + 1], mmap[off + 2], mmap[off + 3]])
        } else if !self.is_float && self.bits_per_sample == 16 {
            i16::from_le_bytes([mmap[off], mmap[off + 1]]) as f32 / 32_768.0
        } else if !self.is_float && self.bits_per_sample == 24 {
            let signed = ((mmap[off + 2] as i8 as i32) << 16)
                | ((mmap[off + 1] as i32) << 8)
                | (mmap[off] as i32);
            signed as f32 / 8_388_608.0
        } else if !self.is_float && self.bits_per_sample == 32 {
            (i32::from_le_bytes([mmap[off], mmap[off + 1], mmap[off + 2], mmap[off + 3]]) as f64
                / 2_147_483_648.0) as f32
        } else {
            0.0
        }
    }
}

pub fn parse_wav_layout(path: &Path) -> Result<WavLayout, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("No se pudo abrir WAV '{}': {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("Error leyendo metadatos de '{}': {e}", path.display()))?;
    let file_size = meta.len();
    let mtime_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);

    let mut header = [0u8; 12];
    file.read_exact(&mut header)
        .map_err(|e| format!("Cabecera RIFF inválida en '{}': {e}", path.display()))?;
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return Err(format!("'{}' no es un archivo RIFF/WAVE válido.", path.display()));
    }

    let mut fmt_audio_tag: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_offset: Option<u64> = None;
    let mut data_bytes: u64 = 0;

    let mut pos = 12u64;
    while pos + 8 <= file_size {
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Seek chunk WAV falló: {e}"))?;
        let mut chunk_hdr = [0u8; 8];
        if file.read_exact(&mut chunk_hdr).is_err() {
            break;
        }
        let chunk_id = &chunk_hdr[0..4];
        let chunk_size = u32::from_le_bytes([
            chunk_hdr[4],
            chunk_hdr[5],
            chunk_hdr[6],
            chunk_hdr[7],
        ]) as u64;
        let payload_pos = pos + 8;

        if chunk_id == b"fmt " && chunk_size >= 16 {
            let mut fmt_buf = vec![0u8; chunk_size.min(64) as usize];
            file.read_exact(&mut fmt_buf)
                .map_err(|e| format!("Error leyendo chunk fmt: {e}"))?;
            let mut audio_tag = u16::from_le_bytes([fmt_buf[0], fmt_buf[1]]);
            channels = u16::from_le_bytes([fmt_buf[2], fmt_buf[3]]);
            sample_rate = u32::from_le_bytes([fmt_buf[4], fmt_buf[5], fmt_buf[6], fmt_buf[7]]);
            bits_per_sample = u16::from_le_bytes([fmt_buf[14], fmt_buf[15]]);
            // WAVE_FORMAT_EXTENSIBLE uses SubFormat GUID at bytes 24..26.
            if audio_tag == 0xFFFE && fmt_buf.len() >= 26 {
                audio_tag = u16::from_le_bytes([fmt_buf[24], fmt_buf[25]]);
            }
            fmt_audio_tag = Some(audio_tag);
        } else if chunk_id == b"data" {
            data_offset = Some(payload_pos);
            let max_avail = file_size.saturating_sub(payload_pos);
            data_bytes = chunk_size.min(max_avail);
            break;
        }

        // RIFF chunks are word-aligned (padded to even byte count).
        let padded = chunk_size + (chunk_size & 1);
        pos = payload_pos.saturating_add(padded);
    }

    let tag = fmt_audio_tag.ok_or_else(|| "WAV sin chunk 'fmt ' válido.".to_string())?;
    let data_off = data_offset.ok_or_else(|| "WAV sin chunk 'data' válido.".to_string())?;
    let is_float = match tag {
        3 => true,
        1 => false,
        other => {
            return Err(format!(
                "Formato WAV no soportado para mmap (tag={other}, bits={bits_per_sample})."
            ));
        }
    };
    if !((is_float && bits_per_sample == 32)
        || (!is_float && matches!(bits_per_sample, 16 | 24 | 32)))
    {
        return Err(format!(
            "Profundidad de bits no soportada en mmap: {bits_per_sample}-bit (float={is_float})."
        ));
    }

    let frame_bytes = (channels as u64).max(1) * ((bits_per_sample as u64) / 8).max(1);
    let total_frames = if frame_bytes > 0 {
        data_bytes / frame_bytes
    } else {
        0
    };

    Ok(WavLayout {
        sample_rate,
        channels,
        bits_per_sample,
        is_float,
        data_offset: data_off,
        data_bytes,
        total_frames,
        file_size,
        mtime_ms,
    })
}

pub fn peaks_cache_path(wav_path: &Path) -> PathBuf {
    let mut os = wav_path.as_os_str().to_os_string();
    os.push(".peaks");
    PathBuf::from(os)
}

struct PeaksCache {
    total_frames: u64,
    sample_rate: u32,
    levels: [Vec<[f32; 2]>; 3],
}

fn try_read_peaks_cache(cache_path: &Path, layout: &WavLayout) -> Option<PeaksCache> {
    let f = File::open(cache_path).ok()?;
    let mut r = BufReader::new(f);
    let mut hdr = [0u8; 46];
    r.read_exact(&mut hdr).ok()?;
    if &hdr[0..4] != PEAKS_MAGIC {
        return None;
    }
    let ver = u32::from_le_bytes(hdr[4..8].try_into().ok()?);
    let size = u64::from_le_bytes(hdr[8..16].try_into().ok()?);
    let mtime = u64::from_le_bytes(hdr[16..24].try_into().ok()?);
    let sr = u32::from_le_bytes(hdr[24..28].try_into().ok()?);
    let ch = u16::from_le_bytes(hdr[28..30].try_into().ok()?);
    let total_frames = u64::from_le_bytes(hdr[30..38].try_into().ok()?);
    let l0_len = u32::from_le_bytes(hdr[38..42].try_into().ok()?) as usize;
    let l1_len = u32::from_le_bytes(hdr[42..46].try_into().ok()?) as usize;

    let mut l2_buf = [0u8; 4];
    r.read_exact(&mut l2_buf).ok()?;
    let l2_len = u32::from_le_bytes(l2_buf) as usize;

    if ver != PEAKS_VERSION
        || size != layout.file_size
        || mtime != layout.mtime_ms
        || sr != layout.sample_rate
        || ch != layout.channels
        || total_frames != layout.total_frames
    {
        return None;
    }

    let read_level = |r: &mut BufReader<File>, len: usize| -> Option<Vec<[f32; 2]>> {
        let mut out = Vec::with_capacity(len);
        let mut pair = [0u8; 8];
        for _ in 0..len {
            r.read_exact(&mut pair).ok()?;
            out.push([
                f32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]),
                f32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]),
            ]);
        }
        Some(out)
    };

    let l0 = read_level(&mut r, l0_len)?;
    let l1 = read_level(&mut r, l1_len)?;
    let l2 = read_level(&mut r, l2_len)?;
    Some(PeaksCache {
        total_frames,
        sample_rate: sr,
        levels: [l0, l1, l2],
    })
}

fn build_and_write_peaks_cache(
    wav_path: &Path,
    cache_path: &Path,
    layout: &WavLayout,
    mmap: &[u8],
) -> Result<PeaksCache, String> {
    let total = layout.total_frames as usize;
    let b0 = MIPMAP_BLOCKS[0];
    let b1 = MIPMAP_BLOCKS[1];
    let b2 = MIPMAP_BLOCKS[2];

    let mut l0 = Vec::with_capacity(total.div_ceil(b0));
    let mut l1 = Vec::with_capacity(total.div_ceil(b1));
    let mut l2 = Vec::with_capacity(total.div_ceil(b2));

    let mut cur0 = [f32::INFINITY, f32::NEG_INFINITY];
    let mut cur1 = [f32::INFINITY, f32::NEG_INFINITY];
    let mut cur2 = [f32::INFINITY, f32::NEG_INFINITY];

    for idx in 0..total {
        let s = layout.read_frame_mono_mmap(mmap, idx as u64);
        cur0[0] = cur0[0].min(s);
        cur0[1] = cur0[1].max(s);
        cur1[0] = cur1[0].min(s);
        cur1[1] = cur1[1].max(s);
        cur2[0] = cur2[0].min(s);
        cur2[1] = cur2[1].max(s);

        if (idx + 1) % b0 == 0 {
            l0.push(cur0);
            cur0 = [f32::INFINITY, f32::NEG_INFINITY];
        }
        if (idx + 1) % b1 == 0 {
            l1.push(cur1);
            cur1 = [f32::INFINITY, f32::NEG_INFINITY];
        }
        if (idx + 1) % b2 == 0 {
            l2.push(cur2);
            cur2 = [f32::INFINITY, f32::NEG_INFINITY];
        }
    }

    if total % b0 != 0 && cur0[0].is_finite() {
        l0.push(cur0);
    }
    if total % b1 != 0 && cur1[0].is_finite() {
        l1.push(cur1);
    }
    if total % b2 != 0 && cur2[0].is_finite() {
        l2.push(cur2);
    }

    if let Ok(file) = File::create(cache_path) {
        let mut w = BufWriter::new(file);
        let _ = w.write_all(PEAKS_MAGIC);
        let _ = w.write_all(&PEAKS_VERSION.to_le_bytes());
        let _ = w.write_all(&layout.file_size.to_le_bytes());
        let _ = w.write_all(&layout.mtime_ms.to_le_bytes());
        let _ = w.write_all(&layout.sample_rate.to_le_bytes());
        let _ = w.write_all(&layout.channels.to_le_bytes());
        let _ = w.write_all(&layout.total_frames.to_le_bytes());
        let _ = w.write_all(&(l0.len() as u32).to_le_bytes());
        let _ = w.write_all(&(l1.len() as u32).to_le_bytes());
        let _ = w.write_all(&(l2.len() as u32).to_le_bytes());
        for level in [&l0, &l1, &l2] {
            for [mn, mx] in level {
                let _ = w.write_all(&mn.to_le_bytes());
                let _ = w.write_all(&mx.to_le_bytes());
            }
        }
        let _ = w.flush();
    } else {
        eprintln!(
            "[peaks] Aviso: no se pudo guardar caché '{}'",
            wav_path.display()
        );
    }

    Ok(PeaksCache {
        total_frames: layout.total_frames,
        sample_rate: layout.sample_rate,
        levels: [l0, l1, l2],
    })
}

pub fn query_waveform_peaks(
    wav_path: &Path,
    start_sec: Option<f64>,
    end_sec: Option<f64>,
    width: usize,
) -> Result<PeakSliceResponse, String> {
    let layout = parse_wav_layout(wav_path)?;
    let dur = layout.duration_seconds().max(1e-6);
    let s_sec = start_sec.unwrap_or(0.0).clamp(0.0, dur);
    let e_sec = end_sec.unwrap_or(dur).clamp((s_sec + 0.001).min(dur), dur);
    let target_bins = width.clamp(16, 4096);

    let start_frame = ((s_sec * layout.sample_rate as f64).floor() as u64).min(layout.total_frames);
    let end_frame = ((e_sec * layout.sample_rate as f64).ceil() as u64)
        .max(start_frame + 1)
        .min(layout.total_frames);
    let span_frames = end_frame.saturating_sub(start_frame).max(1);
    let frames_per_pixel = (span_frames as f64) / (target_bins as f64);

    let file = File::open(wav_path)
        .map_err(|e| format!("Error abriendo '{}' para mmap peaks: {e}", wav_path.display()))?;
    // SAFETY: Session WAV files are immutable once finalized on disk.
    let mmap = unsafe {
        Mmap::map(&file)
            .map_err(|e| format!("Error mmap en '{}': {e}", wav_path.display()))?
    };

    // High zoom (< 48 frames per bin): read exact sample extremes directly from virtual memory.
    if frames_per_pixel < 48.0 {
        let mut bins = Vec::with_capacity(target_bins);
        for col in 0..target_bins {
            let f0 = start_frame + ((col as u64 * span_frames) / target_bins as u64);
            let f1 = (start_frame + (((col + 1) as u64 * span_frames) / target_bins as u64))
                .max(f0 + 1)
                .min(end_frame);
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for f in f0..f1 {
                let s = layout.read_frame_mono_mmap(&mmap, f);
                mn = mn.min(s);
                mx = mx.max(s);
            }
            if !mn.is_finite() {
                bins.push([0.0, 0.0]);
            } else {
                bins.push([mn, mx]);
            }
        }
        return Ok(PeakSliceResponse {
            start_seconds: s_sec,
            end_seconds: e_sec,
            duration_seconds: dur,
            bins,
            resolution_level: 0,
        });
    }

    let cache_path = peaks_cache_path(wav_path);
    let cache = match try_read_peaks_cache(&cache_path, &layout) {
        Some(c) => c,
        None => build_and_write_peaks_cache(wav_path, &cache_path, &layout, &mmap)?,
    };

    let level_idx = if frames_per_pixel >= (MIPMAP_BLOCKS[2] as f64) * 1.25 {
        2
    } else if frames_per_pixel >= (MIPMAP_BLOCKS[1] as f64) * 1.25 {
        1
    } else {
        0
    };

    let block_size = MIPMAP_BLOCKS[level_idx] as u64;
    let level_vec = &cache.levels[level_idx];
    let mut bins = Vec::with_capacity(target_bins);

    for col in 0..target_bins {
        let f0 = start_frame + ((col as u64 * span_frames) / target_bins as u64);
        let f1 = (start_frame + (((col + 1) as u64 * span_frames) / target_bins as u64))
            .max(f0 + 1)
            .min(end_frame);
        let b0 = (f0 / block_size) as usize;
        let b1 = ((f1 - 1) / block_size) as usize;
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        if !level_vec.is_empty() {
            for idx in b0.min(level_vec.len() - 1)..=b1.min(level_vec.len() - 1) {
                mn = mn.min(level_vec[idx][0]);
                mx = mx.max(level_vec[idx][1]);
            }
        }
        if !mn.is_finite() {
            bins.push([0.0, 0.0]);
        } else {
            bins.push([mn, mx]);
        }
    }

    let _ = (cache.total_frames, cache.sample_rate);
    Ok(PeakSliceResponse {
        start_seconds: s_sec,
        end_seconds: e_sec,
        duration_seconds: dur,
        bins,
        resolution_level: level_idx + 1,
    })
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = if chunk.len() > 1 { chunk[1] as usize } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as usize } else { 0 };
        out.push(TABLE[(b0 >> 2) & 0x3F] as char);
        out.push(TABLE[((b0 & 0x03) << 4) | ((b1 >> 4) & 0x0F)] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((b1 & 0x0F) << 2) | ((b2 >> 6) & 0x03)] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[b2 & 0x3F] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn compute_column_log_bins(
    mmap: &[u8],
    layout: &WavLayout,
    start_frame: u64,
    span_frames: u64,
    width: usize,
    height: usize,
    min_freq_hz: f64,
    max_freq_hz: f64,
    fft_size: usize,
) -> Vec<f32> {
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let hann: Vec<f32> = (0..fft_size)
        .map(|i| {
            let phase = 2.0 * std::f32::consts::PI * (i as f32) / ((fft_size - 1) as f32);
            0.5 - 0.5 * phase.cos()
        })
        .collect();
    let win_norm = hann.iter().sum::<f32>().max(1.0);
    let nyquist = (layout.sample_rate as f64) * 0.5;
    let hi_hz = max_freq_hz.min(nyquist).max(min_freq_hz + 100.0);
    let num_fft_bins = fft_size / 2 + 1;

    // Precompute frequency bin ranges for each output row (row 0 = min_freq_hz at bottom; canvas flips vertically).
    let mut row_bin_ranges = Vec::with_capacity(height);
    for row in 0..height {
        let t0 = (row as f64) / (height as f64);
        let t1 = ((row + 1) as f64) / (height as f64);
        let f0 = min_freq_hz * (hi_hz / min_freq_hz).powf(t0);
        let f1 = min_freq_hz * (hi_hz / min_freq_hz).powf(t1);
        let k0 = ((f0 / layout.sample_rate as f64) * fft_size as f64).floor() as usize;
        let k1 = (((f1 / layout.sample_rate as f64) * fft_size as f64).ceil() as usize)
            .max(k0 + 1)
            .min(num_fft_bins - 1);
        row_bin_ranges.push((k0.min(num_fft_bins - 1), k1.max(k0 + 1).min(num_fft_bins)));
    }

    let mut spectrum_db = vec![-96.0f32; height * width];
    let mut buf = vec![Complex32::new(0.0, 0.0); fft_size];

    for col in 0..width {
        let center_frame =
            start_frame + (((col as f64 + 0.5) / width as f64) * span_frames as f64) as u64;
        let half = (fft_size / 2) as u64;
        let base_frame = center_frame.saturating_sub(half);

        for i in 0..fft_size {
            let f_idx = (base_frame + i as u64).min(layout.total_frames.saturating_sub(1));
            let s = layout.read_frame_mono_mmap(mmap, f_idx) * hann[i];
            buf[i] = Complex32::new(s, 0.0);
        }
        fft.process(&mut buf);

        for (row, &(k0, k1)) in row_bin_ranges.iter().enumerate() {
            let mut max_mag = 0.0f32;
            for k in k0..k1 {
                let mag = (buf[k].norm() * 2.0) / win_norm;
                if mag > max_mag {
                    max_mag = mag;
                }
            }
            let db = if max_mag <= 1e-5 {
                -96.0
            } else {
                (20.0 * max_mag.log10()).clamp(-96.0, 0.0)
            };
            spectrum_db[row * width + col] = db;
        }
    }

    spectrum_db
}

/// Pure-Rust streaming mmap STFT spectrogram (plus optional `B - A` spectral difference mode).
pub fn compute_rust_spectrogram(
    input_path: &Path,
    diff_compare_path: Option<&Path>,
    start_seconds: Option<f64>,
    end_seconds: Option<f64>,
    width: usize,
    height: usize,
) -> Result<SpectrogramDataDto, String> {
    let layout = parse_wav_layout(input_path)?;
    let dur = layout.duration_seconds().max(0.05);
    let s_sec = start_seconds.unwrap_or(0.0).clamp(0.0, dur);
    let e_sec = end_seconds.unwrap_or(dur).clamp((s_sec + 0.02).min(dur), dur);

    let start_frame = ((s_sec * layout.sample_rate as f64).floor() as u64).min(layout.total_frames);
    let end_frame = ((e_sec * layout.sample_rate as f64).ceil() as u64)
        .max(start_frame + 1)
        .min(layout.total_frames);
    let span_frames = end_frame.saturating_sub(start_frame).max(1);

    let w = width.clamp(32, 1024);
    let h = height.clamp(24, 256);
    let fft_size = 2048usize;
    let min_freq_hz = 30.0f64;
    let max_freq_hz = 18_000.0f64.min(layout.sample_rate as f64 * 0.5);

    let file_a = File::open(input_path)
        .map_err(|e| format!("No se pudo abrir '{}': {e}", input_path.display()))?;
    let mmap_a = unsafe { Mmap::map(&file_a).map_err(|e| format!("Error mmap: {e}"))? };

    let mut db_grid = compute_column_log_bins(
        &mmap_a,
        &layout,
        start_frame,
        span_frames,
        w,
        h,
        min_freq_hz,
        max_freq_hz,
        fft_size,
    );

    let mut min_db = -90.0f64;
    let max_db = -3.0f64;

    if let Some(cmp_path) = diff_compare_path {
        if cmp_path.is_file() {
            if let Ok(layout_b) = parse_wav_layout(cmp_path) {
                let file_b = File::open(cmp_path)
                    .map_err(|e| format!("No se pudo abrir '{}': {e}", cmp_path.display()))?;
                let mmap_b =
                    unsafe { Mmap::map(&file_b).map_err(|e| format!("Error mmap B: {e}"))? };
                let s_b = ((s_sec * layout_b.sample_rate as f64).floor() as u64)
                    .min(layout_b.total_frames);
                let e_b = ((e_sec * layout_b.sample_rate as f64).ceil() as u64)
                    .max(s_b + 1)
                    .min(layout_b.total_frames);
                let span_b = e_b.saturating_sub(s_b).max(1);
                let db_other = compute_column_log_bins(
                    &mmap_b,
                    &layout_b,
                    s_b,
                    span_b,
                    w,
                    h,
                    min_freq_hz,
                    max_freq_hz,
                    fft_size,
                );
                // Show removed noise/artifact energy or reconstructed harmonic delta mapped into [min_db, max_db].
                for (dst, &other) in db_grid.iter_mut().zip(db_other.iter()) {
                    let delta = (*dst - other).abs();
                    *dst = (min_db as f32) + (delta * 2.1).clamp(0.0, (max_db - min_db) as f32);
                }
                min_db = -90.0;
            }
        }
    }

    let mut u8_bins = vec![0u8; db_grid.len()];
    let range = (max_db - min_db).max(1.0) as f32;
    for (dst, &db) in u8_bins.iter_mut().zip(db_grid.iter()) {
        let norm = ((db - min_db as f32) / range).clamp(0.0, 1.0);
        *dst = (norm * 255.0).round() as u8;
    }

    Ok(SpectrogramDataDto {
        width: w as u32,
        height: h as u32,
        min_freq_hz,
        max_freq_hz,
        min_db,
        max_db,
        start_seconds: s_sec,
        end_seconds: e_sec,
        duration_seconds: dur,
        freq_ticks_hz: vec![60.0, 150.0, 350.0, 1000.0, 3000.0, 8000.0, 16000.0],
        bins_b64: encode_base64(&u8_bins),
    })
}
