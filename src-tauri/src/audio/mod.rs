pub mod capture;
pub mod devices;
pub mod dsp_rt;
pub mod edl;
pub mod import;
pub mod peaks;
pub mod playback;

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const TARGET_SAMPLE_RATE: u32 = 48_000;
pub const TARGET_BITS_PER_SAMPLE: u16 = 32;

pub fn session_dir_path() -> PathBuf {
    if let Some(override_dir) = std::env::var_os("VOICESTUDIO_SESSION_DIR") {
        if !override_dir.is_empty() {
            return PathBuf::from(override_dir);
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("voicestudio").join("sessions");
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".cache")
                .join("voicestudio")
                .join("sessions");
        }
    }
    std::env::temp_dir().join("voicestudio_session")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioClipInfo {
    pub id: String,
    pub name: String,
    pub source_path: String,
    pub session_wav_path: String,
    pub origin: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub sample_format: String,
    pub duration_seconds: f64,
    pub file_size_bytes: u64,
    pub normalized_by_ffmpeg: bool,
    pub created_at_ms: u64,
}

pub fn ensure_session_dir() -> Result<PathBuf, String> {
    let dir = session_dir_path();
    std::fs::create_dir_all(&dir).map_err(|e| {
        format!(
            "No se pudo crear el directorio de sesión '{}': {e}",
            dir.display()
        )
    })?;
    Ok(dir)
}

pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn sanitize_stem(path: &Path) -> String {
    let raw = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("audio");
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
        "audio".to_string()
    } else {
        trimmed.chars().take(48).collect()
    }
}

pub fn inspect_wav_clip(
    session_wav_path: &Path,
    origin: &str,
    source_path: &Path,
    normalized_by_ffmpeg: bool,
) -> Result<AudioClipInfo, String> {
    let reader = hound::WavReader::open(session_wav_path).map_err(|e| {
        format!(
            "No se pudo leer el archivo WAV '{}': {e}",
            session_wav_path.display()
        )
    })?;
    let spec = reader.spec();
    let total_samples = reader.len() as u64;
    let channels = spec.channels.max(1);
    let frames = total_samples / channels as u64;
    let duration_seconds = if spec.sample_rate > 0 {
        frames as f64 / spec.sample_rate as f64
    } else {
        0.0
    };
    let file_size_bytes = std::fs::metadata(session_wav_path)
        .map(|m| m.len())
        .unwrap_or(0);

    let sample_format = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => "pcm_f32le".to_string(),
        (hound::SampleFormat::Float, 64) => "pcm_f64le".to_string(),
        (hound::SampleFormat::Int, bits) => format!("pcm_s{bits}le"),
        _ => "unknown".to_string(),
    };

    let created_at_ms = now_epoch_ms();
    let name = session_wav_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("clip.wav")
        .to_string();

    Ok(AudioClipInfo {
        id: format!("{origin}_{created_at_ms}_{}", sanitize_stem(session_wav_path)),
        name,
        source_path: source_path.to_string_lossy().into_owned(),
        session_wav_path: session_wav_path.to_string_lossy().into_owned(),
        origin: origin.to_string(),
        sample_rate: spec.sample_rate,
        channels: spec.channels,
        bits_per_sample: spec.bits_per_sample,
        sample_format,
        duration_seconds,
        file_size_bytes,
        normalized_by_ffmpeg,
        created_at_ms,
    })
}
