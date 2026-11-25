use super::{
    ensure_session_dir, inspect_wav_clip, now_epoch_ms, sanitize_stem, AudioClipInfo,
    TARGET_BITS_PER_SAMPLE, TARGET_SAMPLE_RATE,
};
use std::path::Path;
use tokio::process::Command;

const SUPPORTED_EXTENSIONS: &[&str] = &["wav", "mp3", "m4a", "flac", "ogg"];

pub async fn import_audio_file(source_path: &Path) -> Result<AudioClipInfo, String> {
    if !source_path.is_file() {
        return Err(format!(
            "El archivo '{}' no existe o no es accesible.",
            source_path.display()
        ));
    }

    let ext = source_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();

    if !SUPPORTED_EXTENSIONS.contains(&ext.as_str()) {
        return Err(format!(
            "Formato no soportado (.{}). Formatos válidos: .wav, .mp3, .m4a, .flac, .ogg.",
            if ext.is_empty() { "sin extensión" } else { &ext }
        ));
    }

    let session_dir = ensure_session_dir()?;
    let stamp = now_epoch_ms();
    let stem = sanitize_stem(source_path);
    let dest_wav = session_dir.join(format!("import_{stamp}_{stem}.wav"));

    let normalized_by_ffmpeg = if ext == "wav" && is_target_48k_f32_wav(source_path) {
        tokio::fs::copy(source_path, &dest_wav)
            .await
            .map_err(|e| {
                format!(
                    "No se pudo copiar el WAV al directorio de sesión '{}': {e}",
                    dest_wav.display()
                )
            })?;
        false
    } else {
        normalize_to_48k_f32_wav(source_path, &dest_wav).await?;
        true
    };

    inspect_wav_clip(&dest_wav, "imported", source_path, normalized_by_ffmpeg)
}

pub fn is_target_48k_f32_wav(path: &Path) -> bool {
    let Ok(reader) = hound::WavReader::open(path) else {
        return false;
    };
    let spec = reader.spec();
    spec.sample_rate == TARGET_SAMPLE_RATE
        && spec.bits_per_sample == TARGET_BITS_PER_SAMPLE
        && spec.sample_format == hound::SampleFormat::Float
}

pub async fn normalize_to_48k_f32_wav(src: &Path, dst: &Path) -> Result<(), String> {
    let output = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
        ])
        .arg(src)
        .args([
            "-vn",
            "-acodec",
            "pcm_f32le",
            "-ar",
            "48000",
            "-f",
            "wav",
        ])
        .arg(dst)
        .output()
        .await
        .map_err(|e| format!("No se pudo ejecutar ffmpeg para normalizar el audio: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let _ = std::fs::remove_file(dst);
        return Err(format!(
            "ffmpeg falló al convertir '{}': {}",
            src.display(),
            stderr.trim()
        ));
    }

    if !dst.is_file() {
        return Err(format!(
            "ffmpeg finalizó pero no generó el archivo esperado '{}'.",
            dst.display()
        ));
    }

    Ok(())
}

pub fn normalize_to_48k_f32_wav_blocking(src: &Path, dst: &Path) -> Result<(), String> {
    let output = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
        ])
        .arg(src)
        .args([
            "-vn",
            "-acodec",
            "pcm_f32le",
            "-ar",
            "48000",
            "-f",
            "wav",
        ])
        .arg(dst)
        .output()
        .map_err(|e| format!("No se pudo ejecutar ffmpeg: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let _ = std::fs::remove_file(dst);
        return Err(format!("ffmpeg falló: {}", stderr.trim()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn normalizes_16bit_44100_wav_to_48khz_f32le() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async {
            let tmp_dir = std::env::temp_dir().join(format!("vs_test_import_{}", now_epoch_ms()));
            std::fs::create_dir_all(&tmp_dir).unwrap();
            let src_wav = tmp_dir.join("input_16bit_44k.wav");

            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 44_100,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(&src_wav, spec).unwrap();
            for n in 0..4410 {
                let sample = ((2.0 * PI * 440.0 * n as f32) / 44_100.0).sin() * 0.5;
                writer.write_sample((sample * i16::MAX as f32) as i16).unwrap();
            }
            writer.finalize().unwrap();

            assert!(!is_target_48k_f32_wav(&src_wav));

            let clip = import_audio_file(&src_wav)
                .await
                .expect("ffmpeg normalization should succeed");
            assert!(clip.normalized_by_ffmpeg);
            assert_eq!(clip.sample_rate, 48_000);
            assert_eq!(clip.bits_per_sample, 32);
            assert_eq!(clip.sample_format, "pcm_f32le");
            assert!(clip.duration_seconds > 0.08 && clip.duration_seconds < 0.15);

            // Verify using ffprobe directly as specified in acceptance criterion
            let ffprobe_out = std::process::Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=codec_name,sample_rate",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    &clip.session_wav_path,
                ])
                .output()
                .expect("ffprobe should run");
            let probe_txt = String::from_utf8_lossy(&ffprobe_out.stdout);
            assert!(probe_txt.contains("pcm_f32le"), "got {probe_txt}");
            assert!(probe_txt.contains("48000"), "got {probe_txt}");

            let _ = std::fs::remove_file(&clip.session_wav_path);
            let _ = std::fs::remove_dir_all(&tmp_dir);
        });
    }

    #[test]
    fn imports_compressed_formats_mp3_flac_ogg_to_48khz_f32le() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async {
            let tmp_dir =
                std::env::temp_dir().join(format!("vs_test_formats_{}", now_epoch_ms()));
            std::fs::create_dir_all(&tmp_dir).unwrap();

            for (ext, codec) in [
                ("mp3", "libmp3lame"),
                ("flac", "flac"),
                ("ogg", "libvorbis"),
            ] {
                let src = tmp_dir.join(format!("sample.{ext}"));
                let gen = std::process::Command::new("ffmpeg")
                    .args([
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        "sine=frequency=440:sample_rate=44100:duration=0.25",
                        "-c:a",
                        codec,
                    ])
                    .arg(&src)
                    .output()
                    .expect("ffmpeg generator should run");
                assert!(
                    gen.status.success(),
                    "failed generating {ext}: {}",
                    String::from_utf8_lossy(&gen.stderr)
                );

                let clip = import_audio_file(&src)
                    .await
                    .unwrap_or_else(|e| panic!("import {ext} failed: {e}"));
                assert!(clip.normalized_by_ffmpeg);
                assert_eq!(clip.sample_rate, 48_000);
                assert_eq!(clip.bits_per_sample, 32);
                assert_eq!(clip.sample_format, "pcm_f32le");

                let _ = std::fs::remove_file(&clip.session_wav_path);
            }

            let _ = std::fs::remove_dir_all(&tmp_dir);
        });
    }
}
