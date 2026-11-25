use crate::audio::capture::{AudioRecorder, RecordingStatus};
use crate::audio::devices::{list_audio_devices, AudioDevicesSnapshot};
use crate::audio::import::import_audio_file;
use crate::audio::{inspect_wav_clip, AudioClipInfo};
use crate::sidecar::{EngineStatus, SidecarManager};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tauri::{AppHandle, State};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioAnalysisDto {
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_seconds: f64,
    pub integrated_lufs: f64,
    pub short_term_lufs_max: f64,
    pub short_term_lufs_mean: f64,
    pub lra: f64,
    pub true_peak_dbtp: f64,
    pub sample_peak_db: f64,
    pub silence_ratio: f64,
    pub peak_linear: f64,
    pub waveform_peaks: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DspParamsDto {
    pub auto_input_level: bool,
    pub hpf_enabled: bool,
    pub hpf_freq_hz: f64,
    pub hpf_slope_db: u32,
    pub denoise_enabled: bool,
    pub denoise_strength_db: f64,
    pub gate_enabled: bool,
    pub gate_auto_threshold: bool,
    pub gate_threshold_db: f64,
    pub gate_ratio: f64,
    pub deesser_enabled: bool,
    pub deesser_low_hz: f64,
    pub deesser_high_hz: f64,
    pub deesser_threshold_db: f64,
    pub deesser_ratio: f64,
    pub deesser_max_reduction_db: f64,
    pub eq_enabled: bool,
    pub eq_low_shelf_hz: f64,
    pub eq_low_shelf_db: f64,
    pub eq_mud_cut_hz: f64,
    pub eq_mud_cut_db: f64,
    pub eq_mud_cut_q: f64,
    pub eq_presence_hz: f64,
    pub eq_presence_db: f64,
    pub eq_presence_q: f64,
    pub eq_high_shelf_hz: f64,
    pub eq_high_shelf_db: f64,
    pub compressor_enabled: bool,
    pub compressor_threshold_db: f64,
    pub compressor_ratio: f64,
    pub compressor_attack_ms: f64,
    pub compressor_release_ms: f64,
    pub target_lufs: f64,
    pub true_peak_ceiling_dbtp: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DspPresetDto {
    pub id: String,
    pub name: String,
    pub subtitle: String,
    pub badge: String,
    pub params: DspParamsDto,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AiRestoreParamsDto {
    pub model: String,
    pub dry_wet: f64,
    pub intensity: f64,
    pub pre_condition_ai: bool,
    pub post_ai_expander: bool,
    pub deepfilter_post_filter: bool,
    pub resemble_denoise_only: bool,
    pub resemble_nfe: u32,
    pub resemble_tau: f64,
    pub chunk_seconds: f64,
    pub overlap_seconds: f64,
}

impl Default for AiRestoreParamsDto {
    fn default() -> Self {
        Self {
            model: "none".to_string(),
            dry_wet: 0.95,
            intensity: 0.92,
            pre_condition_ai: true,
            post_ai_expander: true,
            deepfilter_post_filter: true,
            resemble_denoise_only: false,
            resemble_nfe: 32,
            resemble_tau: 0.35,
            chunk_seconds: 20.0,
            overlap_seconds: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiModelInfoDto {
    pub id: String,
    pub name: String,
    pub description: String,
    pub estimated_size_mb: f64,
    pub downloaded: bool,
    pub local_dir: String,
    pub supports_cpu_fast: bool,
}

#[derive(Debug, Serialize)]
struct DownloadModelBody {
    model_id: String,
    job_id: Option<String>,
}

#[derive(Debug, Serialize)]
struct AnalyzeBody {
    input_path: String,
    num_points: u32,
}

#[derive(Debug, Serialize)]
struct ProcessBody {
    input_path: String,
    job_id: Option<String>,
    params: DspParamsDto,
    ai: AiRestoreParamsDto,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarProcessResponse {
    pub job_id: String,
    pub input_path: String,
    pub output_path: String,
    pub before: AudioAnalysisDto,
    pub after: AudioAnalysisDto,
    pub processing_time_ms: u64,
    pub applied_params: DspParamsDto,
    #[serde(default)]
    pub applied_ai: AiRestoreParamsDto,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProcessDspResult {
    pub process: SidecarProcessResponse,
    pub output_clip: AudioClipInfo,
}

#[tauri::command]
pub fn get_engine_status(sidecar: State<'_, SidecarManager>) -> EngineStatus {
    sidecar.status_snapshot()
}

#[tauri::command]
pub async fn check_engine_health(
    app_handle: AppHandle,
    sidecar: State<'_, SidecarManager>,
) -> Result<EngineStatus, String> {
    Ok(sidecar.check_health_now(&app_handle).await)
}

#[tauri::command]
pub fn restart_engine(
    app_handle: AppHandle,
    sidecar: State<'_, SidecarManager>,
) -> Result<EngineStatus, String> {
    sidecar.start(app_handle)?;
    Ok(sidecar.status_snapshot())
}

#[tauri::command]
pub async fn list_devices() -> Result<AudioDevicesSnapshot, String> {
    tauri::async_runtime::spawn_blocking(list_audio_devices)
        .await
        .map_err(|e| format!("Error enumerando dispositivos de audio: {e}"))?
}

#[tauri::command]
pub fn get_recording_status(recorder: State<'_, AudioRecorder>) -> RecordingStatus {
    recorder.status()
}

#[tauri::command]
pub fn start_recording(
    app_handle: AppHandle,
    recorder: State<'_, AudioRecorder>,
    device_id: Option<String>,
) -> Result<RecordingStatus, String> {
    recorder.start_recording(app_handle, device_id)
}

#[tauri::command]
pub async fn stop_recording(recorder: State<'_, AudioRecorder>) -> Result<AudioClipInfo, String> {
    let rec = recorder.inner().clone();
    tauri::async_runtime::spawn_blocking(move || rec.stop_recording())
        .await
        .map_err(|e| format!("Error deteniendo la grabación: {e}"))?
}

#[tauri::command]
pub async fn import_audio_files(paths: Vec<String>) -> Result<Vec<AudioClipInfo>, String> {
    let mut clips = Vec::with_capacity(paths.len());
    for raw in paths {
        let p = PathBuf::from(raw);
        let clip = import_audio_file(&p).await?;
        clips.push(clip);
    }
    Ok(clips)
}

#[tauri::command]
pub async fn get_dsp_presets(
    sidecar: State<'_, SidecarManager>,
) -> Result<Vec<DspPresetDto>, String> {
    sidecar.get_json("/presets").await
}

#[tauri::command]
pub async fn analyze_audio_clip(
    sidecar: State<'_, SidecarManager>,
    input_path: String,
    num_points: Option<u32>,
) -> Result<AudioAnalysisDto, String> {
    let body = AnalyzeBody {
        input_path,
        num_points: num_points.unwrap_or(2400).clamp(2000, 4000),
    };
    sidecar.post_json("/analyze", &body).await
}

#[tauri::command]
pub async fn get_ai_models(
    sidecar: State<'_, SidecarManager>,
) -> Result<Vec<AiModelInfoDto>, String> {
    sidecar.get_json("/ai/models").await
}

#[tauri::command]
pub async fn download_ai_model(
    sidecar: State<'_, SidecarManager>,
    model_id: String,
    job_id: Option<String>,
) -> Result<AiModelInfoDto, String> {
    let body = DownloadModelBody { model_id, job_id };
    sidecar.post_json("/ai/models/download", &body).await
}

#[tauri::command]
pub async fn process_audio_dsp(
    sidecar: State<'_, SidecarManager>,
    input_path: String,
    params: DspParamsDto,
    ai: Option<AiRestoreParamsDto>,
    job_id: Option<String>,
) -> Result<ProcessDspResult, String> {
    let ai_cfg = ai.unwrap_or_default();
    let origin = if ai_cfg.model != "none" {
        "ai_processed"
    } else {
        "processed"
    };
    let body = ProcessBody {
        input_path,
        job_id,
        params,
        ai: ai_cfg,
    };
    let process: SidecarProcessResponse = sidecar.post_json("/process", &body).await?;
    let output_clip = inspect_wav_clip(
        Path::new(&process.output_path),
        origin,
        Path::new(&process.input_path),
        false,
    )?;

    Ok(ProcessDspResult {
        process,
        output_clip,
    })
}
