use crate::audio::capture::{AudioRecorder, RecordingStatus};
use crate::audio::devices::{list_audio_devices, AudioDevicesSnapshot};
use crate::audio::dsp_rt::{compute_eq_curve, EqCurvePointDto};
use crate::audio::edl::{apply_edl_operation, EdlApplyResult, EdlOperation};
use crate::audio::import::import_audio_file;
use crate::audio::peaks::{compute_rust_spectrogram, query_waveform_peaks, PeakSliceResponse};
use crate::audio::playback::{AudioPlayer, PlaybackStateSnapshot};
use crate::audio::{inspect_wav_clip, AudioClipInfo};
use crate::sidecar::{EngineStatus, SidecarManager};
use crate::storage;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tauri::{AppHandle, State};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioAnalysisDto {
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_seconds: f64,
    pub integrated_lufs: f64,
    #[serde(default)]
    pub active_speech_lufs: Option<f64>,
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
#[serde(default)]
pub struct DspParamsDto {
    pub auto_input_level: bool,
    pub vocal_rider_enabled: bool,
    pub vocal_rider_range_db: f64,
    pub phase_rotator_enabled: bool,
    pub hpf_enabled: bool,
    pub hpf_freq_hz: f64,
    pub hpf_slope_db: u32,
    pub deplosive_enabled: bool,
    pub deplosive_freq_hz: f64,
    pub deplosive_strength_db: f64,
    pub declick_enabled: bool,
    pub declick_sensitivity: f64,
    pub denoise_enabled: bool,
    pub denoise_strength_db: f64,
    pub gate_enabled: bool,
    pub gate_auto_threshold: bool,
    pub gate_threshold_db: f64,
    pub gate_ratio: f64,
    pub gate_range_db: f64,
    pub dynamic_eq_enabled: bool,
    pub dynamic_eq_box_freq_hz: f64,
    pub dynamic_eq_box_max_db: f64,
    pub dynamic_eq_boom_max_db: f64,
    pub adaptive_eq_enabled: bool,
    pub adaptive_eq_strength: f64,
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
    pub warmth_enabled: bool,
    pub warmth_mode: String,
    pub warmth_drive: f64,
    pub compressor_enabled: bool,
    pub compressor_threshold_db: f64,
    pub compressor_ratio: f64,
    pub compressor_attack_ms: f64,
    pub compressor_release_ms: f64,
    pub parallel_comp_enabled: bool,
    pub parallel_comp_mix: f64,
    pub exciter_enabled: bool,
    pub exciter_freq_hz: f64,
    pub exciter_amount: f64,
    pub target_lufs: f64,
    pub true_peak_ceiling_dbtp: f64,
}

impl Default for DspParamsDto {
    fn default() -> Self {
        Self {
            auto_input_level: true,
            vocal_rider_enabled: true,
            vocal_rider_range_db: 7.5,
            phase_rotator_enabled: true,
            hpf_enabled: true,
            hpf_freq_hz: 90.0,
            hpf_slope_db: 24,
            deplosive_enabled: true,
            deplosive_freq_hz: 125.0,
            deplosive_strength_db: 7.5,
            declick_enabled: true,
            declick_sensitivity: 0.55,
            denoise_enabled: false,
            denoise_strength_db: 6.0,
            gate_enabled: false,
            gate_auto_threshold: true,
            gate_threshold_db: -44.0,
            gate_ratio: 1.6,
            gate_range_db: 9.0,
            dynamic_eq_enabled: true,
            dynamic_eq_box_freq_hz: 350.0,
            dynamic_eq_box_max_db: 6.5,
            dynamic_eq_boom_max_db: 5.0,
            adaptive_eq_enabled: true,
            adaptive_eq_strength: 0.65,
            deesser_enabled: true,
            deesser_low_hz: 5500.0,
            deesser_high_hz: 8000.0,
            deesser_threshold_db: -28.0,
            deesser_ratio: 3.5,
            deesser_max_reduction_db: 10.0,
            eq_enabled: true,
            eq_low_shelf_hz: 110.0,
            eq_low_shelf_db: -1.5,
            eq_mud_cut_hz: 300.0,
            eq_mud_cut_db: -3.5,
            eq_mud_cut_q: 0.85,
            eq_presence_hz: 3000.0,
            eq_presence_db: 2.0,
            eq_presence_q: 0.9,
            eq_high_shelf_hz: 9500.0,
            eq_high_shelf_db: 0.0,
            warmth_enabled: false,
            warmth_mode: "tape".to_string(),
            warmth_drive: 0.35,
            compressor_enabled: true,
            compressor_threshold_db: -17.0,
            compressor_ratio: 2.4,
            compressor_attack_ms: 8.0,
            compressor_release_ms: 110.0,
            parallel_comp_enabled: false,
            parallel_comp_mix: 0.18,
            exciter_enabled: false,
            exciter_freq_hz: 6500.0,
            exciter_amount: 0.28,
            target_lufs: -16.0,
            true_peak_ceiling_dbtp: -1.0,
        }
    }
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
    pub wpe_dereverb: bool,
    pub bwe_post_enhance: bool,
    pub lavasr_cutoff_hz: f64,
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
            wpe_dereverb: false,
            bwe_post_enhance: false,
            lavasr_cutoff_hz: 3800.0,
            deepfilter_post_filter: true,
            resemble_denoise_only: true,
            resemble_nfe: 16,
            resemble_tau: 0.30,
            chunk_seconds: 15.0,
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
struct SpectrogramBody {
    input_path: String,
    start_seconds: Option<f64>,
    end_seconds: Option<f64>,
    width: u32,
    height: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpectrogramDataDto {
    pub width: u32,
    pub height: u32,
    pub min_freq_hz: f64,
    pub max_freq_hz: f64,
    pub min_db: f64,
    pub max_db: f64,
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub duration_seconds: f64,
    pub freq_ticks_hz: Vec<f64>,
    pub bins_b64: String,
}

#[derive(Debug, Serialize)]
struct ProcessBody {
    input_path: String,
    job_id: Option<String>,
    params: DspParamsDto,
    ai: AiRestoreParamsDto,
    start_seconds: Option<f64>,
    end_seconds: Option<f64>,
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

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ExportMetadataDto {
    pub title: String,
    pub artist: String,
    pub album: String,
    pub comment: String,
}

#[derive(Debug, Serialize)]
struct ExportBody {
    input_path: String,
    output_path: String,
    format: String,
    lossy_safe_headroom: bool,
    metadata: ExportMetadataDto,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportResponseDto {
    pub input_path: String,
    pub output_path: String,
    pub format: String,
    pub file_size_bytes: u64,
    pub applied_headroom_trim_db: f64,
}

#[derive(Debug, Serialize)]
struct SessionCleanupBody {
    keep_paths: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionCleanupResponseDto {
    pub deleted_count: usize,
    pub freed_bytes: u64,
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

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub fn start_recording(
    app_handle: AppHandle,
    recorder: State<'_, AudioRecorder>,
    device_id: Option<String>,
    channel_mode: Option<String>,
    monitor_enabled: Option<bool>,
    monitor_device_id: Option<String>,
) -> Result<RecordingStatus, String> {
    recorder.start_recording(
        app_handle,
        device_id,
        channel_mode,
        monitor_enabled,
        monitor_device_id,
    )
}

#[tauri::command]
pub fn set_recording_monitor(
    recorder: State<'_, AudioRecorder>,
    enabled: bool,
) -> Result<RecordingStatus, String> {
    recorder.set_monitor_enabled(enabled)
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
pub async fn get_audio_spectrogram(
    sidecar: State<'_, SidecarManager>,
    input_path: String,
    diff_compare_path: Option<String>,
    start_seconds: Option<f64>,
    end_seconds: Option<f64>,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<SpectrogramDataDto, String> {
    let w = width.unwrap_or(360).clamp(120, 720) as usize;
    let h = height.unwrap_or(128).clamp(64, 256) as usize;
    let in_clone = input_path.clone();
    let cmp_clone = diff_compare_path.clone();

    if let Ok(Ok(spec)) = tauri::async_runtime::spawn_blocking(move || {
        compute_rust_spectrogram(
            Path::new(&in_clone),
            cmp_clone.as_deref().map(Path::new),
            start_seconds,
            end_seconds,
            w,
            h,
        )
    })
    .await
    {
        return Ok(spec);
    }

    let body = SpectrogramBody {
        input_path,
        start_seconds,
        end_seconds,
        width: w as u32,
        height: h as u32,
    };
    sidecar.post_json("/spectrogram", &body).await
}

#[tauri::command]
pub async fn get_audio_peaks(
    path: String,
    start_seconds: Option<f64>,
    end_seconds: Option<f64>,
    width: Option<u32>,
) -> Result<PeakSliceResponse, String> {
    let target_w = width.unwrap_or(1024).clamp(64, 4096) as usize;
    tauri::async_runtime::spawn_blocking(move || {
        query_waveform_peaks(Path::new(&path), start_seconds, end_seconds, target_w)
    })
    .await
    .map_err(|e| format!("Error computando mipmap peaks: {e}"))?
}

#[tauri::command]
pub fn get_eq_curve(params: DspParamsDto, sample_rate: Option<f32>) -> Vec<EqCurvePointDto> {
    compute_eq_curve(&params, sample_rate.unwrap_or(48_000.0))
}

#[tauri::command]
pub async fn process_audio_dsp(
    sidecar: State<'_, SidecarManager>,
    input_path: String,
    params: DspParamsDto,
    ai: Option<AiRestoreParamsDto>,
    job_id: Option<String>,
    start_seconds: Option<f64>,
    end_seconds: Option<f64>,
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
        start_seconds,
        end_seconds,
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

#[tauri::command]
pub async fn cancel_processing(
    sidecar: State<'_, SidecarManager>,
    job_id: String,
) -> Result<(), String> {
    sidecar.cancel_job(&job_id).await
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub async fn load_ab_playback(
    app_handle: AppHandle,
    player: State<'_, AudioPlayer>,
    path_a: String,
    path_b: Option<String>,
    lufs_a: Option<f64>,
    lufs_b: Option<f64>,
    device_id: Option<String>,
    auto_play: Option<bool>,
) -> Result<PlaybackStateSnapshot, String> {
    let p = player.inner().clone();
    let app = app_handle.clone();
    tauri::async_runtime::spawn_blocking(move || {
        p.load_tracks(
            app,
            path_a,
            path_b,
            lufs_a,
            lufs_b,
            device_id,
            auto_play.unwrap_or(false),
        )
    })
    .await
    .map_err(|e| format!("Error cargando pistas de reproducción A/B: {e}"))?
}

#[tauri::command]
pub fn get_playback_status(player: State<'_, AudioPlayer>) -> PlaybackStateSnapshot {
    player.status()
}

#[tauri::command]
pub fn playback_set_playing(
    player: State<'_, AudioPlayer>,
    playing: bool,
) -> Result<PlaybackStateSnapshot, String> {
    player.set_playing(playing)
}

#[tauri::command]
pub fn playback_switch_channel(
    player: State<'_, AudioPlayer>,
    channel: String,
) -> Result<PlaybackStateSnapshot, String> {
    player.switch_channel(&channel)
}

#[tauri::command]
pub fn playback_seek(
    player: State<'_, AudioPlayer>,
    seconds: f64,
) -> Result<PlaybackStateSnapshot, String> {
    player.seek(seconds)
}

#[tauri::command]
pub fn playback_set_loop(
    player: State<'_, AudioPlayer>,
    enabled: bool,
    start_seconds: f64,
    end_seconds: f64,
) -> Result<PlaybackStateSnapshot, String> {
    player.set_loop(enabled, start_seconds, end_seconds)
}

#[tauri::command]
pub fn playback_set_loudness_match(
    player: State<'_, AudioPlayer>,
    enabled: bool,
) -> Result<PlaybackStateSnapshot, String> {
    player.set_loudness_match(enabled)
}

#[tauri::command]
pub fn playback_update_lufs(
    player: State<'_, AudioPlayer>,
    lufs_a: Option<f64>,
    lufs_b: Option<f64>,
) -> Result<PlaybackStateSnapshot, String> {
    player.update_lufs(lufs_a, lufs_b)
}

#[tauri::command]
pub fn playback_update_live_dsp(
    player: State<'_, AudioPlayer>,
    params: DspParamsDto,
    live_enabled: Option<bool>,
) -> PlaybackStateSnapshot {
    player.set_live_dsp_params(params, live_enabled)
}

#[tauri::command]
pub fn stop_playback(player: State<'_, AudioPlayer>) {
    player.stop();
}

#[tauri::command]
pub async fn export_audio_clip(
    sidecar: State<'_, SidecarManager>,
    input_path: String,
    output_path: String,
    format: String,
    lossy_safe_headroom: Option<bool>,
    metadata: Option<ExportMetadataDto>,
) -> Result<ExportResponseDto, String> {
    let body = ExportBody {
        input_path,
        output_path,
        format,
        lossy_safe_headroom: lossy_safe_headroom.unwrap_or(true),
        metadata: metadata.unwrap_or_default(),
    };
    sidecar.post_json("/export", &body).await
}

#[tauri::command]
pub async fn cleanup_session_files(
    sidecar: State<'_, SidecarManager>,
    keep_paths: Vec<String>,
) -> Result<SessionCleanupResponseDto, String> {
    let body = SessionCleanupBody { keep_paths };
    sidecar.post_json("/session/cleanup", &body).await
}

#[tauri::command]
pub async fn apply_timeline_edl(
    source_path: String,
    display_name: String,
    operation: EdlOperation,
) -> Result<EdlApplyResult, String> {
    tauri::async_runtime::spawn_blocking(move || {
        apply_edl_operation(Path::new(&source_path), &display_name, operation)
    })
    .await
    .map_err(|e| format!("Error ejecutando operación EDL: {e}"))?
}

#[tauri::command]
pub fn list_custom_presets() -> Result<Vec<DspPresetDto>, String> {
    storage::list_custom_presets()
}

#[tauri::command]
pub fn save_custom_preset(preset: DspPresetDto) -> Result<Vec<DspPresetDto>, String> {
    storage::save_custom_preset(preset)
}

#[tauri::command]
pub fn delete_custom_preset(preset_id: String) -> Result<Vec<DspPresetDto>, String> {
    storage::delete_custom_preset(&preset_id)
}

#[tauri::command]
pub fn save_project_file(path: String, project: serde_json::Value) -> Result<(), String> {
    storage::save_project_file(&path, project)
}

#[tauri::command]
pub fn load_project_file(path: String) -> Result<serde_json::Value, String> {
    storage::load_project_file(&path)
}
