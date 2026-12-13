mod audio;
mod commands;
mod sidecar;
mod storage;

use audio::capture::AudioRecorder;
use audio::playback::AudioPlayer;
use sidecar::SidecarManager;
use tauri::Manager;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let sidecar = SidecarManager::new();
    let recorder = AudioRecorder::new();
    let player = AudioPlayer::new();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(sidecar)
        .manage(recorder)
        .manage(player)
        .invoke_handler(tauri::generate_handler![
            commands::get_engine_status,
            commands::check_engine_health,
            commands::restart_engine,
            commands::list_devices,
            commands::get_recording_status,
            commands::start_recording,
            commands::set_recording_monitor,
            commands::stop_recording,
            commands::import_audio_files,
            commands::get_dsp_presets,
            commands::get_ai_models,
            commands::download_ai_model,
            commands::analyze_audio_clip,
            commands::get_audio_spectrogram,
            commands::get_audio_peaks,
            commands::get_eq_curve,
            commands::process_audio_dsp,
            commands::cancel_processing,
            commands::load_ab_playback,
            commands::get_playback_status,
            commands::playback_set_playing,
            commands::playback_switch_channel,
            commands::playback_seek,
            commands::playback_set_loop,
            commands::playback_set_loudness_match,
            commands::playback_update_lufs,
            commands::playback_update_live_dsp,
            commands::stop_playback,
            commands::export_audio_clip,
            commands::cleanup_session_files,
            commands::apply_timeline_edl,
            commands::list_custom_presets,
            commands::save_custom_preset,
            commands::delete_custom_preset,
            commands::save_project_file,
            commands::load_project_file,
        ])
        .setup(|app| {
            let manager = app.state::<SidecarManager>().inner().clone();
            if let Err(err) = manager.start(app.handle().clone()) {
                eprintln!("[sidecar] startup failed: {err}");
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building VoiceStudio LMDE");

    app.run(|app_handle, event| {
        if matches!(
            event,
            tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit
        ) {
            let player = app_handle.state::<AudioPlayer>();
            player.shutdown();
            let recorder = app_handle.state::<AudioRecorder>();
            recorder.shutdown();
            let manager = app_handle.state::<SidecarManager>();
            manager.shutdown();
        }
    });
}
