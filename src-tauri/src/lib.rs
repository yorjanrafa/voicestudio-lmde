mod audio;
mod commands;
mod sidecar;

use audio::capture::AudioRecorder;
use sidecar::SidecarManager;
use tauri::Manager;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let sidecar = SidecarManager::new();
    let recorder = AudioRecorder::new();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(sidecar)
        .manage(recorder)
        .invoke_handler(tauri::generate_handler![
            commands::get_engine_status,
            commands::check_engine_health,
            commands::restart_engine,
            commands::list_devices,
            commands::get_recording_status,
            commands::start_recording,
            commands::stop_recording,
            commands::import_audio_files,
            commands::get_dsp_presets,
            commands::get_ai_models,
            commands::download_ai_model,
            commands::analyze_audio_clip,
            commands::process_audio_dsp,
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
            let recorder = app_handle.state::<AudioRecorder>();
            recorder.shutdown();
            let manager = app_handle.state::<SidecarManager>();
            manager.shutdown();
        }
    });
}
