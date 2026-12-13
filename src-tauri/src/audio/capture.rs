use super::devices::{
    pick_best_input_config, pick_best_output_config, preferred_host, resolve_input_device,
    resolve_output_device,
};
use super::import::normalize_to_48k_f32_wav_blocking;
use super::{
    ensure_session_dir, inspect_wav_clip, now_epoch_ms, AudioClipInfo, TARGET_BITS_PER_SAMPLE,
    TARGET_SAMPLE_RATE,
};
use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{Device, HostId, SampleFormat, StreamConfig};
use rtrb::{Consumer, Producer, RingBuffer};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};

const RING_BUFFER_SECONDS: usize = 4;
const MONITOR_BUFFER_MS: usize = 120;
const METER_FPS: u32 = 30;
const DB_FLOOR: f32 = -96.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputChannelMode {
    Auto,
    Ch1,
    Ch2,
    Stereo,
}

impl InputChannelMode {
    pub fn from_str_opt(raw: Option<&str>) -> Self {
        match raw.unwrap_or("auto").trim().to_ascii_lowercase().as_str() {
            "ch1" | "left" | "mono1" => Self::Ch1,
            "ch2" | "right" | "mono2" => Self::Ch2,
            "stereo" | "1+2" => Self::Stereo,
            _ => Self::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ch1 => "ch1",
            Self::Ch2 => "ch2",
            Self::Stereo => "stereo",
        }
    }

    pub fn output_channels(self, hw_channels: u16) -> u16 {
        match self {
            Self::Ch1 | Self::Ch2 => 1,
            Self::Stereo => 2,
            Self::Auto => {
                if hw_channels <= 1 {
                    1
                } else {
                    2
                }
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioLevelEvent {
    pub is_recording: bool,
    pub rms: f32,
    pub peak: f32,
    pub rms_db: f32,
    pub peak_db: f32,
    pub clipped: bool,
    pub elapsed_seconds: f64,
    pub dropped_samples: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordingStatus {
    pub is_recording: bool,
    pub device_name: Option<String>,
    pub sample_rate: Option<u32>,
    pub channels: Option<u16>,
    pub hw_channels: Option<u16>,
    pub channel_mode: Option<String>,
    pub monitor_enabled: bool,
    pub output_path: Option<String>,
    pub started_at_ms: Option<u64>,
}

struct WriterOutcome {
    sample_rate: u32,
    total_frames: u64,
    dropped_samples: u64,
    stream_error: bool,
}

enum MonitorCommand {
    SetEnabled(bool),
    Stop,
}

struct ActiveRecording {
    device_name: String,
    sample_rate: u32,
    channels: u16,
    hw_channels: u16,
    channel_mode: InputChannelMode,
    monitor_enabled: Arc<AtomicBool>,
    output_path: PathBuf,
    started_at_ms: u64,
    stop_flag: Arc<AtomicBool>,
    stream_stop_tx: mpsc::Sender<()>,
    monitor_cmd_tx: Option<mpsc::Sender<MonitorCommand>>,
    supervisor_join: Option<JoinHandle<()>>,
    monitor_join: Option<JoinHandle<()>>,
    writer_join: Option<JoinHandle<Result<WriterOutcome, String>>>,
}

#[derive(Clone)]
pub struct AudioRecorder {
    active: Arc<Mutex<Option<ActiveRecording>>>,
}

impl AudioRecorder {
    pub fn new() -> Self {
        Self {
            active: Arc::new(Mutex::new(None)),
        }
    }

    pub fn status(&self) -> RecordingStatus {
        let guard = self.active.lock().expect("recorder mutex poisoned");
        match guard.as_ref() {
            Some(rec) => RecordingStatus {
                is_recording: true,
                device_name: Some(rec.device_name.clone()),
                sample_rate: Some(rec.sample_rate),
                channels: Some(rec.channels),
                hw_channels: Some(rec.hw_channels),
                channel_mode: Some(rec.channel_mode.as_str().to_string()),
                monitor_enabled: rec.monitor_enabled.load(Ordering::Relaxed),
                output_path: Some(rec.output_path.to_string_lossy().into_owned()),
                started_at_ms: Some(rec.started_at_ms),
            },
            None => RecordingStatus {
                is_recording: false,
                device_name: None,
                sample_rate: None,
                channels: None,
                hw_channels: None,
                channel_mode: None,
                monitor_enabled: false,
                output_path: None,
                started_at_ms: None,
            },
        }
    }

    pub fn set_monitor_enabled(&self, enabled: bool) -> Result<RecordingStatus, String> {
        let guard = self.active.lock().expect("recorder mutex poisoned");
        let rec = guard
            .as_ref()
            .ok_or_else(|| "No hay grabación activa para activar monitoreo.".to_string())?;
        rec.monitor_enabled.store(enabled, Ordering::Release);
        if let Some(ref tx) = rec.monitor_cmd_tx {
            let _ = tx.send(MonitorCommand::SetEnabled(enabled));
        }
        Ok(RecordingStatus {
            is_recording: true,
            device_name: Some(rec.device_name.clone()),
            sample_rate: Some(rec.sample_rate),
            channels: Some(rec.channels),
            hw_channels: Some(rec.hw_channels),
            channel_mode: Some(rec.channel_mode.as_str().to_string()),
            monitor_enabled: enabled,
            output_path: Some(rec.output_path.to_string_lossy().into_owned()),
            started_at_ms: Some(rec.started_at_ms),
        })
    }

    pub fn start_recording(
        &self,
        app_handle: AppHandle,
        device_id: Option<String>,
        channel_mode: Option<String>,
        monitor_enabled: Option<bool>,
        monitor_device_id: Option<String>,
    ) -> Result<RecordingStatus, String> {
        let sink: LevelSink = Arc::new(move |payload| {
            let _ = app_handle.emit("audio-level", &payload);
        });
        self.start_recording_with_options(
            device_id,
            channel_mode,
            monitor_enabled.unwrap_or(false),
            monitor_device_id,
            sink,
        )
    }

    #[allow(dead_code)]
    pub fn start_recording_with_sink(
        &self,
        device_id: Option<String>,
        level_sink: LevelSink,
    ) -> Result<RecordingStatus, String> {
        self.start_recording_with_options(device_id, None, false, None, level_sink)
    }

    pub fn start_recording_with_options(
        &self,
        device_id: Option<String>,
        channel_mode_raw: Option<String>,
        monitor_initially_enabled: bool,
        monitor_device_id: Option<String>,
        level_sink: LevelSink,
    ) -> Result<RecordingStatus, String> {
        {
            let guard = self.active.lock().expect("recorder mutex poisoned");
            if guard.is_some() {
                return Err("Ya hay una grabación en curso.".to_string());
            }
        }

        let channel_mode = InputChannelMode::from_str_opt(channel_mode_raw.as_deref());
        let host = preferred_host();
        let is_pw_host = host.id() == HostId::PipeWire;
        let device = resolve_input_device(&host, device_id.as_deref())?;
        let device_name = device
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|_| "Dispositivo de entrada".to_string());
        let (stream_config, sample_format) =
            pick_best_input_config(&device, is_pw_host, channel_mode.as_str())?;
        let sample_rate = stream_config.sample_rate;
        let hw_channels = stream_config.channels.max(1);
        let out_channels = channel_mode.output_channels(hw_channels);

        let session_dir = ensure_session_dir()?;
        let started_at_ms = now_epoch_ms();
        let output_path = session_dir.join(format!("rec_{started_at_ms}.wav"));

        // Pre-allocate wait-free SPSC ring buffer before opening real-time stream.
        let ring_capacity =
            (sample_rate as usize) * (out_channels as usize) * RING_BUFFER_SECONDS;
        let (producer, consumer) = RingBuffer::<f32>::new(ring_capacity.max(16_384));

        let monitor_enabled = Arc::new(AtomicBool::new(monitor_initially_enabled));
        let mon_cap = ((sample_rate as usize * MONITOR_BUFFER_MS) / 1000)
            .max(1024)
            * (out_channels as usize);
        let (mon_prod, mon_cons) = RingBuffer::<f32>::new(mon_cap);

        let stop_flag = Arc::new(AtomicBool::new(false));
        let dropped_samples = Arc::new(AtomicU64::new(0));
        let stream_error = Arc::new(AtomicBool::new(false));

        let writer_join = spawn_writer_thread(
            output_path.clone(),
            sample_rate,
            out_channels,
            consumer,
            Arc::clone(&stop_flag),
            Arc::clone(&dropped_samples),
            Arc::clone(&stream_error),
            level_sink,
        )?;

        let (stream_stop_tx, stream_stop_rx) = mpsc::channel::<()>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);

        let sup_stop_flag = Arc::clone(&stop_flag);
        let sup_dropped = Arc::clone(&dropped_samples);
        let sup_err = Arc::clone(&stream_error);
        let sup_mon_enabled = Arc::clone(&monitor_enabled);

        let supervisor_join = std::thread::Builder::new()
            .name("voicestudio-cpal-supervisor".to_string())
            .spawn(move || {
                run_stream_supervisor(
                    device,
                    stream_config,
                    sample_format,
                    hw_channels,
                    out_channels,
                    channel_mode,
                    producer,
                    Some(mon_prod),
                    sup_mon_enabled,
                    sup_stop_flag,
                    sup_dropped,
                    sup_err,
                    ready_tx,
                    stream_stop_rx,
                );
            })
            .map_err(|e| format!("No se pudo crear el hilo supervisor de audio: {e}"))?;

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                stop_flag.store(true, Ordering::Release);
                let _ = supervisor_join.join();
                let _ = writer_join.join();
                let _ = std::fs::remove_file(&output_path);
                return Err(err);
            }
            Err(_) => {
                stop_flag.store(true, Ordering::Release);
                let _ = supervisor_join.join();
                let _ = writer_join.join();
                let _ = std::fs::remove_file(&output_path);
                return Err(
                    "El hilo de captura de audio finalizó inesperadamente al iniciar.".to_string(),
                );
            }
        }

        // Optional low-latency live input monitor stream on PipeWire output.
        let (monitor_cmd_tx, monitor_join) =
            match spawn_monitor_supervisor(
                monitor_device_id.as_deref(),
                sample_rate,
                out_channels,
                mon_cons,
                Arc::clone(&monitor_enabled),
                Arc::clone(&stop_flag),
            ) {
                Ok((tx, handle)) => (Some(tx), Some(handle)),
                Err(err) => {
                    eprintln!("[audio:capture] Aviso: monitoreo en vivo no disponible ({err})");
                    monitor_enabled.store(false, Ordering::Release);
                    (None, None)
                }
            };

        let status = RecordingStatus {
            is_recording: true,
            device_name: Some(device_name.clone()),
            sample_rate: Some(sample_rate),
            channels: Some(out_channels),
            hw_channels: Some(hw_channels),
            channel_mode: Some(channel_mode.as_str().to_string()),
            monitor_enabled: monitor_enabled.load(Ordering::Relaxed),
            output_path: Some(output_path.to_string_lossy().into_owned()),
            started_at_ms: Some(started_at_ms),
        };

        let mut guard = self.active.lock().expect("recorder mutex poisoned");
        *guard = Some(ActiveRecording {
            device_name,
            sample_rate,
            channels: out_channels,
            hw_channels,
            channel_mode,
            monitor_enabled,
            output_path,
            started_at_ms,
            stop_flag,
            stream_stop_tx,
            monitor_cmd_tx,
            supervisor_join: Some(supervisor_join),
            monitor_join,
            writer_join: Some(writer_join),
        });

        Ok(status)
    }

    pub fn stop_recording(&self) -> Result<AudioClipInfo, String> {
        let mut active = {
            let mut guard = self.active.lock().expect("recorder mutex poisoned");
            guard
                .take()
                .ok_or_else(|| "No hay ninguna grabación activa para detener.".to_string())?
        };

        // 1. Signal real-time callbacks and supervisors to stop and drop cpal::Stream immediately.
        active.stop_flag.store(true, Ordering::Release);
        active.monitor_enabled.store(false, Ordering::Release);
        if let Some(ref mon_tx) = active.monitor_cmd_tx {
            let _ = mon_tx.send(MonitorCommand::Stop);
        }
        let _ = active.stream_stop_tx.send(());

        if let Some(sup) = active.supervisor_join.take() {
            let _ = sup.join();
        }
        if let Some(mon) = active.monitor_join.take() {
            let _ = mon.join();
        }

        // 2. Join disk writer so all queued ring-buffer samples and WAV header are finalized cleanly.
        let outcome = match active.writer_join.take() {
            Some(handle) => handle
                .join()
                .map_err(|_| "El hilo escritor de WAV entró en pánico.".to_string())??,
            None => {
                return Err("Falta el manejador del hilo escritor.".to_string());
            }
        };

        if outcome.total_frames == 0 {
            let _ = std::fs::remove_file(&active.output_path);
            return Err("No se capturaron muestras de audio desde el dispositivo.".to_string());
        }

        if outcome.stream_error {
            eprintln!(
                "[audio:capture] Advertencia: cpal reportó un error de stream; frames={}, xruns_samples={}",
                outcome.total_frames, outcome.dropped_samples
            );
        }

        // Guarantee internal invariant: 32-bit float @ 48 kHz using pure-Rust Rubato if hardware forced e.g. 44.1 kHz.
        if outcome.sample_rate != TARGET_SAMPLE_RATE {
            let resampled_path = active.output_path.with_extension("48k.tmp.wav");
            normalize_to_48k_f32_wav_blocking(&active.output_path, &resampled_path)?;
            std::fs::rename(&resampled_path, &active.output_path).map_err(|e| {
                format!("No se pudo reemplazar el archivo remuestreado a 48 kHz: {e}")
            })?;
        }

        inspect_wav_clip(
            &active.output_path,
            "recorded",
            &active.output_path,
            false,
        )
    }

    pub fn shutdown(&self) {
        let _ = self.stop_recording();
    }
}

impl Drop for AudioRecorder {
    fn drop(&mut self) {
        self.shutdown();
    }
}

type LevelSink = Arc<dyn Fn(AudioLevelEvent) + Send + Sync>;

trait ToF32Sample: cpal::SizedSample + Send + 'static {
    fn to_f32_norm(self) -> f32;
}

impl ToF32Sample for f32 {
    #[inline(always)]
    fn to_f32_norm(self) -> f32 {
        self
    }
}

impl ToF32Sample for i32 {
    #[inline(always)]
    fn to_f32_norm(self) -> f32 {
        (self as f64 / 2_147_483_648.0) as f32
    }
}

impl ToF32Sample for i16 {
    #[inline(always)]
    fn to_f32_norm(self) -> f32 {
        self as f32 / 32_768.0
    }
}

impl ToF32Sample for u16 {
    #[inline(always)]
    fn to_f32_norm(self) -> f32 {
        (self as f32 - 32_768.0) / 32_768.0
    }
}

#[allow(clippy::too_many_arguments)]
fn run_stream_supervisor(
    device: Device,
    config: StreamConfig,
    sample_format: SampleFormat,
    hw_channels: u16,
    out_channels: u16,
    channel_mode: InputChannelMode,
    producer: Producer<f32>,
    monitor_producer: Option<Producer<f32>>,
    monitor_enabled: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    dropped_samples: Arc<AtomicU64>,
    stream_error: Arc<AtomicBool>,
    ready_tx: mpsc::SyncSender<Result<(), String>>,
    stop_rx: mpsc::Receiver<()>,
) {
    let stream_res = match sample_format {
        SampleFormat::F32 => build_typed_input_stream::<f32>(
            &device,
            &config,
            hw_channels,
            out_channels,
            channel_mode,
            producer,
            monitor_producer,
            monitor_enabled,
            stop_flag,
            dropped_samples,
            stream_error,
        ),
        SampleFormat::I32 => build_typed_input_stream::<i32>(
            &device,
            &config,
            hw_channels,
            out_channels,
            channel_mode,
            producer,
            monitor_producer,
            monitor_enabled,
            stop_flag,
            dropped_samples,
            stream_error,
        ),
        SampleFormat::I16 => build_typed_input_stream::<i16>(
            &device,
            &config,
            hw_channels,
            out_channels,
            channel_mode,
            producer,
            monitor_producer,
            monitor_enabled,
            stop_flag,
            dropped_samples,
            stream_error,
        ),
        SampleFormat::U16 => build_typed_input_stream::<u16>(
            &device,
            &config,
            hw_channels,
            out_channels,
            channel_mode,
            producer,
            monitor_producer,
            monitor_enabled,
            stop_flag,
            dropped_samples,
            stream_error,
        ),
        other => Err(format!("Formato de muestreo no soportado: {other:?}")),
    };

    let stream = match stream_res {
        Ok(s) => s,
        Err(err) => {
            let _ = ready_tx.send(Err(err));
            return;
        }
    };

    if let Err(err) = stream.play() {
        let _ = ready_tx.send(Err(format!("No se pudo iniciar la captura de audio: {err}")));
        return;
    }

    let _ = ready_tx.send(Ok(()));
    let _ = stop_rx.recv();
    drop(stream);
}

#[allow(clippy::too_many_arguments)]
fn build_typed_input_stream<T: ToF32Sample>(
    device: &Device,
    config: &StreamConfig,
    hw_channels: u16,
    out_channels: u16,
    channel_mode: InputChannelMode,
    mut producer: Producer<f32>,
    mut monitor_producer: Option<Producer<f32>>,
    monitor_enabled: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    dropped_samples: Arc<AtomicU64>,
    stream_error: Arc<AtomicBool>,
) -> Result<cpal::Stream, String> {
    let err_flag = Arc::clone(&stream_error);
    let err_stop_flag = Arc::clone(&stop_flag);
    let hw_ch = (hw_channels as usize).max(1);
    let out_ch = (out_channels as usize).max(1);

    device
        .build_input_stream(
            config.clone(),
            move |data: &[T], _info: &cpal::InputCallbackInfo| {
                // Real-time audio thread: strictly wait-free, zero allocations, zero locks.
                if stop_flag.load(Ordering::Relaxed) {
                    return;
                }
                let frames = data.len() / hw_ch;
                if frames == 0 {
                    return;
                }
                let target_samples = frames * out_ch;
                let available = producer.slots();
                let write_frames = (available / out_ch).min(frames);

                let do_mon = monitor_enabled.load(Ordering::Relaxed);
                let mon_avail_frames = if do_mon {
                    monitor_producer
                        .as_ref()
                        .map(|mp| mp.slots() / out_ch)
                        .unwrap_or(0)
                } else {
                    0
                };

                for f in 0..write_frames {
                    let base = f * hw_ch;
                    let (s0, s1) = match channel_mode {
                        InputChannelMode::Ch1 => (data[base].to_f32_norm(), 0.0),
                        InputChannelMode::Ch2 => {
                            let idx = if hw_ch >= 2 { base + 1 } else { base };
                            (data[idx].to_f32_norm(), 0.0)
                        }
                        InputChannelMode::Stereo => {
                            let l = data[base].to_f32_norm();
                            let r = if hw_ch >= 2 {
                                data[base + 1].to_f32_norm()
                            } else {
                                l
                            };
                            (l, r)
                        }
                        InputChannelMode::Auto => {
                            let l = data[base].to_f32_norm();
                            let r = if hw_ch >= 2 {
                                data[base + 1].to_f32_norm()
                            } else {
                                0.0
                            };
                            (l, r)
                        }
                    };

                    let _ = producer.push(s0);
                    if out_ch == 2 {
                        let _ = producer.push(s1);
                    }

                    if do_mon && f < mon_avail_frames {
                        if let Some(ref mut mp) = monitor_producer {
                            let _ = mp.push((s0 * 0.85).clamp(-0.98, 0.98));
                            if out_ch == 2 {
                                let _ = mp.push((s1 * 0.85).clamp(-0.98, 0.98));
                            }
                        }
                    }
                }

                let written_samples = write_frames * out_ch;
                if written_samples < target_samples {
                    dropped_samples
                        .fetch_add((target_samples - written_samples) as u64, Ordering::Relaxed);
                }
            },
            move |_err| {
                if !err_stop_flag.load(Ordering::Relaxed) {
                    err_flag.store(true, Ordering::Relaxed);
                }
            },
            None,
        )
        .map_err(|e| format!("No se pudo abrir el stream de entrada en PipeWire/ALSA: {e}"))
}

fn spawn_monitor_supervisor(
    monitor_device_id: Option<&str>,
    in_sample_rate: u32,
    in_channels: u16,
    mut mon_consumer: Consumer<f32>,
    monitor_enabled: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
) -> Result<(mpsc::Sender<MonitorCommand>, JoinHandle<()>), String> {
    let host = preferred_host();
    let device = resolve_output_device(&host, monitor_device_id)?;
    let (stream_config, sample_format) = pick_best_output_config(&device)?;
    let out_sr = stream_config.sample_rate;
    let out_ch = (stream_config.channels as usize).max(1);
    let in_ch = (in_channels as usize).max(1);

    let (cmd_tx, cmd_rx) = mpsc::channel::<MonitorCommand>();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);
    let initially_on = monitor_enabled.load(Ordering::Relaxed);

    let join = std::thread::Builder::new()
        .name("voicestudio-live-monitor".to_string())
        .spawn(move || {
            let ratio = (in_sample_rate as f64) / (out_sr as f64).max(1.0);
            let mut phase = 0.0f64;
            let mut last_l = 0.0f32;
            let mut last_r = 0.0f32;
            let mut cur_l = 0.0f32;
            let mut cur_r = 0.0f32;

            let mon_stop = Arc::clone(&stop_flag);
            let mon_en = Arc::clone(&monitor_enabled);

            let build_cb = move |out: &mut [f32]| {
                if mon_stop.load(Ordering::Relaxed) || !mon_en.load(Ordering::Relaxed) {
                    // Drain stale monitor samples silently when toggled off so re-enabling has zero old buffer lag.
                    let avail = mon_consumer.slots();
                    if avail > 0 {
                        if let Ok(chunk) = mon_consumer.read_chunk(avail) {
                            chunk.commit_all();
                        }
                    }
                    out.fill(0.0);
                    return;
                }

                let frames = out.len() / out_ch;
                if out_sr == in_sample_rate {
                    for f in 0..frames {
                        if mon_consumer.slots() < in_ch {
                            out[f * out_ch..(f + 1) * out_ch].fill(0.0);
                            continue;
                        }
                        let l = mon_consumer.pop().unwrap_or(0.0);
                        let r = if in_ch == 2 {
                            mon_consumer.pop().unwrap_or(l)
                        } else {
                            l
                        };
                        out[f * out_ch] = l;
                        if out_ch >= 2 {
                            out[f * out_ch + 1] = r;
                        }
                        for c in 2..out_ch {
                            out[f * out_ch + c] = 0.0;
                        }
                    }
                } else {
                    for f in 0..frames {
                        phase += ratio;
                        while phase >= 1.0 {
                            phase -= 1.0;
                            last_l = cur_l;
                            last_r = cur_r;
                            if mon_consumer.slots() >= in_ch {
                                cur_l = mon_consumer.pop().unwrap_or(0.0);
                                cur_r = if in_ch == 2 {
                                    mon_consumer.pop().unwrap_or(cur_l)
                                } else {
                                    cur_l
                                };
                            } else {
                                cur_l = 0.0;
                                cur_r = 0.0;
                            }
                        }
                        let t = phase as f32;
                        let l = last_l + (cur_l - last_l) * t;
                        let r = last_r + (cur_r - last_r) * t;
                        out[f * out_ch] = l;
                        if out_ch >= 2 {
                            out[f * out_ch + 1] = r;
                        }
                        for c in 2..out_ch {
                            out[f * out_ch + c] = 0.0;
                        }
                    }
                }
            };

            let stream = match build_typed_monitor_stream(
                &device,
                &stream_config,
                sample_format,
                build_cb,
            ) {
                Ok(s) => s,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };

            if initially_on {
                let _ = stream.play();
            } else {
                let _ = stream.pause();
            }
            let _ = ready_tx.send(Ok(()));

            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    MonitorCommand::SetEnabled(on) => {
                        if on {
                            let _ = stream.play();
                        } else {
                            let _ = stream.pause();
                        }
                    }
                    MonitorCommand::Stop => break,
                }
            }
            drop(stream);
        })
        .map_err(|e| format!("No se pudo lanzar hilo de monitoreo en vivo: {e}"))?;

    match ready_rx.recv() {
        Ok(Ok(())) => Ok((cmd_tx, join)),
        Ok(Err(e)) => {
            let _ = join.join();
            Err(e)
        }
        Err(_) => {
            let _ = join.join();
            Err("El hilo de monitoreo en vivo finalizó al abrir.".to_string())
        }
    }
}

fn build_typed_monitor_stream<F>(
    device: &Device,
    config: &StreamConfig,
    sample_format: SampleFormat,
    mut write_f32: F,
) -> Result<cpal::Stream, String>
where
    F: FnMut(&mut [f32]) + Send + 'static,
{
    match sample_format {
        SampleFormat::F32 => device
            .build_output_stream(
                config.clone(),
                move |data: &mut [f32], _| write_f32(data),
                |_| {},
                None,
            )
            .map_err(|e| format!("Monitor f32 error: {e}")),
        SampleFormat::I16 => {
            let mut scratch = Vec::<f32>::new();
            device
                .build_output_stream(
                    config.clone(),
                    move |data: &mut [i16], _| {
                        scratch.resize(data.len(), 0.0);
                        write_f32(&mut scratch);
                        for (dst, &s) in data.iter_mut().zip(&scratch) {
                            *dst = (s.clamp(-1.0, 1.0) * 32_767.0) as i16;
                        }
                    },
                    |_| {},
                    None,
                )
                .map_err(|e| format!("Monitor i16 error: {e}"))
        }
        SampleFormat::I32 => {
            let mut scratch = Vec::<f32>::new();
            device
                .build_output_stream(
                    config.clone(),
                    move |data: &mut [i32], _| {
                        scratch.resize(data.len(), 0.0);
                        write_f32(&mut scratch);
                        for (dst, &s) in data.iter_mut().zip(&scratch) {
                            *dst = (s.clamp(-1.0, 1.0) as f64 * 2_147_483_647.0) as i32;
                        }
                    },
                    |_| {},
                    None,
                )
                .map_err(|e| format!("Monitor i32 error: {e}"))
        }
        other => Err(format!("Formato monitor no soportado: {other:?}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_writer_thread(
    output_path: PathBuf,
    sample_rate: u32,
    channels: u16,
    mut consumer: Consumer<f32>,
    stop_flag: Arc<AtomicBool>,
    dropped_samples: Arc<AtomicU64>,
    stream_error: Arc<AtomicBool>,
    level_sink: LevelSink,
) -> Result<JoinHandle<Result<WriterOutcome, String>>, String> {
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: TARGET_BITS_PER_SAMPLE,
        sample_format: hound::SampleFormat::Float,
    };

    let file = File::create(&output_path).map_err(|e| {
        format!(
            "No se pudo crear el archivo WAV '{}': {e}",
            output_path.display()
        )
    })?;
    let buf_writer = BufWriter::with_capacity(64 * 1024, file);
    let mut wav_writer = hound::WavWriter::new(buf_writer, spec)
        .map_err(|e| format!("No se pudo inicializar el escritor WAV (hound): {e}"))?;

    std::thread::Builder::new()
        .name("voicestudio-wav-writer".to_string())
        .spawn(move || {
            let mut scratch: Vec<f32> = Vec::with_capacity(16_384);
            let ch_usize = (channels as usize).max(1);
            let meter_target_frames = ((sample_rate / METER_FPS).max(1)) as usize;

            let mut sum_sq: f64 = 0.0;
            let mut peak: f32 = 0.0;
            let mut window_samples: usize = 0;
            let mut total_samples: u64 = 0;
            let mut last_emit = Instant::now();

            loop {
                let avail = consumer.slots();
                if avail > 0 {
                    let to_read = avail.min(16_384);
                    if let Ok(chunk) = consumer.read_chunk(to_read) {
                        scratch.clear();
                        let (first, second) = chunk.as_slices();
                        scratch.extend_from_slice(first);
                        scratch.extend_from_slice(second);
                        chunk.commit_all();
                    }

                    for &sample in &scratch {
                        wav_writer
                            .write_sample(sample)
                            .map_err(|e| format!("Error escribiendo muestra WAV: {e}"))?;

                        let abs = sample.abs();
                        sum_sq += (sample as f64) * (sample as f64);
                        if abs > peak {
                            peak = abs;
                        }
                        window_samples += 1;
                        total_samples += 1;

                        let meter_sample_threshold = meter_target_frames * ch_usize;
                        if window_samples >= meter_sample_threshold
                            || (window_samples >= ch_usize
                                && last_emit.elapsed() >= Duration::from_millis(33))
                        {
                            let rms = (sum_sq / window_samples as f64).sqrt() as f32;
                            let total_frames = total_samples / ch_usize as u64;
                            let payload = AudioLevelEvent {
                                is_recording: true,
                                rms,
                                peak,
                                rms_db: linear_to_dbfs(rms),
                                peak_db: linear_to_dbfs(peak),
                                clipped: peak >= 0.999,
                                elapsed_seconds: total_frames as f64 / sample_rate as f64,
                                dropped_samples: dropped_samples.load(Ordering::Relaxed),
                            };
                            level_sink(payload);

                            sum_sq = 0.0;
                            peak = 0.0;
                            window_samples = 0;
                            last_emit = Instant::now();
                        }
                    }
                } else {
                    if stop_flag.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }

            wav_writer
                .finalize()
                .map_err(|e| format!("Error finalizando cabecera WAV: {e}"))?;

            let total_frames = total_samples / ch_usize as u64;
            let final_event = AudioLevelEvent {
                is_recording: false,
                rms: 0.0,
                peak: 0.0,
                rms_db: DB_FLOOR,
                peak_db: DB_FLOOR,
                clipped: false,
                elapsed_seconds: total_frames as f64 / sample_rate as f64,
                dropped_samples: dropped_samples.load(Ordering::Relaxed),
            };
            level_sink(final_event);

            Ok(WriterOutcome {
                sample_rate,
                total_frames,
                dropped_samples: dropped_samples.load(Ordering::Relaxed),
                stream_error: stream_error.load(Ordering::Relaxed),
            })
        })
        .map_err(|e| format!("No se pudo lanzar el hilo escritor de WAV: {e}"))
}

#[inline]
pub fn linear_to_dbfs(linear: f32) -> f32 {
    if linear <= 1e-6 {
        DB_FLOOR
    } else {
        (20.0 * linear.log10()).clamp(DB_FLOOR, 12.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_linear_levels_to_dbfs_accurately() {
        assert!((linear_to_dbfs(1.0) - 0.0).abs() < 1e-4);
        assert!((linear_to_dbfs(0.5) - (-6.0206)).abs() < 0.01);
        assert_eq!(linear_to_dbfs(0.0), DB_FLOOR);
    }

    #[test]
    fn sample_format_conversions_preserve_normalized_range() {
        assert_eq!(1.25f32.to_f32_norm(), 1.25f32);
        assert!((i16::MAX.to_f32_norm() - 1.0).abs() < 1e-4);
        assert!((i16::MIN.to_f32_norm() + 1.0).abs() < 1e-4);
        assert!((i32::MAX.to_f32_norm() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn channel_mode_maps_outputs_cleanly() {
        assert_eq!(InputChannelMode::Auto.output_channels(1), 1);
        assert_eq!(InputChannelMode::Auto.output_channels(2), 2);
        assert_eq!(InputChannelMode::Ch1.output_channels(2), 1);
        assert_eq!(InputChannelMode::Ch2.output_channels(2), 1);
        assert_eq!(InputChannelMode::Stereo.output_channels(1), 2);
    }

    #[test]
    fn captures_live_pipewire_wav_at_48khz_f32le_with_level_events() {
        let snapshot = crate::audio::devices::list_audio_devices().expect("list devices");
        assert!(
            !snapshot.inputs.is_empty(),
            "expected at least one PipeWire/ALSA input device"
        );

        let recorder = AudioRecorder::new();
        let events = Arc::new(Mutex::new(Vec::<AudioLevelEvent>::new()));
        let events_cb = Arc::clone(&events);

        let status = recorder
            .start_recording_with_sink(
                None,
                Arc::new(move |ev| {
                    events_cb.lock().unwrap().push(ev);
                }),
            )
            .expect("should start recording from default PipeWire input");
        assert!(status.is_recording);

        std::thread::sleep(Duration::from_millis(1200));

        let clip = recorder
            .stop_recording()
            .expect("stop_recording should finalize wav");
        assert_eq!(clip.sample_rate, 48_000);
        assert_eq!(clip.bits_per_sample, 32);
        assert_eq!(clip.sample_format, "pcm_f32le");
        assert!(
            clip.duration_seconds >= 0.8,
            "expected ~1.2s recorded audio, got {}",
            clip.duration_seconds
        );

        let captured_events = events.lock().unwrap();
        let active_ticks = captured_events.iter().filter(|e| e.is_recording).count();
        assert!(
            active_ticks >= 20,
            "expected ~30 FPS audio-level ticks over 1.2s, got {active_ticks}"
        );
        let max_peak = captured_events
            .iter()
            .filter(|e| e.is_recording)
            .map(|e| e.peak)
            .fold(0.0f32, f32::max);
        assert!(
            max_peak > 1e-6,
            "expected live non-zero microphone signal in VU events, got max_peak={max_peak}"
        );
        assert_eq!(
            captured_events.last().map(|e| e.is_recording),
            Some(false)
        );
        assert!(captured_events.iter().all(|e| e.dropped_samples == 0));

        // Verify the WAV samples on disk are also non-zero IEEE floats
        let mut reader = hound::WavReader::open(&clip.session_wav_path).unwrap();
        let nonzero_count = reader
            .samples::<f32>()
            .filter_map(Result::ok)
            .filter(|&s| s.abs() > 1e-7)
            .count();
        assert!(
            nonzero_count > 1000,
            "expected non-zero captured audio samples, got {nonzero_count}"
        );

        let _ = std::fs::remove_file(&clip.session_wav_path);
    }
}
