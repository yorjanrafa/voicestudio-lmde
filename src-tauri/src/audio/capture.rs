use super::devices::{pick_best_input_config, preferred_host, resolve_input_device};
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
const METER_FPS: u32 = 30;
const DB_FLOOR: f32 = -96.0;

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
    pub output_path: Option<String>,
    pub started_at_ms: Option<u64>,
}

struct WriterOutcome {
    sample_rate: u32,
    total_frames: u64,
    dropped_samples: u64,
    stream_error: bool,
}

struct ActiveRecording {
    device_name: String,
    sample_rate: u32,
    channels: u16,
    output_path: PathBuf,
    started_at_ms: u64,
    stop_flag: Arc<AtomicBool>,
    stream_stop_tx: mpsc::Sender<()>,
    supervisor_join: Option<JoinHandle<()>>,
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
                output_path: Some(rec.output_path.to_string_lossy().into_owned()),
                started_at_ms: Some(rec.started_at_ms),
            },
            None => RecordingStatus {
                is_recording: false,
                device_name: None,
                sample_rate: None,
                channels: None,
                output_path: None,
                started_at_ms: None,
            },
        }
    }

    pub fn start_recording(
        &self,
        app_handle: AppHandle,
        device_id: Option<String>,
    ) -> Result<RecordingStatus, String> {
        let sink: LevelSink = Arc::new(move |payload| {
            let _ = app_handle.emit("audio-level", &payload);
        });
        self.start_recording_with_sink(device_id, sink)
    }

    pub fn start_recording_with_sink(
        &self,
        device_id: Option<String>,
        level_sink: LevelSink,
    ) -> Result<RecordingStatus, String> {
        {
            let guard = self.active.lock().expect("recorder mutex poisoned");
            if guard.is_some() {
                return Err("Ya hay una grabación en curso.".to_string());
            }
        }

        let host = preferred_host();
        let is_pw_host = host.id() == HostId::PipeWire;
        let device = resolve_input_device(&host, device_id.as_deref())?;
        let device_name = device
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|_| "Dispositivo de entrada".to_string());
        let (stream_config, sample_format) = pick_best_input_config(&device, is_pw_host)?;
        let sample_rate = stream_config.sample_rate;
        let channels = stream_config.channels;

        let session_dir = ensure_session_dir()?;
        let started_at_ms = now_epoch_ms();
        let output_path = session_dir.join(format!("rec_{started_at_ms}.wav"));

        // Pre-allocate wait-free SPSC ring buffer before opening real-time stream.
        let ring_capacity =
            (sample_rate as usize) * (channels as usize) * RING_BUFFER_SECONDS;
        let (producer, consumer) = RingBuffer::<f32>::new(ring_capacity.max(16_384));

        let stop_flag = Arc::new(AtomicBool::new(false));
        let dropped_samples = Arc::new(AtomicU64::new(0));
        let stream_error = Arc::new(AtomicBool::new(false));

        let writer_join = spawn_writer_thread(
            output_path.clone(),
            sample_rate,
            channels,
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

        let supervisor_join = std::thread::Builder::new()
            .name("voicestudio-cpal-supervisor".to_string())
            .spawn(move || {
                run_stream_supervisor(
                    device,
                    stream_config,
                    sample_format,
                    producer,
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
                return Err("El hilo de captura de audio finalizó inesperadamente al iniciar.".to_string());
            }
        }

        let status = RecordingStatus {
            is_recording: true,
            device_name: Some(device_name.clone()),
            sample_rate: Some(sample_rate),
            channels: Some(channels),
            output_path: Some(output_path.to_string_lossy().into_owned()),
            started_at_ms: Some(started_at_ms),
        };

        let mut guard = self.active.lock().expect("recorder mutex poisoned");
        *guard = Some(ActiveRecording {
            device_name,
            sample_rate,
            channels,
            output_path,
            started_at_ms,
            stop_flag,
            stream_stop_tx,
            supervisor_join: Some(supervisor_join),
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

        // 1. Signal real-time callback and supervisor to stop and drop cpal::Stream immediately.
        active.stop_flag.store(true, Ordering::Release);
        let _ = active.stream_stop_tx.send(());

        if let Some(sup) = active.supervisor_join.take() {
            let _ = sup.join();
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

        // Guarantee internal invariant: 32-bit float @ 48 kHz even if raw ALSA hardware forced 44.1 kHz.
        let mut normalized_by_ffmpeg = false;
        if outcome.sample_rate != TARGET_SAMPLE_RATE {
            let resampled_path = active.output_path.with_extension("48k.tmp.wav");
            normalize_to_48k_f32_wav_blocking(&active.output_path, &resampled_path)?;
            std::fs::rename(&resampled_path, &active.output_path).map_err(|e| {
                format!("No se pudo reemplazar el archivo remuestreado a 48 kHz: {e}")
            })?;
            normalized_by_ffmpeg = true;
        }

        inspect_wav_clip(
            &active.output_path,
            "recorded",
            &active.output_path,
            normalized_by_ffmpeg,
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
    producer: Producer<f32>,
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
            producer,
            stop_flag,
            dropped_samples,
            stream_error,
        ),
        SampleFormat::I32 => build_typed_input_stream::<i32>(
            &device,
            &config,
            producer,
            stop_flag,
            dropped_samples,
            stream_error,
        ),
        SampleFormat::I16 => build_typed_input_stream::<i16>(
            &device,
            &config,
            producer,
            stop_flag,
            dropped_samples,
            stream_error,
        ),
        SampleFormat::U16 => build_typed_input_stream::<u16>(
            &device,
            &config,
            producer,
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
    // Park supervisor until stop_recording() signals shutdown; stream stays local to this thread.
    let _ = stop_rx.recv();
    drop(stream);
}

fn build_typed_input_stream<T: ToF32Sample>(
    device: &Device,
    config: &StreamConfig,
    mut producer: Producer<f32>,
    stop_flag: Arc<AtomicBool>,
    dropped_samples: Arc<AtomicU64>,
    stream_error: Arc<AtomicBool>,
) -> Result<cpal::Stream, String> {
    let err_flag = Arc::clone(&stream_error);
    let err_stop_flag = Arc::clone(&stop_flag);

    device
        .build_input_stream(
            config.clone(),
            move |data: &[T], _info: &cpal::InputCallbackInfo| {
                // Real-time audio thread: strictly wait-free, zero allocations, zero locks, zero I/O.
                if stop_flag.load(Ordering::Relaxed) {
                    return;
                }
                let available = producer.slots();
                let to_write = data.len().min(available);
                if to_write > 0 {
                    if let Ok(mut chunk) = producer.write_chunk(to_write) {
                        let (first, second) = chunk.as_mut_slices();
                        let split = first.len();
                        for (dst, &src) in first.iter_mut().zip(&data[..split]) {
                            *dst = src.to_f32_norm();
                        }
                        for (dst, &src) in second.iter_mut().zip(&data[split..to_write]) {
                            *dst = src.to_f32_norm();
                        }
                        chunk.commit_all();
                    }
                }
                if to_write < data.len() {
                    dropped_samples.fetch_add((data.len() - to_write) as u64, Ordering::Relaxed);
                }
            },
            move |_err| {
                // Ignore PipeWire teardown notification emitted when dropping the stream on stop.
                if !err_stop_flag.load(Ordering::Relaxed) {
                    err_flag.store(true, Ordering::Relaxed);
                }
            },
            None,
        )
        .map_err(|e| format!("No se pudo abrir el stream de entrada en PipeWire/ALSA: {e}"))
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

        let ffprobe_out = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_name,sample_rate,channels",
                "-of",
                "default=noprint_wrappers=1",
                &clip.session_wav_path,
            ])
            .output()
            .expect("ffprobe should execute");
        let probe = String::from_utf8_lossy(&ffprobe_out.stdout);
        println!("LIVE_CAPTURE_FFPROBE:\n{probe}");
        assert!(probe.contains("codec_name=pcm_f32le"), "got: {probe}");
        assert!(probe.contains("sample_rate=48000"), "got: {probe}");

        let _ = std::fs::remove_file(&clip.session_wav_path);
    }
}
