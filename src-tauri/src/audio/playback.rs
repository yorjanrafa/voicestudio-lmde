use super::devices::{pick_best_output_config, preferred_host, resolve_output_device};
use super::dsp_rt::LiveDspProcessor;
use super::peaks::{parse_wav_layout, WavLayout};
use crate::commands::DspParamsDto;
use audioadapter_buffers::direct::InterleavedSlice;
use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{Device, SampleFormat, SizedSample, StreamConfig};
use ebur128::{EbuR128, Mode};
use memmap2::Mmap;
use rtrb::{Consumer, Producer, RingBuffer};
use rubato::{
    Async, FixedAsync, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};
use serde::{Deserialize, Serialize};
use std::f32::consts::FRAC_PI_2;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};

const TELEMETRY_FPS: u64 = 30;
const CMD_QUEUE_CAPACITY: usize = 64;
const STREAM_RING_FRAMES: usize = 3072; // ~64 ms @ 48 kHz -> ~86 KB RAM
const WORKER_CHUNK_FRAMES: usize = 512;
const SWITCH_FADE_MS: f32 = 6.0;
const TRANSPORT_FADE_MS: f32 = 5.0;
const LUFS_SILENCE_FLOOR: f32 = -70.0;
const IDLE_AUTO_PAUSE_MS: u64 = 2500;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaybackStateSnapshot {
    pub is_playing: bool,
    pub active_channel: String,
    pub has_a: bool,
    pub has_b: bool,
    pub position_seconds: f64,
    pub duration_seconds: f64,
    pub loop_enabled: bool,
    pub loop_start_seconds: f64,
    pub loop_end_seconds: f64,
    pub loudness_match: bool,
    pub gain_a_db: f64,
    pub gain_b_db: f64,
    pub compensation_db: f64,
    pub lufs_a: Option<f64>,
    pub lufs_b: Option<f64>,
    pub momentary_lufs: f64,
    pub device_name: Option<String>,
    pub path_a: Option<String>,
    pub path_b: Option<String>,
    #[serde(default)]
    pub live_dsp_enabled: bool,
    #[serde(default)]
    pub gr_comp_db: f64,
    #[serde(default)]
    pub gr_deesser_db: f64,
    #[serde(default)]
    pub gr_expander_db: f64,
    #[serde(default)]
    pub gr_limiter_db: f64,
    #[serde(default)]
    pub gr_dyneq_db: f64,
}

#[derive(Clone, Copy)]
enum PlaybackCommand {
    SetPlaying(bool),
    SetChannel(u8),
    SetLoudnessMatch(bool),
}

#[derive(Clone, Copy, Default)]
struct StereoAbFrame {
    a_l: f32,
    a_r: f32,
    b_l: f32,
    b_r: f32,
    out_frame: u64,
    epoch: u32,
}

struct MappedWaveTrack {
    mmap: Mmap,
    layout: WavLayout,
    peak_linear: f32,
}

impl MappedWaveTrack {
    fn open(path: &Path) -> Result<Self, String> {
        let layout = parse_wav_layout(path)?;
        let file = File::open(path)
            .map_err(|e| format!("No se pudo abrir WAV '{}': {e}", path.display()))?;
        // SAFETY: Session files are written completely before playback mapping.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|e| format!("Error mmap en '{}': {e}", path.display()))?
        };
        let peak_linear = estimate_mmap_peak(&mmap, &layout);
        Ok(Self {
            mmap,
            layout,
            peak_linear,
        })
    }

    /// Reads interleaved stereo (`ch * 2`) frames starting at `src_frame` into `dst`. Zero allocations.
    fn read_stereo_block(&self, start_src_frame: u64, frames: usize, dst: &mut [f32]) {
        let total = self.layout.total_frames;
        let ch = (self.layout.channels as usize).max(1);
        for f in 0..frames {
            let fi = start_src_frame + (f as u64);
            if fi >= total {
                dst[f * 2] = 0.0;
                dst[f * 2 + 1] = 0.0;
            } else if ch == 1 {
                let s = self.layout.read_channel_mmap(&self.mmap, fi, 0);
                dst[f * 2] = s;
                dst[f * 2 + 1] = s;
            } else {
                dst[f * 2] = self.layout.read_channel_mmap(&self.mmap, fi, 0);
                dst[f * 2 + 1] = self.layout.read_channel_mmap(&self.mmap, fi, 1);
            }
        }
    }
}

/// Fast strided peak estimate (< 2 ms in mmap) keeping kernel page faults minimal (< 8 MB on 1.3 GB WAV).
fn estimate_mmap_peak(mmap: &[u8], layout: &WavLayout) -> f32 {
    let total = layout.total_frames;
    if total == 0 {
        return 0.0;
    }
    let ch = (layout.channels as usize).max(1);
    let step = (total / 2048).max(1);
    let mut peak = 0.0f32;
    let mut f = 0u64;
    while f < total {
        for c in 0..ch.min(2) {
            let s = layout.read_channel_mmap(mmap, f, c).abs();
            if s > peak {
                peak = s;
            }
        }
        f += step;
    }
    peak.max(1e-4)
}

struct LiveDspShared {
    params: DspParamsDto,
    generation: u64,
}

struct PlaybackTrackMeta {
    total_frames: u64,
    sample_rate: u32,
    channels: usize,
    has_b_disk: bool,
    peak_a: f32,
    peak_b: f32,
}

struct PlaybackAtomics {
    is_playing: AtomicBool,
    active_channel: AtomicU8,
    current_frame: AtomicU64,
    seek_epoch: AtomicU32,
    seek_target_frame: AtomicU64,
    loop_enabled: AtomicBool,
    loop_start_frame: AtomicU64,
    loop_end_frame: AtomicU64,
    loudness_match: AtomicBool,
    live_dsp_enabled: AtomicBool,
    dsp_generation: AtomicU64,
    matched_gain_a_bits: AtomicU32,
    matched_gain_b_bits: AtomicU32,
    unmatched_gain_a_bits: AtomicU32,
    unmatched_gain_b_bits: AtomicU32,
    compensation_db_bits: AtomicU64,
    lufs_a_bits: AtomicU64,
    lufs_b_bits: AtomicU64,
    momentary_a_bits: AtomicU64,
    momentary_b_bits: AtomicU64,
    gr_comp_bits: AtomicU32,
    gr_deesser_bits: AtomicU32,
    gr_expander_bits: AtomicU32,
    gr_limiter_bits: AtomicU32,
    gr_dyneq_bits: AtomicU32,
    shutdown: AtomicBool,
}

impl PlaybackAtomics {
    #[inline]
    fn encode_opt_f64(val: Option<f64>) -> u64 {
        val.unwrap_or(f64::NAN).to_bits()
    }

    #[inline]
    fn decode_opt_f64(bits: u64) -> Option<f64> {
        let v = f64::from_bits(bits);
        if v.is_finite() {
            Some(v)
        } else {
            None
        }
    }

    #[inline]
    fn gains(&self, loudness_match: bool) -> (f32, f32) {
        if loudness_match {
            (
                f32::from_bits(self.matched_gain_a_bits.load(Ordering::Acquire)),
                f32::from_bits(self.matched_gain_b_bits.load(Ordering::Acquire)),
            )
        } else {
            (
                f32::from_bits(self.unmatched_gain_a_bits.load(Ordering::Acquire)),
                f32::from_bits(self.unmatched_gain_b_bits.load(Ordering::Acquire)),
            )
        }
    }
}

struct ActivePlayback {
    device_name: String,
    path_a: String,
    path_b: Option<String>,
    track_meta: Arc<PlaybackTrackMeta>,
    atomics: Arc<PlaybackAtomics>,
    cmd_tx: Producer<PlaybackCommand>,
    stream_stop_tx: mpsc::Sender<()>,
    streamer_join: Option<JoinHandle<()>>,
    supervisor_join: Option<JoinHandle<()>>,
    emitter_join: Option<JoinHandle<()>>,
}

impl Drop for ActivePlayback {
    fn drop(&mut self) {
        self.atomics.is_playing.store(false, Ordering::Release);
        self.atomics.shutdown.store(true, Ordering::Release);
        let _ = self.stream_stop_tx.send(());
        if let Some(h) = self.streamer_join.take() {
            let _ = h.join();
        }
        if let Some(h) = self.supervisor_join.take() {
            let _ = h.join();
        }
        if let Some(h) = self.emitter_join.take() {
            let _ = h.join();
        }
    }
}

#[derive(Clone)]
pub struct AudioPlayer {
    active: Arc<Mutex<Option<ActivePlayback>>>,
    load_mutex: Arc<Mutex<()>>,
    load_generation: Arc<AtomicU64>,
    live_dsp_shared: Arc<Mutex<LiveDspShared>>,
    live_dsp_enabled_pref: Arc<AtomicBool>,
}

impl AudioPlayer {
    pub fn new() -> Self {
        Self {
            active: Arc::new(Mutex::new(None)),
            load_mutex: Arc::new(Mutex::new(())),
            load_generation: Arc::new(AtomicU64::new(0)),
            live_dsp_shared: Arc::new(Mutex::new(LiveDspShared {
                params: DspParamsDto::default(),
                generation: 1,
            })),
            live_dsp_enabled_pref: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn status(&self) -> PlaybackStateSnapshot {
        let guard = self.active.lock().expect("player mutex poisoned");
        match guard.as_ref() {
            Some(act) => snapshot_from_active(act),
            None => empty_snapshot(),
        }
    }

    pub fn load_tracks(
        &self,
        app_handle: AppHandle,
        path_a: String,
        path_b: Option<String>,
        lufs_a: Option<f64>,
        lufs_b: Option<f64>,
        device_id: Option<String>,
        auto_play: bool,
    ) -> Result<PlaybackStateSnapshot, String> {
        let my_gen = self.load_generation.fetch_add(1, Ordering::AcqRel) + 1;
        let _load_guard = self
            .load_mutex
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        if self.load_generation.load(Ordering::Acquire) != my_gen {
            return Ok(self.status());
        }

        let prev_channel = {
            let guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .as_ref()
                .map(|a| a.atomics.active_channel.load(Ordering::Acquire))
                .unwrap_or(0)
        };
        let prev_loudness_match = {
            let guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .as_ref()
                .map(|a| a.atomics.loudness_match.load(Ordering::Acquire))
                .unwrap_or(true)
        };

        self.stop();

        let host = preferred_host();
        let device = resolve_output_device(&host, device_id.as_deref())?;
        let device_name = device
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|_| "Salida de audio".to_string());
        let (stream_config, sample_format) = pick_best_output_config(&device)?;
        let out_sr = stream_config.sample_rate.max(8_000);
        let out_channels = (stream_config.channels as usize).max(1);

        let track_a = MappedWaveTrack::open(Path::new(&path_a))?;
        let track_b = match path_b.as_deref() {
            Some(pb) if !pb.trim().is_empty() && Path::new(pb).is_file() => {
                Some(MappedWaveTrack::open(Path::new(pb))?)
            }
            _ => None,
        };

        if self.load_generation.load(Ordering::Acquire) != my_gen {
            return Ok(self.status());
        }

        let dur_a = track_a.layout.duration_seconds();
        let total_frames = ((dur_a * (out_sr as f64)).round() as u64).max(1);
        let has_b_disk = track_b.is_some();
        let peak_a = track_a.peak_linear;
        let peak_b = track_b
            .as_ref()
            .map(|tb| tb.peak_linear)
            .unwrap_or(peak_a);

        let track_meta = Arc::new(PlaybackTrackMeta {
            total_frames,
            sample_rate: out_sr,
            channels: out_channels,
            has_b_disk,
            peak_a,
            peak_b,
        });

        let (matched_ga, matched_gb, un_ga, un_gb, comp_db) =
            compute_loudness_gains(peak_a, peak_b, lufs_a, lufs_b, has_b_disk);

        // If offline processed Track B just loaded, keep default playback on rendered B cleanly (unless live preview explicit).
        let live_on = if has_b_disk {
            self.live_dsp_enabled_pref.load(Ordering::Acquire)
        } else {
            self.live_dsp_enabled_pref.load(Ordering::Acquire)
        };
        let has_b_effective = has_b_disk || live_on;
        let initial_channel = if has_b_effective { prev_channel } else { 0 };
        let dsp_gen = self
            .live_dsp_shared
            .lock()
            .map(|s| s.generation)
            .unwrap_or(1);

        let atomics = Arc::new(PlaybackAtomics {
            is_playing: AtomicBool::new(auto_play),
            active_channel: AtomicU8::new(initial_channel),
            current_frame: AtomicU64::new(0),
            seek_epoch: AtomicU32::new(1),
            seek_target_frame: AtomicU64::new(0),
            loop_enabled: AtomicBool::new(false),
            loop_start_frame: AtomicU64::new(0),
            loop_end_frame: AtomicU64::new(total_frames),
            loudness_match: AtomicBool::new(prev_loudness_match),
            live_dsp_enabled: AtomicBool::new(live_on),
            dsp_generation: AtomicU64::new(dsp_gen),
            matched_gain_a_bits: AtomicU32::new(matched_ga.to_bits()),
            matched_gain_b_bits: AtomicU32::new(matched_gb.to_bits()),
            unmatched_gain_a_bits: AtomicU32::new(un_ga.to_bits()),
            unmatched_gain_b_bits: AtomicU32::new(un_gb.to_bits()),
            compensation_db_bits: AtomicU64::new(comp_db.to_bits()),
            lufs_a_bits: AtomicU64::new(PlaybackAtomics::encode_opt_f64(lufs_a)),
            lufs_b_bits: AtomicU64::new(PlaybackAtomics::encode_opt_f64(lufs_b)),
            momentary_a_bits: AtomicU64::new((LUFS_SILENCE_FLOOR as f64).to_bits()),
            momentary_b_bits: AtomicU64::new((LUFS_SILENCE_FLOOR as f64).to_bits()),
            gr_comp_bits: AtomicU32::new(0),
            gr_deesser_bits: AtomicU32::new(0),
            gr_expander_bits: AtomicU32::new(0),
            gr_limiter_bits: AtomicU32::new(0),
            gr_dyneq_bits: AtomicU32::new(0),
            shutdown: AtomicBool::new(false),
        });

        let (mut cmd_tx, cmd_rx) = RingBuffer::<PlaybackCommand>::new(CMD_QUEUE_CAPACITY);
        if initial_channel != 0 {
            let _ = cmd_tx.push(PlaybackCommand::SetChannel(initial_channel));
        }
        let _ = cmd_tx.push(PlaybackCommand::SetLoudnessMatch(prev_loudness_match));
        if auto_play {
            let _ = cmd_tx.push(PlaybackCommand::SetPlaying(true));
        }

        let (frame_tx, frame_rx) = RingBuffer::<StereoAbFrame>::new(STREAM_RING_FRAMES);

        let streamer_meta = Arc::clone(&track_meta);
        let streamer_atomics = Arc::clone(&atomics);
        let streamer_dsp = Arc::clone(&self.live_dsp_shared);
        let streamer_join = std::thread::Builder::new()
            .name("voicestudio-playback-streamer".to_string())
            .spawn(move || {
                run_streaming_worker(
                    track_a,
                    track_b,
                    out_sr,
                    streamer_meta,
                    streamer_atomics,
                    streamer_dsp,
                    frame_tx,
                );
            })
            .map_err(|e| format!("No se pudo lanzar hilo lector mmap: {e}"))?;

        let (stream_stop_tx, stream_stop_rx) = mpsc::channel::<()>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);

        let sup_meta = Arc::clone(&track_meta);
        let sup_atomics = Arc::clone(&atomics);
        let supervisor_join = std::thread::Builder::new()
            .name("voicestudio-playback-cpal".to_string())
            .spawn(move || {
                run_output_supervisor(
                    device,
                    stream_config,
                    sample_format,
                    sup_meta,
                    sup_atomics,
                    cmd_rx,
                    frame_rx,
                    ready_tx,
                    stream_stop_rx,
                );
            })
            .map_err(|e| format!("No se pudo iniciar el hilo de reproducción: {e}"))?;

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                atomics.shutdown.store(true, Ordering::Release);
                let _ = supervisor_join.join();
                let _ = streamer_join.join();
                return Err(err);
            }
            Err(_) => {
                atomics.shutdown.store(true, Ordering::Release);
                let _ = supervisor_join.join();
                let _ = streamer_join.join();
                return Err("El hilo de reproducción finalizó al abrir PipeWire.".to_string());
            }
        }

        let em_meta = Arc::clone(&track_meta);
        let em_atomics = Arc::clone(&atomics);
        let em_dev = device_name.clone();
        let em_pa = path_a.clone();
        let em_pb = path_b.clone();
        let emitter_join = std::thread::Builder::new()
            .name("voicestudio-playback-telemetry".to_string())
            .spawn(move || {
                run_telemetry_emitter(
                    app_handle,
                    em_dev,
                    em_pa,
                    em_pb,
                    em_meta,
                    em_atomics,
                );
            })
            .map_err(|e| format!("No se pudo iniciar el emisor de telemetría: {e}"))?;

        let active = ActivePlayback {
            device_name,
            path_a,
            path_b,
            track_meta,
            atomics,
            cmd_tx,
            stream_stop_tx,
            streamer_join: Some(streamer_join),
            supervisor_join: Some(supervisor_join),
            emitter_join: Some(emitter_join),
        };
        let snap = snapshot_from_active(&active);

        let mut guard = self.active.lock().expect("player mutex poisoned");
        *guard = Some(active);
        Ok(snap)
    }

    pub fn set_live_dsp_params(
        &self,
        params: DspParamsDto,
        live_enabled: Option<bool>,
    ) -> PlaybackStateSnapshot {
        let next_gen = {
            let mut shared = self
                .live_dsp_shared
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            shared.params = params;
            shared.generation = shared.generation.wrapping_add(1);
            shared.generation
        };
        if let Some(en) = live_enabled {
            self.live_dsp_enabled_pref.store(en, Ordering::Release);
        }

        let mut guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let Some(act) = guard.as_mut() else {
            return empty_snapshot();
        };
        act.atomics.dsp_generation.store(next_gen, Ordering::Release);
        if let Some(en) = live_enabled {
            act.atomics.live_dsp_enabled.store(en, Ordering::Release);
            if !en && !act.track_meta.has_b_disk && act.atomics.active_channel.load(Ordering::Acquire) == 1
            {
                act.atomics.active_channel.store(0, Ordering::Release);
                let _ = act.cmd_tx.push(PlaybackCommand::SetChannel(0));
            }
        }
        snapshot_from_active(act)
    }

    pub fn set_playing(&self, playing: bool) -> Result<PlaybackStateSnapshot, String> {
        let mut guard = self.active.lock().expect("player mutex poisoned");
        let Some(act) = guard.as_mut() else {
            return Err("No hay audio cargado para reproducir.".to_string());
        };
        if playing {
            let loop_on = act.atomics.loop_enabled.load(Ordering::Acquire);
            let cur = act.atomics.current_frame.load(Ordering::Acquire);
            let limit = if loop_on {
                act.atomics.loop_end_frame.load(Ordering::Acquire)
            } else {
                act.track_meta.total_frames
            };
            if cur >= limit.saturating_sub(4) {
                let rewind = if loop_on {
                    act.atomics.loop_start_frame.load(Ordering::Acquire)
                } else {
                    0
                };
                act.atomics.current_frame.store(rewind, Ordering::Release);
                act.atomics.seek_target_frame.store(rewind, Ordering::Release);
                act.atomics.seek_epoch.fetch_add(1, Ordering::AcqRel);
            }
        }
        act.atomics.is_playing.store(playing, Ordering::Release);
        let _ = act.cmd_tx.push(PlaybackCommand::SetPlaying(playing));
        Ok(snapshot_from_active(act))
    }

    pub fn switch_channel(&self, channel: &str) -> Result<PlaybackStateSnapshot, String> {
        let mut guard = self.active.lock().expect("player mutex poisoned");
        let Some(act) = guard.as_mut() else {
            return Err("No hay audio cargado para conmutar A/B.".to_string());
        };
        let want_b = channel.eq_ignore_ascii_case("B");
        let has_b_eff = act.track_meta.has_b_disk
            || act.atomics.live_dsp_enabled.load(Ordering::Acquire);
        if want_b && !has_b_eff {
            return Err(
                "Procesa el clip o activa 'Preview DSP en vivo' para habilitar el canal B."
                    .to_string(),
            );
        }
        let code = if want_b { 1u8 } else { 0u8 };
        act.atomics.active_channel.store(code, Ordering::Release);
        let _ = act.cmd_tx.push(PlaybackCommand::SetChannel(code));
        Ok(snapshot_from_active(act))
    }

    pub fn seek(&self, seconds: f64) -> Result<PlaybackStateSnapshot, String> {
        let guard = self.active.lock().expect("player mutex poisoned");
        let Some(act) = guard.as_ref() else {
            return Err("No hay audio cargado para posicionar.".to_string());
        };
        let frame = ((seconds.max(0.0) * act.track_meta.sample_rate as f64).round() as u64)
            .min(act.track_meta.total_frames.saturating_sub(1));
        act.atomics.current_frame.store(frame, Ordering::Release);
        act.atomics.seek_target_frame.store(frame, Ordering::Release);
        act.atomics.seek_epoch.fetch_add(1, Ordering::AcqRel);
        Ok(snapshot_from_active(act))
    }

    pub fn set_loop(
        &self,
        enabled: bool,
        start_seconds: f64,
        end_seconds: f64,
    ) -> Result<PlaybackStateSnapshot, String> {
        let guard = self.active.lock().expect("player mutex poisoned");
        let Some(act) = guard.as_ref() else {
            return Err("No hay audio cargado para configurar bucle.".to_string());
        };
        let sr = act.track_meta.sample_rate as f64;
        let max_f = act.track_meta.total_frames;
        let s_f = ((start_seconds.max(0.0) * sr).round() as u64).min(max_f.saturating_sub(2));
        let mut e_f = ((end_seconds.max(0.0) * sr).round() as u64).min(max_f);
        if e_f <= s_f + (sr as u64 / 20) {
            e_f = max_f;
        }
        act.atomics.loop_enabled.store(enabled, Ordering::Release);
        act.atomics.loop_start_frame.store(s_f, Ordering::Release);
        act.atomics.loop_end_frame.store(e_f, Ordering::Release);
        Ok(snapshot_from_active(act))
    }

    pub fn set_loudness_match(&self, enabled: bool) -> Result<PlaybackStateSnapshot, String> {
        let mut guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let Some(act) = guard.as_mut() else {
            return Err("No hay audio cargado para ajustar compensación LUFS.".to_string());
        };
        act.atomics.loudness_match.store(enabled, Ordering::Release);
        let _ = act.cmd_tx.push(PlaybackCommand::SetLoudnessMatch(enabled));
        Ok(snapshot_from_active(act))
    }

    pub fn update_lufs(
        &self,
        lufs_a: Option<f64>,
        lufs_b: Option<f64>,
    ) -> Result<PlaybackStateSnapshot, String> {
        let guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let Some(act) = guard.as_ref() else {
            return Ok(empty_snapshot());
        };
        let eff_a = lufs_a.or_else(|| {
            PlaybackAtomics::decode_opt_f64(act.atomics.lufs_a_bits.load(Ordering::Acquire))
        });
        let eff_b = lufs_b.or_else(|| {
            PlaybackAtomics::decode_opt_f64(act.atomics.lufs_b_bits.load(Ordering::Acquire))
        });
        let (matched_ga, matched_gb, un_ga, un_gb, comp_db) = compute_loudness_gains(
            act.track_meta.peak_a,
            act.track_meta.peak_b,
            eff_a,
            eff_b,
            act.track_meta.has_b_disk || act.atomics.live_dsp_enabled.load(Ordering::Acquire),
        );
        act.atomics
            .lufs_a_bits
            .store(PlaybackAtomics::encode_opt_f64(eff_a), Ordering::Release);
        act.atomics
            .lufs_b_bits
            .store(PlaybackAtomics::encode_opt_f64(eff_b), Ordering::Release);
        act.atomics
            .matched_gain_a_bits
            .store(matched_ga.to_bits(), Ordering::Release);
        act.atomics
            .matched_gain_b_bits
            .store(matched_gb.to_bits(), Ordering::Release);
        act.atomics
            .unmatched_gain_a_bits
            .store(un_ga.to_bits(), Ordering::Release);
        act.atomics
            .unmatched_gain_b_bits
            .store(un_gb.to_bits(), Ordering::Release);
        act.atomics
            .compensation_db_bits
            .store(comp_db.to_bits(), Ordering::Release);
        Ok(snapshot_from_active(act))
    }

    pub fn stop(&self) {
        let prev = {
            let mut guard = self.active.lock().expect("player mutex poisoned");
            guard.take()
        };
        if let Some(mut act) = prev {
            act.atomics.is_playing.store(false, Ordering::Release);
            act.atomics.shutdown.store(true, Ordering::Release);
            let _ = act.stream_stop_tx.send(());
            if let Some(h) = act.streamer_join.take() {
                let _ = h.join();
            }
            if let Some(h) = act.supervisor_join.take() {
                let _ = h.join();
            }
            if let Some(h) = act.emitter_join.take() {
                let _ = h.join();
            }
        }
    }

    pub fn shutdown(&self) {
        self.stop();
    }
}

fn empty_snapshot() -> PlaybackStateSnapshot {
    PlaybackStateSnapshot {
        is_playing: false,
        active_channel: "A".to_string(),
        has_a: false,
        has_b: false,
        position_seconds: 0.0,
        duration_seconds: 0.0,
        loop_enabled: false,
        loop_start_seconds: 0.0,
        loop_end_seconds: 0.0,
        loudness_match: true,
        gain_a_db: 0.0,
        gain_b_db: 0.0,
        compensation_db: 0.0,
        lufs_a: None,
        lufs_b: None,
        momentary_lufs: LUFS_SILENCE_FLOOR as f64,
        device_name: None,
        path_a: None,
        path_b: None,
        live_dsp_enabled: false,
        gr_comp_db: 0.0,
        gr_deesser_db: 0.0,
        gr_expander_db: 0.0,
        gr_limiter_db: 0.0,
        gr_dyneq_db: 0.0,
    }
}

fn snapshot_from_atomics(
    device_name: &str,
    path_a: &str,
    path_b: Option<&str>,
    meta: &PlaybackTrackMeta,
    atomics: &PlaybackAtomics,
) -> PlaybackStateSnapshot {
    let sr = meta.sample_rate.max(1) as f64;
    let frame = atomics.current_frame.load(Ordering::Acquire);
    let active_ch = atomics.active_channel.load(Ordering::Acquire);
    let loudness_match = atomics.loudness_match.load(Ordering::Acquire);
    let live_dsp_enabled = atomics.live_dsp_enabled.load(Ordering::Acquire);
    let loop_enabled = atomics.loop_enabled.load(Ordering::Acquire);
    let l_start = atomics.loop_start_frame.load(Ordering::Acquire);
    let l_end = atomics.loop_end_frame.load(Ordering::Acquire);
    let lufs_a = PlaybackAtomics::decode_opt_f64(atomics.lufs_a_bits.load(Ordering::Acquire));
    let lufs_b = PlaybackAtomics::decode_opt_f64(atomics.lufs_b_bits.load(Ordering::Acquire));
    let compensation_db = f64::from_bits(atomics.compensation_db_bits.load(Ordering::Acquire));
    let (ga, gb) = atomics.gains(loudness_match);

    let gain_db = |g: f32| -> f64 {
        if g <= 1e-6 {
            -60.0
        } else {
            20.0 * (g as f64).log10()
        }
    };

    let momentary = if active_ch == 1 {
        f64::from_bits(atomics.momentary_b_bits.load(Ordering::Acquire))
    } else {
        f64::from_bits(atomics.momentary_a_bits.load(Ordering::Acquire))
    };

    PlaybackStateSnapshot {
        is_playing: atomics.is_playing.load(Ordering::Acquire),
        active_channel: if active_ch == 1 { "B" } else { "A" }.to_string(),
        has_a: true,
        has_b: meta.has_b_disk || live_dsp_enabled,
        position_seconds: (frame as f64) / sr,
        duration_seconds: (meta.total_frames as f64) / sr,
        loop_enabled,
        loop_start_seconds: (l_start as f64) / sr,
        loop_end_seconds: (l_end as f64) / sr,
        loudness_match,
        gain_a_db: gain_db(ga),
        gain_b_db: gain_db(gb),
        compensation_db: if loudness_match { compensation_db } else { 0.0 },
        lufs_a,
        lufs_b,
        momentary_lufs: momentary.clamp(LUFS_SILENCE_FLOOR as f64, 0.0),
        device_name: Some(device_name.to_string()),
        path_a: Some(path_a.to_string()),
        path_b: path_b.map(|s| s.to_string()),
        live_dsp_enabled,
        gr_comp_db: f32::from_bits(atomics.gr_comp_bits.load(Ordering::Acquire)) as f64,
        gr_deesser_db: f32::from_bits(atomics.gr_deesser_bits.load(Ordering::Acquire)) as f64,
        gr_expander_db: f32::from_bits(atomics.gr_expander_bits.load(Ordering::Acquire)) as f64,
        gr_limiter_db: f32::from_bits(atomics.gr_limiter_bits.load(Ordering::Acquire)) as f64,
        gr_dyneq_db: f32::from_bits(atomics.gr_dyneq_bits.load(Ordering::Acquire)) as f64,
    }
}

fn snapshot_from_active(act: &ActivePlayback) -> PlaybackStateSnapshot {
    snapshot_from_atomics(
        &act.device_name,
        &act.path_a,
        act.path_b.as_deref(),
        &act.track_meta,
        &act.atomics,
    )
}

pub fn compute_loudness_gains(
    peak_a: f32,
    peak_b: f32,
    lufs_a: Option<f64>,
    lufs_b: Option<f64>,
    has_b: bool,
) -> (f32, f32, f32, f32, f64) {
    let safe_peak_a = peak_a.max(1e-4);
    let safe_peak_b = peak_b.max(1e-4);

    let ceiling = 0.95f32;
    let un_trim = (ceiling / safe_peak_a.max(safe_peak_b)).min(1.0);
    let un_ga = un_trim;
    let un_gb = un_trim;

    if !has_b {
        return (un_ga, un_gb, un_ga, un_gb, 0.0);
    }

    let (Some(la), Some(lb)) = (lufs_a, lufs_b) else {
        return (un_ga, un_gb, un_ga, un_gb, 0.0);
    };

    if !la.is_finite() || !lb.is_finite() || la <= -65.0 || lb <= -65.0 {
        return (un_ga, un_gb, un_ga, un_gb, 0.0);
    }

    let raw_comp_db = (lb - la).clamp(-24.0, 24.0);
    let rel_gain_a = 10.0f32.powf((raw_comp_db as f32) / 20.0);
    let peak_after_a = safe_peak_a * rel_gain_a;
    let peak_after_b = safe_peak_b;
    let shared_trim = (ceiling / peak_after_a.max(peak_after_b)).min(1.0);

    (
        rel_gain_a * shared_trim,
        shared_trim,
        un_ga,
        un_gb,
        raw_comp_db,
    )
}

fn create_streaming_resampler(src_sr: u32, dst_sr: u32) -> Option<Async<f32>> {
    if src_sr == dst_sr || src_sr == 0 || dst_sr == 0 {
        return None;
    }
    let params = SincInterpolationParameters::new(96, WindowFunction::BlackmanHarris2)
        .f_cutoff(0.94)
        .oversampling_factor(128)
        .interpolation(SincInterpolationType::Cubic);
    Async::<f32>::new_sinc(
        dst_sr as f64 / src_sr as f64,
        1.1,
        &params,
        WORKER_CHUNK_FRAMES,
        2,
        FixedAsync::Input,
    )
    .ok()
}

struct TrackStreamReader {
    track: MappedWaveTrack,
    resampler: Option<Async<f32>>,
    src_sr: u32,
    dst_sr: u32,
    src_cursor: u64,
    in_scratch: Vec<f32>,
    out_scratch: Vec<f32>,
}

impl TrackStreamReader {
    fn new(track: MappedWaveTrack, dst_sr: u32) -> Self {
        let src_sr = track.layout.sample_rate;
        let resampler = create_streaming_resampler(src_sr, dst_sr);
        let in_cap = WORKER_CHUNK_FRAMES * 2;
        let out_cap = resampler
            .as_ref()
            .map(|r| r.output_frames_max().max(WORKER_CHUNK_FRAMES * 4) * 2)
            .unwrap_or(in_cap);
        Self {
            track,
            resampler,
            src_sr,
            dst_sr,
            src_cursor: 0,
            in_scratch: vec![0.0f32; in_cap],
            out_scratch: vec![0.0f32; out_cap],
        }
    }

    fn seek_out_frame(&mut self, out_frame: u64) {
        let src_f = if self.src_sr == self.dst_sr {
            out_frame
        } else {
            ((out_frame as f64) * (self.src_sr as f64) / (self.dst_sr as f64)).round() as u64
        };
        self.src_cursor = src_f.min(self.track.layout.total_frames);
        if let Some(ref mut r) = self.resampler {
            r.reset();
        }
    }

    fn read_next_stereo(&mut self, dst: &mut Vec<f32>, wanted_out_frames: usize) {
        dst.clear();
        if self.resampler.is_none() {
            dst.resize(wanted_out_frames * 2, 0.0);
            self.track
                .read_stereo_block(self.src_cursor, wanted_out_frames, dst);
            self.src_cursor =
                (self.src_cursor + wanted_out_frames as u64).min(self.track.layout.total_frames);
            return;
        }

        let res = self.resampler.as_mut().unwrap();
        while (dst.len() / 2) < wanted_out_frames {
            let needed = res.input_frames_next();
            self.in_scratch.resize(needed * 2, 0.0);
            self.track
                .read_stereo_block(self.src_cursor, needed, &mut self.in_scratch);
            self.src_cursor =
                (self.src_cursor + needed as u64).min(self.track.layout.total_frames);

            let Ok(in_ad) = InterleavedSlice::new(&self.in_scratch, 2, needed) else {
                break;
            };
            let out_cap = self.out_scratch.len() / 2;
            let Ok(mut out_ad) = InterleavedSlice::new_mut(&mut self.out_scratch, 2, out_cap) else {
                break;
            };
            match res.process_into_buffer(&in_ad, &mut out_ad, None) {
                Ok((_, nbr_out)) if nbr_out > 0 => {
                    dst.extend_from_slice(&self.out_scratch[..nbr_out * 2]);
                }
                _ => break,
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_streaming_worker(
    track_a: MappedWaveTrack,
    track_b: Option<MappedWaveTrack>,
    out_sr: u32,
    meta: Arc<PlaybackTrackMeta>,
    atomics: Arc<PlaybackAtomics>,
    live_dsp_shared: Arc<Mutex<LiveDspShared>>,
    mut frame_tx: Producer<StereoAbFrame>,
) {
    let mut reader_a = TrackStreamReader::new(track_a, out_sr);
    let mut reader_b = track_b.map(|t| TrackStreamReader::new(t, out_sr));

    let init_params = live_dsp_shared
        .lock()
        .map(|s| s.params.clone())
        .unwrap_or_default();
    let mut live_dsp = LiveDspProcessor::new(out_sr, init_params);
    let mut seen_dsp_gen = atomics.dsp_generation.load(Ordering::Acquire);

    let mut meter_a = EbuR128::new(2, out_sr, Mode::M).ok();
    let mut meter_b = EbuR128::new(2, out_sr, Mode::M).ok();

    let mut worker_epoch = atomics.seek_epoch.load(Ordering::Acquire);
    let mut out_pos_frame = atomics.seek_target_frame.load(Ordering::Acquire);
    reader_a.seek_out_frame(out_pos_frame);
    if let Some(ref mut rb) = reader_b {
        rb.seek_out_frame(out_pos_frame);
    }

    let mut buf_a = Vec::<f32>::with_capacity(WORKER_CHUNK_FRAMES * 4);
    let mut buf_b = Vec::<f32>::with_capacity(WORKER_CHUNK_FRAMES * 4);
    let mut staged_frames = Vec::<StereoAbFrame>::with_capacity(WORKER_CHUNK_FRAMES * 2);
    let mut staged_idx = 0usize;

    while !atomics.shutdown.load(Ordering::Acquire) {
        let target_epoch = atomics.seek_epoch.load(Ordering::Acquire);
        if target_epoch != worker_epoch {
            worker_epoch = target_epoch;
            out_pos_frame = atomics.seek_target_frame.load(Ordering::Acquire);
            reader_a.seek_out_frame(out_pos_frame);
            if let Some(ref mut rb) = reader_b {
                rb.seek_out_frame(out_pos_frame);
            }
            live_dsp.reset_state();
            if let Some(ref mut ma) = meter_a {
                ma.reset();
            }
            if let Some(ref mut mb) = meter_b {
                mb.reset();
            }
            staged_frames.clear();
            staged_idx = 0;
        }

        // Check lock-free live DSP parameter updates cleanly between blocks.
        let latest_dsp_gen = atomics.dsp_generation.load(Ordering::Acquire);
        if latest_dsp_gen != seen_dsp_gen {
            if let Ok(shared) = live_dsp_shared.try_lock() {
                live_dsp.update_params(shared.params.clone());
                seen_dsp_gen = shared.generation;
            }
        }

        let live_on = atomics.live_dsp_enabled.load(Ordering::Acquire);
        let loop_on = atomics.loop_enabled.load(Ordering::Acquire);
        let loop_start = atomics.loop_start_frame.load(Ordering::Acquire);
        let loop_end = atomics
            .loop_end_frame
            .load(Ordering::Acquire)
            .min(meta.total_frames);

        // Push any already-staged frames first before reading more mmap chunks.
        while staged_idx < staged_frames.len() && frame_tx.slots() > 0 {
            if frame_tx.push(staged_frames[staged_idx]).is_ok() {
                staged_idx += 1;
            } else {
                break;
            }
        }

        if staged_idx < staged_frames.len() {
            std::thread::sleep(Duration::from_millis(3));
            continue;
        }

        if frame_tx.slots() < WORKER_CHUNK_FRAMES {
            std::thread::sleep(Duration::from_millis(4));
            continue;
        }

        if loop_on && out_pos_frame >= loop_end && loop_end > loop_start {
            out_pos_frame = loop_start;
            reader_a.seek_out_frame(out_pos_frame);
            if let Some(ref mut rb) = reader_b {
                rb.seek_out_frame(out_pos_frame);
            }
            live_dsp.reset_state();
        }

        reader_a.read_next_stereo(&mut buf_a, WORKER_CHUNK_FRAMES);
        let produced_frames = (buf_a.len() / 2).max(WORKER_CHUNK_FRAMES);
        if buf_a.len() < produced_frames * 2 {
            buf_a.resize(produced_frames * 2, 0.0);
        }

        if live_on {
            buf_b.clear();
            buf_b.extend_from_slice(&buf_a[..produced_frames * 2]);
            let tel = live_dsp.process_stereo_block(&mut buf_b);
            atomics
                .gr_comp_bits
                .store(tel.gr_comp_db.to_bits(), Ordering::Release);
            atomics
                .gr_deesser_bits
                .store(tel.gr_deesser_db.to_bits(), Ordering::Release);
            atomics
                .gr_expander_bits
                .store(tel.gr_expander_db.to_bits(), Ordering::Release);
            atomics
                .gr_limiter_bits
                .store(tel.gr_limiter_db.to_bits(), Ordering::Release);
            atomics
                .gr_dyneq_bits
                .store(tel.gr_dyneq_db.to_bits(), Ordering::Release);
        } else if let Some(ref mut rb) = reader_b {
            rb.read_next_stereo(&mut buf_b, produced_frames);
            if buf_b.len() < produced_frames * 2 {
                buf_b.resize(produced_frames * 2, 0.0);
            }
            atomics.gr_comp_bits.store(0, Ordering::Release);
            atomics.gr_deesser_bits.store(0, Ordering::Release);
            atomics.gr_expander_bits.store(0, Ordering::Release);
            atomics.gr_limiter_bits.store(0, Ordering::Release);
            atomics.gr_dyneq_bits.store(0, Ordering::Release);
        } else {
            buf_b.clear();
            buf_b.extend_from_slice(&buf_a[..produced_frames * 2]);
        }

        if atomics.is_playing.load(Ordering::Relaxed) {
            if let Some(ref mut ma) = meter_a {
                let _ = ma.add_frames_f32(&buf_a[..produced_frames * 2]);
                if let Ok(m) = ma.loudness_momentary() {
                    if m.is_finite() {
                        atomics.momentary_a_bits.store(m.to_bits(), Ordering::Release);
                    }
                }
            }
            if let Some(ref mut mb) = meter_b {
                let _ = mb.add_frames_f32(&buf_b[..produced_frames * 2]);
                if let Ok(m) = mb.loudness_momentary() {
                    if m.is_finite() {
                        atomics.momentary_b_bits.store(m.to_bits(), Ordering::Release);
                    }
                }
            }
        }

        staged_frames.clear();
        staged_idx = 0;
        for f in 0..produced_frames {
            let cur_out_f = out_pos_frame.min(meta.total_frames);
            staged_frames.push(StereoAbFrame {
                a_l: buf_a[f * 2],
                a_r: buf_a[f * 2 + 1],
                b_l: buf_b[f * 2],
                b_r: buf_b[f * 2 + 1],
                out_frame: cur_out_f,
                epoch: worker_epoch,
            });
            if out_pos_frame < meta.total_frames {
                out_pos_frame += 1;
            }
            if loop_on && out_pos_frame >= loop_end && loop_end > loop_start {
                out_pos_frame = loop_start;
                reader_a.seek_out_frame(out_pos_frame);
                if let Some(ref mut rb) = reader_b {
                    rb.seek_out_frame(out_pos_frame);
                }
                live_dsp.reset_state();
            }
        }
    }
}

struct RtMixerState {
    meta: Arc<PlaybackTrackMeta>,
    atomics: Arc<PlaybackAtomics>,
    cmd_rx: Consumer<PlaybackCommand>,
    frame_rx: Consumer<StereoAbFrame>,
    target_playing: bool,
    target_channel: u8,
    switch_mix: f32,
    switch_step: f32,
    transport_gain: f32,
    transport_step: f32,
    loudness_match: bool,
    last_good_frame: StereoAbFrame,
}

impl RtMixerState {
    fn new(
        meta: Arc<PlaybackTrackMeta>,
        atomics: Arc<PlaybackAtomics>,
        cmd_rx: Consumer<PlaybackCommand>,
        frame_rx: Consumer<StereoAbFrame>,
    ) -> Self {
        let sr = (meta.sample_rate as f32).max(8_000.0);
        let init_ch = atomics.active_channel.load(Ordering::Acquire);
        let init_playing = atomics.is_playing.load(Ordering::Acquire);
        let init_match = atomics.loudness_match.load(Ordering::Acquire);

        Self {
            meta,
            atomics,
            cmd_rx,
            frame_rx,
            target_playing: init_playing,
            target_channel: init_ch,
            switch_mix: if init_ch == 1 { 1.0 } else { 0.0 },
            switch_step: 1.0 / ((sr * SWITCH_FADE_MS * 0.001).max(1.0)),
            transport_gain: if init_playing { 1.0 } else { 0.0 },
            transport_step: 1.0 / ((sr * TRANSPORT_FADE_MS * 0.001).max(1.0)),
            loudness_match: init_match,
            last_good_frame: StereoAbFrame::default(),
        }
    }

    #[inline]
    fn drain_commands(&mut self) {
        while let Ok(cmd) = self.cmd_rx.pop() {
            match cmd {
                PlaybackCommand::SetPlaying(p) => self.target_playing = p,
                PlaybackCommand::SetChannel(c) => self.target_channel = c,
                PlaybackCommand::SetLoudnessMatch(m) => self.loudness_match = m,
            }
        }
    }

    #[inline]
    fn render_interleaved_f32(&mut self, out: &mut [f32]) {
        let ch = self.meta.channels.max(1);
        let frames = out.len() / ch;
        self.drain_commands();

        if self.atomics.shutdown.load(Ordering::Relaxed) {
            out.fill(0.0);
            return;
        }

        let target_epoch = self.atomics.seek_epoch.load(Ordering::Acquire);
        let (ga, gb) = self.atomics.gains(self.loudness_match);
        let total = self.meta.total_frames;
        let loop_on = self.atomics.loop_enabled.load(Ordering::Acquire);
        let mut reported_frame = self.atomics.current_frame.load(Ordering::Acquire);

        for f in 0..frames {
            let tgt_mix = if self.target_channel == 1 { 1.0 } else { 0.0 };
            if (self.switch_mix - tgt_mix).abs() <= self.switch_step {
                self.switch_mix = tgt_mix;
            } else if self.switch_mix < tgt_mix {
                self.switch_mix += self.switch_step;
            } else {
                self.switch_mix -= self.switch_step;
            }

            let tgt_t = if self.target_playing { 1.0 } else { 0.0 };
            if (self.transport_gain - tgt_t).abs() <= self.transport_step {
                self.transport_gain = tgt_t;
            } else if self.transport_gain < tgt_t {
                self.transport_gain += self.transport_step;
            } else {
                self.transport_gain -= self.transport_step;
            }

            let active_audio = self.target_playing || self.transport_gain > 0.0001;
            if !active_audio {
                for c in 0..ch {
                    out[f * ch + c] = 0.0;
                }
                continue;
            }

            let mut cur_frame = self.last_good_frame;
            while let Ok(pkt) = self.frame_rx.pop() {
                if pkt.epoch == target_epoch {
                    cur_frame = pkt;
                    self.last_good_frame = pkt;
                    reported_frame = pkt.out_frame;
                    break;
                }
            }

            if !loop_on && reported_frame >= total.saturating_sub(1) && self.target_playing {
                self.target_playing = false;
                self.atomics.is_playing.store(false, Ordering::Release);
            }

            let angle = self.switch_mix * FRAC_PI_2;
            let weight_a = angle.cos();
            let weight_b = angle.sin();

            let raw_l = (cur_frame.a_l * ga) * weight_a + (cur_frame.b_l * gb) * weight_b;
            let raw_r = (cur_frame.a_r * ga) * weight_a + (cur_frame.b_r * gb) * weight_b;
            let s_l = (raw_l * self.transport_gain).clamp(-0.995, 0.995);
            let s_r = (raw_r * self.transport_gain).clamp(-0.995, 0.995);

            if ch == 1 {
                out[f] = 0.5 * (s_l + s_r);
            } else {
                out[f * ch] = s_l;
                out[f * ch + 1] = s_r;
                for c in 2..ch {
                    out[f * ch + c] = 0.0;
                }
            }
        }

        self.atomics.current_frame.store(reported_frame, Ordering::Release);
    }
}

fn build_output_stream_typed<S>(
    device: &Device,
    config: &StreamConfig,
    mut mixer: RtMixerState,
    mut scratch: Vec<f32>,
    atomics: Arc<PlaybackAtomics>,
) -> Result<cpal::Stream, String>
where
    S: SizedSample + cpal::FromSample<f32>,
{
    device
        .build_output_stream(
            config.clone(),
            move |data: &mut [S], _info: &cpal::OutputCallbackInfo| {
                if atomics.shutdown.load(Ordering::Relaxed) {
                    data.fill(S::EQUILIBRIUM);
                    return;
                }
                let n = data.len();
                if n > scratch.len() {
                    data.fill(S::EQUILIBRIUM);
                    return;
                }
                mixer.render_interleaved_f32(&mut scratch[..n]);
                for (dst, &val) in data.iter_mut().zip(&scratch[..n]) {
                    *dst = S::from_sample(val);
                }
            },
            move |err| {
                eprintln!("[audio:playback] Advertencia cpal output: {err}");
            },
            None,
        )
        .map_err(|e| format!("No se pudo abrir stream de salida PipeWire: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn run_output_supervisor(
    device: Device,
    config: StreamConfig,
    sample_format: SampleFormat,
    meta: Arc<PlaybackTrackMeta>,
    atomics: Arc<PlaybackAtomics>,
    cmd_rx: Consumer<PlaybackCommand>,
    frame_rx: Consumer<StereoAbFrame>,
    ready_tx: mpsc::SyncSender<Result<(), String>>,
    stop_rx: mpsc::Receiver<()>,
) {
    let mixer = RtMixerState::new(meta, Arc::clone(&atomics), cmd_rx, frame_rx);
    let scratch = vec![0.0f32; 16_384];

    let stream_res = match sample_format {
        SampleFormat::F32 => build_output_stream_typed::<f32>(&device, &config, mixer, scratch, Arc::clone(&atomics)),
        SampleFormat::I16 => build_output_stream_typed::<i16>(&device, &config, mixer, scratch, Arc::clone(&atomics)),
        SampleFormat::I32 => build_output_stream_typed::<i32>(&device, &config, mixer, scratch, Arc::clone(&atomics)),
        SampleFormat::U16 => build_output_stream_typed::<u16>(&device, &config, mixer, scratch, Arc::clone(&atomics)),
        other => {
            let _ = ready_tx.send(Err(format!("Formato de salida no soportado: {other:?}")));
            return;
        }
    };

    let stream = match stream_res {
        Ok(s) => s,
        Err(e) => {
            let _ = ready_tx.send(Err(e));
            return;
        }
    };

    let mut stream_running = atomics.is_playing.load(Ordering::Acquire);
    if stream_running {
        if let Err(e) = stream.play() {
            let _ = ready_tx.send(Err(format!("No se pudo iniciar reproducción en PipeWire: {e}")));
            return;
        }
    } else {
        let _ = stream.pause();
    }

    let _ = ready_tx.send(Ok(()));

    let mut idle_since: Option<Instant> = if stream_running { None } else { Some(Instant::now()) };
    loop {
        if stop_rx.recv_timeout(Duration::from_millis(15)).is_ok() {
            break;
        }
        if atomics.shutdown.load(Ordering::Acquire) {
            break;
        }
        let want_play = atomics.is_playing.load(Ordering::Acquire);
        if want_play {
            idle_since = None;
            if !stream_running {
                let _ = stream.play();
                stream_running = true;
            }
        } else {
            let start = idle_since.get_or_insert_with(Instant::now);
            if stream_running && start.elapsed() >= Duration::from_millis(IDLE_AUTO_PAUSE_MS) {
                let _ = stream.pause();
                stream_running = false;
            }
        }
    }
    drop(stream);
}

fn run_telemetry_emitter(
    app_handle: AppHandle,
    device_name: String,
    path_a: String,
    path_b: Option<String>,
    meta: Arc<PlaybackTrackMeta>,
    atomics: Arc<PlaybackAtomics>,
) {
    let interval = Duration::from_millis(1000 / TELEMETRY_FPS);
    let mut last_playing = atomics.is_playing.load(Ordering::Acquire);
    let mut last_frame = u64::MAX;
    let mut last_dsp_gen = 0u64;
    let mut last_live_flag = atomics.live_dsp_enabled.load(Ordering::Acquire);

    while !atomics.shutdown.load(Ordering::Acquire) {
        let cur_playing = atomics.is_playing.load(Ordering::Acquire);
        let cur_frame = atomics.current_frame.load(Ordering::Acquire);
        let cur_dsp_gen = atomics.dsp_generation.load(Ordering::Acquire);
        let cur_live_flag = atomics.live_dsp_enabled.load(Ordering::Acquire);

        if cur_playing
            || !last_playing
            || cur_frame != last_frame
            || cur_dsp_gen != last_dsp_gen
            || cur_live_flag != last_live_flag
        {
            let snap = snapshot_from_atomics(
                &device_name,
                &path_a,
                path_b.as_deref(),
                &meta,
                &atomics,
            );
            let _ = app_handle.emit("playback-state", &snap);
            last_playing = cur_playing;
            last_frame = cur_frame;
            last_dsp_gen = cur_dsp_gen;
            last_live_flag = cur_live_flag;
        }
        std::thread::sleep(interval);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn computes_loudness_match_gains_without_clipping() {
        let (ga, gb, _ua, _ub, comp_db) =
            compute_loudness_gains(0.4, 0.85, Some(-28.0), Some(-16.0), true);
        assert!((comp_db - 12.0).abs() < 1e-6);
        assert!((0.4 * ga) <= 0.951);
        assert!((0.85 * gb) <= 0.951);
        let ratio_db = 20.0 * (ga / gb).log10();
        assert!((ratio_db - 12.0).abs() < 1e-4);
    }

    #[test]
    fn mapped_wave_track_streams_without_full_heap_copy() {
        let tmp = std::env::temp_dir().join("vs_mmap_stream_test.wav");
        {
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: 48_000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let mut w = hound::WavWriter::create(&tmp, spec).unwrap();
            for i in 0..4096 {
                let s = ((i as f32) * 0.01).sin() * 0.4;
                w.write_sample(s).unwrap();
                w.write_sample(-s).unwrap();
            }
            w.finalize().unwrap();
        }
        let m = MappedWaveTrack::open(&tmp).expect("open mmap track");
        assert_eq!(m.layout.total_frames, 4096);
        assert!(m.peak_linear > 0.35);
        let mut reader = TrackStreamReader::new(m, 44_100);
        let mut dst = Vec::new();
        reader.read_next_stereo(&mut dst, 512);
        assert!(dst.len() >= 512 * 2);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn query_peaks_and_rust_spectrogram_on_synthetic_wav() {
        let tmp: PathBuf = std::env::temp_dir().join("vs_peaks_spec_test.wav");
        {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 48_000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let mut w = hound::WavWriter::create(&tmp, spec).unwrap();
            for i in 0..48_000 {
                let s = (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / 48_000.0).sin() * 0.6;
                w.write_sample(s).unwrap();
            }
            w.finalize().unwrap();
        }
        let peaks = crate::audio::peaks::query_waveform_peaks(&tmp, None, None, 200)
            .expect("query peaks");
        assert_eq!(peaks.bins.len(), 200);
        let spec = crate::audio::peaks::compute_rust_spectrogram(&tmp, None, None, None, 64, 48)
            .expect("rust spectrogram");
        assert_eq!(spec.width, 64);
        assert_eq!(spec.height, 48);
        assert!(!spec.bins_b64.is_empty());
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(crate::audio::peaks::peaks_cache_path(&tmp));
    }

    #[test]
    fn mapped_wave_track_maps_one_hour_wav_with_low_rss() {
        use std::io::Write;
        fn read_vm_rss_kb() -> u64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|txt| {
                    txt.lines()
                        .find(|l| l.starts_with("VmRSS:"))
                        .and_then(|l| l.split_whitespace().nth(1))
                        .and_then(|v| v.parse::<u64>().ok())
                })
                .unwrap_or(0)
        }

        // Sparse 60-minute stereo 48 kHz f32 WAV (~1.38 GB virtual PCM data).
        let frames_60m: u64 = 48_000 * 3600;
        let data_bytes_60m: u32 = (frames_60m * 2 * 4) as u32;
        let riff_size_60m: u32 = data_bytes_60m + 36;
        let tmp = std::env::temp_dir().join("vs_60m_sparse_test.wav");
        {
            let mut f = File::create(&tmp).unwrap();
            let mut hdr = Vec::with_capacity(44);
            hdr.extend_from_slice(b"RIFF");
            hdr.extend_from_slice(&riff_size_60m.to_le_bytes());
            hdr.extend_from_slice(b"WAVE");
            hdr.extend_from_slice(b"fmt ");
            hdr.extend_from_slice(&16u32.to_le_bytes());
            hdr.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
            hdr.extend_from_slice(&2u16.to_le_bytes());
            hdr.extend_from_slice(&48_000u32.to_le_bytes());
            hdr.extend_from_slice(&(48_000u32 * 8).to_le_bytes());
            hdr.extend_from_slice(&8u16.to_le_bytes());
            hdr.extend_from_slice(&32u16.to_le_bytes());
            hdr.extend_from_slice(b"data");
            hdr.extend_from_slice(&data_bytes_60m.to_le_bytes());
            f.write_all(&hdr).unwrap();
            f.set_len(44 + (data_bytes_60m as u64)).unwrap();
        }

        let rss_before_kb = read_vm_rss_kb();
        let t0 = std::time::Instant::now();
        let track = MappedWaveTrack::open(&tmp).expect("mmap 1.38 GB 60m WAV");
        let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut reader = TrackStreamReader::new(track, 48_000);
        reader.seek_out_frame(frames_60m / 2);
        let mut buf = Vec::new();
        reader.read_next_stereo(&mut buf, 1024);
        assert_eq!(buf.len(), 2048);
        let rss_after_kb = read_vm_rss_kb();
        let delta_mb = (rss_after_kb.saturating_sub(rss_before_kb)) as f64 / 1024.0;
        println!(
            "BENCH_60MIN_MMAP: file_mb=1318.4, open_ms={open_ms:.2}, rss_before_mb={:.1}, rss_after_mb={:.1}, delta_mb={delta_mb:.2}",
            rss_before_kb as f64 / 1024.0,
            rss_after_kb as f64 / 1024.0,
        );
        let _ = std::fs::remove_file(&tmp);
        assert!(delta_mb < 24.0, "expected low mmap delta RSS < 24 MB, got {delta_mb:.2} MB");
    }
}
