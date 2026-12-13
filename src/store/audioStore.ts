import { invoke } from "@tauri-apps/api/core";
import { create } from "zustand";

export interface AudioDeviceInfo {
  id: string;
  name: string;
  kind: "input" | "output";
  is_default: boolean;
  is_pipewire: boolean;
  supports_48khz: boolean;
  supports_f32: boolean;
  preferred_sample_rate: number;
  max_channels: number;
  supported_sample_rates: number[];
}

export interface AudioDevicesSnapshot {
  host_name: string;
  inputs: AudioDeviceInfo[];
  outputs: AudioDeviceInfo[];
}

export interface AudioLevelEvent {
  is_recording: boolean;
  rms: number;
  peak: number;
  rms_db: number;
  peak_db: number;
  clipped: boolean;
  elapsed_seconds: number;
  dropped_samples: number;
}

export type InputChannelMode = "auto" | "ch1" | "ch2" | "stereo";

export interface RecordingStatus {
  is_recording: boolean;
  device_name: string | null;
  sample_rate: number | null;
  channels: number | null;
  hw_channels: number | null;
  channel_mode: string | null;
  monitor_enabled: boolean;
  output_path: string | null;
  started_at_ms: number | null;
}

export interface AudioClipInfo {
  id: string;
  name: string;
  source_path: string;
  session_wav_path: string;
  origin: "recorded" | "imported" | string;
  sample_rate: number;
  channels: number;
  bits_per_sample: number;
  sample_format: string;
  duration_seconds: number;
  file_size_bytes: number;
  normalized_by_ffmpeg: boolean;
  created_at_ms: number;
}

interface AudioState {
  devices: AudioDevicesSnapshot | null;
  selectedInputId: string;
  selectedOutputId: string;
  inputChannelMode: InputChannelMode;
  monitorInputEnabled: boolean;
  devicesLoading: boolean;
  recording: RecordingStatus;
  isBusyRecording: boolean;
  isImporting: boolean;
  clips: AudioClipInfo[];
  selectedClipId: string | null;
  error: string | null;
  notice: string | null;

  loadDevices: () => Promise<void>;
  setSelectedInputId: (id: string) => void;
  setSelectedOutputId: (id: string) => void;
  setInputChannelMode: (mode: InputChannelMode) => void;
  setMonitorInputEnabled: (enabled: boolean) => Promise<void>;
  startRecording: () => Promise<void>;
  stopRecording: () => Promise<void>;
  importPaths: (paths: string[]) => Promise<void>;
  registerProcessedClip: (clip: AudioClipInfo) => void;
  selectClip: (id: string) => void;
  clearError: () => void;
  setNotice: (msg: string | null) => void;
}

const IDLE_RECORDING: RecordingStatus = {
  is_recording: false,
  device_name: null,
  sample_rate: null,
  channels: null,
  hw_channels: null,
  channel_mode: null,
  monitor_enabled: false,
  output_path: null,
  started_at_ms: null,
};

export const useAudioStore = create<AudioState>((set, get) => ({
  devices: null,
  selectedInputId: "",
  selectedOutputId: "",
  inputChannelMode: "auto",
  monitorInputEnabled: false,
  devicesLoading: false,
  recording: IDLE_RECORDING,
  isBusyRecording: false,
  isImporting: false,
  clips: [],
  selectedClipId: null,
  error: null,
  notice: null,

  loadDevices: async () => {
    set({ devicesLoading: true });
    try {
      const snapshot = await invoke<AudioDevicesSnapshot>("list_devices");
      set((state) => {
        const inputExists = snapshot.inputs.some(
          (d) => d.id === state.selectedInputId
        );
        const outputExists = snapshot.outputs.some(
          (d) => d.id === state.selectedOutputId
        );

        // Backend sorts inputs with concrete physical PipeWire sources ahead of `input_default`
        // so desktop `.monitor` default sources do not silently hijack microphone capture.
        const defaultInput = snapshot.inputs[0]?.id ?? "";
        const defaultOutput =
          snapshot.outputs.find((d) => d.is_default)?.id ??
          snapshot.outputs[0]?.id ??
          "";

        return {
          devices: snapshot,
          selectedInputId: inputExists ? state.selectedInputId : defaultInput,
          selectedOutputId: outputExists
            ? state.selectedOutputId
            : defaultOutput,
          error: null,
        };
      });
    } catch (err) {
      set({
        error: err instanceof Error ? err.message : String(err),
      });
    } finally {
      set({ devicesLoading: false });
    }
  },

  setSelectedInputId: (id) => set({ selectedInputId: id }),
  setSelectedOutputId: (id) => set({ selectedOutputId: id }),
  setInputChannelMode: (mode) => set({ inputChannelMode: mode }),

  setMonitorInputEnabled: async (enabled) => {
    set({ monitorInputEnabled: enabled });
    if (get().recording.is_recording) {
      try {
        const next = await invoke<RecordingStatus>("set_recording_monitor", {
          enabled,
        });
        set({ recording: next, monitorInputEnabled: next.monitor_enabled });
      } catch (err) {
        set({
          monitorInputEnabled: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    }
  },

  startRecording: async () => {
    const {
      selectedInputId,
      selectedOutputId,
      inputChannelMode,
      monitorInputEnabled,
      isBusyRecording,
      recording,
    } = get();
    if (isBusyRecording || recording.is_recording) return;

    set({ isBusyRecording: true, error: null, notice: null });
    try {
      const next = await invoke<RecordingStatus>("start_recording", {
        deviceId: selectedInputId || null,
        channelMode: inputChannelMode,
        monitorEnabled: monitorInputEnabled,
        monitorDeviceId: selectedOutputId || null,
      });
      set({
        recording: next,
        notice: `Grabando desde ${next.device_name ?? "micrófono"} a ${next.sample_rate ?? 48000} Hz (${next.channels ?? 1}ch, 32-bit float)`,
      });
    } catch (err) {
      set({
        error: err instanceof Error ? err.message : String(err),
      });
    } finally {
      set({ isBusyRecording: false });
    }
  },

  stopRecording: async () => {
    const { isBusyRecording, recording } = get();
    if (isBusyRecording || !recording.is_recording) return;

    set({ isBusyRecording: true, error: null });
    try {
      const clip = await invoke<AudioClipInfo>("stop_recording");
      set((state) => ({
        recording: IDLE_RECORDING,
        clips: [clip, ...state.clips],
        selectedClipId: clip.id,
        notice: `Grabación guardada: ${clip.name} (${clip.duration_seconds.toFixed(1)} s)`,
      }));
    } catch (err) {
      set({
        recording: IDLE_RECORDING,
        error: err instanceof Error ? err.message : String(err),
      });
    } finally {
      set({ isBusyRecording: false });
    }
  },

  importPaths: async (paths) => {
    if (paths.length === 0) return;
    set({ isImporting: true, error: null, notice: null });
    try {
      const imported = await invoke<AudioClipInfo[]>("import_audio_files", {
        paths,
      });
      set((state) => ({
        clips: [...imported, ...state.clips],
        selectedClipId: imported[0]?.id ?? state.selectedClipId,
        notice:
          imported.length === 1
            ? `Importado: ${imported[0].name}`
            : `${imported.length} archivos importados a 48 kHz / 32-bit float`,
      }));
    } catch (err) {
      set({
        error: err instanceof Error ? err.message : String(err),
      });
    } finally {
      set({ isImporting: false });
    }
  },

  registerProcessedClip: (clip) =>
    set((state) => ({
      clips: [
        clip,
        ...state.clips.filter(
          (c) => c.session_wav_path !== clip.session_wav_path
        ),
      ],
      notice: `DSP completado: ${clip.name}`,
    })),

  selectClip: (id) => set({ selectedClipId: id }),
  clearError: () => set({ error: null }),
  setNotice: (msg) => set({ notice: msg }),
}));
