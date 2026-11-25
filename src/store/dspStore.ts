import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { create } from "zustand";
import { useAudioStore, type AudioClipInfo } from "./audioStore";

export type AiModelId = "none" | "deepfilter3" | "resemble_enhance";

export interface AiRestoreParams {
  model: AiModelId;
  dry_wet: number;
  intensity: number;
  pre_condition_ai: boolean;
  post_ai_expander: boolean;
  deepfilter_post_filter: boolean;
  resemble_denoise_only: boolean;
  resemble_nfe: number;
  resemble_tau: number;
  chunk_seconds: number;
  overlap_seconds: number;
}

export interface AiModelInfo {
  id: "deepfilter3" | "resemble_enhance";
  name: string;
  description: string;
  estimated_size_mb: number;
  downloaded: boolean;
  local_dir: string;
  supports_cpu_fast: boolean;
}

export interface AudioAnalysis {
  sample_rate: number;
  channels: number;
  duration_seconds: number;
  integrated_lufs: number;
  short_term_lufs_max: number;
  short_term_lufs_mean: number;
  lra: number;
  true_peak_dbtp: number;
  sample_peak_db: number;
  silence_ratio: number;
  peak_linear: number;
  waveform_peaks: number[];
}

export interface DspParams {
  auto_input_level: boolean;
  hpf_enabled: boolean;
  hpf_freq_hz: number;
  hpf_slope_db: number;
  denoise_enabled: boolean;
  denoise_strength_db: number;
  gate_enabled: boolean;
  gate_auto_threshold: boolean;
  gate_threshold_db: number;
  gate_ratio: number;
  deesser_enabled: boolean;
  deesser_low_hz: number;
  deesser_high_hz: number;
  deesser_threshold_db: number;
  deesser_ratio: number;
  deesser_max_reduction_db: number;
  eq_enabled: boolean;
  eq_low_shelf_hz: number;
  eq_low_shelf_db: number;
  eq_mud_cut_hz: number;
  eq_mud_cut_db: number;
  eq_mud_cut_q: number;
  eq_presence_hz: number;
  eq_presence_db: number;
  eq_presence_q: number;
  eq_high_shelf_hz: number;
  eq_high_shelf_db: number;
  compressor_enabled: boolean;
  compressor_threshold_db: number;
  compressor_ratio: number;
  compressor_attack_ms: number;
  compressor_release_ms: number;
  target_lufs: number;
  true_peak_ceiling_dbtp: number;
}

export interface DspPreset {
  id: string;
  name: string;
  subtitle: string;
  badge: string;
  params: DspParams;
}

export interface DspProgressEvent {
  type: "progress";
  job_id: string;
  percent: number;
  stage: string;
  label: string;
}

export interface SidecarProcessResponse {
  job_id: string;
  input_path: string;
  output_path: string;
  before: AudioAnalysis;
  after: AudioAnalysis;
  processing_time_ms: number;
  applied_params: DspParams;
  applied_ai?: AiRestoreParams;
}

export interface ProcessDspResult {
  process: SidecarProcessResponse;
  output_clip: AudioClipInfo;
}

export const DEFAULT_AI_PARAMS: AiRestoreParams = {
  model: "none",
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
};

export const FALLBACK_AI_MODELS: AiModelInfo[] = [
  {
    id: "deepfilter3",
    name: "DeepFilterNet 3",
    description:
      "Limpieza rápida y ultranatural de ruido estacionario/no estacionario (48 kHz nativo, muy fluido en CPU).",
    estimated_size_mb: 8.7,
    downloaded: false,
    local_dir: "~/.local/share/voicestudio/models/DeepFilterNet3",
    supports_cpu_fast: true,
  },
  {
    id: "resemble_enhance",
    name: "Resemble Enhance",
    description:
      "Restauración generativa completa (Denoiser + Enhancer): elimina eco de habitación y reconstruye agudos.",
    estimated_size_mb: 680.1,
    downloaded: false,
    local_dir: "~/.local/share/voicestudio/models/resemble-enhance/enhancer_stage2",
    supports_cpu_fast: false,
  },
];

export const DEFAULT_DSP_PARAMS: DspParams = {
  auto_input_level: true,
  hpf_enabled: true,
  hpf_freq_hz: 90,
  hpf_slope_db: 24,
  denoise_enabled: false,
  denoise_strength_db: 6,
  gate_enabled: false,
  gate_auto_threshold: true,
  gate_threshold_db: -44,
  gate_ratio: 1.6,
  deesser_enabled: true,
  deesser_low_hz: 5500,
  deesser_high_hz: 8000,
  deesser_threshold_db: -28,
  deesser_ratio: 3.5,
  deesser_max_reduction_db: 10,
  eq_enabled: true,
  eq_low_shelf_hz: 110,
  eq_low_shelf_db: -1.5,
  eq_mud_cut_hz: 240,
  eq_mud_cut_db: -3.5,
  eq_mud_cut_q: 1.0,
  eq_presence_hz: 3000,
  eq_presence_db: 2.0,
  eq_presence_q: 0.9,
  eq_high_shelf_hz: 9500,
  eq_high_shelf_db: 0.0,
  compressor_enabled: true,
  compressor_threshold_db: -17,
  compressor_ratio: 2.4,
  compressor_attack_ms: 8,
  compressor_release_ms: 110,
  target_lufs: -16.0,
  true_peak_ceiling_dbtp: -1.0,
};

export const FALLBACK_PRESETS: DspPreset[] = [
  {
    id: "podcast_studio",
    name: "Podcast Estudio (Estándar)",
    subtitle: "Voz equilibrada, natural y sin artificios · -16.0 LUFS",
    badge: "Recomendado",
    params: DEFAULT_DSP_PARAMS,
  },
  {
    id: "clean_voice_room",
    name: "Claridad / Sala Suave",
    subtitle: "Reducción sutil de soplido y barro sin voz metálica · -16.0 LUFS",
    badge: "Sala",
    params: {
      ...DEFAULT_DSP_PARAMS,
      hpf_freq_hz: 100,
      denoise_enabled: true,
      denoise_strength_db: 8,
      gate_enabled: true,
      gate_threshold_db: -42,
      gate_ratio: 1.6,
      deesser_threshold_db: -29,
      eq_low_shelf_hz: 120,
      eq_low_shelf_db: -2.0,
      eq_mud_cut_db: -4.0,
      eq_presence_db: 2.5,
      eq_high_shelf_hz: 8500,
      eq_high_shelf_db: -1.5,
      compressor_threshold_db: -18,
      compressor_ratio: 2.6,
      compressor_release_ms: 120,
    },
  },
  {
    id: "broadcast_youtube",
    name: "Locución Broadcast / YouTube",
    subtitle: "Alta presencia y pegada controlada para vídeo · -14.0 LUFS",
    badge: "-14 LUFS",
    params: {
      ...DEFAULT_DSP_PARAMS,
      hpf_freq_hz: 85,
      deesser_threshold_db: -27,
      deesser_ratio: 4.0,
      eq_low_shelf_hz: 105,
      eq_low_shelf_db: 0.0,
      eq_mud_cut_db: -3.0,
      eq_presence_hz: 3100,
      eq_presence_db: 2.5,
      eq_high_shelf_db: 0.5,
      compressor_threshold_db: -19,
      compressor_ratio: 3.2,
      compressor_attack_ms: 5,
      compressor_release_ms: 85,
      target_lufs: -14.0,
    },
  },
  {
    id: "natural_mono",
    name: "Voz Natural / Transparente",
    subtitle: "Control dinámico transparente sin colorear · -19.0 LUFS",
    badge: "-19 LUFS",
    params: {
      ...DEFAULT_DSP_PARAMS,
      hpf_freq_hz: 75,
      hpf_slope_db: 18,
      gate_threshold_db: -48,
      gate_ratio: 1.5,
      deesser_threshold_db: -26,
      deesser_ratio: 3.0,
      deesser_max_reduction_db: 8,
      eq_low_shelf_db: 0.0,
      eq_mud_cut_db: -1.5,
      eq_presence_db: 1.0,
      eq_high_shelf_hz: 10000,
      eq_high_shelf_db: 0.0,
      compressor_threshold_db: -20,
      compressor_ratio: 2.0,
      compressor_attack_ms: 12,
      compressor_release_ms: 130,
      target_lufs: -19.0,
    },
  },
];

interface DspState {
  presets: DspPreset[];
  activePresetId: string | "custom";
  params: DspParams;
  aiModels: AiModelInfo[];
  aiParams: AiRestoreParams;
  downloadingModelId: string | null;
  analysesByPath: Record<string, AudioAnalysis>;
  resultsByInputPath: Record<string, SidecarProcessResponse>;
  analyzingPath: string | null;
  isProcessing: boolean;
  progress: DspProgressEvent | null;
  dspError: string | null;

  loadPresets: () => Promise<void>;
  loadAiModels: () => Promise<void>;
  downloadAiModel: (modelId: "deepfilter3" | "resemble_enhance") => Promise<void>;
  updateAiParam: <K extends keyof AiRestoreParams>(
    key: K,
    value: AiRestoreParams[K]
  ) => void;
  applyPreset: (presetId: string) => void;
  updateParam: <K extends keyof DspParams>(key: K, value: DspParams[K]) => void;
  resetParams: () => void;
  initProgressBridge: () => Promise<() => void>;
  analyzeClip: (inputPath: string) => Promise<void>;
  processClip: (inputPath: string) => Promise<void>;
  clearDspError: () => void;
}

export const useDspStore = create<DspState>((set, get) => ({
  presets: FALLBACK_PRESETS,
  activePresetId: "podcast_studio",
  params: DEFAULT_DSP_PARAMS,
  aiModels: FALLBACK_AI_MODELS,
  aiParams: DEFAULT_AI_PARAMS,
  downloadingModelId: null,
  analysesByPath: {},
  resultsByInputPath: {},
  analyzingPath: null,
  isProcessing: false,
  progress: null,
  dspError: null,

  loadPresets: async () => {
    try {
      const list = await invoke<DspPreset[]>("get_dsp_presets");
      if (list.length > 0) {
        set((state) => {
          const current = list.find((p) => p.id === state.activePresetId);
          return {
            presets: list,
            params: current ? { ...current.params } : state.params,
          };
        });
      }
    } catch {
      // Fallback presets remain available if sidecar is still booting
    }
  },

  loadAiModels: async () => {
    try {
      const models = await invoke<AiModelInfo[]>("get_ai_models");
      if (models.length > 0) {
        set({ aiModels: models });
      }
    } catch {
      // Fallback metadata remains until sidecar ready
    }
  },

  downloadAiModel: async (modelId) => {
    if (get().downloadingModelId || get().isProcessing) return;
    const jobId = `dl_${modelId}_${Date.now()}`;
    set({
      downloadingModelId: modelId,
      dspError: null,
      progress: {
        type: "progress",
        job_id: jobId,
        percent: 2,
        stage: "downloading_model",
        label: `Iniciando descarga de ${modelId}…`,
      },
    });
    try {
      const updated = await invoke<AiModelInfo>("download_ai_model", {
        modelId,
        jobId,
      });
      set((state) => ({
        aiModels: state.aiModels.map((m) => (m.id === updated.id ? updated : m)),
      }));
    } catch (err) {
      set({
        dspError: err instanceof Error ? err.message : String(err),
      });
    } finally {
      set({ downloadingModelId: null });
    }
  },

  updateAiParam: (key, value) =>
    set((state) => ({
      aiParams: { ...state.aiParams, [key]: value },
    })),

  applyPreset: (presetId) => {
    const preset = get().presets.find((p) => p.id === presetId);
    if (!preset) return;
    set({
      activePresetId: preset.id,
      params: { ...preset.params },
    });
  },

  updateParam: (key, value) =>
    set((state) => ({
      activePresetId: "custom",
      params: { ...state.params, [key]: value },
    })),

  resetParams: () => {
    const first = get().presets[0] ?? FALLBACK_PRESETS[0];
    set({
      activePresetId: first.id,
      params: { ...first.params },
      aiParams: DEFAULT_AI_PARAMS,
    });
  },

  initProgressBridge: async () => {
    let unlisten: UnlistenFn | null = null;
    try {
      unlisten = await listen<DspProgressEvent>("dsp-progress", (event) => {
        set({ progress: event.payload });
      });
    } catch {
      // Ignore if Tauri runtime not present
    }
    return () => {
      if (unlisten) unlisten();
    };
  },

  analyzeClip: async (inputPath) => {
    const existing = get().analysesByPath[inputPath];
    if (existing || get().analyzingPath === inputPath) return;

    set({ analyzingPath: inputPath, dspError: null });
    try {
      const analysis = await invoke<AudioAnalysis>("analyze_audio_clip", {
        inputPath,
        numPoints: 2400,
      });
      set((state) => ({
        analysesByPath: { ...state.analysesByPath, [inputPath]: analysis },
      }));
    } catch (err) {
      set({
        dspError: err instanceof Error ? err.message : String(err),
      });
    } finally {
      set((state) => ({
        analyzingPath: state.analyzingPath === inputPath ? null : state.analyzingPath,
      }));
    }
  },

  processClip: async (inputPath) => {
    if (get().isProcessing || get().downloadingModelId) return;
    const aiCfg = get().aiParams;
    const jobId = `job_${Date.now()}`;
    set({
      isProcessing: true,
      dspError: null,
      progress: {
        type: "progress",
        job_id: jobId,
        percent: 2,
        stage: "queued",
        label:
          aiCfg.model !== "none"
            ? `Iniciando restauración IA (${aiCfg.model}) + DSP…`
            : "Enviando ruta al motor DSP…",
      },
    });

    try {
      const res = await invoke<ProcessDspResult>("process_audio_dsp", {
        inputPath,
        params: get().params,
        ai: aiCfg,
        jobId,
      });

      useAudioStore.getState().registerProcessedClip(res.output_clip);

      // Refresh local AI model badges in case auto-download ran during processing
      if (aiCfg.model !== "none") {
        void get().loadAiModels();
      }

      set((state) => ({
        analysesByPath: {
          ...state.analysesByPath,
          [inputPath]: res.process.before,
          [res.output_clip.session_wav_path]: res.process.after,
        },
        resultsByInputPath: {
          ...state.resultsByInputPath,
          [inputPath]: res.process,
        },
      }));
    } catch (err) {
      set({
        dspError: err instanceof Error ? err.message : String(err),
      });
    } finally {
      set({ isProcessing: false });
    }
  },

  clearDspError: () => set({ dspError: null }),
}));
