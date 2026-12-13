import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { create } from "zustand";
import { useAudioStore, type AudioClipInfo } from "./audioStore";

export type AiModelId =
  | "none"
  | "deepfilter3"
  | "fastenhancer_48k"
  | "mossformer2_48k"
  | "lavasr_bwe"
  | "resemble_enhance";

export type DownloadableAiModelId = Exclude<AiModelId, "none">;

export interface AiRestoreParams {
  model: AiModelId;
  dry_wet: number;
  intensity: number;
  pre_condition_ai: boolean;
  post_ai_expander: boolean;
  wpe_dereverb: boolean;
  bwe_post_enhance: boolean;
  lavasr_cutoff_hz: number;
  deepfilter_post_filter: boolean;
  resemble_denoise_only: boolean;
  resemble_nfe: number;
  resemble_tau: number;
  chunk_seconds: number;
  overlap_seconds: number;
}

export interface AiModelInfo {
  id: DownloadableAiModelId;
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
  active_speech_lufs?: number;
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
  vocal_rider_enabled: boolean;
  vocal_rider_range_db: number;
  phase_rotator_enabled: boolean;
  hpf_enabled: boolean;
  hpf_freq_hz: number;
  hpf_slope_db: number;
  deplosive_enabled: boolean;
  deplosive_freq_hz: number;
  deplosive_strength_db: number;
  declick_enabled: boolean;
  declick_sensitivity: number;
  denoise_enabled: boolean;
  denoise_strength_db: number;
  gate_enabled: boolean;
  gate_auto_threshold: boolean;
  gate_threshold_db: number;
  gate_ratio: number;
  gate_range_db: number;
  dynamic_eq_enabled: boolean;
  dynamic_eq_box_freq_hz: number;
  dynamic_eq_box_max_db: number;
  dynamic_eq_boom_max_db: number;
  adaptive_eq_enabled: boolean;
  adaptive_eq_strength: number;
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
  warmth_enabled: boolean;
  warmth_mode: "tape" | "tube";
  warmth_drive: number;
  compressor_enabled: boolean;
  compressor_threshold_db: number;
  compressor_ratio: number;
  compressor_attack_ms: number;
  compressor_release_ms: number;
  parallel_comp_enabled: boolean;
  parallel_comp_mix: number;
  exciter_enabled: boolean;
  exciter_freq_hz: number;
  exciter_amount: number;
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

export interface SpectrogramData {
  width: number;
  height: number;
  min_freq_hz: number;
  max_freq_hz: number;
  min_db: number;
  max_db: number;
  start_seconds: number;
  end_seconds: number;
  duration_seconds: number;
  freq_ticks_hz: number[];
  bins_b64: string;
}

export interface TimeSelectionRange {
  startSeconds: number;
  endSeconds: number;
}

export type StudioUiMode = "simple" | "studio";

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
  wpe_dereverb: false,
  bwe_post_enhance: false,
  lavasr_cutoff_hz: 3800,
  deepfilter_post_filter: true,
  resemble_denoise_only: true,
  resemble_nfe: 16,
  resemble_tau: 0.30,
  chunk_seconds: 15.0,
  overlap_seconds: 1.0,
};

export const FALLBACK_AI_MODELS: AiModelInfo[] = [
  {
    id: "deepfilter3",
    name: "DeepFilterNet 3",
    description:
      "Limpieza rápida y ultranatural de ruido estacionario/no estacionario (48 kHz nativo, ~0.10x RT en CPU).",
    estimated_size_mb: 8.7,
    downloaded: false,
    local_dir: "~/.local/share/voicestudio/models/DeepFilterNet3",
    supports_cpu_fast: true,
  },
  {
    id: "fastenhancer_48k",
    name: "FastEnhancer-M (ONNX 48k)",
    description:
      "Streaming RNNFormer 48 kHz sin PyTorch (~0.5x RT CPU): supresión profunda de ruido y sala en una pasada.",
    estimated_size_mb: 6.0,
    downloaded: false,
    local_dir: "~/.local/share/voicestudio/models/FastEnhancerM",
    supports_cpu_fast: true,
  },
  {
    id: "mossformer2_48k",
    name: "MossFormer2 SE 48K (OpenVINO)",
    description:
      "Transformador ONNX 48 kHz de alta fidelidad (ClearerVoice Apache-2.0) acelerado con Intel OpenVINO.",
    estimated_size_mb: 216.9,
    downloaded: false,
    local_dir: "~/.local/share/voicestudio/models/MossFormer2_SE_48K",
    supports_cpu_fast: true,
  },
  {
    id: "lavasr_bwe",
    name: "LavaSR v2 (Super-Resolution 48k)",
    description:
      "Reconstrucción de agudos/claridad (BWE ~0.04x RT CPU) para micrófonos oscuros o audio comprimido.",
    estimated_size_mb: 54.5,
    downloaded: false,
    local_dir: "~/.local/share/voicestudio/models/LavaSR",
    supports_cpu_fast: true,
  },
  {
    id: "resemble_enhance",
    name: "Resemble Enhance (Solo GPU / Legacy)",
    description:
      "Restauración generativa CFM + UnivNet. Alta calidad pero ~12x RT lento en CPU sin GPU.",
    estimated_size_mb: 680.1,
    downloaded: false,
    local_dir: "~/.local/share/voicestudio/models/resemble-enhance/enhancer_stage2",
    supports_cpu_fast: false,
  },
];

export const DEFAULT_DSP_PARAMS: DspParams = {
  auto_input_level: true,
  vocal_rider_enabled: true,
  vocal_rider_range_db: 7.5,
  phase_rotator_enabled: true,
  hpf_enabled: true,
  hpf_freq_hz: 90,
  hpf_slope_db: 24,
  deplosive_enabled: true,
  deplosive_freq_hz: 125,
  deplosive_strength_db: 7.5,
  declick_enabled: true,
  declick_sensitivity: 0.55,
  denoise_enabled: false,
  denoise_strength_db: 6,
  gate_enabled: false,
  gate_auto_threshold: true,
  gate_threshold_db: -44,
  gate_ratio: 1.6,
  gate_range_db: 9.0,
  dynamic_eq_enabled: true,
  dynamic_eq_box_freq_hz: 350,
  dynamic_eq_box_max_db: 6.5,
  dynamic_eq_boom_max_db: 5.0,
  adaptive_eq_enabled: true,
  adaptive_eq_strength: 0.65,
  deesser_enabled: true,
  deesser_low_hz: 5500,
  deesser_high_hz: 8000,
  deesser_threshold_db: -28,
  deesser_ratio: 3.5,
  deesser_max_reduction_db: 10,
  eq_enabled: true,
  eq_low_shelf_hz: 110,
  eq_low_shelf_db: -1.5,
  eq_mud_cut_hz: 300,
  eq_mud_cut_db: -3.5,
  eq_mud_cut_q: 0.85,
  eq_presence_hz: 3000,
  eq_presence_db: 2.0,
  eq_presence_q: 0.9,
  eq_high_shelf_hz: 9500,
  eq_high_shelf_db: 0.0,
  warmth_enabled: false,
  warmth_mode: "tape",
  warmth_drive: 0.35,
  compressor_enabled: true,
  compressor_threshold_db: -17,
  compressor_ratio: 2.4,
  compressor_attack_ms: 8,
  compressor_release_ms: 110,
  parallel_comp_enabled: false,
  parallel_comp_mix: 0.18,
  exciter_enabled: false,
  exciter_freq_hz: 6500,
  exciter_amount: 0.28,
  target_lufs: -16.0,
  true_peak_ceiling_dbtp: -1.0,
};

export const FALLBACK_PRESETS: DspPreset[] = [
  {
    id: "podcast_studio",
    name: "Podcast Estudio (Estándar)",
    subtitle: "Voz equilibrada sin cajón · EQ Dinámica + De-Plosive/Click · -16.0 LUFS",
    badge: "Recomendado",
    params: DEFAULT_DSP_PARAMS,
  },
  {
    id: "radio_warmth",
    name: "Radio FM / Calidez & Aire",
    subtitle: "Válvula sutil + Compresión paralela + Excitador armónico + Anti-Cajón · -15.0 LUFS",
    badge: "Radio Pro",
    params: {
      ...DEFAULT_DSP_PARAMS,
      hpf_freq_hz: 85,
      deplosive_strength_db: 8.0,
      gate_enabled: true,
      gate_range_db: 9.0,
      dynamic_eq_box_freq_hz: 360,
      dynamic_eq_box_max_db: 7.0,
      dynamic_eq_boom_max_db: 5.5,
      adaptive_eq_enabled: true,
      adaptive_eq_strength: 0.70,
      eq_low_shelf_db: -1.0,
      eq_mud_cut_hz: 310,
      eq_presence_hz: 3100,
      eq_presence_db: 2.2,
      eq_high_shelf_db: 0.5,
      warmth_enabled: true,
      warmth_mode: "tube",
      warmth_drive: 0.38,
      compressor_threshold_db: -18,
      compressor_ratio: 2.6,
      compressor_attack_ms: 7,
      compressor_release_ms: 100,
      parallel_comp_enabled: true,
      parallel_comp_mix: 0.18,
      exciter_enabled: true,
      exciter_freq_hz: 6500,
      exciter_amount: 0.3,
      target_lufs: -15.0,
    },
  },
  {
    id: "clean_voice_room",
    name: "Claridad / Anti-Cajón Sala",
    subtitle: "Corte fuerte efecto cajón (350 Hz), soplido y chasquidos · -16.0 LUFS",
    badge: "Sala",
    params: {
      ...DEFAULT_DSP_PARAMS,
      hpf_freq_hz: 100,
      deplosive_freq_hz: 130,
      deplosive_strength_db: 8.5,
      declick_sensitivity: 0.65,
      denoise_enabled: true,
      denoise_strength_db: 8,
      gate_enabled: true,
      gate_threshold_db: -42,
      gate_ratio: 1.6,
      gate_range_db: 10.0,
      dynamic_eq_box_freq_hz: 340,
      dynamic_eq_box_max_db: 8.5,
      dynamic_eq_boom_max_db: 6.5,
      adaptive_eq_enabled: true,
      adaptive_eq_strength: 0.80,
      deesser_threshold_db: -29,
      eq_low_shelf_hz: 120,
      eq_low_shelf_db: -2.0,
      eq_mud_cut_hz: 320,
      eq_mud_cut_db: -4.5,
      eq_mud_cut_q: 0.8,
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
    subtitle: "Alta pegada con compresión paralela y cinta sutil · -14.0 LUFS",
    badge: "-14 LUFS",
    params: {
      ...DEFAULT_DSP_PARAMS,
      hpf_freq_hz: 85,
      deesser_threshold_db: -27,
      deesser_ratio: 4.0,
      eq_low_shelf_hz: 105,
      eq_low_shelf_db: 0.0,
      eq_mud_cut_hz: 290,
      eq_mud_cut_db: -3.0,
      eq_presence_hz: 3100,
      eq_presence_db: 2.5,
      eq_high_shelf_db: 0.5,
      warmth_enabled: true,
      warmth_mode: "tape",
      warmth_drive: 0.28,
      adaptive_eq_enabled: true,
      adaptive_eq_strength: 0.60,
      compressor_threshold_db: -19,
      compressor_ratio: 3.2,
      compressor_attack_ms: 5,
      compressor_release_ms: 85,
      parallel_comp_enabled: true,
      parallel_comp_mix: 0.16,
      exciter_enabled: true,
      exciter_freq_hz: 6800,
      exciter_amount: 0.22,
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
      deplosive_freq_hz: 115,
      deplosive_strength_db: 5.5,
      declick_enabled: false,
      gate_threshold_db: -48,
      gate_ratio: 1.5,
      gate_range_db: 8.0,
      dynamic_eq_box_freq_hz: 340,
      dynamic_eq_box_max_db: 4.0,
      dynamic_eq_boom_max_db: 3.5,
      adaptive_eq_enabled: true,
      adaptive_eq_strength: 0.25,
      deesser_threshold_db: -26,
      deesser_ratio: 3.0,
      deesser_max_reduction_db: 8,
      eq_low_shelf_db: 0.0,
      eq_mud_cut_hz: 280,
      eq_mud_cut_db: -1.5,
      eq_mud_cut_q: 0.9,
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
  uiMode: StudioUiMode;
  presets: DspPreset[];
  activePresetId: string | "custom";
  params: DspParams;
  aiModels: AiModelInfo[];
  aiParams: AiRestoreParams;
  downloadingModelId: string | null;
  analysesByPath: Record<string, AudioAnalysis>;
  spectrogramsByKey: Record<string, SpectrogramData>;
  resultsByInputPath: Record<string, SidecarProcessResponse>;
  resultsByClipPath: Record<string, SidecarProcessResponse>;
  selectedRangesByPath: Record<string, TimeSelectionRange | null>;
  analyzingPath: string | null;
  loadingSpectrogramKey: string | null;
  isProcessing: boolean;
  isCancelling: boolean;
  activeJobId: string | null;
  progress: DspProgressEvent | null;
  dspError: string | null;

  setUiMode: (mode: StudioUiMode) => void;
  setSelectedRange: (inputPath: string, range: TimeSelectionRange | null) => void;
  loadPresets: () => Promise<void>;
  loadAiModels: () => Promise<void>;
  downloadAiModel: (modelId: DownloadableAiModelId) => Promise<void>;
  updateAiParam: <K extends keyof AiRestoreParams>(
    key: K,
    value: AiRestoreParams[K]
  ) => void;
  selectAiModel: (model: AiModelId, cpuOnly: boolean) => void;
  applyPreset: (presetId: string) => void;
  updateParam: <K extends keyof DspParams>(key: K, value: DspParams[K]) => void;
  resetParams: () => void;
  initProgressBridge: () => Promise<() => void>;
  analyzeClip: (inputPath: string) => Promise<void>;
  loadSpectrogram: (
    inputPath: string,
    startSeconds?: number | null,
    endSeconds?: number | null,
    diffComparePath?: string | null
  ) => Promise<SpectrogramData | null>;
  processClip: (
    inputPath: string,
    range?: TimeSelectionRange | null
  ) => Promise<ProcessDspResult | null>;
  cancelProcessing: () => Promise<void>;
  clearResultForPath: (inputPath: string) => void;
  clearDspError: () => void;
}

export function spectrogramCacheKey(
  inputPath: string,
  startSeconds?: number | null,
  endSeconds?: number | null,
  diffComparePath?: string | null
): string {
  const s = startSeconds !== undefined && startSeconds !== null ? startSeconds.toFixed(2) : "full";
  const e = endSeconds !== undefined && endSeconds !== null ? endSeconds.toFixed(2) : "full";
  const d = diffComparePath ? `|diff=${diffComparePath}` : "";
  return `${inputPath}|${s}|${e}${d}`;
}

export function normalizeDspParams(partial?: Partial<DspParams> | null): DspParams {
  const merged = { ...DEFAULT_DSP_PARAMS, ...(partial ?? {}) };
  const result: Record<string, unknown> = {};
  for (const [k, defVal] of Object.entries(DEFAULT_DSP_PARAMS)) {
    const raw = (merged as Record<string, unknown>)[k];
    if (typeof defVal === "number") {
      result[k] = typeof raw === "number" && Number.isFinite(raw) ? raw : defVal;
    } else if (typeof defVal === "boolean") {
      result[k] = typeof raw === "boolean" ? raw : defVal;
    } else if (k === "warmth_mode") {
      result[k] = raw === "tube" ? "tube" : "tape";
    } else {
      result[k] = raw ?? defVal;
    }
  }
  return result as unknown as DspParams;
}

export const useDspStore = create<DspState>((set, get) => ({
  uiMode: "studio",
  presets: FALLBACK_PRESETS,
  activePresetId: "podcast_studio",
  params: DEFAULT_DSP_PARAMS,
  aiModels: FALLBACK_AI_MODELS,
  aiParams: DEFAULT_AI_PARAMS,
  downloadingModelId: null,
  analysesByPath: {},
  spectrogramsByKey: {},
  resultsByInputPath: {},
  resultsByClipPath: {},
  selectedRangesByPath: {},
  analyzingPath: null,
  loadingSpectrogramKey: null,
  isProcessing: false,
  isCancelling: false,
  activeJobId: null,
  progress: null,
  dspError: null,

  setUiMode: (mode) => set({ uiMode: mode }),

  setSelectedRange: (inputPath, range) =>
    set((state) => ({
      selectedRangesByPath: { ...state.selectedRangesByPath, [inputPath]: range },
    })),

  loadPresets: async () => {
    try {
      const rawList = await invoke<DspPreset[]>("get_dsp_presets");
      if (rawList.length > 0) {
        const list = rawList.map((p) => ({
          ...p,
          params: normalizeDspParams(p.params),
        }));
        set((state) => {
          const current = list.find((p) => p.id === state.activePresetId);
          return {
            presets: list,
            params: current ? normalizeDspParams(current.params) : normalizeDspParams(state.params),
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

  selectAiModel: (model, cpuOnly) =>
    set((state) => {
      if (model === "resemble_enhance" && cpuOnly && state.aiParams.model !== "resemble_enhance") {
        return {
          aiParams: {
            ...state.aiParams,
            model,
            resemble_denoise_only: true,
            resemble_nfe: Math.min(state.aiParams.resemble_nfe, 16),
            resemble_tau: Math.min(state.aiParams.resemble_tau, 0.30),
            chunk_seconds: Math.min(state.aiParams.chunk_seconds, 12),
          },
        };
      }
      return {
        aiParams: { ...state.aiParams, model },
      };
    }),

  applyPreset: (presetId) => {
    const preset = get().presets.find((p) => p.id === presetId);
    if (!preset) return;
    set({
      activePresetId: preset.id,
      params: normalizeDspParams(preset.params),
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
      params: normalizeDspParams(first.params),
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

  loadSpectrogram: async (inputPath, startSeconds, endSeconds, diffComparePath) => {
    const key = spectrogramCacheKey(inputPath, startSeconds, endSeconds, diffComparePath);
    const cached = get().spectrogramsByKey[key];
    if (cached) return cached;

    set({ loadingSpectrogramKey: key });
    try {
      const data = await invoke<SpectrogramData>("get_audio_spectrogram", {
        inputPath,
        diffComparePath: diffComparePath ?? null,
        startSeconds: startSeconds ?? null,
        endSeconds: endSeconds ?? null,
        width: 360,
        height: 128,
      });
      set((state) => ({
        spectrogramsByKey: { ...state.spectrogramsByKey, [key]: data },
      }));
      return data;
    } catch (err) {
      set({
        dspError: err instanceof Error ? err.message : String(err),
      });
      return null;
    } finally {
      set((state) => ({
        loadingSpectrogramKey:
          state.loadingSpectrogramKey === key ? null : state.loadingSpectrogramKey,
      }));
    }
  },

  processClip: async (inputPath, range) => {
    if (get().isProcessing || get().downloadingModelId) return null;
    const aiCfg = get().aiParams;
    const jobId = `job_${Date.now()}`;
    const hasSlice =
      range !== undefined &&
      range !== null &&
      range.endSeconds - range.startSeconds >= 0.2;

    set({
      isProcessing: true,
      isCancelling: false,
      activeJobId: jobId,
      dspError: null,
      progress: {
        type: "progress",
        job_id: jobId,
        percent: 2,
        stage: "queued",
        label: hasSlice
          ? `Procesando fragmento (${(range.endSeconds - range.startSeconds).toFixed(1)} s)…`
          : aiCfg.model !== "none"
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
        startSeconds: hasSlice ? range.startSeconds : null,
        endSeconds: hasSlice ? range.endSeconds : null,
      });

      useAudioStore.getState().registerProcessedClip(res.output_clip);

      // Refresh local AI model badges in case auto-download ran during processing
      if (aiCfg.model !== "none") {
        void get().loadAiModels();
      }

      set((state) => ({
        analysesByPath: {
          ...state.analysesByPath,
          [res.process.input_path]: res.process.before,
          [res.output_clip.session_wav_path]: res.process.after,
        },
        resultsByInputPath: {
          ...state.resultsByInputPath,
          [inputPath]: res.process,
        },
        resultsByClipPath: {
          ...state.resultsByClipPath,
          [inputPath]: res.process,
          [res.process.input_path]: res.process,
          [res.output_clip.session_wav_path]: res.process,
        },
      }));
      return res;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.startsWith("CANCELLED:")) {
        useAudioStore.getState().setNotice("Procesamiento cancelado por el usuario.");
      } else {
        set({ dspError: msg });
      }
      return null;
    } finally {
      set({ isProcessing: false, isCancelling: false, activeJobId: null });
    }
  },

  cancelProcessing: async () => {
    const { isProcessing, isCancelling, activeJobId } = get();
    if (!isProcessing || isCancelling || !activeJobId) return;
    set({
      isCancelling: true,
      progress: {
        type: "progress",
        job_id: activeJobId,
        percent: get().progress?.percent ?? 0,
        stage: "cancelled",
        label: "Cancelando trabajo activo…",
      },
    });
    try {
      await invoke("cancel_processing", { jobId: activeJobId });
    } catch (err) {
      set({
        dspError: err instanceof Error ? err.message : String(err),
      });
    }
  },

  clearResultForPath: (inputPath) =>
    set((state) => {
      const nextIn = { ...state.resultsByInputPath };
      delete nextIn[inputPath];
      const nextClip = { ...state.resultsByClipPath };
      delete nextClip[inputPath];
      return { resultsByInputPath: nextIn, resultsByClipPath: nextClip };
    }),

  clearDspError: () => set({ dspError: null }),
}));
