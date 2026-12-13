import { invoke } from "@tauri-apps/api/core";
import { open, save } from "@tauri-apps/plugin-dialog";
import { create } from "zustand";
import { type AudioClipInfo, useAudioStore } from "./audioStore";
import {
  type AiRestoreParams,
  type DspParams,
  type DspPreset,
  type SidecarProcessResponse,
  type TimeSelectionRange,
  useDspStore,
} from "./dspStore";

export interface UndoSnapshot {
  label: string;
  selectedClipId: string | null;
  clips: AudioClipInfo[];
  dspParams: DspParams;
  aiParams: AiRestoreParams;
  activePresetId: string;
  selectedRange: TimeSelectionRange | null;
  resultsByInputPath: Record<string, SidecarProcessResponse>;
  resultsByClipPath: Record<string, SidecarProcessResponse>;
}

export interface ProjectFilePayload {
  version: number;
  savedAtIso: string;
  clips: AudioClipInfo[];
  selectedClipId: string | null;
  dspParams: DspParams;
  aiParams: AiRestoreParams;
  activePresetId: string;
  resultsByInputPath: Record<string, SidecarProcessResponse>;
  resultsByClipPath: Record<string, SidecarProcessResponse>;
  selectedRangesByPath: Record<string, TimeSelectionRange | null>;
}

interface ProjectStoreState {
  undoStack: UndoSnapshot[];
  redoStack: UndoSnapshot[];
  customPresets: DspPreset[];
  projectBusy: boolean;
  lastSavedProjectPath: string | null;

  pushSnapshot: (label: string) => void;
  undo: () => string | null;
  redo: () => string | null;
  loadCustomPresets: () => Promise<void>;
  saveCustomPreset: (name: string, params: DspParams) => Promise<void>;
  deleteCustomPreset: (presetId: string) => Promise<void>;
  saveProjectDialog: () => Promise<string | null>;
  loadProjectDialog: () => Promise<string | null>;
}

function captureCurrentSnapshot(label: string): UndoSnapshot {
  const audio = useAudioStore.getState();
  const dsp = useDspStore.getState();
  const selClip = audio.clips.find((c) => c.id === audio.selectedClipId) ?? null;
  return {
    label,
    selectedClipId: audio.selectedClipId,
    clips: [...audio.clips],
    dspParams: { ...dsp.params },
    aiParams: { ...dsp.aiParams },
    activePresetId: dsp.activePresetId,
    selectedRange: selClip
      ? dsp.selectedRangesByPath[selClip.session_wav_path] ?? null
      : null,
    resultsByInputPath: { ...dsp.resultsByInputPath },
    resultsByClipPath: { ...dsp.resultsByClipPath },
  };
}

function applySnapshot(snap: UndoSnapshot) {
  useAudioStore.setState({
    clips: [...snap.clips],
    selectedClipId: snap.selectedClipId,
  });
  const selClip = snap.clips.find((c) => c.id === snap.selectedClipId) ?? null;
  useDspStore.setState((s) => ({
    params: { ...snap.dspParams },
    aiParams: { ...snap.aiParams },
    activePresetId: snap.activePresetId,
    resultsByInputPath: { ...snap.resultsByInputPath },
    resultsByClipPath: { ...snap.resultsByClipPath },
    selectedRangesByPath: selClip
      ? { ...s.selectedRangesByPath, [selClip.session_wav_path]: snap.selectedRange }
      : s.selectedRangesByPath,
  }));
}

export const useProjectStore = create<ProjectStoreState>((set, get) => ({
  undoStack: [],
  redoStack: [],
  customPresets: [],
  projectBusy: false,
  lastSavedProjectPath: null,

  pushSnapshot: (label) => {
    const snap = captureCurrentSnapshot(label);
    set((s) => ({
      undoStack: [...s.undoStack.slice(-39), snap],
      redoStack: [],
    }));
  },

  undo: () => {
    const { undoStack, redoStack } = get();
    if (undoStack.length === 0) return null;
    const prev = undoStack[undoStack.length - 1];
    const current = captureCurrentSnapshot(`Rehacer: ${prev.label}`);
    applySnapshot(prev);
    set({
      undoStack: undoStack.slice(0, -1),
      redoStack: [...redoStack.slice(-39), current],
    });
    return prev.label;
  },

  redo: () => {
    const { undoStack, redoStack } = get();
    if (redoStack.length === 0) return null;
    const next = redoStack[redoStack.length - 1];
    const current = captureCurrentSnapshot(next.label.replace(/^Rehacer:\s*/, ""));
    applySnapshot(next);
    set({
      redoStack: redoStack.slice(0, -1),
      undoStack: [...undoStack.slice(-39), current],
    });
    return next.label;
  },

  loadCustomPresets: async () => {
    try {
      const list = await invoke<DspPreset[]>("list_custom_presets");
      set({ customPresets: list });
    } catch {
      // Non-Tauri fallback
    }
  },

  saveCustomPreset: async (name, params) => {
    const trimmed = name.trim();
    if (!trimmed) return;
    const id = `custom_${trimmed.toLowerCase().replace(/[^a-z0-9]+/g, "_")}_${Date.now().toString().slice(-4)}`;
    const list = await invoke<DspPreset[]>("save_custom_preset", {
      preset: {
        id,
        name: trimmed,
        subtitle: "Preset de usuario guardado en ~/.config/voicestudio",
        badge: "Usuario",
        params,
      },
    });
    set({ customPresets: list });
    useDspStore.setState({ activePresetId: list.find((p) => p.name === trimmed)?.id ?? id });
  },

  deleteCustomPreset: async (presetId) => {
    const list = await invoke<DspPreset[]>("delete_custom_preset", { presetId });
    set({ customPresets: list });
  },

  saveProjectDialog: async () => {
    const path = await save({
      title: "Guardar proyecto VoiceStudio LMDE",
      defaultPath: get().lastSavedProjectPath ?? "proyecto.vstudio.json",
      filters: [{ name: "Proyecto VoiceStudio", extensions: ["vstudio.json", "json"] }],
    });
    if (!path) return null;
    set({ projectBusy: true });
    try {
      const audio = useAudioStore.getState();
      const dsp = useDspStore.getState();
      const payload: ProjectFilePayload = {
        version: 2,
        savedAtIso: new Date().toISOString(),
        clips: audio.clips,
        selectedClipId: audio.selectedClipId,
        dspParams: dsp.params,
        aiParams: dsp.aiParams,
        activePresetId: dsp.activePresetId,
        resultsByInputPath: dsp.resultsByInputPath,
        resultsByClipPath: dsp.resultsByClipPath,
        selectedRangesByPath: dsp.selectedRangesByPath,
      };
      await invoke("save_project_file", { path, project: payload });
      set({ lastSavedProjectPath: path });
      return path;
    } finally {
      set({ projectBusy: false });
    }
  },

  loadProjectDialog: async () => {
    const selected = await open({
      multiple: false,
      title: "Abrir proyecto VoiceStudio LMDE",
      filters: [{ name: "Proyecto VoiceStudio", extensions: ["vstudio.json", "json"] }],
    });
    const path = typeof selected === "string" ? selected : Array.isArray(selected) ? selected[0] : null;
    if (!path) return null;

    set({ projectBusy: true });
    try {
      const payload = await invoke<ProjectFilePayload>("load_project_file", { path });
      if (!payload || !Array.isArray(payload.clips)) {
        throw new Error("El archivo .vstudio.json no contiene clips válidos.");
      }
      get().pushSnapshot("Proyecto anterior");
      useAudioStore.setState({
        clips: payload.clips,
        selectedClipId: payload.selectedClipId ?? payload.clips[0]?.id ?? null,
      });
      useDspStore.setState({
        params: { ...useDspStore.getState().params, ...payload.dspParams },
        aiParams: { ...useDspStore.getState().aiParams, ...payload.aiParams },
        activePresetId: payload.activePresetId || "custom",
        resultsByInputPath: payload.resultsByInputPath ?? {},
        resultsByClipPath: payload.resultsByClipPath ?? {},
        selectedRangesByPath: payload.selectedRangesByPath ?? {},
      });
      set({ lastSavedProjectPath: path });
      return path;
    } finally {
      set({ projectBusy: false });
    }
  },
}));
