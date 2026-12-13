import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { create } from "zustand";

export type EnginePhase = "starting" | "ready" | "error" | "stopped";

export interface HardwareInfo {
  backend: "cuda" | "rocm" | "cpu";
  torch_device: string;
  device_name: string;
  vram_total_mb: number | null;
  vram_free_mb: number | null;
  system_ram_total_mb: number;
  system_ram_available_mb: number;
  cpu_threads: number;
  hardware_accel_detected: boolean;
  note: string | null;
  onnx_providers?: string[];
  openvino_available?: boolean;
  simd_flags?: string[];
}

export interface HealthPayload {
  status: string;
  service: string;
  version: string;
  python_version: string;
  pid: number;
  uptime_seconds: number;
  session_dir: string;
  hardware?: HardwareInfo | null;
}

export interface EngineStatus {
  phase: EnginePhase;
  port: number | null;
  pid: number | null;
  health_url: string | null;
  health: HealthPayload | null;
  error: string | null;
}

interface EngineState {
  status: EngineStatus;
  checking: boolean;
  initSidecarBridge: () => Promise<() => void>;
  checkHealth: () => Promise<void>;
  restartEngine: () => Promise<void>;
}

const INITIAL_STATUS: EngineStatus = {
  phase: "starting",
  port: null,
  pid: null,
  health_url: null,
  health: null,
  error: null,
};

export const useEngineStore = create<EngineState>((set) => ({
  status: INITIAL_STATUS,
  checking: false,

  initSidecarBridge: async () => {
    let unlisten: UnlistenFn | null = null;

    try {
      unlisten = await listen<EngineStatus>("engine-status", (event) => {
        set({ status: event.payload });
      });

      const current = await invoke<EngineStatus>("get_engine_status");
      set({ status: current });
    } catch (err) {
      set({
        status: {
          ...INITIAL_STATUS,
          phase: "error",
          error:
            err instanceof Error
              ? err.message
              : "No se pudo conectar con el núcleo Tauri.",
        },
      });
    }

    return () => {
      if (unlisten) {
        unlisten();
      }
    };
  },

  checkHealth: async () => {
    set({ checking: true });
    try {
      const next = await invoke<EngineStatus>("check_engine_health");
      set({ status: next });
    } catch (err) {
      set((state) => ({
        status: {
          ...state.status,
          phase: "error",
          error: err instanceof Error ? err.message : String(err),
        },
      }));
    } finally {
      set({ checking: false });
    }
  },

  restartEngine: async () => {
    set({ checking: true });
    try {
      const next = await invoke<EngineStatus>("restart_engine");
      set({ status: next });
    } catch (err) {
      set((state) => ({
        status: {
          ...state.status,
          phase: "error",
          error: err instanceof Error ? err.message : String(err),
        },
      }));
    } finally {
      set({ checking: false });
    }
  },
}));
