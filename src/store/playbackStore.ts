import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { create } from "zustand";

export interface PlaybackStateSnapshot {
  is_playing: boolean;
  active_channel: "A" | "B";
  has_a: boolean;
  has_b: boolean;
  position_seconds: number;
  duration_seconds: number;
  loop_enabled: boolean;
  loop_start_seconds: number;
  loop_end_seconds: number;
  loudness_match: boolean;
  gain_a_db: number;
  gain_b_db: number;
  compensation_db: number;
  lufs_a: number | null;
  lufs_b: number | null;
  momentary_lufs: number;
  device_name: string | null;
  path_a: string | null;
  path_b: string | null;
  live_dsp_enabled?: boolean;
  gr_comp_db?: number;
  gr_deesser_db?: number;
  gr_expander_db?: number;
  gr_limiter_db?: number;
  gr_dyneq_db?: number;
}

export const IDLE_PLAYBACK: PlaybackStateSnapshot = {
  is_playing: false,
  active_channel: "A",
  has_a: false,
  has_b: false,
  position_seconds: 0,
  duration_seconds: 0,
  loop_enabled: false,
  loop_start_seconds: 0,
  loop_end_seconds: 0,
  loudness_match: true,
  gain_a_db: 0,
  gain_b_db: 0,
  compensation_db: 0,
  lufs_a: null,
  lufs_b: null,
  momentary_lufs: -70,
  device_name: null,
  path_a: null,
  path_b: null,
  live_dsp_enabled: false,
  gr_comp_db: 0,
  gr_deesser_db: 0,
  gr_expander_db: 0,
  gr_limiter_db: 0,
  gr_dyneq_db: 0,
};

interface PlaybackStoreState {
  playback: PlaybackStateSnapshot;
  loadingTracks: boolean;
  playbackError: string | null;

  initPlaybackBridge: () => Promise<() => void>;
  loadTracks: (opts: {
    pathA: string;
    pathB?: string | null;
    lufsA?: number | null;
    lufsB?: number | null;
    deviceId?: string | null;
    autoPlay?: boolean;
  }) => Promise<PlaybackStateSnapshot | null>;
  setPlaying: (playing: boolean) => Promise<void>;
  togglePlayPause: () => Promise<void>;
  switchChannel: (channel: "A" | "B") => Promise<void>;
  toggleAB: () => Promise<void>;
  seek: (seconds: number) => Promise<void>;
  setLoop: (enabled: boolean, startSeconds: number, endSeconds: number) => Promise<void>;
  toggleLoudnessMatch: () => Promise<void>;
  updateLufs: (lufsA?: number | null, lufsB?: number | null) => Promise<void>;
  updateLiveDsp: (params: Record<string, unknown>, liveEnabled?: boolean) => Promise<void>;
  stopPlayback: () => Promise<void>;
  clearPlaybackError: () => void;
}

export const usePlaybackStore = create<PlaybackStoreState>((set, get) => ({
  playback: IDLE_PLAYBACK,
  loadingTracks: false,
  playbackError: null,

  initPlaybackBridge: async () => {
    let unlisten: UnlistenFn | null = null;
    try {
      const initial = await invoke<PlaybackStateSnapshot>("get_playback_status");
      set({ playback: initial });
      unlisten = await listen<PlaybackStateSnapshot>("playback-state", (event) => {
        set({ playback: event.payload });
      });
    } catch {
      // Non-Tauri environment fallback
    }
    return () => {
      if (unlisten) unlisten();
    };
  },

  loadTracks: async ({ pathA, pathB, lufsA, lufsB, deviceId, autoPlay }) => {
    set({ loadingTracks: true, playbackError: null });
    try {
      const snap = await invoke<PlaybackStateSnapshot>("load_ab_playback", {
        pathA,
        pathB: pathB ?? null,
        lufsA: lufsA ?? null,
        lufsB: lufsB ?? null,
        deviceId: deviceId || null,
        autoPlay: autoPlay ?? false,
      });
      set({ playback: snap });
      return snap;
    } catch (err) {
      set({
        playbackError: err instanceof Error ? err.message : String(err),
      });
      return null;
    } finally {
      set({ loadingTracks: false });
    }
  },

  setPlaying: async (playing) => {
    try {
      const snap = await invoke<PlaybackStateSnapshot>("playback_set_playing", {
        playing,
      });
      set({ playback: snap, playbackError: null });
    } catch (err) {
      set({
        playbackError: err instanceof Error ? err.message : String(err),
      });
    }
  },

  togglePlayPause: async () => {
    const { playback, setPlaying } = get();
    if (!playback.has_a) return;
    await setPlaying(!playback.is_playing);
  },

  switchChannel: async (channel) => {
    try {
      const snap = await invoke<PlaybackStateSnapshot>("playback_switch_channel", {
        channel,
      });
      set({ playback: snap, playbackError: null });
    } catch (err) {
      set({
        playbackError: err instanceof Error ? err.message : String(err),
      });
    }
  },

  toggleAB: async () => {
    const { playback, switchChannel } = get();
    if (!playback.has_a || !playback.has_b) return;
    await switchChannel(playback.active_channel === "A" ? "B" : "A");
  },

  seek: async (seconds) => {
    try {
      const snap = await invoke<PlaybackStateSnapshot>("playback_seek", {
        seconds,
      });
      set({ playback: snap });
    } catch (err) {
      set({
        playbackError: err instanceof Error ? err.message : String(err),
      });
    }
  },

  setLoop: async (enabled, startSeconds, endSeconds) => {
    try {
      const snap = await invoke<PlaybackStateSnapshot>("playback_set_loop", {
        enabled,
        startSeconds,
        endSeconds,
      });
      set({ playback: snap });
    } catch (err) {
      set({
        playbackError: err instanceof Error ? err.message : String(err),
      });
    }
  },

  toggleLoudnessMatch: async () => {
    const next = !get().playback.loudness_match;
    try {
      const snap = await invoke<PlaybackStateSnapshot>(
        "playback_set_loudness_match",
        { enabled: next }
      );
      set({ playback: snap });
    } catch (err) {
      set({
        playbackError: err instanceof Error ? err.message : String(err),
      });
    }
  },

  updateLufs: async (lufsA, lufsB) => {
    try {
      const snap = await invoke<PlaybackStateSnapshot>("playback_update_lufs", {
        lufsA: lufsA ?? null,
        lufsB: lufsB ?? null,
      });
      if (snap.has_a) {
        set({ playback: snap });
      }
    } catch {
      // Ignore if stream was unloaded concurrently
    }
  },

  updateLiveDsp: async (params, liveEnabled) => {
    try {
      const snap = await invoke<PlaybackStateSnapshot>(
        "playback_update_live_dsp",
        {
          params,
          liveEnabled: liveEnabled ?? null,
        }
      );
      if (snap.has_a) {
        set({ playback: snap });
      }
    } catch {
      // Ignore outside Tauri or unloaded
    }
  },

  stopPlayback: async () => {
    try {
      await invoke("stop_playback");
      set({ playback: IDLE_PLAYBACK });
    } catch {
      // Ignore cleanup errors
    }
  },

  clearPlaybackError: () => set({ playbackError: null }),
}));
