import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Download,
  FileAudio,
  FolderOpen,
  FolderOutput,
  Layers,
  Loader2,
  Redo2,
  RefreshCw,
  RotateCcw,
  Save,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Undo2,
  Waves,
} from "lucide-react";
import { ABToggle } from "./components/ABToggle";
import { AiEnginePanel } from "./components/AiEnginePanel";
import { BatchQueueModal } from "./components/BatchQueueModal";
import { DspRack } from "./components/DspRack";
import { ExportModal } from "./components/ExportModal";
import { ImportDropZone } from "./components/ImportDropZone";
import { LufsMeter } from "./components/LufsMeter";
import { RecorderPanel } from "./components/RecorderPanel";
import { Spectrogram } from "./components/Spectrogram";
import { formatDuration } from "./components/VuMeter";
import {
  WaveformCanvas,
  type EdlOperation,
  type ViewTimeRange,
} from "./components/WaveformCanvas";
import { useAudioStore, type AudioClipInfo } from "./store/audioStore";
import {
  spectrogramCacheKey,
  useDspStore,
  type TimeSelectionRange,
} from "./store/dspStore";
import { useEngineStore, type EnginePhase } from "./store/engineStore";
import { usePlaybackStore } from "./store/playbackStore";
import { useProjectStore } from "./store/projectStore";

type VizTab = "wave" | "spec" | "split";

const PHASE_COPY: Record<
  EnginePhase,
  { label: string; isEnglish: boolean }
> = {
  ready: { label: "Engine Ready", isEnglish: true },
  starting: { label: "Iniciando motor…", isEnglish: false },
  error: { label: "Engine Error", isEnglish: true },
  stopped: { label: "Motor detenido", isEnglish: false },
};

function StatusIcon({ phase }: { phase: EnginePhase }) {
  if (phase === "ready") {
    return <CheckCircle2 className="size-4 shrink-0" aria-hidden="true" />;
  }
  if (phase === "starting") {
    return (
      <Loader2
        className="size-4 shrink-0 animate-spin motion-safe-pulse"
        aria-hidden="true"
      />
    );
  }
  return <AlertTriangle className="size-4 shrink-0" aria-hidden="true" />;
}

function splitFileName(name: string): { stem: string; ext: string } {
  const dot = name.lastIndexOf(".");
  if (dot <= 0) return { stem: name, ext: "" };
  return { stem: name.slice(0, dot), ext: name.slice(dot) };
}

function formatSize(bytes: number): string {
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(0)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function handleTablistArrowKeys(
  e: React.KeyboardEvent<HTMLDivElement>,
  onMove: (nextIdx: number) => void,
  count: number,
  currentIdx: number
) {
  let next = -1;
  if (e.key === "ArrowRight") next = (currentIdx + 1) % count;
  else if (e.key === "ArrowLeft") next = (currentIdx - 1 + count) % count;
  else if (e.key === "Home") next = 0;
  else if (e.key === "End") next = count - 1;
  if (next >= 0) {
    e.preventDefault();
    onMove(next);
  }
}

function ClipRow({
  clip,
  isSelected,
  onSelect,
  onCopyPath,
  onExportClip,
  copiedId,
  engineReady,
}: {
  clip: AudioClipInfo;
  isSelected: boolean;
  onSelect: () => void;
  onCopyPath: (clip: AudioClipInfo) => void;
  onExportClip: (clip: AudioClipInfo) => void;
  copiedId: string | null;
  engineReady: boolean;
}) {
  const { stem, ext } = splitFileName(clip.name);
  const isCopied = copiedId === clip.id;

  const originLabel =
    clip.origin === "recorded"
      ? "Grabado en estudio"
      : clip.origin === "ai_processed"
        ? "Restaurado IA + DSP"
        : clip.origin === "processed"
          ? "Procesado DSP"
          : clip.normalized_by_ffmpeg
            ? "Normalizado FFmpeg"
            : "WAV nativo";

  return (
    <li
      className={`flex flex-wrap items-center justify-between gap-3 rounded-md border px-4 py-3 ${
        isSelected
          ? "border-[var(--accent-emerald)] bg-[var(--bg-elevated)]"
          : "border-[var(--border-subtle)] bg-[var(--bg-console)]"
      }`}
    >
      <button
        type="button"
        onClick={onSelect}
        className="flex min-w-0 flex-1 items-center gap-3 text-left focus-visible:outline-2 focus-visible:outline-[var(--accent-emerald)] focus-visible:outline-offset-2"
      >
        <FileAudio
          className="size-5 shrink-0 text-[var(--accent-emerald)]"
          aria-hidden="true"
        />
        <div className="min-w-0 flex-1">
          <div className="filename-keep-ext studio-mono text-sm font-semibold text-[var(--text-primary)]">
            <span>{stem}</span>
            {ext}
          </div>
          <div className="studio-mono mt-0.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-[var(--text-secondary)]">
            <span>{clip.sample_format}</span>
            <span>{clip.sample_rate} Hz</span>
            <span>{clip.bits_per_sample}-bit float</span>
            <span>{clip.channels === 1 ? "Mono" : `${clip.channels}ch`}</span>
            <span>{formatDuration(clip.duration_seconds)}</span>
            <span>{formatSize(clip.file_size_bytes)}</span>
            <span>{originLabel}</span>
          </div>
        </div>
      </button>

      <div className="flex shrink-0 items-center gap-2">
        <button
          type="button"
          disabled={!engineReady}
          onClick={() => onExportClip(clip)}
          className="studio-control inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium text-[var(--accent-emerald)] disabled:opacity-45"
        >
          <Download className="size-3.5" aria-hidden="true" />
          <span>Exportar…</span>
        </button>

        <button
          type="button"
          onClick={() => onCopyPath(clip)}
          className="studio-control inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs"
        >
          {isCopied ? (
            <>
              <Check
                className="size-3.5 text-[var(--accent-emerald)]"
                aria-hidden="true"
              />
              <span>Ruta copiada</span>
            </>
          ) : (
            <>
              <Copy className="size-3.5" aria-hidden="true" />
              <span>Copiar ruta</span>
            </>
          )}
        </button>
      </div>
    </li>
  );
}

export function App() {
  const { status, checking, initSidecarBridge, checkHealth, restartEngine } =
    useEngineStore();
  const {
    clips,
    selectedClipId,
    selectedOutputId,
    error: audioError,
    notice: audioNotice,
    selectClip,
    clearError,
    setNotice,
  } = useAudioStore();
  const {
    uiMode,
    setUiMode,
    params,
    analysesByPath,
    spectrogramsByKey,
    resultsByInputPath,
    resultsByClipPath,
    selectedRangesByPath,
    analyzingPath,
    loadingSpectrogramKey,
    isProcessing,
    downloadingModelId,
    dspError,
    setSelectedRange,
    loadPresets,
    loadAiModels,
    initProgressBridge,
    analyzeClip,
    loadSpectrogram,
    processClip,
    clearResultForPath,
    clearDspError,
  } = useDspStore();
  const {
    playback,
    initPlaybackBridge,
    loadTracks,
    togglePlayPause,
    toggleAB,
    seek,
    setLoop,
    updateLufs,
    updateLiveDsp,
  } = usePlaybackStore();
  const {
    undoStack,
    redoStack,
    projectBusy,
    pushSnapshot,
    undo,
    redo,
    loadCustomPresets,
    saveProjectDialog,
    loadProjectDialog,
  } = useProjectStore();

  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [exportClips, setExportClips] = useState<AudioClipInfo[] | null>(null);
  const [showBatchModal, setShowBatchModal] = useState(false);
  const [edlBusy, setEdlBusy] = useState(false);
  const [cleaningSession, setCleaningSession] = useState(false);
  const [vizTab, setVizTab] = useState<VizTab>("wave");
  const [viewRange, setViewRange] = useState<ViewTimeRange>({
    start: 0,
    end: 10,
  });

  const vizTabsRef = useRef<HTMLDivElement | null>(null);
  const modeTabsRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    let cleanEngine: (() => void) | undefined;
    let cleanProgress: (() => void) | undefined;
    let cleanPlayback: (() => void) | undefined;

    void initSidecarBridge().then((fn) => {
      if (cancelled) fn();
      else cleanEngine = fn;
    });
    void initProgressBridge().then((fn) => {
      if (cancelled) fn();
      else cleanProgress = fn;
    });
    void initPlaybackBridge().then((fn) => {
      if (cancelled) fn();
      else cleanPlayback = fn;
    });

    return () => {
      cancelled = true;
      cleanEngine?.();
      cleanProgress?.();
      cleanPlayback?.();
    };
  }, [initSidecarBridge, initProgressBridge, initPlaybackBridge]);

  const selectedClip =
    clips.find((c) => c.id === selectedClipId) ?? clips[0] ?? null;

  useEffect(() => {
    void loadCustomPresets();
    if (status.phase === "ready") {
      void loadPresets();
      void loadAiModels();
    }
  }, [status.phase, loadPresets, loadAiModels, loadCustomPresets]);

  useEffect(() => {
    if (selectedClip && status.phase === "ready") {
      void analyzeClip(selectedClip.session_wav_path);
    }
  }, [selectedClip, status.phase, analyzeClip]);

  const selectedPath = selectedClip?.session_wav_path ?? null;
  const processResult = selectedPath
    ? resultsByClipPath[selectedPath] ?? resultsByInputPath[selectedPath] ?? null
    : null;
  const beforeAnalysis =
    processResult?.before ??
    (selectedPath ? analysesByPath[selectedPath] ?? null : null);
  const afterAnalysis = processResult?.after ?? null;

  const activePathA = processResult?.input_path ?? selectedPath;
  const activePathB = processResult?.output_path ?? null;
  const activeDuration =
    beforeAnalysis?.duration_seconds ?? selectedClip?.duration_seconds ?? 1;
  const isFragmentResult =
    processResult !== null &&
    selectedPath !== null &&
    processResult.input_path !== selectedPath &&
    selectedPath !== processResult.output_path;
  const selectedRange = selectedPath
    ? selectedRangesByPath[selectedPath] ?? null
    : null;

  // Reset visible zoom range cleanly whenever track A/B duration changes
  useEffect(() => {
    setViewRange({ start: 0, end: Math.max(0.1, activeDuration) });
  }, [activePathA, activePathB, activeDuration]);

  // Keep Rust lock-free A/B player loaded cleanly when active tracks or output device change
  useEffect(() => {
    if (!activePathA) return;
    void loadTracks({
      pathA: activePathA,
      pathB: activePathB,
      lufsA:
        beforeAnalysis?.active_speech_lufs ??
        beforeAnalysis?.integrated_lufs ??
        null,
      lufsB:
        afterAnalysis?.active_speech_lufs ??
        afterAnalysis?.integrated_lufs ??
        null,
      deviceId: selectedOutputId,
      autoPlay: false,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activePathA, activePathB, selectedOutputId]);

  // Push late active-speech LUFS measurements to AudioPlayer instantaneously without reloading buffers
  useEffect(() => {
    if (!activePathA || playback.path_a !== activePathA) return;
    const la =
      beforeAnalysis?.active_speech_lufs ??
      beforeAnalysis?.integrated_lufs ??
      null;
    const lb =
      afterAnalysis?.active_speech_lufs ??
      afterAnalysis?.integrated_lufs ??
      null;
    if (la !== null || lb !== null) {
      void updateLufs(la, lb);
    }
  }, [
    activePathA,
    playback.path_a,
    beforeAnalysis?.integrated_lufs,
    beforeAnalysis?.active_speech_lufs,
    afterAnalysis?.integrated_lufs,
    afterAnalysis?.active_speech_lufs,
    updateLufs,
  ]);

  // Debounced logarithmic spectrogram calculation for visible window
  const fullWindow =
    viewRange.start <= 0.05 && viewRange.end >= activeDuration - 0.05;
  const specStart = fullWindow ? null : viewRange.start;
  const specEnd = fullWindow ? null : viewRange.end;

  useEffect(() => {
    if (vizTab === "wave" || status.phase !== "ready" || !activePathA) return;
    const timer = window.setTimeout(() => {
      void loadSpectrogram(activePathA, specStart, specEnd);
      if (activePathB) {
        void loadSpectrogram(activePathB, specStart, specEnd);
      }
    }, 140);
    return () => window.clearTimeout(timer);
  }, [
    vizTab,
    status.phase,
    activePathA,
    activePathB,
    specStart,
    specEnd,
    loadSpectrogram,
  ]);

  const specBeforeKey = activePathA
    ? spectrogramCacheKey(activePathA, specStart, specEnd)
    : "";
  const specAfterKey = activePathB
    ? spectrogramCacheKey(activePathB, specStart, specEnd)
    : "";
  const specDiffKey =
    activePathA && activePathB
      ? spectrogramCacheKey(activePathB, specStart, specEnd, activePathA)
      : "";
  const beforeSpec = activePathA ? spectrogramsByKey[specBeforeKey] ?? null : null;
  const afterSpec = activePathB ? spectrogramsByKey[specAfterKey] ?? null : null;
  const diffSpec = specDiffKey ? spectrogramsByKey[specDiffKey] ?? null : null;
  const specLoading =
    loadingSpectrogramKey !== null &&
    (loadingSpectrogramKey === specBeforeKey ||
      loadingSpectrogramKey === specAfterKey ||
      loadingSpectrogramKey === specDiffKey);

  // Global DAW keyboard shortcuts: Space (Play/Pause), B (Switch A/B), Ctrl+Z / Ctrl+Y (Undo/Redo)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      const inEditable =
        target?.isContentEditable ||
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT";
      const keyboardFocusedButton =
        (tag === "BUTTON" || target?.getAttribute("role") === "tab") &&
        Boolean(target?.matches?.(":focus-visible"));

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !inEditable) {
        e.preventDefault();
        if (e.shiftKey) {
          const lbl = redo();
          if (lbl) setNotice(`Rehecho: ${lbl}`);
        } else {
          const lbl = undo();
          if (lbl) setNotice(`Deshecho: ${lbl}`);
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y" && !inEditable) {
        e.preventDefault();
        const lbl = redo();
        if (lbl) setNotice(`Rehecho: ${lbl}`);
      } else if (e.code === "Space" && !inEditable && !keyboardFocusedButton) {
        e.preventDefault();
        void togglePlayPause();
      } else if (
        (e.key === "b" || e.key === "B") &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        tag !== "TEXTAREA" &&
        tag !== "SELECT" &&
        !(tag === "INPUT" && (target as HTMLInputElement).type === "text")
      ) {
        e.preventDefault();
        void toggleAB();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [togglePlayPause, toggleAB, undo, redo, setNotice]);

  const handleEdlApply = useCallback(
    async (op: EdlOperation) => {
      if (!selectedClip || edlBusy) return;
      setEdlBusy(true);
      try {
        pushSnapshot(`Edición ${op.kind} en ${selectedClip.name}`);
        const res = await invoke<{ clip: AudioClipInfo; removed_seconds: number }>(
          "apply_timeline_edl",
          {
            sourcePath: selectedClip.session_wav_path,
            displayName: selectedClip.name,
            operation: op,
          }
        );
        useAudioStore.getState().registerProcessedClip(res.clip);
        setSelectedRange(selectedClip.session_wav_path, null);
        setNotice(
          res.removed_seconds > 0.05
            ? `Edición EDL aplicada (${res.removed_seconds.toFixed(1)} s eliminados)`
            : `Edición EDL no destructiva aplicada: ${res.clip.name}`
        );
      } catch (err) {
        setNotice(err instanceof Error ? err.message : String(err));
      } finally {
        setEdlBusy(false);
      }
    },
    [selectedClip, edlBusy, pushSnapshot, setSelectedRange, setNotice]
  );

  const handleProcessClip = useCallback(
    async (range: TimeSelectionRange | null) => {
      if (!selectedPath) return;
      pushSnapshot("Antes de procesar IA + DSP");
      await updateLiveDsp(params as unknown as Record<string, unknown>, false);
      const res = await processClip(selectedPath, range);
      if (!res) return;
      if (range) {
        setSelectedRange(selectedPath, null);
        // After fragment processing, pre-load sliced A+B into loop cleanly
        await loadTracks({
          pathA: res.process.input_path,
          pathB: res.process.output_path,
          lufsA: res.process.before.integrated_lufs,
          lufsB: res.process.after.integrated_lufs,
          deviceId: selectedOutputId,
          autoPlay: false,
        });
        await setLoop(true, 0, res.process.before.duration_seconds);
      }
    },
    [
      selectedPath,
      pushSnapshot,
      updateLiveDsp,
      params,
      processClip,
      setSelectedRange,
      loadTracks,
      selectedOutputId,
      setLoop,
    ]
  );

  const handleCopyPath = async (clip: AudioClipInfo) => {
    try {
      await navigator.clipboard.writeText(clip.session_wav_path);
      setCopiedId(clip.id);
      setNotice(`Ruta copiada: ${clip.session_wav_path}`);
      window.setTimeout(() => {
        setCopiedId((curr) => (curr === clip.id ? null : curr));
      }, 1500);
    } catch {
      setNotice(`Archivo en: ${clip.session_wav_path}`);
    }
  };

  const canProcess =
    Boolean(selectedPath) &&
    status.phase === "ready" &&
    !isProcessing &&
    downloadingModelId === null;

  const phaseMeta = PHASE_COPY[status.phase];
  const combinedError = audioError ?? dspError ?? status.error;

  const vizTabs: Array<{ id: VizTab; label: string }> = [
    { id: "wave", label: "Forma de Onda" },
    { id: "spec", label: "Espectrograma" },
    { id: "split", label: "Vista Dividida A/B" },
  ];

  const processedClips = clips.filter(
    (c) => c.origin === "processed" || c.origin === "ai_processed"
  );

  const handleCleanupSession = async () => {
    if (cleaningSession || status.phase !== "ready") return;
    setCleaningSession(true);
    try {
      const keepPaths = clips.map((c) => c.session_wav_path);
      const res = await invoke<{ deleted_count: number; freed_bytes: number }>(
        "cleanup_session_files",
        { keepPaths }
      );
      const mb = (res.freed_bytes / (1024 * 1024)).toFixed(1);
      setNotice(
        res.deleted_count > 0
          ? `Limpieza completada: ${res.deleted_count} temporales eliminados (${mb} MB liberados)`
          : "No había archivos temporales huérfanos en la caché de sesión"
      );
    } catch (err) {
      setNotice(err instanceof Error ? err.message : String(err));
    } finally {
      setCleaningSession(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-[var(--bg-console)] text-[var(--text-primary)]">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--border-subtle)] bg-[var(--bg-panel)] px-6 py-3">
        <div className="flex items-center gap-3">
          <div
            className="flex size-9 items-center justify-center rounded-md border border-[var(--border-control)] bg-[var(--bg-elevated)] text-[var(--accent-emerald)]"
            aria-hidden="true"
          >
            <Waves className="size-5" />
          </div>
          <div>
            <h1 className="text-base font-semibold tracking-tight text-[var(--text-primary)]">
              VoiceStudio LMDE
            </h1>
            <p className="text-xs text-[var(--text-secondary)]">
              Fase 4 · Reproductor A/B Compensado + Espectrograma 20 Hz–20 kHz +
              Modo Dual
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div
            role="status"
            aria-live="polite"
            data-phase={status.phase}
            className="status-badge inline-flex items-center gap-2 rounded-full px-3.5 py-1.5 text-xs font-semibold tracking-wide"
          >
            <StatusIcon phase={status.phase} />
            <span lang={phaseMeta.isEnglish ? "en" : undefined}>
              {phaseMeta.label}
            </span>
          </div>

          {status.port !== null && (
            <span className="studio-mono rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-[11px] text-[var(--text-secondary)]">
              127.0.0.1:{status.port}
            </span>
          )}

          <button
            type="button"
            disabled={undoStack.length === 0}
            onClick={() => {
              const lbl = undo();
              if (lbl) setNotice(`Deshecho: ${lbl}`);
            }}
            title="Deshacer (Ctrl+Z)"
            className="studio-control inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 text-xs font-medium disabled:opacity-40"
          >
            <Undo2 className="size-3.5" aria-hidden="true" />
            <span>Deshacer</span>
          </button>

          <button
            type="button"
            disabled={redoStack.length === 0}
            onClick={() => {
              const lbl = redo();
              if (lbl) setNotice(`Rehecho: ${lbl}`);
            }}
            title="Rehacer (Ctrl+Y)"
            className="studio-control inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 text-xs font-medium disabled:opacity-40"
          >
            <Redo2 className="size-3.5" aria-hidden="true" />
          </button>

          <button
            type="button"
            disabled={projectBusy}
            onClick={() =>
              void loadProjectDialog()
                .then((p) => {
                  if (p) setNotice(`Proyecto cargado: ${p}`);
                })
                .catch((err) => setNotice(err instanceof Error ? err.message : String(err)))
            }
            title="Abrir proyecto (.vstudio.json)"
            className="studio-control inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 text-xs font-medium disabled:opacity-45"
          >
            <FolderOpen className="size-3.5" aria-hidden="true" />
            <span>Abrir</span>
          </button>

          <button
            type="button"
            disabled={projectBusy || clips.length === 0}
            onClick={() =>
              void saveProjectDialog()
                .then((p) => {
                  if (p) setNotice(`Proyecto guardado: ${p}`);
                })
                .catch((err) => setNotice(err instanceof Error ? err.message : String(err)))
            }
            title="Guardar proyecto (.vstudio.json)"
            className="studio-control inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 text-xs font-medium disabled:opacity-45"
          >
            <Save className="size-3.5" aria-hidden="true" />
            <span>Guardar</span>
          </button>

          <button
            type="button"
            disabled={status.phase !== "ready"}
            onClick={() => setShowBatchModal(true)}
            title="Abrir Cola Batch para importar, restaurar con IA y exportar varios archivos"
            className="studio-control inline-flex items-center gap-1.5 rounded-md border-[var(--accent-emerald)] px-3 py-1.5 text-xs font-semibold text-[var(--accent-emerald)] disabled:opacity-45"
          >
            <Layers className="size-3.5" aria-hidden="true" />
            <span>Cola Batch</span>
          </button>

          <button
            type="button"
            onClick={() => void checkHealth()}
            disabled={checking}
            className="studio-control inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium disabled:opacity-50"
          >
            <RefreshCw
              className={`size-3.5 ${checking ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            <span>/health</span>
          </button>

          <button
            type="button"
            onClick={() => void restartEngine()}
            disabled={checking}
            className="studio-control inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium disabled:opacity-50"
          >
            <RotateCcw className="size-3.5" aria-hidden="true" />
            <span>Reiniciar</span>
          </button>
        </div>
      </header>

      <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-5 px-6 py-5">
        {combinedError && (
          <div
            role="alert"
            className="flex items-start justify-between gap-3 rounded-md border border-[var(--accent-rose)] bg-[var(--accent-rose-bg)] px-4 py-3 text-xs text-[var(--text-primary)]"
          >
            <div className="flex items-start gap-2.5">
              <AlertTriangle
                className="mt-0.5 size-4 shrink-0 text-[var(--accent-rose)]"
                aria-hidden="true"
              />
              <span className="studio-mono break-all">{combinedError}</span>
            </div>
            {(audioError || dspError) && (
              <button
                type="button"
                onClick={() => {
                  clearError();
                  clearDspError();
                }}
                className="studio-control rounded px-2 py-0.5 text-[11px]"
              >
                Cerrar
              </button>
            )}
          </div>
        )}

        <p
          role="status"
          aria-live="polite"
          className={
            audioNotice
              ? "studio-mono rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-4 py-2 text-xs text-[var(--accent-emerald)]"
              : "sr-only"
          }
        >
          {audioNotice ?? ""}
        </p>

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <RecorderPanel />
          </div>
          <ImportDropZone />
        </div>

        {/* Synchronized A/B Transport Bar */}
        <ABToggle
          hasRegionSelection={selectedRange !== null}
          regionStart={selectedRange?.startSeconds ?? 0}
          regionEnd={selectedRange?.endSeconds ?? activeDuration}
        />

        {/* Waveform + Logarithmic Spectrogram + Live EBU R128 Meter */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <section
            aria-labelledby="viz-heading"
            className="flex flex-col gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div
                ref={vizTabsRef}
                role="tablist"
                aria-label="Modo de visualización de audio"
                onKeyDown={(e) => {
                  const idx = vizTabs.findIndex((t) => t.id === vizTab);
                  handleTablistArrowKeys(
                    e,
                    (nextIdx) => {
                      setVizTab(vizTabs[nextIdx].id);
                      const btns =
                        vizTabsRef.current?.querySelectorAll<HTMLButtonElement>(
                          '[role="tab"]'
                        );
                      btns?.[nextIdx]?.focus();
                    },
                    vizTabs.length,
                    idx
                  );
                }}
                className="studio-tablist"
              >
                {vizTabs.map((t) => (
                  <button
                    key={t.id}
                    id={`viz-tab-${t.id}`}
                    type="button"
                    role="tab"
                    aria-selected={vizTab === t.id}
                    tabIndex={vizTab === t.id ? 0 : -1}
                    onClick={() => setVizTab(t.id)}
                    className="studio-tab text-xs font-semibold uppercase tracking-wider"
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              {isFragmentResult && selectedPath && (
                <button
                  type="button"
                  onClick={() => clearResultForPath(selectedPath)}
                  className="studio-control studio-mono rounded px-2.5 py-1 text-[11px]"
                >
                  Volver al clip completo
                </button>
              )}
            </div>

            <h2 id="viz-heading" className="sr-only">
              Visualización interactiva de forma de onda y espectrograma
            </h2>

            {(vizTab === "wave" || vizTab === "split") && (
              <div
                role="tabpanel"
                aria-labelledby={`viz-tab-${vizTab}`}
                tabIndex={0}
              >
                <WaveformCanvas
                  before={beforeAnalysis}
                  after={afterAnalysis}
                  isAnalyzing={
                    selectedPath !== null && analyzingPath === selectedPath
                  }
                  clipName={
                    isFragmentResult
                      ? `${selectedClip?.name ?? "Clip"} [Fragmento ${activeDuration.toFixed(1)}s]`
                      : selectedClip?.name ?? null
                  }
                  clipPathA={activePathA}
                  clipPathB={activePathB}
                  durationSeconds={activeDuration}
                  positionSeconds={playback.position_seconds}
                  activeChannel={playback.active_channel}
                  viewRange={viewRange}
                  onViewRangeChange={setViewRange}
                  selectedRange={selectedRange}
                  onSelectedRangeChange={(r) => {
                    if (selectedPath) setSelectedRange(selectedPath, r);
                  }}
                  onSeek={(sec) => void seek(sec)}
                  onProcessSelection={() =>
                    void handleProcessClip(selectedRange)
                  }
                  canProcessSelection={canProcess}
                  onEdlApply={(op) => void handleEdlApply(op)}
                  edlBusy={edlBusy}
                />
              </div>
            )}

            {(vizTab === "spec" || vizTab === "split") && (
              <div
                role="tabpanel"
                aria-labelledby={`viz-tab-${vizTab}`}
                tabIndex={0}
              >
                <Spectrogram
                  beforeSpec={beforeSpec}
                  afterSpec={afterSpec}
                  diffSpec={diffSpec}
                  loading={specLoading}
                  hasAfter={afterAnalysis !== null}
                  viewRange={viewRange}
                  positionSeconds={playback.position_seconds}
                  selectedRange={selectedRange}
                  onSeek={(sec) => void seek(sec)}
                  onNeedDiff={() => {
                    if (activePathA && activePathB) {
                      void loadSpectrogram(
                        activePathB,
                        specStart,
                        specEnd,
                        activePathA
                      );
                    }
                  }}
                />
              </div>
            )}
          </section>

          <LufsMeter
            before={beforeAnalysis}
            after={afterAnalysis}
            targetLufs={params.target_lufs}
            ceilingDbtp={params.true_peak_ceiling_dbtp}
            momentaryLufs={playback.momentary_lufs}
            activeChannel={playback.active_channel}
            isPlaying={playback.is_playing}
          />
        </div>

        {/* Dual Control Mode Switcher (Modo Rápido vs Modo Estudio) */}
        <section
          aria-label="Selector de complejidad de controles"
          className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-5 py-3"
        >
          <div
            ref={modeTabsRef}
            role="tablist"
            aria-label="Panel de control dual Simple o Estudio"
            onKeyDown={(e) => {
              const cur = uiMode === "simple" ? 0 : 1;
              handleTablistArrowKeys(
                e,
                (next) => {
                  setUiMode(next === 0 ? "simple" : "studio");
                  const btns =
                    modeTabsRef.current?.querySelectorAll<HTMLButtonElement>(
                      '[role="tab"]'
                    );
                  btns?.[next]?.focus();
                },
                2,
                cur
              );
            }}
            className="studio-tablist border-b-0"
          >
            <button
              id="mode-tab-simple"
              type="button"
              role="tab"
              aria-selected={uiMode === "simple"}
              tabIndex={uiMode === "simple" ? 0 : -1}
              onClick={() => setUiMode("simple")}
              className="studio-tab inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider"
            >
              <Sparkles className="size-3.5" aria-hidden="true" />
              <span>Modo Rápido (Simple)</span>
            </button>
            <button
              id="mode-tab-studio"
              type="button"
              role="tab"
              aria-selected={uiMode === "studio"}
              tabIndex={uiMode === "studio" ? 0 : -1}
              onClick={() => setUiMode("studio")}
              className="studio-tab inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider"
            >
              <SlidersHorizontal className="size-3.5" aria-hidden="true" />
              <span>Modo Estudio (Experto)</span>
            </button>
          </div>

          <span className="text-xs text-[var(--text-secondary)]">
            {uiMode === "simple"
              ? "Preset + Intensidad IA + Procesar sin complejidad."
              : "Control total de parámetros IA + Rack DSP paramétrico completo."}
          </span>
        </section>

        <AiEnginePanel engineReady={status.phase === "ready"} />

        <DspRack
          selectedClipPath={selectedPath}
          selectedClipName={selectedClip?.name ?? null}
          selectedRange={selectedRange}
          onProcess={(range) => void handleProcessClip(range)}
          engineReady={status.phase === "ready"}
        />

        <section
          aria-labelledby="clips-heading"
          className="flex flex-1 flex-col gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-3">
            <div>
              <h2
                id="clips-heading"
                className="text-sm font-semibold uppercase tracking-wider text-[var(--text-primary)]"
              >
                Sesión Actual ({clips.length})
              </h2>
              <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
                Todos los clips internos se almacenan en la{" "}
                <span className="studio-mono">caché de sesión XDG (~/.cache/voicestudio)</span>{" "}
                en formato WAV IEEE Float (pcm_f32le, 48000 Hz).
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {processedClips.length > 0 && status.phase === "ready" && (
                <button
                  type="button"
                  onClick={() => setExportClips(processedClips)}
                  className="studio-control inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold text-[var(--accent-emerald)]"
                >
                  <FolderOutput className="size-3.5" aria-hidden="true" />
                  <span>Exportar lote ({processedClips.length})</span>
                </button>
              )}
              <button
                type="button"
                disabled={cleaningSession || status.phase !== "ready"}
                onClick={() => void handleCleanupSession()}
                className="studio-control inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium disabled:opacity-45"
              >
                <Trash2 className="size-3.5" aria-hidden="true" />
                <span>{cleaningSession ? "Limpiando…" : "Limpiar temporales"}</span>
              </button>
            </div>
          </div>

          {clips.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center rounded-md border border-dashed border-[var(--border-subtle)] bg-[var(--bg-console)] px-4 py-8 text-center">
              <p className="text-sm font-medium text-[var(--text-primary)]">
                Aún no hay tomas ni archivos importados en esta sesión
              </p>
              <p className="mt-1 text-xs text-[var(--text-secondary)]">
                Graba desde PipeWire o arrastra un audio para analizarlo y
                procesarlo con la cadena DSP.
              </p>
            </div>
          ) : (
            <ul className="flex flex-col gap-2.5">
              {clips.map((clip) => (
                <ClipRow
                  key={clip.id}
                  clip={clip}
                  isSelected={clip.id === selectedClip?.id}
                  onSelect={() => selectClip(clip.id)}
                  onCopyPath={(c) => void handleCopyPath(c)}
                  onExportClip={(c) => setExportClips([c])}
                  copiedId={copiedId}
                  engineReady={status.phase === "ready"}
                />
              ))}
            </ul>
          )}
        </section>
      </main>

      {exportClips && exportClips.length > 0 && (
        <ExportModal
          clipsToExport={exportClips}
          onClose={() => setExportClips(null)}
          onSuccess={(msg) => setNotice(msg)}
        />
      )}

      {showBatchModal && (
        <BatchQueueModal
          sessionClips={clips}
          onClose={() => setShowBatchModal(false)}
        />
      )}

      <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] bg-[var(--bg-panel)] px-6 py-2.5 text-xs text-[var(--text-secondary)]">
        <span>
          VoiceStudio LMDE · Fase 4 (Reproductor A/B + Espectrograma 20 Hz–20
          kHz + DeepFilterNet 3 / Resemble Enhance)
        </span>
        <span className="studio-mono">
          {status.health
            ? `Python ${status.health.python_version} (PID ${status.health.pid}) · ${
                status.health.hardware?.backend.toUpperCase() ?? "CPU"
              } · ${status.health.session_dir}`
            : "Esperando sidecar…"}
        </span>
      </footer>
    </div>
  );
}

export default App;
