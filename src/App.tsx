import { useEffect, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  FileAudio,
  Loader2,
  RefreshCw,
  RotateCcw,
  Waves,
} from "lucide-react";
import { AiEnginePanel } from "./components/AiEnginePanel";
import { DspRack } from "./components/DspRack";
import { ImportDropZone } from "./components/ImportDropZone";
import { LufsMeter } from "./components/LufsMeter";
import { RecorderPanel } from "./components/RecorderPanel";
import { formatDuration } from "./components/VuMeter";
import { WaveformPreview } from "./components/WaveformPreview";
import { useAudioStore, type AudioClipInfo } from "./store/audioStore";
import { useDspStore } from "./store/dspStore";
import { useEngineStore, type EnginePhase } from "./store/engineStore";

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

function ClipRow({
  clip,
  isSelected,
  onSelect,
  onCopyPath,
  copiedId,
}: {
  clip: AudioClipInfo;
  isSelected: boolean;
  onSelect: () => void;
  onCopyPath: (clip: AudioClipInfo) => void;
  copiedId: string | null;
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

      <button
        type="button"
        onClick={() => onCopyPath(clip)}
        className="studio-control inline-flex shrink-0 items-center gap-1.5 rounded-md px-2.5 py-1 text-xs"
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
    </li>
  );
}

export function App() {
  const { status, checking, initSidecarBridge, checkHealth, restartEngine } =
    useEngineStore();
  const {
    clips,
    selectedClipId,
    error: audioError,
    notice: audioNotice,
    selectClip,
    clearError,
    setNotice,
  } = useAudioStore();
  const {
    params,
    analysesByPath,
    resultsByInputPath,
    analyzingPath,
    dspError,
    loadPresets,
    loadAiModels,
    initProgressBridge,
    analyzeClip,
    clearDspError,
  } = useDspStore();

  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    let cleanEngine: (() => void) | undefined;
    let cleanProgress: (() => void) | undefined;

    void initSidecarBridge().then((fn) => {
      if (cancelled) {
        fn();
      } else {
        cleanEngine = fn;
      }
    });
    void initProgressBridge().then((fn) => {
      if (cancelled) {
        fn();
      } else {
        cleanProgress = fn;
      }
    });

    return () => {
      cancelled = true;
      cleanEngine?.();
      cleanProgress?.();
    };
  }, [initSidecarBridge, initProgressBridge]);

  const selectedClip =
    clips.find((c) => c.id === selectedClipId) ?? clips[0] ?? null;

  useEffect(() => {
    if (status.phase === "ready") {
      void loadPresets();
      void loadAiModels();
    }
  }, [status.phase, loadPresets, loadAiModels]);

  useEffect(() => {
    if (selectedClip && status.phase === "ready") {
      void analyzeClip(selectedClip.session_wav_path);
    }
  }, [selectedClip, status.phase, analyzeClip]);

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

  const selectedPath = selectedClip?.session_wav_path ?? null;
  const processResult = selectedPath
    ? resultsByInputPath[selectedPath] ?? null
    : null;
  const beforeAnalysis =
    processResult?.before ??
    (selectedPath ? analysesByPath[selectedPath] ?? null : null);
  const afterAnalysis = processResult?.after ?? null;

  const phaseMeta = PHASE_COPY[status.phase];
  const combinedError = audioError ?? dspError ?? status.error;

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
              Fase 3 · Captura 32-bit float + Restauración IA + Cadena DSP EBU
              R128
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

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <WaveformPreview
            before={beforeAnalysis}
            after={afterAnalysis}
            isAnalyzing={
              selectedPath !== null && analyzingPath === selectedPath
            }
            clipName={selectedClip?.name ?? null}
          />
          <LufsMeter
            before={beforeAnalysis}
            after={afterAnalysis}
            targetLufs={params.target_lufs}
            ceilingDbtp={params.true_peak_ceiling_dbtp}
          />
        </div>

        <AiEnginePanel engineReady={status.phase === "ready"} />

        <DspRack
          selectedClipPath={selectedPath}
          selectedClipName={selectedClip?.name ?? null}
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
                Todos los clips internos se almacenan en{" "}
                <span className="studio-mono">/tmp/voicestudio_session/</span>{" "}
                en formato WAV IEEE Float (pcm_f32le, 48000 Hz).
              </p>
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
                  copiedId={copiedId}
                />
              ))}
            </ul>
          )}
        </section>
      </main>

      <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] bg-[var(--bg-panel)] px-6 py-2.5 text-xs text-[var(--text-secondary)]">
        <span>
          VoiceStudio LMDE · Fase 3 (DeepFilterNet 3 + Resemble Enhance +
          Pedalboard EBU R128)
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
