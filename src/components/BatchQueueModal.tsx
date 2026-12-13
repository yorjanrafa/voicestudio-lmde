import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import {
  CheckCircle2,
  FolderOpen,
  Layers,
  Loader2,
  Play,
  Plus,
  Square,
  Trash2,
  X,
  XCircle,
} from "lucide-react";
import { useRef, useState } from "react";
import type { AudioClipInfo } from "../store/audioStore";
import {
  useDspStore,
  type AiModelId,
  type DspParams,
  type ProcessDspResult,
} from "../store/dspStore";
import { useProjectStore } from "../store/projectStore";

type BatchFormat =
  | "wav_24"
  | "wav_16"
  | "wav_32f"
  | "flac"
  | "mp3_320"
  | "mp3_192"
  | "opus_160"
  | "opus_96";

interface BatchItem {
  id: string;
  label: string;
  sourcePath: string;
  isAlreadySessionWav: boolean;
  status: "queued" | "importing" | "processing" | "exporting" | "done" | "error";
  detail?: string;
  outputPath?: string;
  lufsBefore?: number;
  lufsAfter?: number;
}

const BATCH_FORMATS: Array<{ id: BatchFormat; label: string; ext: string }> = [
  { id: "wav_24", label: "WAV 24-bit PCM", ext: "wav" },
  { id: "wav_16", label: "WAV 16-bit CD", ext: "wav" },
  { id: "wav_32f", label: "WAV 32-bit Float", ext: "wav" },
  { id: "flac", label: "FLAC Lossless", ext: "flac" },
  { id: "mp3_320", label: "MP3 320 kbps", ext: "mp3" },
  { id: "mp3_192", label: "MP3 192 kbps", ext: "mp3" },
  { id: "opus_160", label: "Opus 160 kbps", ext: "ogg" },
  { id: "opus_96", label: "Opus 96 kbps", ext: "ogg" },
];

export function BatchQueueModal({
  sessionClips,
  onClose,
}: {
  sessionClips: AudioClipInfo[];
  onClose: () => void;
}) {
  const { presets, params, aiParams, aiModels } = useDspStore();
  const { customPresets } = useProjectStore();

  const [items, setItems] = useState<BatchItem[]>(() =>
    sessionClips.map((c) => ({
      id: c.id,
      label: c.name,
      sourcePath: c.session_wav_path,
      isAlreadySessionWav: true,
      status: "queued",
    }))
  );
  const [outputDir, setOutputDir] = useState<string>("");
  const [selectedPresetId, setSelectedPresetId] = useState<string>("__current__");
  const [selectedAiModel, setSelectedAiModel] = useState<AiModelId>(aiParams.model);
  const [format, setFormat] = useState<BatchFormat>("wav_24");
  const [artist, setArtist] = useState("");
  const [album, setAlbum] = useState("");
  const [running, setRunning] = useState(false);
  const [batchError, setBatchError] = useState<string | null>(null);
  const abortRef = useRef(false);

  const allPresets = [...presets, ...customPresets];

  const handleAddExternalFiles = async () => {
    const selected = await open({
      multiple: true,
      title: "Agregar archivos a la Cola Batch",
      filters: [
        {
          name: "Audio / Vídeo",
          extensions: [
            "wav",
            "mp3",
            "m4a",
            "flac",
            "ogg",
            "aac",
            "mp4",
            "mkv",
            "mov",
            "webm",
          ],
        },
      ],
    });
    if (!selected) return;
    const paths = Array.isArray(selected) ? selected : [selected];
    const next: BatchItem[] = paths.map((p, idx) => ({
      id: `ext_${Date.now()}_${idx}`,
      label: p.split("/").pop() ?? p,
      sourcePath: p,
      isAlreadySessionWav: false,
      status: "queued",
    }));
    setItems((prev) => [...prev, ...next]);
  };

  const handlePickOutputDir = async () => {
    const dir = await open({
      directory: true,
      multiple: false,
      title: "Carpeta de destino para la Cola Batch",
    });
    if (typeof dir === "string" && dir.trim()) {
      setOutputDir(dir);
    }
  };

  const resolveDspParams = (): DspParams => {
    if (selectedPresetId === "__current__") return params;
    const found = allPresets.find((p) => p.id === selectedPresetId);
    return found ? found.params : params;
  };

  const handleStartQueue = async () => {
    if (running || items.length === 0) return;
    if (!outputDir.trim()) {
      setBatchError("Elige primero la carpeta de salida para guardar los archivos procesados.");
      return;
    }

    setBatchError(null);
    setRunning(true);
    abortRef.current = false;

    const dspCfg = resolveDspParams();
    const aiCfg = { ...aiParams, model: selectedAiModel };
    const ext = BATCH_FORMATS.find((f) => f.id === format)?.ext ?? "wav";

    for (const item of items) {
      if (abortRef.current) break;
      if (item.status === "done") continue;

      try {
        let wavInput = item.sourcePath;
        if (!item.isAlreadySessionWav) {
          setItems((prev) =>
            prev.map((x) => (x.id === item.id ? { ...x, status: "importing" } : x))
          );
          const imported = await invoke<AudioClipInfo[]>("import_audio_files", {
            paths: [item.sourcePath],
          });
          if (!imported[0]) {
            throw new Error("Falló la decodificación nativa.");
          }
          wavInput = imported[0].session_wav_path;
        }

        if (abortRef.current) break;
        setItems((prev) =>
          prev.map((x) => (x.id === item.id ? { ...x, status: "processing" } : x))
        );

        const jobId = `batch_${item.id}_${Date.now()}`;
        const proc = await invoke<ProcessDspResult>("process_audio_dsp", {
          inputPath: wavInput,
          params: dspCfg,
          ai: aiCfg,
          jobId,
          startSeconds: null,
          endSeconds: null,
        });

        if (abortRef.current) break;
        setItems((prev) =>
          prev.map((x) => (x.id === item.id ? { ...x, status: "exporting" } : x))
        );

        const baseName = item.label.replace(/\.[^/.]+$/, "");
        const outFile = `${outputDir.replace(/\/$/, "")}/${baseName}_VoiceStudio.${ext}`;
        await invoke("export_audio_clip", {
          inputPath: proc.output_clip.session_wav_path,
          outputPath: outFile,
          format,
          lossySafeHeadroom: true,
          metadata: {
            title: baseName,
            artist: artist.trim(),
            album: album.trim(),
            comment: `VoiceStudio LMDE (${selectedAiModel})`,
          },
        });

        setItems((prev) =>
          prev.map((x) =>
            x.id === item.id
              ? {
                  ...x,
                  status: "done",
                  outputPath: outFile,
                  lufsBefore: proc.process.before.integrated_lufs,
                  lufsAfter: proc.process.after.integrated_lufs,
                }
              : x
          )
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setItems((prev) =>
          prev.map((x) =>
            x.id === item.id ? { ...x, status: "error", detail: msg } : x
          )
        );
      }
    }

    setRunning(false);
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="batch-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs"
    >
      <div className="flex max-h-[90vh] w-full max-w-3xl flex-col gap-4 overflow-y-auto rounded-lg border border-[var(--border-control)] bg-[var(--bg-panel)] p-5 shadow-2xl">
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-3">
          <div className="flex items-center gap-2">
            <Layers className="size-4 text-[var(--accent-emerald)]" aria-hidden="true" />
            <h2
              id="batch-modal-title"
              className="text-sm font-semibold uppercase tracking-wider text-[var(--text-primary)]"
            >
              Cola Batch Completa (Importar + IA + DSP + Exportar)
            </h2>
          </div>
          <button
            type="button"
            disabled={running}
            onClick={onClose}
            aria-label="Cerrar cola batch"
            className="studio-control rounded p-1 text-[var(--text-secondary)] disabled:opacity-45"
          >
            <X className="size-4" />
          </button>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="flex flex-col gap-1">
            <label htmlFor="batch-ai-select" className="text-xs text-[var(--text-secondary)]">
              Motor IA para todo el lote
            </label>
            <select
              id="batch-ai-select"
              disabled={running}
              value={selectedAiModel}
              onChange={(e) => setSelectedAiModel(e.target.value as AiModelId)}
              className="studio-select studio-mono rounded px-2.5 py-1.5 text-xs"
            >
              <option value="none">Solo Rack DSP (sin IA)</option>
              {aiModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} {m.downloaded ? "✓" : "(auto-descarga)"}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="batch-preset-select" className="text-xs text-[var(--text-secondary)]">
              Perfil DSP
            </label>
            <select
              id="batch-preset-select"
              disabled={running}
              value={selectedPresetId}
              onChange={(e) => setSelectedPresetId(e.target.value)}
              className="studio-select studio-mono rounded px-2.5 py-1.5 text-xs"
            >
              <option value="__current__">Ajustes actuales del Rack DSP</option>
              {allPresets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name} ({p.badge})
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="batch-format-select" className="text-xs text-[var(--text-secondary)]">
              Formato de exportación
            </label>
            <select
              id="batch-format-select"
              disabled={running}
              value={format}
              onChange={(e) => setFormat(e.target.value as BatchFormat)}
              className="studio-select studio-mono rounded px-2.5 py-1.5 text-xs"
            >
              {BATCH_FORMATS.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.label} (.{f.ext})
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-1">
            <span className="text-xs text-[var(--text-secondary)]">Carpeta de salida</span>
            <button
              type="button"
              disabled={running}
              onClick={() => void handlePickOutputDir()}
              className="studio-control studio-mono flex items-center justify-between gap-2 rounded px-2.5 py-1.5 text-left text-xs"
            >
              <span className="truncate">
                {outputDir ? outputDir : "Seleccionar carpeta destino…"}
              </span>
              <FolderOpen className="size-3.5 shrink-0 text-[var(--accent-emerald)]" />
            </button>
          </div>

          <input
            type="text"
            placeholder="Artista / Podcast (opcional ID3)"
            value={artist}
            disabled={running}
            onChange={(e) => setArtist(e.target.value)}
            className="studio-select rounded px-2.5 py-1.5 text-xs"
          />
          <input
            type="text"
            placeholder="Álbum / Programa (opcional ID3)"
            value={album}
            disabled={running}
            onChange={(e) => setAlbum(e.target.value)}
            className="studio-select rounded px-2.5 py-1.5 text-xs"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="studio-mono text-xs text-[var(--text-secondary)]">
            Archivos en cola: {items.length}
          </span>
          <button
            type="button"
            disabled={running}
            onClick={() => void handleAddExternalFiles()}
            className="studio-control inline-flex items-center gap-1.5 rounded px-3 py-1 text-xs font-medium disabled:opacity-45"
          >
            <Plus className="size-3.5" aria-hidden="true" />
            <span>Añadir archivos externos…</span>
          </button>
        </div>

        <ul className="flex max-h-60 flex-col gap-1.5 overflow-y-auto rounded border border-[var(--border-subtle)] bg-[var(--bg-console)] p-2.5">
          {items.length === 0 ? (
            <li className="py-6 text-center text-xs text-[var(--text-secondary)]">
              No hay archivos en cola. Añade archivos con el botón superior.
            </li>
          ) : (
            items.map((item) => (
              <li
                key={item.id}
                className="flex flex-wrap items-center justify-between gap-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3 py-2 text-xs"
              >
                <div className="min-w-0 flex-1">
                  <div className="studio-mono truncate font-medium text-[var(--text-primary)]">
                    {item.label}
                  </div>
                  <div className="studio-mono text-[10px] text-[var(--text-secondary)]">
                    {item.status === "done" && item.lufsAfter !== undefined
                      ? `Listo: ${item.lufsBefore?.toFixed(1)} → ${item.lufsAfter.toFixed(1)} LUFS · ${item.outputPath}`
                      : item.status === "error"
                        ? `Error: ${item.detail}`
                        : item.sourcePath}
                  </div>
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  <span className="studio-mono text-[11px]">
                    {item.status === "queued" && "En cola"}
                    {item.status === "importing" && (
                      <span className="inline-flex items-center gap-1 text-[var(--accent-amber)]">
                        <Loader2 className="size-3 animate-spin" /> Importando
                      </span>
                    )}
                    {item.status === "processing" && (
                      <span className="inline-flex items-center gap-1 text-[var(--accent-emerald)]">
                        <Loader2 className="size-3 animate-spin" /> Procesando
                      </span>
                    )}
                    {item.status === "exporting" && (
                      <span className="inline-flex items-center gap-1 text-[var(--accent-emerald)]">
                        <Loader2 className="size-3 animate-spin" /> Exportando
                      </span>
                    )}
                    {item.status === "done" && (
                      <span className="inline-flex items-center gap-1 text-[var(--accent-emerald)]">
                        <CheckCircle2 className="size-3.5" /> Completado
                      </span>
                    )}
                    {item.status === "error" && (
                      <span className="inline-flex items-center gap-1 text-[var(--accent-rose)]">
                        <XCircle className="size-3.5" /> Error
                      </span>
                    )}
                  </span>
                  {!running && item.status !== "done" && (
                    <button
                      type="button"
                      onClick={() =>
                        setItems((prev) => prev.filter((x) => x.id !== item.id))
                      }
                      aria-label={`Quitar ${item.label}`}
                      className="rounded p-1 text-[var(--text-secondary)] hover:text-[var(--accent-rose)]"
                    >
                      <Trash2 className="size-3.5" />
                    </button>
                  )}
                </div>
              </li>
            ))
          )}
        </ul>

        {batchError && (
          <p className="studio-mono rounded border border-[var(--accent-rose)] bg-[var(--accent-rose-bg)] px-3 py-1.5 text-xs text-[var(--text-primary)]">
            {batchError}
          </p>
        )}

        <div className="flex flex-wrap items-center justify-end gap-2.5 pt-1">
          {running && (
            <button
              type="button"
              onClick={() => {
                abortRef.current = true;
              }}
              className="studio-control inline-flex items-center gap-1.5 rounded border border-[var(--accent-rose)] bg-[var(--accent-rose-bg)] px-3 py-1.5 text-xs font-semibold text-[var(--accent-rose)]"
            >
              <Square className="size-3.5 fill-current" />
              <span>Detener tras archivo actual</span>
            </button>
          )}
          <button
            type="button"
            disabled={running || items.length === 0}
            onClick={() => void handleStartQueue()}
            className="record-btn-idle studio-control inline-flex items-center gap-2 rounded px-4 py-1.5 text-xs font-semibold disabled:opacity-45"
          >
            <Play className="size-3.5" />
            <span>
              {running
                ? "Ejecutando lote…"
                : `Iniciar Cola (${items.filter((i) => i.status !== "done").length})`}
            </span>
          </button>
        </div>
      </div>
    </div>
  );
}
