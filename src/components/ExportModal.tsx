import { invoke } from "@tauri-apps/api/core";
import { open, save } from "@tauri-apps/plugin-dialog";
import { Download, FolderOutput, X } from "lucide-react";
import { useState } from "react";
import type { AudioClipInfo } from "../store/audioStore";

export type ExportFormatId =
  | "wav_24"
  | "wav_16"
  | "wav_32f"
  | "flac"
  | "mp3_320"
  | "mp3_192"
  | "opus_160"
  | "opus_96";

interface ExportFormatSpec {
  id: ExportFormatId;
  label: string;
  ext: string;
  hint: string;
}

const EXPORT_FORMATS: ExportFormatSpec[] = [
  { id: "wav_24", label: "WAV 24-bit PCM (Máster Estudio)", ext: "wav", hint: "48 kHz sin pérdida" },
  { id: "wav_16", label: "WAV 16-bit PCM (Dither TPDF)", ext: "wav", hint: "Estándar distribución" },
  { id: "wav_32f", label: "WAV 32-bit Float (Archivo DAW)", ext: "wav", hint: "Rango dinámico infinito" },
  { id: "flac", label: "FLAC 24-bit Lossless", ext: "flac", hint: "Sin pérdida comprimido" },
  { id: "mp3_320", label: "MP3 320 kbps CBR + ID3", ext: "mp3", hint: "Máxima compatibilidad" },
  { id: "mp3_192", label: "MP3 192 kbps + ID3", ext: "mp3", hint: "Podcast ligero" },
  { id: "opus_160", label: "Opus 160 kbps VBR", ext: "opus", hint: "Alta fidelidad streaming" },
  { id: "opus_96", label: "Opus 96 kbps Voz", ext: "opus", hint: "Óptimo voz hablada" },
];

interface ExportResultDto {
  input_path: string;
  output_path: string;
  format: string;
  file_size_bytes: number;
  applied_headroom_trim_db: number;
}

function defaultStem(name: string): string {
  const dot = name.lastIndexOf(".");
  const base = dot > 0 ? name.slice(0, dot) : name;
  return base.replace(/[^\w.-]+/g, "_").slice(0, 60) || "voicestudio_export";
}

export function ExportModal({
  clipsToExport,
  onClose,
  onSuccess,
}: {
  clipsToExport: AudioClipInfo[];
  onClose: () => void;
  onSuccess: (msg: string) => void;
}) {
  const isBatch = clipsToExport.length > 1;
  const primary = clipsToExport[0];
  const [format, setFormat] = useState<ExportFormatId>("wav_24");
  const [lossyHeadroom, setLossyHeadroom] = useState(true);
  const [title, setTitle] = useState(isBatch ? "" : defaultStem(primary.name));
  const [artist, setArtist] = useState("");
  const [album, setAlbum] = useState("VoiceStudio LMDE");
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const spec = EXPORT_FORMATS.find((f) => f.id === format) ?? EXPORT_FORMATS[0];

  const handleExport = async () => {
    if (busy || clipsToExport.length === 0) return;
    setError(null);

    try {
      if (!isBatch) {
        const picked = await save({
          title: "Exportar audio procesado",
          defaultPath: `${defaultStem(primary.name)}.${spec.ext}`,
          filters: [{ name: spec.label, extensions: [spec.ext] }],
        });
        if (!picked) return;

        setBusy(true);
        const res = await invoke<ExportResultDto>("export_audio_clip", {
          inputPath: primary.session_wav_path,
          outputPath: picked,
          format,
          lossySafeHeadroom: lossyHeadroom,
          metadata: { title, artist, album, comment },
        });
        const mb = (res.file_size_bytes / (1024 * 1024)).toFixed(2);
        onSuccess(`Exportado (${spec.ext.toUpperCase()}, ${mb} MB): ${res.output_path}`);
        onClose();
      } else {
        const dir = await open({
          title: `Seleccionar carpeta para exportar ${clipsToExport.length} archivos`,
          directory: true,
        });
        if (!dir || Array.isArray(dir)) return;

        setBusy(true);
        let totalBytes = 0;
        for (const clip of clipsToExport) {
          const outPath = `${dir}/${defaultStem(clip.name)}.${spec.ext}`;
          const res = await invoke<ExportResultDto>("export_audio_clip", {
            inputPath: clip.session_wav_path,
            outputPath: outPath,
            format,
            lossySafeHeadroom: lossyHeadroom,
            metadata: {
              title: defaultStem(clip.name),
              artist,
              album,
              comment,
            },
          });
          totalBytes += res.file_size_bytes;
        }
        const mb = (totalBytes / (1024 * 1024)).toFixed(2);
        onSuccess(
          `Lote completado: ${clipsToExport.length} archivos (${spec.ext.toUpperCase()}, ${mb} MB) en ${dir}`
        );
        onClose();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="export-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
    >
      <div className="w-full max-w-lg rounded-lg border border-[var(--border-control)] bg-[var(--bg-panel)] p-5 shadow-2xl flex flex-col gap-4">
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-3">
          <div className="flex items-center gap-2">
            {isBatch ? (
              <FolderOutput className="size-4 text-[var(--accent-emerald)]" aria-hidden="true" />
            ) : (
              <Download className="size-4 text-[var(--accent-emerald)]" aria-hidden="true" />
            )}
            <h2 id="export-modal-title" className="text-sm font-semibold uppercase tracking-wider text-[var(--text-primary)]">
              {isBatch
                ? `Exportación por Lotes (${clipsToExport.length} clips)`
                : `Exportar: ${primary.name}`}
            </h2>
          </div>
          <button
            type="button"
            disabled={busy}
            onClick={onClose}
            aria-label="Cerrar diálogo de exportación"
            className="studio-control rounded p-1 text-xs disabled:opacity-50"
          >
            <X className="size-4" aria-hidden="true" />
          </button>
        </div>

        <div className="flex flex-col gap-3">
          <div className="flex flex-col gap-1.5">
            <label htmlFor="export-format" className="text-xs font-medium text-[var(--text-secondary)]">
              Formato y calidad de salida
            </label>
            <select
              id="export-format"
              value={format}
              disabled={busy}
              onChange={(e) => setFormat(e.target.value as ExportFormatId)}
              className="studio-select studio-mono rounded-md px-3 py-2 text-xs"
            >
              {EXPORT_FORMATS.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.label} — {f.hint}
                </option>
              ))}
            </select>
          </div>

          {format.startsWith("mp3_") || format.startsWith("opus_") ? (
            <label
              htmlFor="export-lossy-headroom"
              className="inline-flex cursor-pointer items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-xs text-[var(--text-primary)]"
            >
              <span>Protección inter-sample lossy (-1.5 dBTP antes de comprimir)</span>
              <input
                id="export-lossy-headroom"
                type="checkbox"
                checked={lossyHeadroom}
                disabled={busy}
                onChange={(e) => setLossyHeadroom(e.target.checked)}
                className="studio-switch"
              />
            </label>
          ) : null}

          <fieldset className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3">
            <legend className="px-1 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
              Metadatos (ID3 / Vorbis / RIFF)
            </legend>
            {!isBatch && (
              <input
                type="text"
                value={title}
                disabled={busy}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Título del episodio / pista"
                aria-label="Título"
                className="rounded border border-[var(--border-control)] bg-[var(--bg-console)] px-2.5 py-1.5 text-xs text-[var(--text-primary)]"
              />
            )}
            <input
              type="text"
              value={artist}
              disabled={busy}
              onChange={(e) => setArtist(e.target.value)}
              placeholder="Locutor / Artista"
              aria-label="Artista"
              className="rounded border border-[var(--border-control)] bg-[var(--bg-console)] px-2.5 py-1.5 text-xs text-[var(--text-primary)]"
            />
            <input
              type="text"
              value={album}
              disabled={busy}
              onChange={(e) => setAlbum(e.target.value)}
              placeholder="Podcast / Programa"
              aria-label="Álbum o Podcast"
              className="rounded border border-[var(--border-control)] bg-[var(--bg-console)] px-2.5 py-1.5 text-xs text-[var(--text-primary)]"
            />
            <input
              type="text"
              value={comment}
              disabled={busy}
              onChange={(e) => setComment(e.target.value)}
              placeholder="Comentario opcional"
              aria-label="Comentario"
              className="rounded border border-[var(--border-control)] bg-[var(--bg-console)] px-2.5 py-1.5 text-xs text-[var(--text-primary)]"
            />
          </fieldset>
        </div>

        {error && (
          <p className="studio-mono rounded border border-[var(--accent-rose)] bg-[var(--accent-rose-bg)] px-3 py-2 text-xs text-[var(--accent-rose)]">
            {error}
          </p>
        )}

        <div className="flex items-center justify-end gap-2.5 border-t border-[var(--border-subtle)] pt-3">
          <button
            type="button"
            disabled={busy}
            onClick={onClose}
            className="studio-control rounded-md px-3 py-1.5 text-xs font-medium disabled:opacity-50"
          >
            Cancelar
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleExport()}
            className="record-btn-idle studio-control inline-flex items-center gap-1.5 rounded-md px-4 py-1.5 text-xs font-semibold disabled:opacity-50"
          >
            <Download className="size-3.5" aria-hidden="true" />
            <span>{busy ? "Exportando…" : isBatch ? "Elegir carpeta y exportar" : "Guardar archivo…"}</span>
          </button>
        </div>
      </div>
    </div>
  );
}
