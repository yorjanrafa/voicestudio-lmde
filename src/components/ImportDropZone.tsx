import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open } from "@tauri-apps/plugin-dialog";
import { FileAudio, UploadCloud } from "lucide-react";
import { useEffect, useState } from "react";
import { useAudioStore } from "../store/audioStore";

const ALLOWED_EXTENSIONS = new Set(["wav", "mp3", "m4a", "flac", "ogg"]);

function filterSupportedAudioPaths(paths: string[]): string[] {
  return paths.filter((p) => {
    const ext = p.split(".").pop()?.toLowerCase() ?? "";
    return ALLOWED_EXTENSIONS.has(ext);
  });
}

export function ImportDropZone() {
  const { isImporting, importPaths, setNotice } = useAudioStore();
  const [isDraggingOver, setIsDraggingOver] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let unlisten: (() => void) | undefined;

    void getCurrentWebview()
      .onDragDropEvent((event) => {
        if (event.payload.type === "enter" || event.payload.type === "over") {
          setIsDraggingOver(true);
        } else if (event.payload.type === "leave") {
          setIsDraggingOver(false);
        } else if (event.payload.type === "drop") {
          setIsDraggingOver(false);
          const valid = filterSupportedAudioPaths(event.payload.paths);
          if (valid.length === 0) {
            setNotice(
              "Formato no compatible. Arrastra archivos .wav, .mp3, .m4a, .flac u .ogg."
            );
            return;
          }
          void importPaths(valid);
        }
      })
      .then((fn) => {
        if (cancelled) {
          fn();
        } else {
          unlisten = fn;
        }
      });

    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, [importPaths, setNotice]);

  const handleBrowse = async () => {
    const selected = await open({
      multiple: true,
      title: "Importar audio a VoiceStudio LMDE",
      filters: [
        {
          name: "Audio y vídeo compatible",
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
            "opus",
            "aiff",
          ],
        },
      ],
    });
    if (!selected) return;
    const paths = Array.isArray(selected) ? selected : [selected];
    await importPaths(paths);
  };

  return (
    <section
      aria-labelledby="import-heading"
      data-dragging={isDraggingOver ? "true" : "false"}
      className="drop-zone flex flex-col justify-between gap-4 rounded-lg border border-dashed p-5"
    >
      <div className="flex flex-col gap-2">
        <div className="flex items-center gap-2 text-[var(--accent-emerald)]">
          <UploadCloud className="size-5 shrink-0" aria-hidden="true" />
          <h2
            id="import-heading"
            className="text-sm font-semibold uppercase tracking-wider text-[var(--text-primary)]"
          >
            Importación y Decodificación Nativa (Rust)
          </h2>
        </div>

        <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
          Arrastra archivos{" "}
          <span className="studio-mono text-[var(--text-primary)]">
            .wav, .mp3, .m4a, .flac, .ogg, .aac, .mp4, .mkv, .mov, .webm
          </span>{" "}
          a la ventana o selecciónalos manualmente. Se decodifican y remuestrean
          en streaming (Symphonia + Rubato) a WAV 48 kHz 32-bit float en la{" "}
          <span className="studio-mono text-[var(--text-primary)]">
            caché XDG de sesión
          </span>
          .
        </p>
      </div>

      {isImporting && (
        <div className="flex flex-col gap-1.5">
          <label
            htmlFor="ffmpeg-import-progress"
            className="text-xs font-medium text-[var(--accent-emerald)]"
          >
            Normalizando audio a 48 kHz · pcm_f32le…
          </label>
          <progress
            id="ffmpeg-import-progress"
            aria-label="Normalizando audio con FFmpeg a 48 kHz 32-bit float"
            className="studio-progress w-full"
          />
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3">
        <button
          type="button"
          disabled={isImporting}
          onClick={() => void handleBrowse()}
          className="studio-control inline-flex items-center gap-2 rounded-md px-3.5 py-2 text-xs font-semibold disabled:opacity-50"
        >
          <FileAudio className="size-4" aria-hidden="true" />
          <span>{isImporting ? "Importando…" : "Seleccionar archivo…"}</span>
        </button>

        <span className="studio-mono text-[11px] text-[var(--text-secondary)]">
          {isDraggingOver ? "Suelta para importar" : "Dropzone activa"}
        </span>
      </div>
    </section>
  );
}
