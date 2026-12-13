import { Pause, Play, Repeat, RotateCcw, Scale } from "lucide-react";
import type { KeyboardEvent } from "react";
import { useRef } from "react";
import { usePlaybackStore } from "../store/playbackStore";
import { formatDuration } from "./VuMeter";

function handleToolbarKeyDown(
  e: KeyboardEvent<HTMLDivElement>,
  container: HTMLDivElement | null
) {
  if (!container || "focusGroup" in HTMLElement.prototype) return;
  const items = Array.from(
    container.querySelectorAll<HTMLButtonElement>("button")
  );
  if (items.length === 0) return;

  const idx = items.indexOf(document.activeElement as HTMLButtonElement);
  if (idx < 0) return;

  let nextIdx = -1;
  if (e.key === "ArrowRight") nextIdx = (idx + 1) % items.length;
  else if (e.key === "ArrowLeft")
    nextIdx = (idx - 1 + items.length) % items.length;
  else if (e.key === "Home") nextIdx = 0;
  else if (e.key === "End") nextIdx = items.length - 1;

  if (nextIdx >= 0) {
    e.preventDefault();
    items.forEach((btn, i) => {
      btn.tabIndex = i === nextIdx ? 0 : -1;
    });
    items[nextIdx].focus();
  }
}

export function ABToggle({
  hasRegionSelection,
  regionStart,
  regionEnd,
}: {
  hasRegionSelection: boolean;
  regionStart: number;
  regionEnd: number;
}) {
  const {
    playback,
    loadingTracks,
    playbackError,
    togglePlayPause,
    switchChannel,
    seek,
    setLoop,
    toggleLoudnessMatch,
    clearPlaybackError,
  } = usePlaybackStore();

  const toolbarRef = useRef<HTMLDivElement | null>(null);

  const canPlay = playback.has_a && !loadingTracks;
  const canSwitchB = playback.has_a && playback.has_b && !loadingTracks;
  const compSign = playback.compensation_db >= 0 ? "+" : "";

  const handleToggleLoop = () => {
    if (!playback.has_a) return;
    if (playback.loop_enabled) {
      void setLoop(false, 0, playback.duration_seconds);
    } else if (hasRegionSelection && regionEnd - regionStart >= 0.2) {
      void setLoop(true, regionStart, regionEnd);
    } else {
      void setLoop(true, 0, playback.duration_seconds);
    }
  };

  return (
    <section
      aria-labelledby="ab-player-heading"
      className="flex flex-col gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-4 py-3.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2.5">
          <h2
            id="ab-player-heading"
            className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]"
          >
            Reproductor Sincronizado &amp; Comparador A/B
          </h2>
          <span className="studio-mono rounded bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px] text-[var(--text-secondary)]">
            Atajos: Espacio (Play/Pause) · B (Alternar A/B)
          </span>
        </div>

        <div className="studio-mono flex flex-wrap items-center gap-3 text-xs">
          <span className="text-[var(--text-primary)]">
            {formatDuration(playback.position_seconds)} /{" "}
            {formatDuration(playback.duration_seconds)}
          </span>
          {playback.device_name && (
            <span className="hidden text-[11px] text-[var(--text-secondary)] sm:inline">
              Salida: {playback.device_name}
            </span>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div
          ref={toolbarRef}
          role="toolbar"
          {...({ focusgroup: "toolbar wrap" } as Record<string, string>)}
          aria-label="Controles de transporte y conmutador A/B"
          onKeyDown={(e) => handleToolbarKeyDown(e, toolbarRef.current)}
          className="studio-toolbar"
        >
          <div role="group" aria-label="Transporte" className="studio-toolbar-group">
            <button
              type="button"
              tabIndex={0}
              aria-pressed={playback.is_playing}
              aria-disabled={!canPlay}
              title="Reproducir o pausar (Espacio)"
              onClick={() => {
                if (canPlay) void togglePlayPause();
              }}
              className="studio-toolbar-btn studio-mono inline-flex items-center gap-1.5 text-xs font-semibold"
            >
              {playback.is_playing ? (
                <>
                  <Pause className="size-3.5" aria-hidden="true" />
                  <span>Pausar</span>
                </>
              ) : (
                <>
                  <Play className="size-3.5" aria-hidden="true" />
                  <span>{loadingTracks ? "Cargando…" : "Reproducir"}</span>
                </>
              )}
            </button>

            <button
              type="button"
              tabIndex={-1}
              aria-disabled={!canPlay}
              aria-label="Volver al inicio"
              title="Volver al inicio"
              onClick={() => {
                if (!canPlay) return;
                const target = playback.loop_enabled
                  ? playback.loop_start_seconds
                  : hasRegionSelection
                    ? regionStart
                    : 0;
                void seek(target);
              }}
              className="studio-toolbar-btn inline-flex items-center gap-1 text-xs"
            >
              <RotateCcw className="size-3.5" aria-hidden="true" />
            </button>
          </div>

          <span
            role="separator"
            aria-orientation="vertical"
            className="studio-toolbar-sep"
          />

          <div
            role="group"
            aria-label="Selector de canal A Crudo o B Procesado"
            className="studio-toolbar-group"
          >
            <button
              type="button"
              tabIndex={-1}
              data-channel="A"
              aria-pressed={playback.has_a && playback.active_channel === "A"}
              aria-disabled={!canPlay}
              title="Escuchar señal cruda A (tecla B)"
              onClick={() => {
                if (canPlay) void switchChannel("A");
              }}
              className="studio-toolbar-btn studio-mono inline-flex items-center gap-1.5 text-xs font-semibold"
            >
              <span>A · Crudo</span>
            </button>

            <button
              type="button"
              tabIndex={-1}
              data-channel="B"
              aria-pressed={playback.has_b && playback.active_channel === "B"}
              aria-disabled={!canSwitchB}
              title="Escuchar señal procesada B (tecla B)"
              onClick={() => {
                if (canSwitchB) void switchChannel("B");
              }}
              className="studio-toolbar-btn studio-mono inline-flex items-center gap-1.5 text-xs font-semibold"
            >
              <span>
                {playback.live_dsp_enabled ? "B · Live DSP" : "B · Procesado"}
              </span>
            </button>
          </div>

          <span
            role="separator"
            aria-orientation="vertical"
            className="studio-toolbar-sep"
          />

          <div
            role="group"
            aria-label="Compensación LUFS y bucle"
            className="studio-toolbar-group"
          >
            <button
              type="button"
              tabIndex={-1}
              aria-pressed={playback.loudness_match}
              aria-disabled={!canSwitchB}
              title="Igualar LUFS de voz activa (VAD) del canal A respecto al canal B"
              onClick={() => {
                if (canSwitchB) void toggleLoudnessMatch();
              }}
              className="studio-toolbar-btn inline-flex items-center gap-1.5 text-xs font-medium"
            >
              <Scale className="size-3.5" aria-hidden="true" />
              <span>Igualar LUFS</span>
            </button>

            <button
              type="button"
              tabIndex={-1}
              aria-pressed={playback.loop_enabled}
              aria-disabled={!canPlay}
              title={
                hasRegionSelection
                  ? "Reproducir selección en bucle"
                  : "Reproducir en bucle"
              }
              onClick={() => {
                if (canPlay) handleToggleLoop();
              }}
              className="studio-toolbar-btn inline-flex items-center gap-1.5 text-xs font-medium"
            >
              <Repeat className="size-3.5" aria-hidden="true" />
              <span>
                {hasRegionSelection ? "Bucle selección" : "Bucle"}
              </span>
            </button>
          </div>
        </div>

        <div className="studio-mono text-[11px] text-[var(--text-secondary)]">
          {!playback.has_a ? (
            <span>Graba o importa un audio para habilitar reproducción A/B.</span>
          ) : !playback.has_b ? (
            <span>Solo canal A cargado · procesa para habilitar comparación B.</span>
          ) : playback.loudness_match ? (
            <span className="text-[var(--accent-emerald)]">
              LUFS compensado: Canal A {compSign}
              {playback.compensation_db.toFixed(1)} dB (cambio &lt;10 ms sin saltos de volumen)
            </span>
          ) : (
            <span className="text-[var(--accent-amber)]">
              Sin compensación LUFS (ganancia nativa 1:1)
            </span>
          )}
        </div>
      </div>

      {playback.has_a && playback.live_dsp_enabled && (
        <div className="grid grid-cols-2 gap-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-console)] px-3 py-2 sm:grid-cols-4">
          {(
            [
              ["Compresor GR", playback.gr_comp_db ?? 0, "var(--accent-emerald)"],
              ["De-Esser GR", playback.gr_deesser_db ?? 0, "var(--accent-amber)"],
              ["Expansor GR", playback.gr_expander_db ?? 0, "#38bdf8"],
              ["Limitador GR", playback.gr_limiter_db ?? 0, "var(--accent-rose)"],
            ] as const
          ).map(([lbl, dbVal, barColor]) => {
            const pct = Math.min(100, (dbVal / 18) * 100);
            return (
              <div key={lbl} className="flex flex-col gap-1">
                <div className="studio-mono flex items-center justify-between text-[10px]">
                  <span className="text-[var(--text-secondary)]">{lbl}</span>
                  <span className="text-[var(--text-primary)]">
                    -{dbVal.toFixed(1)} dB
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-panel)]">
                  <div
                    className="h-full transition-[width] duration-75"
                    style={{ width: `${pct}%`, backgroundColor: barColor }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}

      {playbackError && (
        <div className="flex items-center justify-between gap-2 rounded border border-[var(--accent-rose)] bg-[var(--accent-rose-bg)] px-3 py-1.5 text-[11px] text-[var(--text-primary)]">
          <span className="studio-mono">{playbackError}</span>
          <button
            type="button"
            onClick={clearPlaybackError}
            className="studio-control rounded px-2 py-0.5 text-[10px]"
          >
            Cerrar
          </button>
        </div>
      )}
    </section>
  );
}
