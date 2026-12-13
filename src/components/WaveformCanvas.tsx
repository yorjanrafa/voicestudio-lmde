import { invoke } from "@tauri-apps/api/core";
import {
  Activity,
  Maximize2,
  Scissors,
  Sparkles,
  VolumeX,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { AudioAnalysis, TimeSelectionRange } from "../store/dspStore";
import { formatDuration } from "./VuMeter";

export type EdlOperation =
  | { kind: "trim"; start_seconds: number; end_seconds: number }
  | { kind: "mute_selection"; start_seconds: number; end_seconds: number }
  | { kind: "fade_in"; start_seconds: number; end_seconds: number }
  | { kind: "fade_out"; start_seconds: number; end_seconds: number }
  | {
      kind: "truncate_silence";
      threshold_db: number;
      min_silence_sec: number;
      keep_silence_sec: number;
    };

interface PeakSliceResponse {
  start_seconds: number;
  end_seconds: number;
  duration_seconds: number;
  bins: Array<[number, number]>;
  resolution_level: number;
}

export interface ViewTimeRange {
  start: number;
  end: number;
}

function drawBipolarMipmapLane(
  ctx: CanvasRenderingContext2D,
  bins: Array<[number, number]>,
  top: number,
  height: number,
  width: number,
  fillColor: string
) {
  const midY = top + height / 2;
  const halfAmp = Math.max(4, height / 2 - 6);

  ctx.strokeStyle = "#27313f";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(width, midY);
  ctx.stroke();

  if (bins.length === 0) return;

  const barCount = Math.min(width, bins.length);
  const stepX = width / barCount;
  ctx.fillStyle = fillColor;
  ctx.beginPath();
  for (let i = 0; i < barCount; i++) {
    const b0 = Math.floor((i / barCount) * bins.length);
    const b1 = Math.max(b0 + 1, Math.floor(((i + 1) / barCount) * bins.length));
    let mn = 0;
    let mx = 0;
    for (let k = b0; k < Math.min(bins.length, b1); k++) {
      if (bins[k][0] < mn) mn = bins[k][0];
      if (bins[k][1] > mx) mx = bins[k][1];
    }
    const yTop = midY - Math.max(0.015, Math.abs(mx)) * halfAmp;
    const yBot = midY + Math.max(0.015, Math.abs(mn)) * halfAmp;
    const x = i * stepX;
    ctx.rect(x, yTop, Math.max(1, stepX * 0.85), Math.max(1.5, yBot - yTop));
  }
  ctx.fill();
}

function drawWaveformLane(
  ctx: CanvasRenderingContext2D,
  peaks: number[],
  totalDuration: number,
  viewStart: number,
  viewEnd: number,
  top: number,
  height: number,
  width: number,
  fillColor: string
) {
  const midY = top + height / 2;
  const halfAmp = Math.max(4, height / 2 - 6);

  ctx.strokeStyle = "#27313f";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(width, midY);
  ctx.stroke();

  if (peaks.length === 0 || totalDuration <= 0 || viewEnd <= viewStart) return;

  const startIdx = Math.max(
    0,
    Math.floor((viewStart / totalDuration) * peaks.length)
  );
  const endIdx = Math.min(
    peaks.length - 1,
    Math.ceil((viewEnd / totalDuration) * peaks.length)
  );
  const visibleCount = Math.max(1, endIdx - startIdx + 1);
  const barCount = Math.min(width, visibleCount);
  const stepX = width / barCount;

  ctx.fillStyle = fillColor;
  ctx.beginPath();
  for (let i = 0; i < barCount; i++) {
    const p0 = startIdx + Math.floor((i / barCount) * visibleCount);
    const p1 = Math.max(
      p0 + 1,
      startIdx + Math.floor(((i + 1) / barCount) * visibleCount)
    );
    let peak = 0;
    for (let k = p0; k < Math.min(peaks.length, p1); k++) {
      if (peaks[k] > peak) peak = peaks[k];
    }
    const amp = Math.max(0.015, peak) * halfAmp;
    const x = i * stepX;
    ctx.rect(x, midY - amp, Math.max(1, stepX * 0.82), amp * 2);
  }
  ctx.fill();
}

export function WaveformCanvas({
  before,
  after,
  isAnalyzing,
  clipName,
  clipPathA,
  clipPathB,
  durationSeconds,
  positionSeconds,
  activeChannel,
  viewRange,
  onViewRangeChange,
  selectedRange,
  onSelectedRangeChange,
  onSeek,
  onProcessSelection,
  canProcessSelection,
  onEdlApply,
  edlBusy,
}: {
  before: AudioAnalysis | null;
  after: AudioAnalysis | null;
  isAnalyzing: boolean;
  clipName: string | null;
  clipPathA?: string | null;
  clipPathB?: string | null;
  durationSeconds: number;
  positionSeconds: number;
  activeChannel: "A" | "B";
  viewRange: ViewTimeRange;
  onViewRangeChange: (next: ViewTimeRange) => void;
  selectedRange: TimeSelectionRange | null;
  onSelectedRangeChange: (next: TimeSelectionRange | null) => void;
  onSeek: (sec: number) => void;
  onProcessSelection?: () => void;
  canProcessSelection?: boolean;
  onEdlApply?: (op: EdlOperation) => void;
  edlBusy?: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragStateRef = useRef<{
    startX: number;
    anchorSec: number;
    moved: boolean;
  } | null>(null);
  const [liveDragRange, setLiveDragRange] = useState<TimeSelectionRange | null>(
    null
  );
  const [zoomPeaksA, setZoomPeaksA] = useState<PeakSliceResponse | null>(null);
  const [zoomPeaksB, setZoomPeaksB] = useState<PeakSliceResponse | null>(null);

  const dur = Math.max(durationSeconds, before?.duration_seconds ?? 0, 0.1);
  const vStart = Math.max(0, Math.min(viewRange.start, dur));
  const vEnd = Math.max(vStart + 0.05, Math.min(viewRange.end || dur, dur));
  const viewSpan = Math.max(0.05, vEnd - vStart);
  const zoomFactor = dur / viewSpan;
  const activeSelection = liveDragRange ?? selectedRange;

  // Query high-resolution Rust mmap `.peaks` mipmaps dynamically on zoom.
  useEffect(() => {
    if (!clipPathA || zoomFactor <= 1.2) {
      setZoomPeaksA(null);
      setZoomPeaksB(null);
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      try {
        const resA = await invoke<PeakSliceResponse>("get_audio_peaks", {
          path: clipPathA,
          startSeconds: vStart,
          endSeconds: vEnd,
          width: 900,
        });
        if (!cancelled) setZoomPeaksA(resA);
        if (clipPathB) {
          const resB = await invoke<PeakSliceResponse>("get_audio_peaks", {
            path: clipPathB,
            startSeconds: vStart,
            endSeconds: vEnd,
            width: 900,
          });
          if (!cancelled) setZoomPeaksB(resB);
        } else if (!cancelled) {
          setZoomPeaksB(null);
        }
      } catch {
        // Fallback to static waveform array
      }
    }, 45);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [clipPathA, clipPathB, vStart, vEnd, zoomFactor]);

  const clientXToSec = (clientX: number): number => {
    const canvas = canvasRef.current;
    if (!canvas) return 0;
    const rect = canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    return vStart + frac * viewSpan;
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(260, Math.floor(rect.width));
    const height = Math.max(150, Math.floor(rect.height));

    if (
      canvas.width !== Math.floor(width * dpr) ||
      canvas.height !== Math.floor(height * dpr)
    ) {
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    ctx.fillStyle = "#0b0e12";
    ctx.fillRect(0, 0, width, height);

    const rulerH = 20;
    ctx.fillStyle = "#11161d";
    ctx.fillRect(0, 0, width, rulerH);
    ctx.strokeStyle = "#27313f";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, rulerH);
    ctx.lineTo(width, rulerH);
    ctx.stroke();

    // Time ticks along ruler
    const tickCount = 6;
    ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillStyle = "#94a3b8";
    for (let i = 0; i <= tickCount; i++) {
      const frac = i / tickCount;
      const x = frac * width;
      const sec = vStart + frac * viewSpan;
      ctx.strokeStyle = "#1f2937";
      ctx.beginPath();
      ctx.moveTo(x, rulerH - 4);
      ctx.lineTo(x, height);
      ctx.stroke();
      const labelX = i === tickCount ? x - 34 : x + 3;
      ctx.fillText(`${sec.toFixed(1)}s`, Math.max(2, labelX), 13);
    }

    if (before) {
      const waveTop = rulerH + 2;
      const waveH = height - waveTop - 2;
      const colorA = after
        ? activeChannel === "A"
          ? "rgba(251, 191, 36, 0.72)"
          : "rgba(148, 163, 184, 0.55)"
        : "rgba(56, 189, 248, 0.78)";
      const colorB =
        activeChannel === "B"
          ? "rgba(52, 211, 153, 0.90)"
          : "rgba(52, 211, 153, 0.52)";

      if (after) {
        const laneH = Math.floor(waveH / 2);
        if (zoomPeaksA && zoomPeaksA.bins.length > 0) {
          drawBipolarMipmapLane(ctx, zoomPeaksA.bins, waveTop, laneH - 2, width, colorA);
        } else {
          drawWaveformLane(
            ctx,
            before.waveform_peaks,
            before.duration_seconds || dur,
            vStart,
            vEnd,
            waveTop,
            laneH - 2,
            width,
            colorA
          );
        }
        ctx.strokeStyle = "#27313f";
        ctx.beginPath();
        ctx.moveTo(0, waveTop + laneH);
        ctx.lineTo(width, waveTop + laneH);
        ctx.stroke();

        if (zoomPeaksB && zoomPeaksB.bins.length > 0) {
          drawBipolarMipmapLane(
            ctx,
            zoomPeaksB.bins,
            waveTop + laneH + 2,
            laneH - 2,
            width,
            colorB
          );
        } else {
          drawWaveformLane(
            ctx,
            after.waveform_peaks,
            after.duration_seconds || dur,
            vStart,
            vEnd,
            waveTop + laneH + 2,
            laneH - 2,
            width,
            colorB
          );
        }

        ctx.fillStyle = activeChannel === "A" ? "#fbbf24" : "#94a3b8";
        ctx.fillText("A · CRUDO", 8, waveTop + 12);
        ctx.fillStyle = activeChannel === "B" ? "#34d399" : "#6ee7b7";
        ctx.fillText("B · PROCESADO EBU R128", 8, waveTop + laneH + 14);
      } else if (zoomPeaksA && zoomPeaksA.bins.length > 0) {
        drawBipolarMipmapLane(ctx, zoomPeaksA.bins, waveTop, waveH, width, colorA);
      } else {
        drawWaveformLane(
          ctx,
          before.waveform_peaks,
          before.duration_seconds || dur,
          vStart,
          vEnd,
          waveTop,
          waveH,
          width,
          colorA
        );
      }
    }

    // Selected region overlay
    if (activeSelection && activeSelection.endSeconds > activeSelection.startSeconds) {
      const x0 = ((activeSelection.startSeconds - vStart) / viewSpan) * width;
      const x1 = ((activeSelection.endSeconds - vStart) / viewSpan) * width;
      const rx = Math.max(0, x0);
      const rw = Math.min(width, x1) - rx;
      if (rw > 1) {
        ctx.fillStyle = "rgba(251, 191, 36, 0.16)";
        ctx.fillRect(rx, rulerH, rw, height - rulerH);
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x0, rulerH);
        ctx.lineTo(x0, height);
        ctx.moveTo(x1, rulerH);
        ctx.lineTo(x1, height);
        ctx.stroke();
      }
    }

    // Playhead cursor
    if (positionSeconds >= vStart && positionSeconds <= vEnd) {
      const px = ((positionSeconds - vStart) / viewSpan) * width;
      ctx.strokeStyle = activeChannel === "B" ? "#34d399" : "#fb7185";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, rulerH);
      ctx.lineTo(px, height);
      ctx.stroke();
    }

    ctx.strokeStyle = "#27313f";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, width - 1, height - 1);
  }, [before, after, dur, vStart, vEnd, viewSpan, activeSelection, positionSeconds, activeChannel]);

  const applyZoom = (nextFactor: number, anchorSec?: number) => {
    const clampedFactor = Math.max(1, Math.min(32, nextFactor));
    const newSpan = dur / clampedFactor;
    const pivot = anchorSec ?? (vStart + vEnd) / 2;
    const frac = (pivot - vStart) / viewSpan;
    let nextStart = pivot - frac * newSpan;
    nextStart = Math.max(0, Math.min(dur - newSpan, nextStart));
    onViewRangeChange({
      start: nextStart,
      end: Math.min(dur, nextStart + newSpan),
    });
  };

  const selectTenSecondSample = () => {
    const start = Math.max(0, Math.min(Math.max(0, dur - 10), positionSeconds));
    const end = Math.min(dur, start + 10);
    onSelectedRangeChange({ startSeconds: start, endSeconds: end });
  };

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2">
          <Activity
            className="size-4 text-[var(--accent-emerald)]"
            aria-hidden="true"
          />
          <span className="font-semibold uppercase tracking-wider text-[var(--text-primary)]">
            Forma de Onda (Zoom &amp; Selección)
          </span>
        </div>

        <div
          role="toolbar"
          aria-label="Herramientas de zoom y selección de onda"
          className="studio-toolbar"
        >
          <div role="group" aria-label="Zoom" className="studio-toolbar-group">
            <button
              type="button"
              aria-label="Alejar zoom"
              title="Alejar zoom"
              aria-disabled={!before || zoomFactor <= 1.05}
              onClick={() => applyZoom(zoomFactor / 1.6)}
              className="studio-toolbar-btn inline-flex items-center"
            >
              <ZoomOut className="size-3.5" aria-hidden="true" />
            </button>
            <span className="studio-mono px-1 text-[11px] text-[var(--text-secondary)]">
              {zoomFactor.toFixed(1)}x
            </span>
            <button
              type="button"
              aria-label="Acercar zoom"
              title="Acercar zoom"
              aria-disabled={!before || zoomFactor >= 31.5}
              onClick={() => applyZoom(zoomFactor * 1.6)}
              className="studio-toolbar-btn inline-flex items-center"
            >
              <ZoomIn className="size-3.5" aria-hidden="true" />
            </button>
            <button
              type="button"
              aria-label="Ver clip completo"
              title="Ver clip completo"
              aria-disabled={!before || zoomFactor <= 1.05}
              onClick={() => onViewRangeChange({ start: 0, end: dur })}
              className="studio-toolbar-btn inline-flex items-center"
            >
              <Maximize2 className="size-3.5" aria-hidden="true" />
            </button>
          </div>

          <span
            role="separator"
            aria-orientation="vertical"
            className="studio-toolbar-sep"
          />

          <div role="group" aria-label="Selección rápida" className="studio-toolbar-group">
            <button
              type="button"
              aria-disabled={!before}
              title="Seleccionar fragmento de 10 segundos para pruebas rápidas"
              onClick={() => {
                if (before) selectTenSecondSample();
              }}
              className="studio-toolbar-btn studio-mono inline-flex items-center gap-1 text-[11px]"
            >
              <Scissors className="size-3" aria-hidden="true" />
              <span>10 s</span>
            </button>
            {activeSelection && (
              <button
                type="button"
                aria-label="Limpiar selección"
                title="Limpiar selección"
                onClick={() => onSelectedRangeChange(null)}
                className="studio-toolbar-btn inline-flex items-center text-[11px]"
              >
                <X className="size-3.5" aria-hidden="true" />
              </button>
            )}
          </div>
        </div>
      </div>

      <canvas
        ref={canvasRef}
        aria-label="Lienzo interactivo de forma de onda: clic para posicionar, arrastra para seleccionar fragmento, rueda para zoom"
        onWheel={(e) => {
          if (!before) return;
          if (Math.abs(e.deltaY) >= Math.abs(e.deltaX)) {
            e.preventDefault();
            const factor = e.deltaY < 0 ? zoomFactor * 1.25 : zoomFactor / 1.25;
            applyZoom(factor, clientXToSec(e.clientX));
          } else if (zoomFactor > 1.05) {
            e.preventDefault();
            const shift = (e.deltaX / 300) * viewSpan;
            const ns = Math.max(0, Math.min(dur - viewSpan, vStart + shift));
            onViewRangeChange({ start: ns, end: ns + viewSpan });
          }
        }}
        onPointerDown={(e) => {
          if (!before) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          const sec = clientXToSec(e.clientX);
          dragStateRef.current = { startX: e.clientX, anchorSec: sec, moved: false };
        }}
        onPointerMove={(e) => {
          const drag = dragStateRef.current;
          if (!drag) return;
          if (Math.abs(e.clientX - drag.startX) > 4) {
            drag.moved = true;
          }
          if (drag.moved) {
            const curSec = clientXToSec(e.clientX);
            setLiveDragRange({
              startSeconds: Math.min(drag.anchorSec, curSec),
              endSeconds: Math.max(drag.anchorSec, curSec),
            });
          }
        }}
        onPointerUp={(e) => {
          const drag = dragStateRef.current;
          dragStateRef.current = null;
          setLiveDragRange(null);
          if (!drag) return;
          if (drag.moved) {
            const curSec = clientXToSec(e.clientX);
            const s = Math.min(drag.anchorSec, curSec);
            const en = Math.max(drag.anchorSec, curSec);
            if (en - s >= 0.2) {
              onSelectedRangeChange({ startSeconds: s, endSeconds: en });
            }
          } else {
            onSeek(clientXToSec(e.clientX));
          }
        }}
        className="h-44 w-full cursor-crosshair rounded border border-[var(--border-subtle)] touch-none"
      />

      {zoomFactor > 1.05 && (
        <div className="flex items-center gap-2 text-[11px]">
          <label
            htmlFor="waveform-pan-slider"
            className="shrink-0 text-[var(--text-secondary)]"
          >
            Desplazar
          </label>
          <input
            id="waveform-pan-slider"
            type="range"
            min={0}
            max={Math.max(0.01, dur - viewSpan)}
            step={0.05}
            value={vStart}
            onChange={(e) => {
              const ns = parseFloat(e.target.value);
              onViewRangeChange({
                start: ns,
                end: Math.min(dur, ns + viewSpan),
              });
            }}
            className="studio-slider"
          />
          <span className="studio-mono shrink-0 text-[var(--text-secondary)]">
            {formatDuration(vStart)}–{formatDuration(vEnd)}
          </span>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)]">
        <span className="studio-mono">
          {isAnalyzing
            ? "Analizando…"
            : selectedRange
              ? `Selección: ${selectedRange.startSeconds.toFixed(1)}s → ${selectedRange.endSeconds.toFixed(1)}s (${(selectedRange.endSeconds - selectedRange.startSeconds).toFixed(1)}s)`
              : clipName
                ? `${clipName} · Arrastra en la onda para seleccionar fragmento o haz clic para situar cursor`
                : "Selecciona o graba un clip"}
        </span>

        <div className="flex flex-wrap items-center gap-2">
          {onEdlApply && clipPathA && (
            <>
              {selectedRange && (
                <>
                  <button
                    type="button"
                    disabled={edlBusy}
                    onClick={() =>
                      onEdlApply({
                        kind: "trim",
                        start_seconds: selectedRange.startSeconds,
                        end_seconds: selectedRange.endSeconds,
                      })
                    }
                    className="studio-control studio-mono inline-flex items-center gap-1 rounded px-2.5 py-1 text-[11px] disabled:opacity-45"
                    title="Recortar el clip manteniendo solo la selección (no destructivo)"
                  >
                    <Scissors className="size-3" aria-hidden="true" />
                    <span>Recortar</span>
                  </button>
                  <button
                    type="button"
                    disabled={edlBusy}
                    onClick={() =>
                      onEdlApply({
                        kind: "mute_selection",
                        start_seconds: selectedRange.startSeconds,
                        end_seconds: selectedRange.endSeconds,
                      })
                    }
                    className="studio-control studio-mono inline-flex items-center gap-1 rounded px-2.5 py-1 text-[11px] disabled:opacity-45"
                    title="Silenciar ruidos/toses en la selección sin mover tiempos"
                  >
                    <VolumeX className="size-3" aria-hidden="true" />
                    <span>Silenciar</span>
                  </button>
                  <button
                    type="button"
                    disabled={edlBusy}
                    onClick={() =>
                      onEdlApply({
                        kind: "fade_in",
                        start_seconds: selectedRange.startSeconds,
                        end_seconds: selectedRange.endSeconds,
                      })
                    }
                    className="studio-control studio-mono rounded px-2 py-1 text-[11px] disabled:opacity-45"
                    title="Aplicar Fade-In suave en la selección"
                  >
                    Fade In
                  </button>
                  <button
                    type="button"
                    disabled={edlBusy}
                    onClick={() =>
                      onEdlApply({
                        kind: "fade_out",
                        start_seconds: selectedRange.startSeconds,
                        end_seconds: selectedRange.endSeconds,
                      })
                    }
                    className="studio-control studio-mono rounded px-2 py-1 text-[11px] disabled:opacity-45"
                    title="Aplicar Fade-Out suave en la selección"
                  >
                    Fade Out
                  </button>
                </>
              )}
              <button
                type="button"
                disabled={edlBusy}
                onClick={() =>
                  onEdlApply({
                    kind: "truncate_silence",
                    threshold_db: -42.0,
                    min_silence_sec: 0.45,
                    keep_silence_sec: 0.16,
                  })
                }
                className="studio-control studio-mono rounded px-2.5 py-1 text-[11px] disabled:opacity-45"
                title="Acortar pausas largas de silencio de forma automática (EDL no destructivo)"
              >
                {edlBusy ? "Editando…" : "Truncar silencios"}
              </button>
            </>
          )}

          {selectedRange && onProcessSelection && (
            <button
              type="button"
              disabled={!canProcessSelection}
              onClick={onProcessSelection}
              className="record-btn-idle studio-control studio-mono inline-flex items-center gap-1.5 rounded px-3 py-1 text-[11px] font-semibold disabled:opacity-45"
            >
              <Sparkles className="size-3.5" aria-hidden="true" />
              <span>
                Procesar solo selección (
                {(selectedRange.endSeconds - selectedRange.startSeconds).toFixed(1)}s)
              </span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
