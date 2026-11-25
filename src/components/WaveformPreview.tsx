import { Activity } from "lucide-react";
import { useEffect, useRef } from "react";
import type { AudioAnalysis } from "../store/dspStore";

function drawWaveformLane(
  ctx: CanvasRenderingContext2D,
  peaks: number[],
  top: number,
  height: number,
  width: number,
  strokeColor: string,
  fillColor: string
) {
  const midY = top + height / 2;
  const halfAmp = Math.max(4, height / 2 - 4);

  // Centerline
  ctx.strokeStyle = "#27313f";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(width, midY);
  ctx.stroke();

  if (peaks.length === 0) return;

  ctx.fillStyle = fillColor;
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 1;

  const barCount = Math.min(width, peaks.length);
  const stepX = width / barCount;

  ctx.beginPath();
  for (let i = 0; i < barCount; i++) {
    const idx = Math.min(
      peaks.length - 1,
      Math.floor((i / barCount) * peaks.length)
    );
    const amp = Math.max(0.015, peaks[idx]) * halfAmp;
    const x = i * stepX;
    ctx.rect(x, midY - amp, Math.max(1, stepX * 0.8), amp * 2);
  }
  ctx.fill();
}

export function WaveformPreview({
  before,
  after,
  isAnalyzing,
  clipName,
}: {
  before: AudioAnalysis | null;
  after: AudioAnalysis | null;
  isAnalyzing: boolean;
  clipName: string | null;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(240, Math.floor(rect.width));
    const height = Math.max(110, Math.floor(rect.height));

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
    ctx.strokeStyle = "#27313f";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, width - 1, height - 1);

    if (!before) {
      return;
    }

    if (after) {
      const laneHeight = Math.floor(height / 2);
      drawWaveformLane(
        ctx,
        before.waveform_peaks,
        2,
        laneHeight - 4,
        width,
        "#64748b",
        "rgba(148, 163, 184, 0.65)"
      );
      ctx.strokeStyle = "#27313f";
      ctx.beginPath();
      ctx.moveTo(0, laneHeight);
      ctx.lineTo(width, laneHeight);
      ctx.stroke();

      drawWaveformLane(
        ctx,
        after.waveform_peaks,
        laneHeight + 2,
        laneHeight - 4,
        width,
        "#34d399",
        "rgba(52, 211, 153, 0.85)"
      );

      ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
      ctx.fillStyle = "#94a3b8";
      ctx.fillText("CRUDO (ENTRADA)", 8, 12);
      ctx.fillStyle = "#34d399";
      ctx.fillText("PROCESADO DSP + EBU R128", 8, laneHeight + 14);
    } else {
      drawWaveformLane(
        ctx,
        before.waveform_peaks,
        4,
        height - 8,
        width,
        "#38bdf8",
        "rgba(56, 189, 248, 0.72)"
      );
    }
  }, [before, after]);

  return (
    <section
      aria-labelledby="waveform-preview-heading"
      className="flex flex-col gap-2.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2">
          <Activity
            className="size-4 text-[var(--accent-emerald)]"
            aria-hidden="true"
          />
          <h2
            id="waveform-preview-heading"
            className="font-semibold uppercase tracking-wider text-[var(--text-primary)]"
          >
            Envolvente de Onda (2400 puntos)
          </h2>
        </div>

        <span className="studio-mono text-[11px] text-[var(--text-secondary)]">
          {isAnalyzing
            ? "Analizando forma de onda y LUFS…"
            : clipName ?? "Selecciona o graba un clip"}
        </span>
      </div>

      <canvas
        ref={canvasRef}
        role="img"
        aria-label={
          after
            ? "Comparación visual de forma de onda cruda y procesada por DSP"
            : "Forma de onda normalizada del clip seleccionado"
        }
        className="block h-36 w-full"
      />
    </section>
  );
}
