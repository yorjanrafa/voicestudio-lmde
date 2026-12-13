import { BarChart3 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { SpectrogramData, TimeSelectionRange } from "../store/dspStore";
import type { ViewTimeRange } from "./WaveformCanvas";

// Precompute 256-entry RGB magma/emerald studio LUT (-90 dB -> 0 dB) once.
const SPEC_LUT = (() => {
  const lut = new Uint8ClampedArray(256 * 3);
  const stops = [
    [0.0, 11, 14, 18],
    [0.25, 22, 42, 68],
    [0.52, 16, 128, 122],
    [0.76, 52, 211, 153],
    [0.9, 251, 191, 36],
    [1.0, 254, 249, 195],
  ];
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const span = Math.max(1e-6, s1[0] - s0[0]);
    const f = (t - s0[0]) / span;
    lut[i * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
    lut[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
    lut[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
  }
  return lut;
})();

function renderSpecToOffscreen(spec: SpectrogramData): HTMLCanvasElement {
  const off = document.createElement("canvas");
  off.width = spec.width;
  off.height = spec.height;
  const octx = off.getContext("2d");
  if (!octx) return off;

  const raw = atob(spec.bins_b64);
  const img = octx.createImageData(spec.width, spec.height);
  const data = img.data;

  // Row 0 in spectrogram payload is lowest frequency (20 Hz); flip vertically so low Hz sit at bottom.
  for (let y = 0; y < spec.height; y++) {
    const srcRow = spec.height - 1 - y;
    for (let x = 0; x < spec.width; x++) {
      const byteIdx = srcRow * spec.width + x;
      const val = byteIdx < raw.length ? raw.charCodeAt(byteIdx) : 0;
      const pIdx = (y * spec.width + x) * 4;
      data[pIdx] = SPEC_LUT[val * 3];
      data[pIdx + 1] = SPEC_LUT[val * 3 + 1];
      data[pIdx + 2] = SPEC_LUT[val * 3 + 2];
      data[pIdx + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  return off;
}

function drawFreqGrid(
  ctx: CanvasRenderingContext2D,
  spec: SpectrogramData,
  top: number,
  height: number,
  width: number
) {
  const logMin = Math.log10(spec.min_freq_hz);
  const logSpan = Math.max(0.1, Math.log10(spec.max_freq_hz) - logMin);

  ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
  for (const freq of spec.freq_ticks_hz) {
    const norm = (Math.log10(freq) - logMin) / logSpan;
    const y = top + height - norm * height;
    if (y < top + 8 || y > top + height - 4) continue;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();

    const label = freq >= 1000 ? `${freq / 1000}k` : `${freq}`;
    ctx.fillStyle = "rgba(241, 245, 249, 0.78)";
    ctx.fillText(label, width - 30, y - 2);
  }
}

export function Spectrogram({
  beforeSpec,
  afterSpec,
  diffSpec,
  loading,
  hasAfter,
  viewRange,
  positionSeconds,
  selectedRange,
  onSeek,
  onNeedDiff,
}: {
  beforeSpec: SpectrogramData | null;
  afterSpec: SpectrogramData | null;
  diffSpec?: SpectrogramData | null;
  loading: boolean;
  hasAfter: boolean;
  viewRange: ViewTimeRange;
  positionSeconds: number;
  selectedRange: TimeSelectionRange | null;
  onSeek: (sec: number) => void;
  onNeedDiff?: () => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [inspectChannel, setInspectChannel] = useState<
    "split" | "A" | "B" | "diff"
  >("split");

  useEffect(() => {
    if (inspectChannel === "diff" && hasAfter && onNeedDiff) {
      onNeedDiff();
    }
  }, [inspectChannel, hasAfter, viewRange.start, viewRange.end, onNeedDiff]);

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
    ctx.fillStyle = "#0b0e12";
    ctx.fillRect(0, 0, width, height);

    if (!beforeSpec) {
      ctx.strokeStyle = "#27313f";
      ctx.strokeRect(0.5, 0.5, width - 1, height - 1);
      return;
    }

    const showSplit = hasAfter && afterSpec !== null && inspectChannel === "split";
    ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';

    if (inspectChannel === "diff" && hasAfter && diffSpec) {
      const off = renderSpecToOffscreen(diffSpec);
      ctx.drawImage(off, 0, 0, width, height);
      drawFreqGrid(ctx, diffSpec, 0, height, width);
      ctx.fillStyle = "#fb7185";
      ctx.fillText("DIFERENCIA |B − A| (RUIDO REMOVIDO / ARMÓNICOS RESTAURADOS)", 8, 13);
    } else if (showSplit && afterSpec) {
      const laneH = Math.floor(height / 2);
      const offA = renderSpecToOffscreen(beforeSpec);
      const offB = renderSpecToOffscreen(afterSpec);
      ctx.drawImage(offA, 0, 0, width, laneH - 1);
      drawFreqGrid(ctx, beforeSpec, 0, laneH - 1, width);
      ctx.fillStyle = "#fbbf24";
      ctx.fillText("ESPECTRO A · CRUDO (20 Hz – 20 kHz)", 8, 12);

      ctx.strokeStyle = "#27313f";
      ctx.beginPath();
      ctx.moveTo(0, laneH);
      ctx.lineTo(width, laneH);
      ctx.stroke();

      ctx.drawImage(offB, 0, laneH + 1, width, laneH - 1);
      drawFreqGrid(ctx, afterSpec, laneH + 1, laneH - 1, width);
      ctx.fillStyle = "#34d399";
      ctx.fillText("ESPECTRO B · PROCESADO (20 Hz – 20 kHz)", 8, laneH + 13);
    } else {
      const target =
        inspectChannel === "B" && afterSpec ? afterSpec : beforeSpec;
      const off = renderSpecToOffscreen(target);
      ctx.drawImage(off, 0, 0, width, height);
      drawFreqGrid(ctx, target, 0, height, width);
      ctx.fillStyle = target === afterSpec ? "#34d399" : "#38bdf8";
      ctx.fillText(
        target === afterSpec
          ? "ESPECTRO B · PROCESADO (20 Hz – 20 kHz)"
          : "ESPECTRO A · CRUDO (20 Hz – 20 kHz)",
        8,
        13
      );
    }

    const vStart = viewRange.start;
    const vSpan = Math.max(0.05, viewRange.end - vStart);

    if (selectedRange && selectedRange.endSeconds > selectedRange.startSeconds) {
      const sx0 = ((selectedRange.startSeconds - vStart) / vSpan) * width;
      const sx1 = ((selectedRange.endSeconds - vStart) / vSpan) * width;
      ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(sx0, 0);
      ctx.lineTo(sx0, height);
      ctx.moveTo(sx1, 0);
      ctx.lineTo(sx1, height);
      ctx.stroke();
    }

    if (positionSeconds >= vStart && positionSeconds <= viewRange.end) {
      const px = ((positionSeconds - vStart) / vSpan) * width;
      ctx.strokeStyle = "#f1f5f9";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
      ctx.stroke();
    }

    ctx.strokeStyle = "#27313f";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, width - 1, height - 1);
  }, [
    beforeSpec,
    afterSpec,
    diffSpec,
    hasAfter,
    inspectChannel,
    viewRange,
    positionSeconds,
    selectedRange,
  ]);

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2">
          <BarChart3
            className="size-4 text-[var(--accent-emerald)]"
            aria-hidden="true"
          />
          <span className="font-semibold uppercase tracking-wider text-[var(--text-primary)]">
            Espectrograma Logarítmico (20 Hz – 20 kHz)
          </span>
        </div>

        {hasAfter && (
          <div
            role="group"
            aria-label="Inspección de espectrograma"
            className="studio-toolbar-group"
          >
            {(
              [
                ["split", "A | B"],
                ["A", "Solo A"],
                ["B", "Solo B"],
                ["diff", "Dif (B-A)"],
              ] as const
            ).map(([mode, lbl]) => (
              <button
                key={mode}
                type="button"
                aria-pressed={inspectChannel === mode}
                onClick={() => setInspectChannel(mode)}
                className="studio-toolbar-btn studio-mono px-2 py-0.5 text-[11px]"
              >
                {lbl}
              </button>
            ))}
          </div>
        )}
      </div>

      <canvas
        ref={canvasRef}
        aria-label="Espectrograma logarítmico de frecuencias 20 Hz a 20 kHz"
        onClick={(e) => {
          if (!beforeSpec) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const frac = Math.max(
            0,
            Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width))
          );
          const span = Math.max(0.05, viewRange.end - viewRange.start);
          onSeek(viewRange.start + frac * span);
        }}
        className="h-44 w-full cursor-pointer rounded border border-[var(--border-subtle)]"
      />

      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)]">
        <span className="studio-mono">
          {loading
            ? "Calculando FFT logarítmica…"
            : "Rango: 20 Hz – 20 kHz · Escala: -90 dBFS (oscuro) a 0 dBFS (amarillo claro)"}
        </span>
      </div>
    </div>
  );
}
