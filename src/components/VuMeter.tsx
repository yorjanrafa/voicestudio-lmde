import { listen } from "@tauri-apps/api/event";
import { AlertOctagon } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { AudioLevelEvent } from "../store/audioStore";

const DB_MIN = -60;
const DB_MAX = 0;
const DB_TICKS = [-60, -48, -36, -24, -12, -6, 0];

function dbToNorm(db: number): number {
  const clamped = Math.max(DB_MIN, Math.min(DB_MAX, db));
  return (clamped - DB_MIN) / (DB_MAX - DB_MIN);
}

interface MeterSnapshot {
  rmsDb: number;
  peakDb: number;
  peakHoldDb: number;
  peakHoldTime: number;
  clipped: boolean;
  droppedSamples: number;
  elapsedSeconds: number;
  isRecording: boolean;
}

export function formatDuration(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${String(mins).padStart(2, "0")}:${secs.toFixed(1).padStart(4, "0")}`;
}

export function VuMeter({ isRecording }: { isRecording: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const meterRef = useRef<MeterSnapshot>({
    rmsDb: -96,
    peakDb: -96,
    peakHoldDb: -96,
    peakHoldTime: 0,
    clipped: false,
    droppedSamples: 0,
    elapsedSeconds: 0,
    isRecording: false,
  });

  const [displayReadout, setDisplayReadout] = useState({
    rmsDb: -96,
    peakDb: -96,
    clipped: false,
    droppedSamples: 0,
    elapsedSeconds: 0,
  });

  useEffect(() => {
    let lastUiSync = 0;
    const unlistenPromise = listen<AudioLevelEvent>("audio-level", (event) => {
      const p = event.payload;
      const now = performance.now();
      const prev = meterRef.current;

      let nextHoldDb = prev.peakHoldDb;
      let nextHoldTime = prev.peakHoldTime;
      if (p.peak_db >= prev.peakHoldDb || now - prev.peakHoldTime > 1200) {
        nextHoldDb = p.peak_db;
        nextHoldTime = now;
      }

      meterRef.current = {
        rmsDb: p.rms_db,
        peakDb: p.peak_db,
        peakHoldDb: nextHoldDb,
        peakHoldTime: nextHoldTime,
        clipped: prev.clipped || p.clipped,
        droppedSamples: p.dropped_samples,
        elapsedSeconds: p.elapsed_seconds,
        isRecording: p.is_recording,
      };

      if (!p.is_recording || now - lastUiSync >= 66) {
        lastUiSync = now;
        setDisplayReadout({
          rmsDb: p.rms_db,
          peakDb: p.peak_db,
          clipped: meterRef.current.clipped,
          droppedSamples: p.dropped_samples,
          elapsedSeconds: p.elapsed_seconds,
        });
      }
    });

    return () => {
      void unlistenPromise.then((unlisten) => unlisten());
    };
  }, []);

  useEffect(() => {
    if (!isRecording) {
      meterRef.current.isRecording = false;
    } else {
      meterRef.current.clipped = false;
      meterRef.current.peakHoldDb = -96;
      meterRef.current.droppedSamples = 0;
      meterRef.current.elapsedSeconds = 0;
      setDisplayReadout({
        rmsDb: -96,
        peakDb: -96,
        clipped: false,
        droppedSamples: 0,
        elapsedSeconds: 0,
      });
    }
  }, [isRecording]);

  useEffect(() => {
    let rafId = 0;
    let smoothedRms = 0;
    let smoothedPeak = 0;

    const draw = (now: number) => {
      const canvas = canvasRef.current;
      if (canvas) {
        const dpr = window.devicePixelRatio || 1;
        const rect = canvas.getBoundingClientRect();
        const width = Math.max(200, Math.floor(rect.width));
        const height = Math.max(40, Math.floor(rect.height));

        if (
          canvas.width !== Math.floor(width * dpr) ||
          canvas.height !== Math.floor(height * dpr)
        ) {
          canvas.width = Math.floor(width * dpr);
          canvas.height = Math.floor(height * dpr);
        }

        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, width, height);

          const m = meterRef.current;
          const targetRms = m.isRecording ? dbToNorm(m.rmsDb) : 0;
          const targetPeak = m.isRecording ? dbToNorm(m.peakDb) : 0;

          if (m.isRecording && now - m.peakHoldTime > 1200) {
            m.peakHoldDb = Math.max(-96, m.peakHoldDb - 0.6);
          }

          smoothedRms += (targetRms - smoothedRms) * (targetRms > smoothedRms ? 0.55 : 0.22);
          smoothedPeak += (targetPeak - smoothedPeak) * (targetPeak > smoothedPeak ? 0.75 : 0.25);

          const barTop = 6;
          const barHeight = height - 24;

          // Track background
          ctx.fillStyle = "#0b0e12";
          ctx.fillRect(0, barTop, width, barHeight);
          ctx.strokeStyle = "#2b3646";
          ctx.lineWidth = 1;
          ctx.strokeRect(0.5, barTop + 0.5, width - 1, barHeight - 1);

          // Studio gradient fill (emerald -> amber -> rose)
          const grad = ctx.createLinearGradient(0, 0, width, 0);
          grad.addColorStop(0.0, "#10b981");
          grad.addColorStop(0.76, "#34d399");
          grad.addColorStop(0.86, "#fbbf24");
          grad.addColorStop(0.96, "#fb7185");
          grad.addColorStop(1.0, "#f43f5e");

          // RMS body
          const rmsPx = Math.round(smoothedRms * (width - 2));
          if (rmsPx > 0) {
            ctx.fillStyle = grad;
            ctx.fillRect(1, barTop + 2, rmsPx, barHeight - 4);
          }

          // Instantaneous Peak band
          const peakPx = Math.round(smoothedPeak * (width - 2));
          if (peakPx > 2) {
            ctx.fillStyle = "rgba(241, 245, 249, 0.35)";
            ctx.fillRect(Math.max(1, peakPx - 3), barTop + 1, 3, barHeight - 2);
          }

          // Peak Hold indicator line
          const holdNorm = m.isRecording ? dbToNorm(m.peakHoldDb) : 0;
          if (holdNorm > 0.01) {
            const holdX = Math.min(width - 3, Math.max(1, Math.round(holdNorm * (width - 2))));
            ctx.fillStyle = m.peakHoldDb >= -1.0 ? "#fb7185" : "#f8fafc";
            ctx.fillRect(holdX, barTop + 1, 2, barHeight - 2);
          }

          // Scale ticks
          ctx.fillStyle = "#94a3b8";
          ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
          ctx.textBaseline = "top";
          for (const db of DB_TICKS) {
            const norm = dbToNorm(db);
            const x = Math.round(norm * (width - 1));
            ctx.fillStyle = db >= -3 ? "#fb7185" : "#475569";
            ctx.fillRect(x, barTop + barHeight, 1, 4);

            ctx.fillStyle = db >= -3 ? "#fda4af" : "#94a3b8";
            if (db === -60) {
              ctx.textAlign = "left";
              ctx.fillText("-60", 2, barTop + barHeight + 5);
            } else if (db === 0) {
              ctx.textAlign = "right";
              ctx.fillText("0 dBFS", width - 2, barTop + barHeight + 5);
            } else {
              ctx.textAlign = "center";
              ctx.fillText(String(db), x, barTop + barHeight + 5);
            }
          }
        }
      }

      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, []);

  const resetClipLatch = () => {
    meterRef.current.clipped = false;
    setDisplayReadout((prev) => ({ ...prev, clipped: false }));
  };

  return (
    <div className="flex flex-col gap-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-3">
          <span className="font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
            Medidor VU (32-bit float)
          </span>
          <span className="studio-mono text-[var(--text-primary)]">
            RMS{" "}
            {displayReadout.rmsDb <= -95
              ? "-∞"
              : `${displayReadout.rmsDb.toFixed(1)} dB`}
          </span>
          <span className="studio-mono text-[var(--text-secondary)]">
            Peak{" "}
            {displayReadout.peakDb <= -95
              ? "-∞"
              : `${displayReadout.peakDb.toFixed(1)} dBFS`}
          </span>
        </div>

        <div className="flex items-center gap-2.5">
          <span className="studio-mono text-[var(--text-secondary)]">
            {displayReadout.droppedSamples} XRuns
          </span>
          <button
            type="button"
            onClick={resetClipLatch}
            aria-label={
              displayReadout.clipped
                ? "Clipping detectado en entrada ADC, pulsar para restablecer"
                : "Sin clipping"
            }
            data-clipped={displayReadout.clipped ? "true" : "false"}
            className="clip-indicator studio-mono inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-semibold"
          >
            <AlertOctagon className="size-3" aria-hidden="true" />
            <span lang="en">
              {displayReadout.clipped ? "CLIP 0 dBFS" : "HEADROOM OK"}
            </span>
          </button>
        </div>
      </div>

      <canvas
        ref={canvasRef}
        aria-label="Medidor de nivel de entrada en tiempo real"
        role="img"
        className="block h-14 w-full"
      />

      <div className="flex items-center justify-between text-[11px] text-[var(--text-secondary)]">
        <span>Zona óptima voz: -18 a -6 dBFS</span>
        <span className="studio-mono">
          Duración capturada: {formatDuration(displayReadout.elapsedSeconds)}
        </span>
      </div>
    </div>
  );
}
