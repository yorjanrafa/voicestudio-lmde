import { AlertTriangle, CheckCircle2, Gauge } from "lucide-react";
import type { AudioAnalysis } from "../store/dspStore";

function formatLufs(val: number | undefined): string {
  if (val === undefined) return "—";
  if (val <= -69.5) return "-∞ LUFS";
  return `${val.toFixed(1)} LUFS`;
}

function formatDbtp(val: number | undefined): string {
  if (val === undefined) return "—";
  if (val <= -95) return "-∞ dBTP";
  return `${val.toFixed(2)} dBTP`;
}

function MetricCard({
  title,
  analysis,
  targetLufs,
  ceilingDbtp,
  isProcessed,
}: {
  title: string;
  analysis: AudioAnalysis | null;
  targetLufs: number;
  ceilingDbtp: number;
  isProcessed: boolean;
}) {
  const lufsOk =
    isProcessed &&
    analysis !== null &&
    Math.abs(analysis.integrated_lufs - targetLufs) <= 0.2;
  const tpOk =
    isProcessed &&
    analysis !== null &&
    analysis.true_peak_dbtp <= ceilingDbtp;

  return (
    <div
      className={`flex flex-col gap-3 rounded-md border p-3.5 ${
        isProcessed && analysis
          ? "border-[var(--accent-emerald)] bg-[var(--bg-elevated)]"
          : "border-[var(--border-subtle)] bg-[var(--bg-console)]"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
          {title}
        </span>

        {isProcessed && analysis && (
          <span
            className={`studio-mono inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
              lufsOk && tpOk
                ? "border-[var(--accent-emerald)] bg-[var(--accent-emerald-bg)] text-[var(--accent-emerald)]"
                : "border-[var(--accent-amber)] bg-[var(--accent-amber-bg)] text-[var(--accent-amber)]"
            }`}
          >
            {lufsOk && tpOk ? (
              <CheckCircle2 className="size-3" aria-hidden="true" />
            ) : (
              <AlertTriangle className="size-3" aria-hidden="true" />
            )}
            <span>
              {lufsOk && tpOk ? "EBU R128 OK" : "Fuera de rango"}
            </span>
          </span>
        )}
      </div>

      <dl className="grid grid-cols-2 gap-x-4 gap-y-2.5 text-xs">
        <div>
          <dt className="text-[11px] text-[var(--text-secondary)]">
            Integrated LUFS / Voz Activa
          </dt>
          <dd className="studio-mono mt-0.5 text-sm font-semibold text-[var(--text-primary)]">
            {formatLufs(analysis?.integrated_lufs)}
            {analysis?.active_speech_lufs !== undefined && (
              <span className="ml-1.5 text-[11px] font-normal text-[var(--text-secondary)]">
                (VAD {formatLufs(analysis.active_speech_lufs)})
              </span>
            )}
          </dd>
        </div>

        <div>
          <dt className="text-[11px] text-[var(--text-secondary)]">
            True Peak (4x)
          </dt>
          <dd className="studio-mono mt-0.5 text-sm font-semibold text-[var(--text-primary)]">
            {formatDbtp(analysis?.true_peak_dbtp)}
          </dd>
        </div>

        <div>
          <dt className="text-[11px] text-[var(--text-secondary)]">
            Short-Term (Máx / Med)
          </dt>
          <dd className="studio-mono mt-0.5 text-xs text-[var(--text-primary)]">
            {analysis
              ? `${analysis.short_term_lufs_max.toFixed(1)} / ${analysis.short_term_lufs_mean.toFixed(1)} LUFS`
              : "—"}
          </dd>
        </div>

        <div>
          <dt className="text-[11px] text-[var(--text-secondary)]">
            Loudness Range (LRA)
          </dt>
          <dd className="studio-mono mt-0.5 text-xs text-[var(--text-primary)]">
            {analysis ? `${analysis.lra.toFixed(1)} LU` : "—"}
          </dd>
        </div>
      </dl>
    </div>
  );
}

export function LufsMeter({
  before,
  after,
  targetLufs,
  ceilingDbtp,
  momentaryLufs,
  activeChannel,
  isPlaying,
}: {
  before: AudioAnalysis | null;
  after: AudioAnalysis | null;
  targetLufs: number;
  ceilingDbtp: number;
  momentaryLufs?: number;
  activeChannel?: "A" | "B";
  isPlaying?: boolean;
}) {
  const momVal = momentaryLufs ?? -70;
  const momPct = Math.max(0, Math.min(100, ((momVal + 60) / 60) * 100));

  return (
    <section
      aria-labelledby="lufs-meter-heading"
      className="flex flex-col gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Gauge
            className="size-4 text-[var(--accent-emerald)]"
            aria-hidden="true"
          />
          <h2
            id="lufs-meter-heading"
            className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]"
          >
            Medidor EBU R128 / ITU-R BS.1770-4
          </h2>
        </div>

        <span className="studio-mono text-[11px] text-[var(--text-secondary)]">
          Objetivo: {targetLufs.toFixed(1)} LUFS · Techo ≤{" "}
          {ceilingDbtp.toFixed(1)} dBTP
        </span>
      </div>

      {/* Live Momentary LUFS (400 ms) bar driven by A/B playhead */}
      <div className="flex flex-col gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-console)] px-3 py-2">
        <div className="studio-mono flex items-center justify-between gap-2 text-[11px]">
          <span className="text-[var(--text-secondary)]">
            Momentary LUFS (400 ms · Canal {activeChannel ?? "A"})
          </span>
          <span
            className={
              isPlaying
                ? "font-semibold text-[var(--accent-emerald)]"
                : "text-[var(--text-secondary)]"
            }
          >
            {isPlaying ? formatLufs(momVal) : "—"}
          </span>
        </div>
        <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--bg-elevated)]">
          <div
            className="h-full rounded-full bg-[var(--accent-emerald)] transition-[width] duration-75"
            style={{ width: `${isPlaying ? momPct : 0}%` }}
          />
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <MetricCard
          title="Antes (Entrada Cruda)"
          analysis={before}
          targetLufs={targetLufs}
          ceilingDbtp={ceilingDbtp}
          isProcessed={false}
        />
        <MetricCard
          title="Después (DSP Broadcast)"
          analysis={after}
          targetLufs={targetLufs}
          ceilingDbtp={ceilingDbtp}
          isProcessed={true}
        />
      </div>
    </section>
  );
}
