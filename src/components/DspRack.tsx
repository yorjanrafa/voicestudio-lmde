import { invoke } from "@tauri-apps/api/core";
import {
  Activity,
  BookmarkPlus,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Radio,
  RotateCcw,
  Sliders,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useEffect, useState, type CSSProperties } from "react";
import { useDspStore, type DspParams, type TimeSelectionRange } from "../store/dspStore";
import { usePlaybackStore } from "../store/playbackStore";
import { useProjectStore } from "../store/projectStore";

interface EqCurvePoint {
  freq_hz: number;
  gain_db: number;
}

function EqCurveVisualizer({
  params,
}: {
  params: DspParams;
}) {
  const [points, setPoints] = useState<EqCurvePoint[]>([]);

  useEffect(() => {
    let cancelled = false;
    const t = window.setTimeout(async () => {
      try {
        const res = await invoke<EqCurvePoint[]>("get_eq_curve", {
          params,
          sampleRate: 48000,
        });
        if (!cancelled) setPoints(res);
      } catch {
        // Fallback outside Tauri
      }
    }, 35);
    return () => {
      cancelled = true;
      window.clearTimeout(t);
    };
  }, [
    params.hpf_enabled,
    params.hpf_freq_hz,
    params.hpf_slope_db,
    params.eq_enabled,
    params.eq_low_shelf_hz,
    params.eq_low_shelf_db,
    params.eq_mud_cut_hz,
    params.eq_mud_cut_db,
    params.eq_mud_cut_q,
    params.eq_presence_hz,
    params.eq_presence_db,
    params.eq_presence_q,
    params.eq_high_shelf_hz,
    params.eq_high_shelf_db,
  ]);

  const w = 640;
  const h = 112;
  const fMinLog = Math.log10(20);
  const fMaxLog = Math.log10(20000);
  const toX = (hz: number) =>
    ((Math.log10(Math.max(20, Math.min(20000, hz))) - fMinLog) /
      (fMaxLog - fMinLog)) *
    w;
  const toY = (db: number) => {
    const clamped = Math.max(-18, Math.min(18, db));
    return h / 2 - (clamped / 18) * (h * 0.42);
  };

  const pathD =
    points.length > 1
      ? points
          .map((pt, i) => `${i === 0 ? "M" : "L"} ${toX(pt.freq_hz).toFixed(1)} ${toY(pt.gain_db).toFixed(1)}`)
          .join(" ")
      : `M 0 ${h / 2} L ${w} ${h / 2}`;

  const areaD = `${pathD} L ${w} ${h / 2} L 0 ${h / 2} Z`;
  const gridFreqs = [50, 100, 300, 1000, 3000, 8000, 16000];

  return (
    <div className="flex flex-col gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-console)] px-3 py-2.5">
      <div className="flex items-center justify-between text-[11px]">
        <span className="inline-flex items-center gap-1.5 font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
          <Activity className="size-3.5 text-[var(--accent-emerald)]" aria-hidden="true" />
          Curva de Transferencia EQ + HPF (20 Hz – 20 kHz)
        </span>
        <span className="studio-mono text-[10px] text-[var(--text-secondary)]">
          ±18 dB
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="h-24 w-full overflow-visible"
        role="img"
        aria-label="Curva de respuesta en frecuencia de HPF y EQ paramétrica"
      >
        <line x1={0} y1={h / 2} x2={w} y2={h / 2} stroke="#2a3444" strokeWidth={1} />
        <line x1={0} y1={toY(6)} x2={w} y2={toY(6)} stroke="#1c2430" strokeDasharray="3 3" />
        <line x1={0} y1={toY(-6)} x2={w} y2={toY(-6)} stroke="#1c2430" strokeDasharray="3 3" />
        {gridFreqs.map((f) => {
          const x = toX(f);
          const lbl = f >= 1000 ? `${f / 1000}k` : String(f);
          return (
            <g key={f}>
              <line x1={x} y1={4} x2={x} y2={h - 14} stroke="#1c2430" />
              <text
                x={x}
                y={h - 2}
                textAnchor="middle"
                fill="#64748b"
                fontSize="9"
                fontFamily="JetBrains Mono, monospace"
              >
                {lbl}
              </text>
            </g>
          );
        })}
        <path d={areaD} fill="rgba(52, 211, 153, 0.14)" />
        <path d={pathD} fill="none" stroke="#34d399" strokeWidth={2.2} strokeLinejoin="round" />
        {params.eq_enabled && (
          <>
            <circle cx={toX(params.eq_low_shelf_hz)} cy={toY(params.eq_low_shelf_db)} r={4} fill="#38bdf8" />
            <circle cx={toX(params.eq_mud_cut_hz)} cy={toY(params.eq_mud_cut_db)} r={4} fill="#fbbf24" />
            <circle cx={toX(params.eq_presence_hz)} cy={toY(params.eq_presence_db)} r={4} fill="#34d399" />
            <circle cx={toX(params.eq_high_shelf_hz)} cy={toY(params.eq_high_shelf_db)} r={4} fill="#c084fc" />
          </>
        )}
      </svg>
    </div>
  );
}

function SliderField({
  id,
  label,
  value,
  min,
  max,
  step,
  unit,
  disabled,
  onChange,
}: {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  disabled?: boolean;
  onChange: (next: number) => void;
}) {
  const safeValue = Number.isFinite(value) ? value : min;
  const formatted = `${Number.isInteger(step) ? safeValue.toFixed(0) : safeValue.toFixed(1)} ${unit}`;
  const styleVars = {
    "--attr-min": String(min),
    "--attr-max": String(max),
    "--control-value": String(safeValue),
  } as CSSProperties;

  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center justify-between gap-2 text-xs">
        <label htmlFor={id} className="text-[var(--text-secondary)]">
          {label}
        </label>
        <span className="studio-mono text-[11px] font-semibold text-[var(--text-primary)]">
          {formatted}
        </span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={safeValue}
        disabled={disabled}
        aria-valuetext={formatted}
        style={styleVars}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="studio-slider disabled:opacity-45"
      />
    </div>
  );
}

function ModuleToggle({
  id,
  label,
  checked,
  onChange,
}: {
  id: string;
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label
      htmlFor={id}
      className="inline-flex cursor-pointer items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]"
    >
      <input
        id={id}
        type="checkbox"
        {...({ switch: "" } as Record<string, string>)}
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="studio-switch"
      />
      <span>{label}</span>
    </label>
  );
}

const LUFS_PRESETS = [
  { label: "-16 LUFS (Estéreo / Estándar)", value: -16.0 },
  { label: "-19 LUFS (Podcast Mono)", value: -19.0 },
  { label: "-14 LUFS (YouTube)", value: -14.0 },
];

export function DspRack({
  selectedClipPath,
  selectedClipName,
  selectedRange,
  onProcess,
  engineReady,
}: {
  selectedClipPath: string | null;
  selectedClipName: string | null;
  selectedRange?: TimeSelectionRange | null;
  onProcess?: (range: TimeSelectionRange | null) => void;
  engineReady: boolean;
}) {
  const {
    uiMode,
    presets,
    activePresetId,
    params,
    aiParams,
    downloadingModelId,
    isProcessing,
    isCancelling,
    progress,
    applyPreset,
    updateParam,
    resetParams,
    processClip,
    cancelProcessing,
  } = useDspStore();

  const { playback, updateLiveDsp, switchChannel } = usePlaybackStore();
  const { customPresets, saveCustomPreset, deleteCustomPreset, pushSnapshot } =
    useProjectStore();

  const [showAdvanced, setShowAdvanced] = useState(true);
  const [savingPresetName, setSavingPresetName] = useState("");
  const [showPresetForm, setShowPresetForm] = useState(false);

  const liveEnabled = Boolean(playback.live_dsp_enabled);

  // Stream parameter edits into the real-time Rust DSP engine whenever Live Preview is active.
  useEffect(() => {
    if (!liveEnabled) return;
    const t = window.setTimeout(() => {
      void updateLiveDsp(params as unknown as Record<string, unknown>, true);
    }, 30);
    return () => window.clearTimeout(t);
  }, [params, liveEnabled, updateLiveDsp]);

  const toggleLivePreview = async () => {
    const next = !liveEnabled;
    await updateLiveDsp(params as unknown as Record<string, unknown>, next);
    if (next && playback.has_a) {
      await switchChannel("B");
    }
  };

  const setNum = (key: keyof DspParams) => (val: number) =>
    updateParam(key, val as never);

  const hasRange =
    selectedRange !== undefined &&
    selectedRange !== null &&
    selectedRange.endSeconds - selectedRange.startSeconds >= 0.2;

  const triggerProcess = (range: TimeSelectionRange | null) => {
    if (!selectedClipPath) return;
    if (onProcess) {
      onProcess(range);
    } else {
      void processClip(selectedClipPath, range);
    }
  };

  const canProcess =
    Boolean(selectedClipPath) &&
    engineReady &&
    !isProcessing &&
    downloadingModelId === null;

  return (
    <section
      aria-labelledby="dsp-rack-heading"
      className="flex flex-col gap-4 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-3.5">
        <div>
          <div className="flex items-center gap-2">
            <Sliders
              className="size-4 text-[var(--accent-emerald)]"
              aria-hidden="true"
            />
            <h2
              id="dsp-rack-heading"
              className="text-sm font-semibold uppercase tracking-wider text-[var(--text-primary)]"
            >
              Perfiles de Estudio &amp; Rack DSP
            </h2>
          </div>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            {uiMode === "simple"
              ? "Modo Rápido: elige un perfil de estudio estándar y procesa directamente."
              : "Modo Estudio: ajusta manualmente la cadena (HPF → Reducción Ruido → De-Esser → EQ → Compresor → EBU R128)."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {playback.has_a && (
            <button
              type="button"
              aria-pressed={liveEnabled}
              disabled={isProcessing}
              onClick={() => void toggleLivePreview()}
              title="Audiciona tus ajustes EQ/Dinámica al instante sobre el canal B sin esperar renderizado"
              className={`studio-control studio-mono inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold disabled:opacity-45 ${
                liveEnabled
                  ? "border-[var(--accent-emerald)] bg-[var(--accent-emerald-bg)] text-[var(--accent-emerald)]"
                  : ""
              }`}
            >
              <Radio className="size-3.5" aria-hidden="true" />
              <span>Preview en vivo {liveEnabled ? "ON" : "OFF"}</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              pushSnapshot("Antes de restablecer Rack");
              resetParams();
            }}
            disabled={isProcessing}
            className="studio-control inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium disabled:opacity-50"
          >
            <RotateCcw className="size-3.5" aria-hidden="true" />
            <span>Restablecer</span>
          </button>

          {hasRange && selectedRange && (
            <button
              type="button"
              disabled={!canProcess}
              onClick={() => triggerProcess(null)}
              className="studio-control inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium disabled:opacity-45"
            >
              <span>Procesar clip completo</span>
            </button>
          )}

          <button
            type="button"
            disabled={!canProcess}
            onClick={() => triggerProcess(hasRange && selectedRange ? selectedRange : null)}
            className="record-btn-idle studio-control inline-flex items-center gap-2 rounded-md px-4 py-1.5 text-xs font-semibold disabled:opacity-45"
          >
            <Sparkles className="size-3.5" aria-hidden="true" />
            <span>
              {isProcessing
                ? aiParams.model !== "none"
                  ? "Restaurando IA + DSP…"
                  : "Procesando DSP…"
                : hasRange && selectedRange
                  ? `Procesar selección (${(selectedRange.endSeconds - selectedRange.startSeconds).toFixed(1)} s)`
                  : selectedClipName
                    ? aiParams.model !== "none"
                      ? `Restaurar IA + Procesar (${selectedClipName})`
                      : `Procesar (${selectedClipName})`
                    : aiParams.model !== "none"
                      ? "Restaurar con IA + Procesar DSP"
                      : "Procesar Cadena DSP"}
            </span>
          </button>
        </div>
      </div>

      {/* Studio Factory + User Presets */}
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
            Perfiles Predeterminados &amp; Personales
          </span>
          <div className="flex flex-wrap items-center gap-2">
            {activePresetId === "custom" && (
              <span className="studio-mono rounded border border-[var(--accent-amber)] bg-[var(--accent-amber-bg)] px-2 py-0.5 text-[11px] font-semibold text-[var(--accent-amber)]">
                Ajuste personalizado activo
              </span>
            )}
            <button
              type="button"
              onClick={() => setShowPresetForm((v) => !v)}
              className="studio-control inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px]"
            >
              <BookmarkPlus className="size-3" aria-hidden="true" />
              <span>Guardar preset…</span>
            </button>
          </div>
        </div>

        {showPresetForm && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (!savingPresetName.trim()) return;
              void saveCustomPreset(savingPresetName, params).then(() => {
                setSavingPresetName("");
                setShowPresetForm(false);
              });
            }}
            className="flex flex-wrap items-center gap-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-console)] px-3 py-2"
          >
            <input
              type="text"
              placeholder="Nombre de tu perfil (ej. Mi Voz SM7B)…"
              value={savingPresetName}
              onChange={(e) => setSavingPresetName(e.target.value)}
              className="studio-select flex-1 rounded px-2.5 py-1 text-xs"
            />
            <button
              type="submit"
              className="record-btn-idle studio-control rounded px-3 py-1 text-xs font-semibold"
            >
              Guardar en ~/.config/voicestudio
            </button>
          </form>
        )}

        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
          {presets.map((preset) => {
            const active = activePresetId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                aria-pressed={active}
                disabled={isProcessing}
                onClick={() => {
                  pushSnapshot(`Preset ${preset.name}`);
                  applyPreset(preset.id);
                }}
                className={`studio-control flex flex-col items-start justify-between gap-1.5 rounded-md border p-3 text-left transition-colors disabled:opacity-50 ${
                  active
                    ? "border-[var(--accent-emerald)] bg-[var(--accent-emerald-bg)]"
                    : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
                }`}
              >
                <div className="flex w-full items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[var(--text-primary)]">
                    {preset.name}
                  </span>
                  <span
                    className={`studio-mono inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                      active
                        ? "text-[var(--accent-emerald)]"
                        : "text-[var(--text-secondary)]"
                    }`}
                  >
                    {active && (
                      <CheckCircle2 className="size-3" aria-hidden="true" />
                    )}
                    {preset.badge}
                  </span>
                </div>
                <span className="text-[11px] leading-snug text-[var(--text-secondary)]">
                  {preset.subtitle}
                </span>
              </button>
            );
          })}
        </div>

        {customPresets.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span className="studio-mono text-[11px] text-[var(--text-secondary)]">
              Mis perfiles:
            </span>
            {customPresets.map((cp) => {
              const active = activePresetId === cp.id;
              return (
                <div key={cp.id} className="inline-flex items-center gap-1">
                  <button
                    type="button"
                    aria-pressed={active}
                    onClick={() => {
                      pushSnapshot(`Preset ${cp.name}`);
                      useDspStore.setState({
                        activePresetId: cp.id,
                        params: { ...params, ...cp.params },
                      });
                    }}
                    className={`studio-control studio-mono rounded px-2.5 py-1 text-[11px] ${
                      active
                        ? "border-[var(--accent-emerald)] bg-[var(--accent-emerald-bg)] text-[var(--accent-emerald)]"
                        : ""
                    }`}
                  >
                    {cp.name}
                  </button>
                  <button
                    type="button"
                    aria-label={`Eliminar preset ${cp.name}`}
                    onClick={() => void deleteCustomPreset(cp.id)}
                    className="rounded p-1 text-[var(--text-secondary)] hover:text-[var(--accent-rose)]"
                  >
                    <Trash2 className="size-3" />
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Live Frequency Response Curve (HPF + Parametric EQ) */}
      <EqCurveVisualizer params={params} />

      {/* Quick Selectable Pro Filter Bar (available in both Simple and Studio mode) */}
      <div className="flex flex-col gap-2 border-t border-[var(--border-subtle)] pt-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
            Filtros Pro Seleccionables (Encender / Apagar)
          </span>
          <span className="studio-mono text-[11px] text-[var(--text-secondary)]">
            Anti-Cajón · Calidez · Limpieza transitoria · Densidad · Aire
          </span>
        </div>

        <div
          role="group"
          aria-label="Filtros procesadores de voz seleccionables"
          className="flex flex-wrap gap-2"
        >
          {(
            [
              ["vocal_rider_enabled", "Vocal Rider (VAD)"],
              ["phase_rotator_enabled", "Rotador de Fase"],
              ["adaptive_eq_enabled", "Balance Espectral Auto"],
              ["dynamic_eq_enabled", "EQ Dinámica Anti-Cajón"],
              ["deplosive_enabled", "De-Plosive (<125 Hz)"],
              ["declick_enabled", "De-Mouth-Click (LPC)"],
              ["warmth_enabled", `Calidez Warmth (${params.warmth_mode === "tube" ? "Válvula" : "Cinta"})`],
              ["parallel_comp_enabled", "Compresión Paralela"],
              ["exciter_enabled", "Excitador Aire (8–16k)"],
              ["gate_enabled", `Expansor Suave (-${(Number.isFinite(params.gate_range_db) ? params.gate_range_db : 9).toFixed(0)} dB)`],
            ] as const
          ).map(([key, label]) => {
            const on = Boolean(params[key]);
            return (
              <button
                key={key}
                type="button"
                aria-pressed={on}
                disabled={isProcessing}
                onClick={() => updateParam(key, !on as never)}
                className="studio-toolbar-btn studio-mono inline-flex items-center gap-1.5 text-[11px] font-medium disabled:opacity-45"
              >
                <span>{label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {(isProcessing || progress) && (
        <div className="flex flex-col gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-console)] px-3.5 py-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-medium text-[var(--accent-emerald)]">
              {progress?.label ?? "Listo"}
            </span>
            <div className="flex items-center gap-2.5">
              <span className="studio-mono text-[var(--text-secondary)]">
                {progress?.percent ?? 0}%
              </span>
              {isProcessing && (
                <button
                  type="button"
                  disabled={isCancelling}
                  onClick={() => void cancelProcessing()}
                  className="studio-control rounded border border-[var(--accent-rose)] bg-[var(--accent-rose-bg)] px-2.5 py-0.5 text-[11px] font-semibold text-[var(--accent-rose)] disabled:opacity-50"
                >
                  {isCancelling ? "Cancelando…" : "Cancelar"}
                </button>
              )}
            </div>
          </div>
          <progress
            aria-label="Progreso del procesamiento DSP"
            value={progress?.percent ?? 0}
            max={100}
            className="studio-progress-determinate w-full"
          />
        </div>
      )}

      {uiMode === "studio" && (
        <>
          <div className="flex items-center justify-between border-t border-[var(--border-subtle)] pt-3">
            <button
              type="button"
              aria-expanded={showAdvanced}
              onClick={() => setShowAdvanced((v) => !v)}
              className="studio-control inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-medium"
            >
              {showAdvanced ? (
                <ChevronUp className="size-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="size-3.5" aria-hidden="true" />
              )}
              <span>
                {showAdvanced
                  ? "Ocultar ajuste fino (Sliders DSP)"
                  : "Mostrar ajuste fino (Sliders DSP)"}
              </span>
            </button>

            <div className="flex flex-wrap items-center gap-4">
              <ModuleToggle
                id="toggle-auto-level"
                label="Auto-nivelado"
                checked={params.auto_input_level}
                onChange={(v) => updateParam("auto_input_level", v)}
              />
              <ModuleToggle
                id="toggle-vocal-rider"
                label="Vocal Rider (VAD)"
                checked={params.vocal_rider_enabled}
                onChange={(v) => updateParam("vocal_rider_enabled", v)}
              />
              <ModuleToggle
                id="toggle-phase-rotator"
                label="Rotador de Fase"
                checked={params.phase_rotator_enabled}
                onChange={(v) => updateParam("phase_rotator_enabled", v)}
              />
            </div>
          </div>

          {showAdvanced && (
        <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-3">
          {/* 1. HPF */}
          <fieldset className="flex flex-col gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3.5">
            <legend className="px-1">
              <ModuleToggle
                id="dsp-hpf-enabled"
                label="1. Filtro Paso Alto (HPF)"
                checked={params.hpf_enabled}
                onChange={(v) => updateParam("hpf_enabled", v)}
              />
            </legend>
            <SliderField
              id="dsp-hpf-freq"
              label="Frecuencia de corte"
              value={params.hpf_freq_hz}
              min={50}
              max={120}
              step={1}
              unit="Hz"
              disabled={!params.hpf_enabled}
              onChange={setNum("hpf_freq_hz")}
            />
            <div className="flex items-center justify-between gap-2 text-xs">
              <label
                htmlFor="dsp-hpf-slope"
                className="text-[var(--text-secondary)]"
              >
                Pendiente
              </label>
              <select
                id="dsp-hpf-slope"
                value={params.hpf_slope_db}
                disabled={!params.hpf_enabled}
                onChange={(e) =>
                  updateParam("hpf_slope_db", parseInt(e.target.value, 10))
                }
                className="studio-select studio-mono rounded px-2.5 py-1 text-xs disabled:opacity-45"
              >
                <option value={18}>18 dB/oct</option>
                <option value={24}>24 dB/oct</option>
              </select>
            </div>
          </fieldset>

          {/* 2. Pure-DSP Stationary Noise Reduction & Soft Expander */}
          <fieldset className="flex flex-col gap-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3.5">
            <legend className="px-1">
              <ModuleToggle
                id="dsp-denoise-enabled"
                label="2. Limpieza Ruido DSP & Expander"
                checked={params.denoise_enabled}
                onChange={(v) => updateParam("denoise_enabled", v)}
              />
            </legend>
            <SliderField
              id="dsp-denoise-strength"
              label="Atenuación ruido estacionario"
              value={params.denoise_strength_db}
              min={0}
              max={24}
              step={1}
              unit="dB"
              disabled={!params.denoise_enabled}
              onChange={setNum("denoise_strength_db")}
            />
            <div className="flex items-center justify-between gap-2 pt-0.5">
              <ModuleToggle
                id="dsp-gate-enabled"
                label="Expander suave"
                checked={params.gate_enabled}
                onChange={(v) => updateParam("gate_enabled", v)}
              />
              <label
                htmlFor="dsp-gate-auto"
                className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-[var(--text-secondary)]"
              >
                <input
                  id="dsp-gate-auto"
                  type="checkbox"
                  {...({ switch: "" } as Record<string, string>)}
                  checked={params.gate_auto_threshold}
                  disabled={!params.gate_enabled}
                  onChange={(e) =>
                    updateParam("gate_auto_threshold", e.target.checked)
                  }
                  className="studio-switch"
                />
                <span>Umbral auto</span>
              </label>
            </div>
            <SliderField
              id="dsp-gate-ratio"
              label="Ratio expander en pausas"
              value={params.gate_ratio}
              min={1.2}
              max={8}
              step={0.1}
              unit=":1"
              disabled={!params.gate_enabled}
              onChange={setNum("gate_ratio")}
            />
            <SliderField
              id="dsp-gate-range"
              label="Techo máx. atenuación (-dB)"
              value={params.gate_range_db}
              min={3}
              max={24}
              step={1}
              unit="dB"
              disabled={!params.gate_enabled}
              onChange={setNum("gate_range_db")}
            />
            {!params.gate_auto_threshold && (
              <SliderField
                id="dsp-gate-thresh"
                label="Umbral manual expander"
                value={params.gate_threshold_db}
                min={-65}
                max={-20}
                step={0.5}
                unit="dB"
                disabled={!params.gate_enabled}
                onChange={setNum("gate_threshold_db")}
              />
            )}
          </fieldset>

          {/* 3. Dynamic De-Esser */}
          <fieldset className="flex flex-col gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3.5">
            <legend className="px-1">
              <ModuleToggle
                id="dsp-deesser-enabled"
                label="3. De-Esser (5.5–8 kHz)"
                checked={params.deesser_enabled}
                onChange={(v) => updateParam("deesser_enabled", v)}
              />
            </legend>
            <SliderField
              id="dsp-deesser-thresh"
              label="Umbral"
              value={params.deesser_threshold_db}
              min={-45}
              max={-6}
              step={0.5}
              unit="dB"
              disabled={!params.deesser_enabled}
              onChange={setNum("deesser_threshold_db")}
            />
            <SliderField
              id="dsp-deesser-ratio"
              label="Ratio sibilancia"
              value={params.deesser_ratio}
              min={1.5}
              max={10}
              step={0.5}
              unit=":1"
              disabled={!params.deesser_enabled}
              onChange={setNum("deesser_ratio")}
            />
          </fieldset>

          {/* 4. Parametric EQ (4 bands) */}
          <fieldset className="flex flex-col gap-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3.5">
            <legend className="px-1">
              <ModuleToggle
                id="dsp-eq-enabled"
                label="4. EQ Paramétrico (4 Bandas)"
                checked={params.eq_enabled}
                onChange={(v) => updateParam("eq_enabled", v)}
              />
            </legend>
            <SliderField
              id="dsp-eq-low"
              label={`Low-shelf Calidez (${params.eq_low_shelf_hz} Hz)`}
              value={params.eq_low_shelf_db}
              min={-12}
              max={12}
              step={0.5}
              unit="dB"
              disabled={!params.eq_enabled}
              onChange={setNum("eq_low_shelf_db")}
            />
            <SliderField
              id="dsp-eq-mud"
              label={`Peak 1 Corte Cajón/Barro (${params.eq_mud_cut_hz} Hz)`}
              value={params.eq_mud_cut_db}
              min={-12}
              max={6}
              step={0.5}
              unit="dB"
              disabled={!params.eq_enabled}
              onChange={setNum("eq_mud_cut_db")}
            />
            <SliderField
              id="dsp-eq-mud-freq"
              label="Frec. corte estático Cajón"
              value={params.eq_mud_cut_hz}
              min={150}
              max={550}
              step={10}
              unit="Hz"
              disabled={!params.eq_enabled}
              onChange={setNum("eq_mud_cut_hz")}
            />
            <SliderField
              id="dsp-eq-pres"
              label={`Peak 2 Presencia (${((Number.isFinite(params.eq_presence_hz) ? params.eq_presence_hz : 3000) / 1000).toFixed(1)} kHz)`}
              value={params.eq_presence_db}
              min={-12}
              max={12}
              step={0.5}
              unit="dB"
              disabled={!params.eq_enabled}
              onChange={setNum("eq_presence_db")}
            />
            <SliderField
              id="dsp-eq-air"
              label={`High-shelf Aire (${((Number.isFinite(params.eq_high_shelf_hz) ? params.eq_high_shelf_hz : 9500) / 1000).toFixed(1)} kHz)`}
              value={params.eq_high_shelf_db}
              min={-12}
              max={12}
              step={0.5}
              unit="dB"
              disabled={!params.eq_enabled}
              onChange={setNum("eq_high_shelf_db")}
            />
          </fieldset>

          {/* 5. Vocal Compressor */}
          <fieldset className="flex flex-col gap-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3.5">
            <legend className="px-1">
              <ModuleToggle
                id="dsp-comp-enabled"
                label="5. Compresor Vocal"
                checked={params.compressor_enabled}
                onChange={(v) => updateParam("compressor_enabled", v)}
              />
            </legend>
            <SliderField
              id="dsp-comp-thresh"
              label="Threshold"
              value={params.compressor_threshold_db}
              min={-40}
              max={-2}
              step={0.5}
              unit="dB"
              disabled={!params.compressor_enabled}
              onChange={setNum("compressor_threshold_db")}
            />
            <SliderField
              id="dsp-comp-ratio"
              label="Ratio"
              value={params.compressor_ratio}
              min={1.2}
              max={12}
              step={0.2}
              unit=":1"
              disabled={!params.compressor_enabled}
              onChange={setNum("compressor_ratio")}
            />
            <SliderField
              id="dsp-vocal-rider-range"
              label="Rango dinámico Vocal Rider (VAD)"
              value={Number.isFinite(params.vocal_rider_range_db) ? params.vocal_rider_range_db : 7.5}
              min={0}
              max={12}
              step={0.5}
              unit="±dB"
              disabled={!params.vocal_rider_enabled}
              onChange={setNum("vocal_rider_range_db")}
            />
            <div className="grid grid-cols-2 gap-2.5">
              <SliderField
                id="dsp-comp-attack"
                label="Attack"
                value={params.compressor_attack_ms}
                min={1}
                max={80}
                step={1}
                unit="ms"
                disabled={!params.compressor_enabled}
                onChange={setNum("compressor_attack_ms")}
              />
              <SliderField
                id="dsp-comp-release"
                label="Release"
                value={params.compressor_release_ms}
                min={20}
                max={500}
                step={5}
                unit="ms"
                disabled={!params.compressor_enabled}
                onChange={setNum("compressor_release_ms")}
              />
            </div>
          </fieldset>

          {/* 6. EBU R128 + True Peak Limiter */}
          <fieldset className="flex flex-col gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3.5">
            <legend className="px-1 text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
              6. True-Peak &amp; EBU R128
            </legend>

            <div className="flex flex-wrap gap-1.5">
              {LUFS_PRESETS.map((preset) => {
                const active = Math.abs(params.target_lufs - preset.value) < 0.05;
                return (
                  <button
                    key={preset.value}
                    type="button"
                    aria-pressed={active}
                    onClick={() => updateParam("target_lufs", preset.value)}
                    className={`studio-control rounded-md px-2.5 py-1 text-[11px] font-medium ${
                      active
                        ? "border-[var(--accent-emerald)] bg-[var(--accent-emerald-bg)] text-[var(--accent-emerald)]"
                        : ""
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>

            <SliderField
              id="dsp-target-lufs"
              label="Objetivo integrado"
              value={params.target_lufs}
              min={-24}
              max={-9}
              step={0.5}
              unit="LUFS"
              onChange={setNum("target_lufs")}
            />
            <SliderField
              id="dsp-tp-ceiling"
              label="Techo True-Peak estricto"
              value={params.true_peak_ceiling_dbtp}
              min={-3.0}
              max={-0.5}
              step={0.1}
              unit="dBTP"
              onChange={setNum("true_peak_ceiling_dbtp")}
            />
          </fieldset>

          {/* 7. Dynamic EQ (Proximity + Anti-Boxy / Cajon) */}
          <fieldset className="flex flex-col gap-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3.5">
            <legend className="px-1">
              <ModuleToggle
                id="dsp-dyn-eq-enabled"
                label="7. EQ Dinámica Anti-Cajón"
                checked={params.dynamic_eq_enabled}
                onChange={(v) => updateParam("dynamic_eq_enabled", v)}
              />
            </legend>
            <SliderField
              id="dsp-dyn-box-freq"
              label="Centro resonancia Cajón"
              value={params.dynamic_eq_box_freq_hz}
              min={200}
              max={600}
              step={10}
              unit="Hz"
              disabled={!params.dynamic_eq_enabled}
              onChange={setNum("dynamic_eq_box_freq_hz")}
            />
            <SliderField
              id="dsp-dyn-box-max"
              label="Reducción máx. Cajón"
              value={params.dynamic_eq_box_max_db}
              min={0}
              max={12}
              step={0.5}
              unit="dB"
              disabled={!params.dynamic_eq_enabled}
              onChange={setNum("dynamic_eq_box_max_db")}
            />
            <SliderField
              id="dsp-dyn-boom-max"
              label="Control proximidad (<205 Hz)"
              value={params.dynamic_eq_boom_max_db}
              min={0}
              max={12}
              step={0.5}
              unit="dB"
              disabled={!params.dynamic_eq_enabled}
              onChange={setNum("dynamic_eq_boom_max_db")}
            />
            <div className="pt-1 border-t border-[var(--border-subtle)]">
              <ModuleToggle
                id="dsp-adaptive-eq-enabled"
                label="Balance Espectral Auto (Anti-Cajón + Presencia)"
                checked={params.adaptive_eq_enabled}
                onChange={(v) => updateParam("adaptive_eq_enabled", v)}
              />
            </div>
            <SliderField
              id="dsp-adaptive-eq-str"
              label="Intensidad balance adaptativo"
              value={Math.round((Number.isFinite(params.adaptive_eq_strength) ? params.adaptive_eq_strength : 0.65) * 100)}
              min={0}
              max={100}
              step={5}
              unit="%"
              disabled={!params.adaptive_eq_enabled}
              onChange={(v) => updateParam("adaptive_eq_strength", v / 100)}
            />
          </fieldset>

          {/* 8. De-Plosive + De-Mouth-Click */}
          <fieldset className="flex flex-col gap-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3.5">
            <legend className="px-1">
              <ModuleToggle
                id="dsp-deplosive-enabled"
                label="8. De-Plosive & De-Click"
                checked={params.deplosive_enabled}
                onChange={(v) => updateParam("deplosive_enabled", v)}
              />
            </legend>
            <SliderField
              id="dsp-deplosive-str"
              label={`Atenuación golpes P/B/T (<${params.deplosive_freq_hz} Hz)`}
              value={params.deplosive_strength_db}
              min={0}
              max={15}
              step={0.5}
              unit="dB"
              disabled={!params.deplosive_enabled}
              onChange={setNum("deplosive_strength_db")}
            />
            <div className="pt-1">
              <ModuleToggle
                id="dsp-declick-enabled"
                label="De-Mouth-Click (saliva)"
                checked={params.declick_enabled}
                onChange={(v) => updateParam("declick_enabled", v)}
              />
            </div>
            <SliderField
              id="dsp-declick-sens"
              label="Sensibilidad chasquidos"
              value={Math.round(params.declick_sensitivity * 100)}
              min={0}
              max={100}
              step={5}
              unit="%"
              disabled={!params.declick_enabled}
              onChange={(v) => updateParam("declick_sensitivity", v / 100)}
            />
          </fieldset>

          {/* 9. Analog Warmth + Parallel Compression + Aural Exciter */}
          <fieldset className="flex flex-col gap-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3.5">
            <legend className="px-1">
              <ModuleToggle
                id="dsp-warmth-enabled"
                label="9. Warmth, Paralela & Excitador"
                checked={params.warmth_enabled}
                onChange={(v) => updateParam("warmth_enabled", v)}
              />
            </legend>
            <div className="flex items-center justify-between gap-2 text-xs">
              <label
                htmlFor="dsp-warmth-mode"
                className="text-[var(--text-secondary)]"
              >
                Carácter analógico
              </label>
              <select
                id="dsp-warmth-mode"
                value={params.warmth_mode}
                disabled={!params.warmth_enabled}
                onChange={(e) =>
                  updateParam(
                    "warmth_mode",
                    e.target.value === "tube" ? "tube" : "tape"
                  )
                }
                className="studio-select studio-mono rounded px-2.5 py-1 text-xs disabled:opacity-45"
              >
                <option value="tape">Cinta (Tape)</option>
                <option value="tube">Válvula (Tube)</option>
              </select>
            </div>
            <SliderField
              id="dsp-warmth-drive"
              label="Saturación / Calidez (Drive)"
              value={Math.round(params.warmth_drive * 100)}
              min={0}
              max={100}
              step={5}
              unit="%"
              disabled={!params.warmth_enabled}
              onChange={(v) => updateParam("warmth_drive", v / 100)}
            />
            <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
              <ModuleToggle
                id="dsp-parallel-comp"
                label="Paralela"
                checked={params.parallel_comp_enabled}
                onChange={(v) => updateParam("parallel_comp_enabled", v)}
              />
              <ModuleToggle
                id="dsp-exciter-enabled"
                label="Excitador"
                checked={params.exciter_enabled}
                onChange={(v) => updateParam("exciter_enabled", v)}
              />
            </div>
            <SliderField
              id="dsp-parallel-mix"
              label="Mezcla compresión paralela"
              value={Math.round(params.parallel_comp_mix * 100)}
              min={0}
              max={45}
              step={1}
              unit="%"
              disabled={!params.parallel_comp_enabled}
              onChange={(v) => updateParam("parallel_comp_mix", v / 100)}
            />
            <SliderField
              id="dsp-exciter-amt"
              label={`Aire armónico (>${((Number.isFinite(params.exciter_freq_hz) ? params.exciter_freq_hz : 6500) / 1000).toFixed(1)} kHz)`}
              value={Math.round((Number.isFinite(params.exciter_amount) ? params.exciter_amount : 0.28) * 100)}
              min={0}
              max={100}
              step={5}
              unit="%"
              disabled={!params.exciter_enabled}
              onChange={(v) => updateParam("exciter_amount", v / 100)}
            />
          </fieldset>
        </div>
          )}
        </>
      )}
    </section>
  );
}
