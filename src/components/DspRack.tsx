import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  RotateCcw,
  Sliders,
  Sparkles,
} from "lucide-react";
import { useState, type CSSProperties } from "react";
import { useDspStore, type DspParams } from "../store/dspStore";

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
  const formatted = `${Number.isInteger(step) ? value.toFixed(0) : value.toFixed(1)} ${unit}`;
  const styleVars = {
    "--attr-min": String(min),
    "--attr-max": String(max),
    "--control-value": String(value),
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
        value={value}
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
  engineReady,
}: {
  selectedClipPath: string | null;
  selectedClipName: string | null;
  engineReady: boolean;
}) {
  const {
    presets,
    activePresetId,
    params,
    aiParams,
    downloadingModelId,
    isProcessing,
    progress,
    applyPreset,
    updateParam,
    resetParams,
    processClip,
  } = useDspStore();

  const [showAdvanced, setShowAdvanced] = useState(true);

  const setNum = (key: keyof DspParams) => (val: number) =>
    updateParam(key, val as never);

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
              Perfiles de Estudio &amp; Rack DSP (Fase 2)
            </h2>
          </div>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Elige un perfil estándar calibrado o ajusta manualmente la cadena
            (HPF → Reducción Ruido DSP &amp; Expander → De-Esser → EQ →
            Compresor → EBU R128).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={resetParams}
            disabled={isProcessing}
            className="studio-control inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium disabled:opacity-50"
          >
            <RotateCcw className="size-3.5" aria-hidden="true" />
            <span>Restablecer</span>
          </button>

          <button
            type="button"
            disabled={!canProcess}
            onClick={() => {
              if (selectedClipPath) void processClip(selectedClipPath);
            }}
            className="record-btn-idle studio-control inline-flex items-center gap-2 rounded-md px-4 py-1.5 text-xs font-semibold disabled:opacity-45"
          >
            <Sparkles className="size-3.5" aria-hidden="true" />
            <span>
              {isProcessing
                ? aiParams.model !== "none"
                  ? "Restaurando IA + DSP…"
                  : "Procesando DSP…"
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

      {/* Studio Factory Presets */}
      <div className="flex flex-col gap-2">
        <div className="flex items-center justify-between gap-2 text-xs">
          <span className="font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
            Opciones Predeterminadas Estándar
          </span>
          {activePresetId === "custom" && (
            <span className="studio-mono rounded border border-[var(--accent-amber)] bg-[var(--accent-amber-bg)] px-2 py-0.5 text-[11px] font-semibold text-[var(--accent-amber)]">
              Ajuste personalizado activo
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
          {presets.map((preset) => {
            const active = activePresetId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                aria-pressed={active}
                disabled={isProcessing}
                onClick={() => applyPreset(preset.id)}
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
      </div>

      {(isProcessing || progress) && (
        <div className="flex flex-col gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-console)] px-3.5 py-2.5">
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="font-medium text-[var(--accent-emerald)]">
              {progress?.label ?? "Listo"}
            </span>
            <span className="studio-mono text-[var(--text-secondary)]">
              {progress?.percent ?? 0}%
            </span>
          </div>
          <progress
            aria-label="Progreso del procesamiento DSP"
            value={progress?.percent ?? 0}
            max={100}
            className="studio-progress-determinate w-full"
          />
        </div>
      )}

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

        <ModuleToggle
          id="toggle-auto-level"
          label="Auto-nivelado de entrada"
          checked={params.auto_input_level}
          onChange={(v) => updateParam("auto_input_level", v)}
        />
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
              label={`Peak 1 Corte Barro (${params.eq_mud_cut_hz} Hz)`}
              value={params.eq_mud_cut_db}
              min={-12}
              max={6}
              step={0.5}
              unit="dB"
              disabled={!params.eq_enabled}
              onChange={setNum("eq_mud_cut_db")}
            />
            <SliderField
              id="dsp-eq-pres"
              label={`Peak 2 Presencia (${(params.eq_presence_hz / 1000).toFixed(1)} kHz)`}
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
              label={`High-shelf Aire (${(params.eq_high_shelf_hz / 1000).toFixed(1)} kHz)`}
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
        </div>
      )}
    </section>
  );
}
