import {
  CheckCircle2,
  Cpu,
  Download,
  HardDrive,
  Sparkles,
} from "lucide-react";
import type { CSSProperties } from "react";
import { useDspStore, type AiModelId } from "../store/dspStore";
import { useEngineStore } from "../store/engineStore";

function AiSlider({
  id,
  label,
  value,
  min,
  max,
  step,
  formatted,
  disabled,
  onChange,
}: {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  formatted: string;
  disabled?: boolean;
  onChange: (next: number) => void;
}) {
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

export function AiEnginePanel({ engineReady }: { engineReady: boolean }) {
  const hardware = useEngineStore((s) => s.status.health?.hardware ?? null);
  const {
    aiModels,
    aiParams,
    downloadingModelId,
    isProcessing,
    progress,
    downloadAiModel,
    updateAiParam,
  } = useDspStore();

  const busy = isProcessing || downloadingModelId !== null;
  const dfMeta = aiModels.find((m) => m.id === "deepfilter3");
  const reMeta = aiModels.find((m) => m.id === "resemble_enhance");

  const hwBadgeText = hardware
    ? hardware.hardware_accel_detected
      ? `${hardware.backend.toUpperCase()} · ${hardware.device_name}${
          hardware.vram_total_mb ? ` (${hardware.vram_total_mb} MB VRAM)` : ""
        }`
      : `CPU · ${hardware.cpu_threads} hilos · ${(
          hardware.system_ram_available_mb / 1024
        ).toFixed(1)} GB RAM disp.`
    : "Detectando hardware…";

  const selectModel = (model: AiModelId) => updateAiParam("model", model);

  return (
    <section
      aria-labelledby="ai-engine-heading"
      className="flex flex-col gap-4 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-3.5">
        <div>
          <div className="flex items-center gap-2">
            <Sparkles
              className="size-4 text-[var(--accent-emerald)]"
              aria-hidden="true"
            />
            <h2
              id="ai-engine-heading"
              className="text-sm font-semibold uppercase tracking-wider text-[var(--text-primary)]"
            >
              Motor de Restauración IA Multi-Modelo (Fase 3)
            </h2>
          </div>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Eliminación neuronal local de ruido, ventilador y reverberación +
            mezcla paralela Dry/Wet antes de la cadena DSP.
          </p>
        </div>

        <div
          className="studio-mono inline-flex items-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-1.5 text-[11px] text-[var(--text-primary)]"
          title={hardware?.note ?? hwBadgeText}
        >
          <Cpu
            className="size-3.5 shrink-0 text-[var(--accent-emerald)]"
            aria-hidden="true"
          />
          <span>{hwBadgeText}</span>
        </div>
      </div>

      {hardware?.note && (
        <p className="studio-mono rounded border border-[var(--accent-amber)] bg-[var(--accent-amber-bg)] px-3 py-1.5 text-[11px] text-[var(--accent-amber)]">
          {hardware.note}
        </p>
      )}

      {/* Mutually exclusive AI model selector (3 options as native radio choice cards) */}
      <fieldset className="flex flex-col gap-2.5 border-0 p-0">
        <legend className="mb-1 text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
          Motor de restauración previo al DSP
        </legend>

        <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
          {/* Option 0: Bypass AI */}
          <label
            htmlFor="ai-model-none"
            className="choice-card flex flex-col justify-between gap-2 rounded-md p-3.5"
          >
            <div className="choice-card-header flex items-center justify-between gap-2">
              <span className="flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
                <input
                  id="ai-model-none"
                  type="radio"
                  name="aiModel"
                  value="none"
                  checked={aiParams.model === "none"}
                  disabled={busy}
                  onChange={() => selectModel("none")}
                  className="choice-radio"
                />
                <span>Sin IA (Solo DSP)</span>
              </span>
              <span className="studio-mono rounded bg-[var(--bg-console)] px-2 py-0.5 text-[10px] text-[var(--text-secondary)]">
                Instantáneo
              </span>
            </div>
            <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
              Aplica únicamente la cadena DSP Broadcast y normalización EBU R128
              sobre micrófonos ya limpios.
            </p>
          </label>

          {/* Option 1: DeepFilterNet 3 */}
          <label
            htmlFor="ai-model-df3"
            className="choice-card flex flex-col justify-between gap-2 rounded-md p-3.5"
          >
            <div className="flex flex-col gap-2">
              <div className="choice-card-header flex items-center justify-between gap-2">
                <span className="flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
                  <input
                    id="ai-model-df3"
                    type="radio"
                    name="aiModel"
                    value="deepfilter3"
                    checked={aiParams.model === "deepfilter3"}
                    disabled={busy}
                    onChange={() => selectModel("deepfilter3")}
                    className="choice-radio"
                  />
                  <span>DeepFilterNet 3</span>
                </span>
                <span
                  className={`studio-mono inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-semibold ${
                    dfMeta?.downloaded
                      ? "bg-[var(--accent-emerald-bg)] text-[var(--accent-emerald)]"
                      : "bg-[var(--bg-console)] text-[var(--text-secondary)]"
                  }`}
                >
                  {dfMeta?.downloaded ? (
                    <>
                      <CheckCircle2 className="size-3" aria-hidden="true" />
                      <span>Local</span>
                    </>
                  ) : (
                    <>
                      <HardDrive className="size-3" aria-hidden="true" />
                      <span>8.7 MB</span>
                    </>
                  )}
                </span>
              </div>
              <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
                {dfMeta?.description ??
                  "Limpieza rápida y ultranatural de ruido estacionario/no estacionario a 48 kHz."}
              </p>
            </div>

            {!dfMeta?.downloaded && (
              <div className="pt-1">
                <button
                  type="button"
                  disabled={!engineReady || busy}
                  onClick={(e) => {
                    e.preventDefault();
                    void downloadAiModel("deepfilter3");
                  }}
                  className="studio-control inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-[11px] font-medium disabled:opacity-50"
                >
                  <Download className="size-3.5" aria-hidden="true" />
                  <span>
                    {downloadingModelId === "deepfilter3"
                      ? "Descargando…"
                      : "Descargar pesos (8.7 MB)"}
                  </span>
                </button>
              </div>
            )}
          </label>

          {/* Option 2: Resemble Enhance */}
          <label
            htmlFor="ai-model-resemble"
            className="choice-card flex flex-col justify-between gap-2 rounded-md p-3.5"
          >
            <div className="flex flex-col gap-2">
              <div className="choice-card-header flex items-center justify-between gap-2">
                <span className="flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
                  <input
                    id="ai-model-resemble"
                    type="radio"
                    name="aiModel"
                    value="resemble_enhance"
                    checked={aiParams.model === "resemble_enhance"}
                    disabled={busy}
                    onChange={() => selectModel("resemble_enhance")}
                    className="choice-radio"
                  />
                  <span>Resemble Enhance</span>
                </span>
                <span
                  className={`studio-mono inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-semibold ${
                    reMeta?.downloaded
                      ? "bg-[var(--accent-emerald-bg)] text-[var(--accent-emerald)]"
                      : "bg-[var(--bg-console)] text-[var(--text-secondary)]"
                  }`}
                >
                  {reMeta?.downloaded ? (
                    <>
                      <CheckCircle2 className="size-3" aria-hidden="true" />
                      <span>Local</span>
                    </>
                  ) : (
                    <>
                      <HardDrive className="size-3" aria-hidden="true" />
                      <span>680 MB</span>
                    </>
                  )}
                </span>
              </div>
              <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
                {reMeta?.description ??
                  "Denoiser + Enhancer generativo: elimina eco de cuarto y reconstruye agudos de estudio."}
              </p>
            </div>

            {!reMeta?.downloaded && (
              <div className="pt-1">
                <button
                  type="button"
                  disabled={!engineReady || busy}
                  onClick={(e) => {
                    e.preventDefault();
                    void downloadAiModel("resemble_enhance");
                  }}
                  className="studio-control inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-[11px] font-medium disabled:opacity-50"
                >
                  <Download className="size-3.5" aria-hidden="true" />
                  <span>
                    {downloadingModelId === "resemble_enhance"
                      ? "Descargando…"
                      : "Descargar pesos (680 MB)"}
                  </span>
                </button>
              </div>
            )}
          </label>
        </div>
      </fieldset>

      {downloadingModelId !== null && progress?.stage === "downloading_model" && (
        <div className="flex flex-col gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-console)] px-3.5 py-2.5">
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="font-medium text-[var(--accent-emerald)]">
              {progress.label}
            </span>
            <span className="studio-mono text-[var(--text-secondary)]">
              {progress.percent}%
            </span>
          </div>
          <progress
            aria-label="Descargando modelo IA"
            value={progress.percent}
            max={100}
            className="studio-progress-determinate w-full"
          />
        </div>
      )}

      {aiParams.model !== "none" && (
        <div className="grid grid-cols-1 gap-4 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-4 md:grid-cols-2">
          <fieldset className="flex flex-col gap-3 border-0 p-0">
            <legend className="mb-1 text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
              Acondicionamiento &amp; Mezcla Overlap-Add
            </legend>
            <label
              htmlFor="ai-pre-condition"
              className="inline-flex cursor-pointer items-center justify-between gap-2 text-xs text-[var(--text-primary)]"
            >
              <span>Pre-acondicionado IA (HPF 75 Hz + anti-clipping)</span>
              <input
                id="ai-pre-condition"
                type="checkbox"
                {...({ switch: "" } as Record<string, string>)}
                checked={aiParams.pre_condition_ai}
                disabled={busy}
                onChange={(e) =>
                  updateAiParam("pre_condition_ai", e.target.checked)
                }
                className="studio-switch"
              />
            </label>
            <label
              htmlFor="ai-post-expander"
              className="inline-flex cursor-pointer items-center justify-between gap-2 text-xs text-[var(--text-primary)]"
            >
              <span>Expansor suave en pausas (-52 dB post-IA)</span>
              <input
                id="ai-post-expander"
                type="checkbox"
                {...({ switch: "" } as Record<string, string>)}
                checked={aiParams.post_ai_expander}
                disabled={busy}
                onChange={(e) =>
                  updateAiParam("post_ai_expander", e.target.checked)
                }
                className="studio-switch"
              />
            </label>
            <AiSlider
              id="ai-dry-wet"
              label={
                aiParams.model === "resemble_enhance" &&
                !aiParams.resemble_denoise_only
                  ? "Dry / Wet (Mezcla espectral STFT)"
                  : "Dry / Wet (Alineado en fase)"
              }
              value={Math.round(aiParams.dry_wet * 100)}
              min={0}
              max={100}
              step={1}
              formatted={`${Math.round(aiParams.dry_wet * 100)}%`}
              disabled={busy}
              onChange={(v) => updateAiParam("dry_wet", v / 100)}
            />
            <AiSlider
              id="ai-intensity"
              label="Intensidad IA (supresión / lambda)"
              value={Math.round(aiParams.intensity * 100)}
              min={0}
              max={100}
              step={1}
              formatted={`${Math.round(aiParams.intensity * 100)}%`}
              disabled={busy}
              onChange={(v) => updateAiParam("intensity", v / 100)}
            />
            <AiSlider
              id="ai-chunk-seconds"
              label="Ventana Overlap-Add (1s crossfade)"
              value={aiParams.chunk_seconds}
              min={15}
              max={30}
              step={1}
              formatted={`${aiParams.chunk_seconds.toFixed(0)} s`}
              disabled={busy}
              onChange={(v) => updateAiParam("chunk_seconds", v)}
            />
          </fieldset>

          <fieldset className="flex flex-col gap-3 border-0 p-0">
            <legend className="mb-1 text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
              {aiParams.model === "resemble_enhance"
                ? "Parámetros Resemble Enhance"
                : "Opciones DeepFilterNet 3"}
            </legend>

            {aiParams.model === "resemble_enhance" ? (
              <>
                <label
                  htmlFor="ai-resemble-denoise-only"
                  className="inline-flex cursor-pointer items-center justify-between gap-2 text-xs text-[var(--text-primary)]"
                >
                  <span>Solo limpieza rápida (denoise_only, sin vocoder)</span>
                  <input
                    id="ai-resemble-denoise-only"
                    type="checkbox"
                    {...({ switch: "" } as Record<string, string>)}
                    checked={aiParams.resemble_denoise_only}
                    disabled={busy}
                    onChange={(e) =>
                      updateAiParam("resemble_denoise_only", e.target.checked)
                    }
                    className="studio-switch"
                  />
                </label>
                <AiSlider
                  id="ai-resemble-nfe"
                  label="Pasos de inferencia (NFE)"
                  value={aiParams.resemble_nfe}
                  min={8}
                  max={64}
                  step={4}
                  formatted={`${aiParams.resemble_nfe} pasos`}
                  disabled={busy || aiParams.resemble_denoise_only}
                  onChange={(v) => updateAiParam("resemble_nfe", v)}
                />
                <AiSlider
                  id="ai-resemble-tau"
                  label="Temperatura / Agresividad (Tau)"
                  value={aiParams.resemble_tau}
                  min={0}
                  max={1}
                  step={0.05}
                  formatted={aiParams.resemble_tau.toFixed(2)}
                  disabled={busy || aiParams.resemble_denoise_only}
                  onChange={(v) => updateAiParam("resemble_tau", v)}
                />
                <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
                  {!hardware?.hardware_accel_detected &&
                  !aiParams.resemble_denoise_only ? (
                    <>
                      Modo generativo anti-eco activo (CFM + UnivNet con mezcla
                      espectral y crossfade equal-power). En CPU puede tardar
                      varios minutos; baja{" "}
                      <span className="studio-mono text-[var(--text-primary)]">
                        NFE (16–32)
                      </span>{" "}
                      o activa{" "}
                      <span className="studio-mono text-[var(--text-primary)]">
                        denoise_only
                      </span>{" "}
                      para pasadas rápidas.
                    </>
                  ) : (
                    <>
                      En{" "}
                      <span className="studio-mono text-[var(--text-primary)]">
                        denoise_only
                      </span>{" "}
                      limpia el ruido preservando 100% la fase natural de tu voz
                      sin reconstrucción sintética.
                    </>
                  )}
                </p>
              </>
            ) : (
              <>
                <label
                  htmlFor="ai-deepfilter-post-filter"
                  className="inline-flex cursor-pointer items-center justify-between gap-2 text-xs text-[var(--text-primary)]"
                >
                  <span>Post-filtro armónico (Post-Filter DF3)</span>
                  <input
                    id="ai-deepfilter-post-filter"
                    type="checkbox"
                    {...({ switch: "" } as Record<string, string>)}
                    checked={aiParams.deepfilter_post_filter}
                    disabled={busy}
                    onChange={(e) =>
                      updateAiParam("deepfilter_post_filter", e.target.checked)
                    }
                    className="studio-switch"
                  />
                </label>
                <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
                  DeepFilterNet 3 opera nativamente a{" "}
                  <span className="studio-mono text-[var(--text-primary)]">
                    48 kHz
                  </span>{" "}
                  eliminando ventiladores, tráfico y ruido de micrófono en CPU.
                  Con{" "}
                  <span className="studio-mono text-[var(--text-primary)]">
                    Post-Filter + Dry/Wet 95%
                  </span>{" "}
                  logra máxima limpieza sin artefactos robóticos.
                </p>
              </>
            )}
          </fieldset>
        </div>
      )}
    </section>
  );
}
