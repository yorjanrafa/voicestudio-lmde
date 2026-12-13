import {
  CheckCircle2,
  Cpu,
  Download,
  HardDrive,
  Sparkles,
} from "lucide-react";
import type { CSSProperties } from "react";
import { useDspStore, type AiModelId, type DownloadableAiModelId } from "../store/dspStore";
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
    uiMode,
    aiModels,
    aiParams,
    downloadingModelId,
    isProcessing,
    progress,
    downloadAiModel,
    updateAiParam,
    selectAiModel,
  } = useDspStore();

  const busy = isProcessing || downloadingModelId !== null;
  const cpuOnly = !hardware?.hardware_accel_detected;

  const hwBadgeText = hardware
    ? hardware.hardware_accel_detected
      ? `${hardware.backend.toUpperCase()} · ${hardware.device_name}${
          hardware.vram_total_mb ? ` (${hardware.vram_total_mb} MB VRAM)` : ""
        }`
      : `${hardware.openvino_available ? "CPU + OpenVINO" : "CPU"} · ${hardware.cpu_threads} hilos · ${(
          hardware.system_ram_available_mb / 1024
        ).toFixed(1)} GB RAM`
    : "Detectando hardware…";

  const selectModel = (model: AiModelId) => selectAiModel(model, cpuOnly);

  const AI_CARDS: Array<{
    id: AiModelId;
    title: string;
    sizeBadge: string;
    fallbackDesc: string;
    tag?: string;
  }> = [
    {
      id: "none",
      title: "Sin IA (Solo DSP)",
      sizeBadge: "Instantáneo",
      fallbackDesc:
        "Aplica únicamente la cadena DSP Broadcast y normalización EBU R128 sobre micrófonos ya limpios.",
    },
    {
      id: "deepfilter3",
      title: "DeepFilterNet 3",
      sizeBadge: "8.7 MB",
      fallbackDesc:
        "Limpieza rápida (~0.10x RT) de ruido estacionario/no estacionario a 48 kHz.",
      tag: "CPU Rápido",
    },
    {
      id: "fastenhancer_48k",
      title: "FastEnhancer-M (ONNX 48k)",
      sizeBadge: "6.0 MB",
      fallbackDesc:
        "Streaming RNNFormer ONNX (~0.50x RT CPU, sin PyTorch): limpieza profunda de ruido y sala.",
      tag: "Recomendado CPU",
    },
    {
      id: "mossformer2_48k",
      title: "MossFormer2 SE 48K",
      sizeBadge: "217 MB",
      fallbackDesc:
        "Transformador ONNX + Intel OpenVINO (Apache-2.0) para ruido complejo y salas con eco.",
      tag: "OpenVINO Pro",
    },
    {
      id: "lavasr_bwe",
      title: "LavaSR v2 (BWE 48k)",
      sizeBadge: "54.5 MB",
      fallbackDesc:
        "Super-Resolución ultrarrápida (~0.04x RT CPU): restaura agudos/aire perdidos de micros oscuros o Zoom.",
      tag: "BWE Aire",
    },
    {
      id: "resemble_enhance",
      title: "Resemble Enhance",
      sizeBadge: "680 MB",
      fallbackDesc:
        "Generativo pesado (CFM + UnivNet). Excelente en GPU; muy lento (~12x RT) en CPU.",
      tag: "Solo GPU",
    },
  ];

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

      {/* Mutually exclusive AI model selector rendered uniformly from AI_CARDS */}
      <fieldset className="flex flex-col gap-2.5 border-0 p-0">
        <legend className="mb-1 text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
          Motor de restauración previo al DSP
        </legend>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          {AI_CARDS.map((card) => {
            const meta =
              card.id === "none"
                ? undefined
                : aiModels.find((m) => m.id === card.id);
            const downloaded = card.id === "none" ? true : Boolean(meta?.downloaded);
            const radioId = `ai-model-${card.id}`;

            return (
              <label
                key={card.id}
                htmlFor={radioId}
                className="choice-card flex flex-col justify-between gap-2 rounded-md p-3.5"
              >
                <div className="flex flex-col gap-2">
                  <div className="choice-card-header flex items-center justify-between gap-2">
                    <span className="flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
                      <input
                        id={radioId}
                        type="radio"
                        name="aiModel"
                        value={card.id}
                        checked={aiParams.model === card.id}
                        disabled={busy}
                        onChange={() => selectModel(card.id)}
                        className="choice-radio"
                      />
                      <span>{card.title}</span>
                    </span>
                    <span
                      className={`studio-mono inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-semibold ${
                        card.id === "none"
                          ? "bg-[var(--bg-console)] text-[var(--text-secondary)]"
                          : downloaded
                            ? "bg-[var(--accent-emerald-bg)] text-[var(--accent-emerald)]"
                            : "bg-[var(--bg-console)] text-[var(--text-secondary)]"
                      }`}
                    >
                      {card.id !== "none" && downloaded ? (
                        <>
                          <CheckCircle2 className="size-3" aria-hidden="true" />
                          <span>Local</span>
                        </>
                      ) : card.id !== "none" ? (
                        <>
                          <HardDrive className="size-3" aria-hidden="true" />
                          <span>{card.sizeBadge}</span>
                        </>
                      ) : (
                        <span>{card.sizeBadge}</span>
                      )}
                    </span>
                  </div>
                  <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
                    {meta?.description ?? card.fallbackDesc}
                  </p>
                </div>

                {card.id !== "none" && !downloaded && (
                  <div className="pt-1">
                    <button
                      type="button"
                      disabled={!engineReady || busy}
                      onClick={(e) => {
                        e.preventDefault();
                        void downloadAiModel(card.id as DownloadableAiModelId);
                      }}
                      className="studio-control inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-[11px] font-medium disabled:opacity-50"
                    >
                      <Download className="size-3.5" aria-hidden="true" />
                      <span>
                        {downloadingModelId === card.id
                          ? "Descargando…"
                          : `Descargar (${card.sizeBadge})`}
                      </span>
                    </button>
                  </div>
                )}
              </label>
            );
          })}
        </div>

        {/* Cross-cutting fast CPU dereverb & BWE modular toggles */}
        <div className="mt-1 flex flex-wrap items-center gap-4 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-console)] px-3.5 py-2.5 text-xs">
          <label
            htmlFor="ai-wpe-dereverb"
            className="inline-flex cursor-pointer items-center gap-2 text-[var(--text-primary)]"
          >
            <input
              id="ai-wpe-dereverb"
              type="checkbox"
              {...({ switch: "" } as Record<string, string>)}
              checked={aiParams.wpe_dereverb}
              disabled={busy}
              onChange={(e) => updateAiParam("wpe_dereverb", e.target.checked)}
              className="studio-switch"
            />
            <span>Pre-Dereverb WPE (~0.05x RT, quita eco de cuarto)</span>
          </label>

          {aiParams.model !== "none" &&
            aiParams.model !== "lavasr_bwe" &&
            aiParams.model !== "resemble_enhance" && (
              <label
                htmlFor="ai-bwe-post"
                className="inline-flex cursor-pointer items-center gap-2 text-[var(--text-primary)]"
              >
                <input
                  id="ai-bwe-post"
                  type="checkbox"
                  {...({ switch: "" } as Record<string, string>)}
                  checked={aiParams.bwe_post_enhance}
                  disabled={busy}
                  onChange={(e) =>
                    updateAiParam("bwe_post_enhance", e.target.checked)
                  }
                  className="studio-switch"
                />
                <span>Post-BWE LavaSR v2 (recuperar agudos/aire ~0.04x RT)</span>
              </label>
            )}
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

      {aiParams.model !== "none" && uiMode === "simple" && (
        <div className="grid grid-cols-1 gap-4 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-4 md:grid-cols-2">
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
            id="ai-dry-wet"
            label="Dry / Wet (Mezcla limpio/original)"
            value={Math.round(aiParams.dry_wet * 100)}
            min={0}
            max={100}
            step={1}
            formatted={`${Math.round(aiParams.dry_wet * 100)}%`}
            disabled={busy}
            onChange={(v) => updateAiParam("dry_wet", v / 100)}
          />
        </div>
      )}

      {aiParams.model !== "none" && uiMode === "studio" && (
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
              min={10}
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
                : aiParams.model === "lavasr_bwe" || aiParams.bwe_post_enhance
                  ? "Parámetros BWE & Motor IA"
                  : aiParams.model === "deepfilter3"
                    ? "Opciones DeepFilterNet 3"
                    : "Motor ONNX / OpenVINO CPU"}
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
                      Modo generativo completo activo (CFM + UnivNet). En CPU
                      tarda <strong>~12x el tiempo real</strong> (~12 min por
                      cada 1 min de audio) y puede sonar sintético si el micro
                      no capta agudos; activa{" "}
                      <span className="studio-mono text-[var(--text-primary)]">
                        denoise_only
                      </span>{" "}
                      para pasadas rápidas (~1.4x) o prueba{" "}
                      <span className="studio-mono text-[var(--text-primary)]">
                        NFE 16 / Tau 0.30
                      </span>
                      .
                    </>
                  ) : (
                    <>
                      En{" "}
                      <span className="studio-mono text-[var(--text-primary)]">
                        denoise_only
                      </span>{" "}
                      limpia el ruido preservando 100% la fase natural (~1.4x en
                      CPU). Desactívalo solo si necesitas reconstrucción
                      generativa anti-eco.
                    </>
                  )}
                </p>
              </>
            ) : aiParams.model === "deepfilter3" ? (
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
                {(aiParams.bwe_post_enhance) && (
                  <AiSlider
                    id="ai-lavasr-cutoff"
                    label="Cruce Linkwitz-Riley BWE (Hz)"
                    value={aiParams.lavasr_cutoff_hz}
                    min={2000}
                    max={8000}
                    step={100}
                    formatted={`${aiParams.lavasr_cutoff_hz.toFixed(0)} Hz`}
                    disabled={busy}
                    onChange={(v) => updateAiParam("lavasr_cutoff_hz", v)}
                  />
                )}
                <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
                  DeepFilterNet 3 opera nativamente a{" "}
                  <span className="studio-mono text-[var(--text-primary)]">
                    48 kHz
                  </span>{" "}
                  eliminando ventiladores, tráfico y ruido de micrófono en CPU (~0.10x RT).
                </p>
              </>
            ) : (
              <>
                {(aiParams.model === "lavasr_bwe" || aiParams.bwe_post_enhance) && (
                  <AiSlider
                    id="ai-lavasr-cutoff"
                    label="Cruce Linkwitz-Riley BWE (Hz)"
                    value={aiParams.lavasr_cutoff_hz}
                    min={2000}
                    max={8000}
                    step={100}
                    formatted={`${aiParams.lavasr_cutoff_hz.toFixed(0)} Hz`}
                    disabled={busy}
                    onChange={(v) => updateAiParam("lavasr_cutoff_hz", v)}
                  />
                )}
                <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
                  {aiParams.model === "fastenhancer_48k" &&
                    "FastEnhancer-M (MIT) ejecuta bloques RNNFormer streaming en ONNX Runtime CPU (~0.5x RT, sin PyTorch). Activa WPE si la sala tiene eco marcado."}
                  {aiParams.model === "mossformer2_48k" &&
                    "MossFormer2 SE 48K (ClearerVoice Apache-2.0) ejecuta máscaras espectrales de alta fidelidad sobre Intel OpenVINO / ONNX en ventanas de 15 s."}
                  {aiParams.model === "lavasr_bwe" &&
                    "LavaSR v2 (Apache-2.0) usa Vocos + Linkwitz-Riley (~0.04x RT CPU) para extender agudos perdidos en micrófonos oscuros o audio de 8–16 kHz."}
                </p>
              </>
            )}
          </fieldset>
        </div>
      )}
    </section>
  );
}
