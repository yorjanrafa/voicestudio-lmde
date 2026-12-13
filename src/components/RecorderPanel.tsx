import { Headphones, Mic, RefreshCw, Speaker, Square } from "lucide-react";
import { useEffect, useState } from "react";
import { type InputChannelMode, useAudioStore } from "../store/audioStore";
import { VuMeter, formatDuration } from "./VuMeter";

export function RecorderPanel() {
  const {
    devices,
    selectedInputId,
    selectedOutputId,
    inputChannelMode,
    monitorInputEnabled,
    devicesLoading,
    recording,
    isBusyRecording,
    loadDevices,
    setSelectedInputId,
    setSelectedOutputId,
    setInputChannelMode,
    setMonitorInputEnabled,
    startRecording,
    stopRecording,
  } = useAudioStore();

  const [elapsedUi, setElapsedUi] = useState(0);

  useEffect(() => {
    void loadDevices();
  }, [loadDevices]);

  useEffect(() => {
    if (!recording.is_recording || !recording.started_at_ms) {
      setElapsedUi(0);
      return;
    }
    const startMs = recording.started_at_ms;
    const id = window.setInterval(() => {
      setElapsedUi(Math.max(0, (Date.now() - startMs) / 1000));
    }, 100);
    return () => window.clearInterval(id);
  }, [recording.is_recording, recording.started_at_ms]);

  const inputs = devices?.inputs ?? [];
  const outputs = devices?.outputs ?? [];

  return (
    <section
      aria-labelledby="recorder-heading"
      className="flex flex-col gap-4 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-3.5">
        <div>
          <h2
            id="recorder-heading"
            className="text-sm font-semibold uppercase tracking-wider text-[var(--text-primary)]"
          >
            Grabación en Tiempo Real (<span lang="en">PipeWire / 32-bit float</span>)
          </h2>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Ring buffer wait-free (rtrb) hacia WAV IEEE Float 48 kHz sin bloqueos ni XRuns.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadDevices()}
          disabled={devicesLoading || recording.is_recording}
          className="studio-control inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium disabled:opacity-50"
        >
          <RefreshCw
            className={`size-3.5 ${devicesLoading ? "animate-spin" : ""}`}
            aria-hidden="true"
          />
          <span>Actualizar dispositivos</span>
        </button>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <div className="flex flex-col gap-1.5">
          <label
            htmlFor="input-device-select"
            className="flex items-center gap-1.5 text-xs font-medium text-[var(--text-secondary)]"
          >
            <Mic className="size-3.5" aria-hidden="true" />
            <span>Micrófono / Entrada ({inputs.length})</span>
          </label>
          <select
            id="input-device-select"
            name="inputDevice"
            value={selectedInputId}
            disabled={recording.is_recording || inputs.length === 0}
            onChange={(e) => setSelectedInputId(e.target.value)}
            className="studio-select studio-mono rounded-md px-3 py-2 text-xs disabled:opacity-60"
          >
            {inputs.length === 0 ? (
              <option value="">
                {devicesLoading
                  ? "Detectando dispositivos PipeWire…"
                  : "Sin entradas detectadas"}
              </option>
            ) : (
              inputs.map((dev) => (
                <option key={dev.id} value={dev.id}>
                  {dev.name}
                  {dev.is_default ? " ★" : ""}
                  {dev.is_pipewire ? " [PipeWire]" : ""} · {dev.max_channels}ch ·{" "}
                  {dev.preferred_sample_rate / 1000} kHz
                  {dev.supports_f32 ? " f32" : ""}
                </option>
              ))
            )}
          </select>

          <div className="mt-1 flex flex-wrap items-center gap-2">
            <label
              htmlFor="input-channel-mode"
              className="text-[11px] text-[var(--text-secondary)]"
            >
              Canales:
            </label>
            <select
              id="input-channel-mode"
              value={inputChannelMode}
              disabled={recording.is_recording}
              onChange={(e) =>
                setInputChannelMode(e.target.value as InputChannelMode)
              }
              className="studio-select studio-mono rounded px-2 py-1 text-[11px] disabled:opacity-60"
            >
              <option value="auto">Auto (nativo)</option>
              <option value="ch1">Canal 1 (Mono L)</option>
              <option value="ch2">Canal 2 (Mono R)</option>
              <option value="stereo">Estéreo (1+2)</option>
            </select>

            <button
              type="button"
              aria-pressed={monitorInputEnabled}
              onClick={() => void setMonitorInputEnabled(!monitorInputEnabled)}
              title="Escucha directa del micrófono por audífonos (cuidado con altavoces)"
              className={`studio-control inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-[11px] font-medium ${
                monitorInputEnabled
                  ? "border-[var(--accent-emerald)] text-[var(--accent-emerald)]"
                  : "text-[var(--text-secondary)]"
              }`}
            >
              <Headphones className="size-3" aria-hidden="true" />
              <span>Monitor {monitorInputEnabled ? "ON" : "OFF"}</span>
            </button>
          </div>
        </div>

        <div className="flex flex-col gap-1.5">
          <label
            htmlFor="output-device-select"
            className="flex items-center gap-1.5 text-xs font-medium text-[var(--text-secondary)]"
          >
            <Speaker className="size-3.5" aria-hidden="true" />
            <span>Salida de monitoreo ({outputs.length})</span>
          </label>
          <select
            id="output-device-select"
            name="outputDevice"
            value={selectedOutputId}
            disabled={outputs.length === 0}
            onChange={(e) => setSelectedOutputId(e.target.value)}
            className="studio-select studio-mono rounded-md px-3 py-2 text-xs disabled:opacity-60"
          >
            {outputs.length === 0 ? (
              <option value="">
                {devicesLoading
                  ? "Detectando salidas PipeWire…"
                  : "Sin salidas detectadas"}
              </option>
            ) : (
              outputs.map((dev) => (
                <option key={dev.id} value={dev.id}>
                  {dev.name}
                  {dev.is_default ? " ★" : ""}
                  {dev.is_pipewire ? " [PipeWire]" : ""} ·{" "}
                  {dev.preferred_sample_rate / 1000} kHz
                </option>
              ))
            )}
          </select>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-4 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-console)] px-4 py-3">
        <div className="flex flex-wrap items-center gap-3">
          {!recording.is_recording ? (
            <button
              type="button"
              aria-pressed="false"
              disabled={isBusyRecording || inputs.length === 0}
              onClick={() => void startRecording()}
              className="record-btn-idle studio-control inline-flex items-center gap-2 rounded-md px-4 py-2 text-xs font-semibold disabled:opacity-50"
            >
              <Mic className="size-4" aria-hidden="true" />
              <span>Grabar 32-bit float</span>
            </button>
          ) : (
            <button
              type="button"
              aria-pressed="true"
              disabled={isBusyRecording}
              onClick={() => void stopRecording()}
              className="record-btn-active studio-control inline-flex items-center gap-2 rounded-md px-4 py-2 text-xs font-semibold disabled:opacity-50"
            >
              <Square className="size-3.5 fill-current" aria-hidden="true" />
              <span>Detener grabación</span>
            </button>
          )}

          <div
            data-recording={recording.is_recording ? "true" : "false"}
            className="rec-pill studio-mono inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-semibold"
          >
            <span
              className={`size-2 rounded-full ${
                recording.is_recording
                  ? "bg-[var(--accent-rose)] motion-safe-pulse animate-pulse"
                  : "bg-[var(--text-secondary)]"
              }`}
              aria-hidden="true"
            />
            <span>{recording.is_recording ? "REC" : "LISTO"}</span>
            <span>{formatDuration(elapsedUi)}</span>
          </div>
        </div>

        <div className="studio-mono text-xs text-[var(--text-secondary)]">
          {recording.is_recording
            ? `${recording.sample_rate ?? 48000} Hz · ${recording.channels ?? 1}ch · IEEE Float`
            : "Objetivo interno: 48000 Hz · pcm_f32le"}
        </div>
      </div>

      <VuMeter isRecording={recording.is_recording} />
    </section>
  );
}
