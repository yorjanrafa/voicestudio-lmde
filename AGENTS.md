# Reglas de Ingeniería - VoiceStudio LMDE

1. Trabaja estrictamente una fase a la vez. No avances a la siguiente fase hasta verificar el Criterio de Aceptación de la actual.
2. Todo procesamiento de audio interno debe mantenerse en 32-bit float a 48 kHz. Solo convertir a 16/24-bit o MP3/Opus en el paso final de exportación.
3. Nunca bloquear el hilo de audio en tiempo real en Rust (prohibido usar mutexes pesados, allocations dinámicas o I/O de disco dentro del callback de cpal).
4. Nunca depender del Python del sistema operativo Debian; todas las dependencias Python deben declararse en `audio-engine/pyproject.toml` y ejecutarse vía `uv`.
5. Todo procesamiento pesado en Python (IA y DSP) debe ejecutarse en hilos/procesos worker asíncronos reportando progreso por WebSocket; nunca bloquear el event loop de FastAPI.
6. Maneja siempre el cierre limpio del sidecar Python al cerrar Tauri.

## Arquitectura Fija

- **SO Objetivo**: Linux Mint LMDE (Debian Stable) con PipeWire.
- **Core & Grabación**: Rust + Tauri v2 (`src-tauri/`).
- **UI**: React + TypeScript + TailwindCSS (`src/`).
- **Motor DSP e IA**: Sidecar Python 3.11 aislado con `uv` (`audio-engine/`).
- **Transferencia de Audio**: Nunca enviar audio PCM crudo por JSON/WebSocket. Intercambiar rutas absolutas de archivos temporales `.wav` (32-bit float) en `/tmp/voicestudio_session/` o `~/.cache/voicestudio/`.
