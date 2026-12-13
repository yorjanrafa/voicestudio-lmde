# VoiceStudio LMDE

Estudio local de grabación, restauración neuronal de voz y masterización Broadcast para **Linux Mint LMDE / Debian** sobre **PipeWire**, construido con **Rust + Tauri v2**, **React + TypeScript** y un motor **Python (ONNX Runtime / OpenVINO + PyTorch)**.

## Arquitectura Principal

- **Motor Nativo Rust (`src-tauri/`)**:
  - Captura PipeWire en tiempo real a `32-bit float` (`cpal` + `rtrb`) con selección de canales (`auto`, `ch1`, `ch2`, `stereo`) y monitoreo en vivo opcional.
  - Decodificación y remuestreo en streaming (`symphonia` + `rubato`) para `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.aac`, `.mp4`, `.mkv`, `.mov`, `.webm`, `.opus` y `.aiff`.
  - Reproducción A/B compensada por LUFS en streaming cero-copia (`memmap2`), medidores `ebur128`, mipmaps `.peaks`, espectrograma STFT (`rustfft`, incluyendo diferencia `|B - A|`), cadena DSP RT (`biquad` `DirectForm1`) con preview en vivo y edición timeline EDL no destructiva (`Trim`, `Silenciar`, `Fade In/Out`, `Truncar silencios`).
- **Motor IA & DSP Offline (`audio-engine/`)**:
  - Aceleración CPU vía `onnxruntime-openvino` + `silero-vad` ONNX (`active_speech_lufs`, Vocal Rider y balance espectral LTAS por ventanas VAD).
  - Modelos descargables bajo demanda: **DeepFilterNet 3**, **FastEnhancer-M (ONNX 48 kHz)**, **MossFormer2 SE 48K (OpenVINO)**, **LavaSR v2 (BWE 48 kHz)**, **Resemble Enhance**, además de dereverberación lineal **NARA-WPE**.
  - Cadena DSP Broadcast: De-Clip cúbico, HPF cero-fase, Vocal Rider, De-Plosive dinámico, De-Mouth-Click (LPC), Balance espectral adaptativo, EQ dinámica anti-cajón, De-Esser cero-fase, EQ paramétrica 4 bandas, Rotador de fase, Warmth (`tape`/`tube`), Compresor + Compresión paralela, Aural Exciter, Expansor lookahead y normalización **EBU R128** (`True-Peak` Brickwall Limiter).
- **Interfaz (`src/`)**:
  - Modo Rápido y Modo Estudio, curva de respuesta EQ en tiempo real, medidores GR, proyectos `.vstudio.json` con Deshacer/Rehacer (`Ctrl+Z`/`Ctrl+Y`), presets personales (`~/.config/voicestudio/presets/`) y **Cola Batch** completa (importar + IA + DSP + exportar WAV/FLAC/MP3/Opus).

## Instalación y Construcción

Consulta el listado completo de dependencias bloqueadas y requisitos del sistema en [`DEPENDENCIES.md`](./DEPENDENCIES.md).

```bash
# Instalar dependencias del sistema, Rust, Tauri CLI, uv y entornos Python/Node
./scripts/setup-lmde.sh

# Desarrollo en vivo
npm run tauri dev

# Pruebas, build release y empaquetado .deb
./scripts/build-deb.sh
```
