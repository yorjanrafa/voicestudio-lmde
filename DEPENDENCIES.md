# Dependencias de VoiceStudio LMDE

Documentación exacta de dependencias, versiones bloqueadas (`uv.lock`, `Cargo.lock`, `package-lock.json`), modelos IA descargables e instrucciones de reconstrucción tras limpiar artefactos compilados.

---

## 1. Herramientas Base y Paquetes del Sistema (LMDE / Debian Stable)

### Runtime y compilación (`apt`)
Declarados en [setup-lmde.sh](file:///home/wow/.gemini/antigravity/scratch/voicestudio-lmde/scripts/setup-lmde.sh) y [tauri.conf.json](file:///home/wow/.gemini/antigravity/scratch/voicestudio-lmde/src-tauri/tauri.conf.json):

- **Compilación nativa / Tauri WebKit**: `build-essential`, `pkg-config`, `libasound2-dev`, `libpipewire-0.3-dev`, `libclang-dev`, `libwebkit2gtk-4.1-dev`, `libssl-dev`, `libgtk-3-dev`, `libayatana-appindicator3-dev`, `librsvg2-dev`, `curl`
- **Dependencias `.deb` en ejecución**: `ffmpeg`, `libsndfile1`, `libpipewire-0.3-0`, `python3`, `python3-venv`, `libwebkit2gtk-4.1-0`, `libgtk-3-0`

### Toolchains requeridos para compilar
- **Rust**: `rustc` >= `1.87` (`rustup toolchain install stable`) + `tauri-cli` (`cargo install tauri-cli --version "^2" --locked`)
- **Node.js + npm**: Node.js LTS con `npm`
- **Python**: `3.11` (`>=3.11,<3.12`) gestionado con **`uv`** (`https://astral.sh/uv/install.sh`)

---

## 2. Frontend React / TypeScript ([package.json](file:///home/wow/.gemini/antigravity/scratch/voicestudio-lmde/package.json) · [package-lock.json](file:///home/wow/.gemini/antigravity/scratch/voicestudio-lmde/package-lock.json))

### Producción (`dependencies`)
| Paquete | Rango `package.json` | Versión bloqueada |
|---|---|---|
| `react` | `^19.1.0` | `19.3.1` |
| `react-dom` | `^19.1.0` | `19.3.1` |
| `zustand` | `^5.0.5` | `5.1.0` |
| `@tauri-apps/api` | `^2.5.0` | `2.12.5` |
| `@tauri-apps/plugin-dialog` | `^2.2.0` | `2.8.4` |
| `lucide-react` | `^0.511.0` | `0.511.0` |

### Desarrollo (`devDependencies`)
| Paquete | Rango `package.json` | Versión bloqueada |
|---|---|---|
| `@tauri-apps/cli` | `^2.5.0` | `2.12.6` |
| `vite` | `^6.3.5` | `6.4.6` |
| `typescript` | `^5.8.3` | `5.9.3` |
| `tailwindcss` | `^4.1.8` | `4.3.5` |
| `@tailwindcss/vite` | `^4.1.8` | `4.3.5` |
| `@vitejs/plugin-react` | `^4.5.0` | `4.x` |
| `@types/react` / `@types/react-dom` | `^19.1.6` / `^19.1.3` | `19.x` |

---

## 3. Backend Nativo Rust ([Cargo.toml](file:///home/wow/.gemini/antigravity/scratch/voicestudio-lmde/src-tauri/Cargo.toml) · [Cargo.lock](file:///home/wow/.gemini/antigravity/scratch/voicestudio-lmde/src-tauri/Cargo.lock))

| Crate | Declaración `Cargo.toml` | Versión bloqueada | Uso en el sistema |
|---|---|---|---|
| `tauri` | `2` | `2.12.7` | Runtime de escritorio IPC/eventos |
| `tauri-plugin-dialog` | `2` | `2.8.4` | Diálogos nativos abrir/guardar/carpeta |
| `cpal` | `0.18` (`features = ["pipewire"]`) | `0.18.2` | Captura y reproducción PipeWire/ALSA |
| `rtrb` | `0.3` | `0.3.6` | Ring buffers SPSC lock-free en hilo RT |
| `symphonia` | `0.5` (`features = ["all"]`) | `0.5.5` | Decodificador nativo WAV/MP3/M4A/FLAC/OGG/AAC/MP4/MKV |
| `rubato` | `5.1` (`features = ["fft_resampler"]`) | `5.1.0` | Remuestreo sinc/FFT streaming de alta calidad |
| `audioadapter-buffers` | `5.1` | `5.2.0` | Adaptadores de slice intercalados para `rubato` |
| `memmap2` | `0.9` | `0.9.12` | Mapeo cero-copia de WAV largos en disco |
| `biquad` | `0.6` | `0.6.0` | Filtros `DirectForm1` DSP en tiempo real |
| `ebur128` | `0.1` | `0.1.11` | Medición momentánea ITU-R BS.1770 / EBU R128 |
| `rustfft` | `6.4` | `6.4.1` | Espectrograma STFT logarítmico y modo `B - A` |
| `hound` | `3.5` | `3.5.1` | Lectura y escritura WAV PCM / IEEE float32 |
| `tokio` | `1` (`process`, `sync`, `time`) | `1.54.1` | Tareas async y gestión de sidecar |
| `reqwest` | `0.12` (`json`, sin default) | `0.13.5` | Cliente HTTP hacia sidecar FastAPI |
| `tokio-tungstenite` | `0.26` | `0.26.2` | Relay WebSocket `/ws/progress` |
| `serde` / `serde_json` | `1` | `1.0.229` / `1.0.154` | Serialización IPC y `.vstudio.json` |
| `libc` | `0.2` | `0.2.x` | Control de grupo de procesos Unix (`SIGTERM`/`PR_SET_PDEATHSIG`) |

*(Build: `tauri-build = 2`; Dev-test: `tokio` `rt`).*

---

## 4. Motor IA y DSP Python ([pyproject.toml](file:///home/wow/.gemini/antigravity/scratch/voicestudio-lmde/audio-engine/pyproject.toml) · [uv.lock](file:///home/wow/.gemini/antigravity/scratch/voicestudio-lmde/audio-engine/uv.lock))

> Requiere `Python >=3.11,<3.12`. `torch` y `torchaudio` provienen del índice explícito `https://download.pytorch.org/whl/cpu`. Además `[tool.uv] override-dependencies` omite extras de entrenamiento/UI de `resemble-enhance` (`deepspeed`, `gradio`, `matplotlib`, `pandas`, `librosa`, `resampy`, `celluloid`, `ptflops`, `tabulate`, `torchvision`).

| Paquete | Rango `pyproject.toml` | Versión bloqueada | Función |
|---|---|---|---|
| `torch` | `==2.5.1` (`pytorch-cpu`) | `2.5.1+cpu` | Inferencia neuronal CPU |
| `torchaudio` | `==2.5.1` (`pytorch-cpu`) | `2.5.1+cpu` | Kaldi fbanks (MossFormer2), Mel (LavaSR) |
| `onnxruntime-openvino` | `>=1.20.0` | `1.24.1` | `CPUExecutionProvider` y `OpenVINOExecutionProvider` |
| `deepfilternet` | `==0.5.6` | `0.5.6` | Motor denoiser DeepFilterNet 3 (48 kHz) |
| `silero-vad` | `>=6.0` | `6.3` | Modelo `silero_vad.onnx` (VAD 16 kHz / LUFS activo) |
| `nara-wpe` | `>=0.0.11` | `0.0.11` | Dereverberación lineal WPE |
| `vocos` | `>=0.1.0` | `0.1.0` | Backbone y cabecera iSTFT para LavaSR v2 |
| `resemble-enhance` | `==0.0.1` | `0.0.1` | Motor generativo CFM + UnivNet |
| `pedalboard` | `>=0.9.26` | `0.9.26` | EQ, Compresor y BrickwallLimiter 4x True-Peak |
| `pyloudnorm` | `>=0.2.0` | `0.2.0` | Medición integrada ITU-R BS.1770-4 / LUFS |
| `numpy` | `>=1.26.2,<2.0` | `1.26.4` | Procesamiento vectorial DSP |
| `scipy` | `>=1.11.4,<2.0` | `1.17.1` | Filtros Butterworth cero-fase (`sosfiltfilt`), STFT, `resample_poly` |
| `soundfile` | `>=0.12.1` | `0.14.0` | Lectura/escritura WAV float32 (`libsndfile`) |
| `huggingface-hub` | `>=0.25.0` | `2.4.0` | Utilidades de descarga |
| `fastapi` | `>=0.115.0` | `0.165.0` | Servidor REST local del sidecar |
| `uvicorn[standard]` | `>=0.34.0` | `0.54.0` | Servidor ASGI HTTP + WebSocket |
| `websockets` | `>=14.0` | — | Canal `/ws/progress` |
| `pyyaml` / `omegaconf` | `>=6.0` / `>=2.3.0` | `6.0.4` / — | Carga de configs YAML de modelos |
| `pydantic` | (transitiva FastAPI) | `2.14.4` | Validación de parámetros DSP / IA / Export |

*(Grupo `dev`: `httpx2>=2.16.2`).*

---

## 5. Modelos IA (Descarga Bajo Demanda en `~/.local/share/voicestudio/models/`)

Definidos en [models_registry.py](file:///home/wow/.gemini/antigravity/scratch/voicestudio-lmde/audio-engine/pipeline/models_registry.py):

| Modelo (`model_id`) | Carpeta local | Tamaño aprox. | Origen |
|---|---|---|---|
| `deepfilter3` | `DeepFilterNet3/` | `8.7 MB` | `github.com/Rikorose/DeepFilterNet` (`DeepFilterNet3.zip`) |
| `fastenhancer_48k` | `FastEnhancerM/m.onnx` | `6.0 MB` | `github.com/aask1357/fastenhancer` (`v0.1.0/m.onnx`) |
| `mossformer2_48k` | `MossFormer2_SE_48K/mossformer2_se_48k.onnx` | `217 MB` | `huggingface.co/mhavo/mossformer2-se-48k-onnx` (SHA-256 verificado) |
| `lavasr_bwe` | `LavaSR/{enhancer_v2,denoiser}` | `54.5 MB` | `huggingface.co/YatharthS/LavaSR` |
| `resemble_enhance` | `resemble-enhance/enhancer_stage2/` | `680 MB` | `huggingface.co/ResembleAI/resemble-enhance` |

---

## 6. Cómo Reconstruir Todo Desde Cero

Desde la raíz del proyecto (`/home/wow/.gemini/antigravity/scratch/voicestudio-lmde`):

```bash
# 1. Instalar dependencias del sistema, Rust, Tauri CLI, uv, Python venv y node_modules:
./scripts/setup-lmde.sh

# 2. (Opcional) Modo desarrollo con hot-reload:
npm run tauri dev

# 3. Compilar release y generar el paquete Debian (.deb):
./scripts/build-deb.sh
```
