#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

echo "[build-deb] 1/3 Verificando entorno Python del motor..."
cd "$ROOT_DIR/audio-engine"
uv run --no-sync python -m unittest discover -s tests -v

echo "[build-deb] 2/3 Compilando frontend (Vite + TypeScript)..."
cd "$ROOT_DIR"
npm run build

echo "[build-deb] 3/3 Generando paquete Debian (.deb) con Tauri..."
cargo tauri build --bundles deb

echo "[build-deb] Paquete generado:"
find "$ROOT_DIR/src-tauri/target/release/bundle/deb" -maxdepth 2 -name "*.deb" -ls
