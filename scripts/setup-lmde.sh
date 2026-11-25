#!/usr/bin/env bash
set -euo pipefail

# VoiceStudio LMDE - Environment Setup Script (Linux Mint LMDE / Debian Stable)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "==> [1/5] Installing Debian/LMDE native dependencies..."
APT_PACKAGES=(
  build-essential
  pkg-config
  libasound2-dev
  libpipewire-0.3-dev
  libclang-dev
  libwebkit2gtk-4.1-dev
  libssl-dev
  libgtk-3-dev
  libayatana-appindicator3-dev
  librsvg2-dev
  ffmpeg
  curl
)

if command -v sudo >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y "${APT_PACKAGES[@]}"
else
  apt-get update
  apt-get install -y "${APT_PACKAGES[@]}"
fi

echo "==> [2/5] Checking Rust toolchain (rustup / cargo)..."
if ! command -v rustup >/dev/null 2>&1; then
  echo "Installing rustup..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
fi
if [ -f "${HOME}/.cargo/env" ]; then
  # shellcheck disable=SC1091
  source "${HOME}/.cargo/env"
fi
export PATH="${HOME}/.cargo/bin:${PATH}"

if command -v rustup >/dev/null 2>&1; then
  rustup toolchain install stable
  rustup default stable
fi
rustc --version
cargo --version

echo "==> [3/5] Checking Tauri CLI (cargo-tauri)..."
if ! cargo tauri --version >/dev/null 2>&1; then
  echo "Installing tauri-cli via cargo..."
  cargo install tauri-cli --version "^2" --locked
fi

echo "==> [4/5] Checking uv (Python package & environment manager)..."
export PATH="${HOME}/.local/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

echo "==> [5/5] Syncing project dependencies..."
cd "${ROOT_DIR}/audio-engine"
uv python install 3.11
uv sync

cd "${ROOT_DIR}"
if command -v npm >/dev/null 2>&1; then
  npm install
else
  echo "WARNING: npm not found. Please install Node.js LTS (e.g. via nvm) and run 'npm install'."
fi

echo "==> Setup complete! Run 'cargo tauri dev' (or 'npm run tauri dev') inside ${ROOT_DIR}."
