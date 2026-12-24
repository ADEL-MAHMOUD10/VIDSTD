#!/usr/bin/env bash
set -euo pipefail

VIDSTD_VERSION="${VIDSTD_VERSION:-v1.2.0}"
if [[ -n "${VIDSTD_ARCHIVE_URL:-}" ]]; then
  ARCHIVE_URL="${VIDSTD_ARCHIVE_URL}"
elif [[ "${VIDSTD_VERSION}" == "main" ]]; then
  ARCHIVE_URL="https://github.com/ADEL-MAHMOUD10/VIDSTD/archive/refs/heads/main.zip"
elif [[ "${VIDSTD_VERSION}" =~ ^[0-9a-fA-F]{7,40}$ ]]; then
  ARCHIVE_URL="https://github.com/ADEL-MAHMOUD10/VIDSTD/archive/${VIDSTD_VERSION}.zip"
else
  ARCHIVE_URL="https://github.com/ADEL-MAHMOUD10/VIDSTD/archive/refs/tags/${VIDSTD_VERSION}.zip"
fi
EXTRAS="${1:-}"
PKG_SPEC="${ARCHIVE_URL}"
if [[ "${EXTRAS}" == "--full" ]]; then
  PKG_SPEC="imgstd[full] @ ${ARCHIVE_URL}"
fi

echo "[*] Installing IMGSTD / VIDSTD (${VIDSTD_VERSION})..."
if ! command -v uv >/dev/null 2>&1; then
  echo "[*] 'uv' not found — installing uv (handles Python & isolated CLI automatically)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi

# Ensure ffmpeg is installed (best-effort system package manager; falls back to imageio-ffmpeg in `vidstd setup`)
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[*] 'ffmpeg' not found — attempting automatic installation..."
  if [[ "$(uname -s)" == "Darwin" ]] && command -v brew >/dev/null 2>&1; then
    brew install ffmpeg || true
  elif [[ "$(id -u)" -eq 0 ]]; then
    if command -v apt-get >/dev/null 2>&1; then
      apt-get update -qq && apt-get install -y -qq ffmpeg || true
    elif command -v dnf >/dev/null 2>&1; then
      dnf install -y -q ffmpeg || true
    elif command -v pacman >/dev/null 2>&1; then
      pacman -S --noconfirm ffmpeg || true
    fi
  elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    if command -v apt-get >/dev/null 2>&1; then
      sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg || true
    elif command -v dnf >/dev/null 2>&1; then
      sudo dnf install -y -q ffmpeg || true
    fi
  else
    echo "[*] System package manager requires privileges — 'vidstd setup' will install bundled imageio-ffmpeg fallback."
  fi
fi

uv tool install --force --python 3.12 "${PKG_SPEC}"
uv tool update-shell >/dev/null 2>&1 || true

VIDSTD_BIN="$(command -v vidstd || echo "${HOME}/.local/bin/vidstd")"

# GPU ORT detection/install is handled once inside `vidstd setup`
SETUP_ARGS=(setup)
if [[ "${IMGSTD_ORT_CPU_ONLY:-0}" == "1" ]]; then
  SETUP_ARGS+=(--cpu-only)
fi

echo "[*] Running initial model setup, GPU check & environment doctor..."
"${VIDSTD_BIN}" "${SETUP_ARGS[@]}"
"${VIDSTD_BIN}" doctor

echo "[+] Done! Ensure ~/.local/bin is in your PATH, then run: vidstd --help"
