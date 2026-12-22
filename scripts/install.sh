#!/usr/bin/env bash
set -euo pipefail

ARCHIVE_URL="${VIDSTD_ARCHIVE_URL:-https://github.com/ADEL-MAHMOUD10/VIDSTD/archive/refs/heads/main.zip}"
EXTRAS="${1:-}"
PKG_SPEC="${ARCHIVE_URL}"
if [[ "${EXTRAS}" == "--full" ]]; then
  PKG_SPEC="imgstd[full] @ ${ARCHIVE_URL}"
fi

echo "[*] Installing IMGSTD / VIDSTD..."
if ! command -v uv >/dev/null 2>&1; then
  echo "[*] 'uv' not found — installing uv (handles Python & isolated CLI automatically)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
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
