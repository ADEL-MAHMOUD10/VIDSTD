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

if command -v nvidia-smi >/dev/null 2>&1 && [[ "${IMGSTD_ORT_CPU_ONLY:-0}" != "1" ]]; then
  TOOL_DIR="$(uv tool dir 2>/dev/null || true)"
  TOOL_PY="${TOOL_DIR}/imgstd/bin/python"
  if [[ -x "${TOOL_PY}" ]]; then
    echo "[*] NVIDIA GPU detected — enabling onnxruntime-gpu..."
    uv pip uninstall --python "${TOOL_PY}" onnxruntime >/dev/null 2>&1 || true
    uv pip install --python "${TOOL_PY}" --upgrade "onnxruntime-gpu>=1.18.0" || true
  fi
fi

VIDSTD_BIN="$(command -v vidstd || echo "${HOME}/.local/bin/vidstd")"

echo "[*] Running initial model setup & environment doctor..."
"${VIDSTD_BIN}" setup
"${VIDSTD_BIN}" doctor

echo "[+] Done! Ensure ~/.local/bin is in your PATH, then run: vidstd --help"
