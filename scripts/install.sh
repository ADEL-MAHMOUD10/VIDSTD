#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${VIDSTD_REPO_URL:-https://github.com/ADEL-MAHMOUD10/VIDSTD.git}"
EXTRAS="${1:-}"
PKG_SPEC="git+${REPO_URL}"
if [[ "${EXTRAS}" == "--full" ]]; then
  PKG_SPEC="imgstd[full] @ git+${REPO_URL}"
fi

echo "[*] Installing IMGSTD / VIDSTD..."
if command -v uv >/dev/null 2>&1; then
  uv tool install --force "${PKG_SPEC}"
  VIDSTD_BIN="$(command -v vidstd || echo "${HOME}/.local/bin/vidstd")"
else
  INSTALL_HOME="${HOME}/.imgstd"
  VENV_DIR="${INSTALL_HOME}/venv"
  PYTHON_BIN="${PYTHON_BIN:-python3}"
  if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    PYTHON_BIN="python"
  fi
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/python" -m pip install --upgrade pip
  "${VENV_DIR}/bin/python" -m pip install "${PKG_SPEC}"

  mkdir -p "${HOME}/.local/bin"
  ln -sf "${VENV_DIR}/bin/vidstd" "${HOME}/.local/bin/vidstd"
  ln -sf "${VENV_DIR}/bin/imgstd" "${HOME}/.local/bin/imgstd"
  ln -sf "${VENV_DIR}/bin/imgstd-mcp" "${HOME}/.local/bin/imgstd-mcp"
  VIDSTD_BIN="${VENV_DIR}/bin/vidstd"
fi

echo "[*] Running initial model setup & environment doctor..."
"${VIDSTD_BIN}" setup
"${VIDSTD_BIN}" doctor

echo "[+] Done! Ensure ~/.local/bin is in your PATH, then run: vidstd --help"
