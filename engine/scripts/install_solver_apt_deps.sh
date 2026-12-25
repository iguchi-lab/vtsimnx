#!/usr/bin/env bash
# C++ ソルバビルド用 apt 依存（CI / Dockerfile 共通）。
# Ubuntu 24.04 想定。packages.microsoft.com が apt update を壊す場合は除去する。
set -euo pipefail

# Lightweight Eigen-only builds may explicitly omit SuiteSparse.
# The default remains the existing KLU-enabled dependency set.
packages=(build-essential cmake libeigen3-dev)
case "${VTSIMNX_APT_ENABLE_KLU:-1}" in
  1) packages+=(libsuitesparse-dev) ;;
  0) ;;
  *) echo "VTSIMNX_APT_ENABLE_KLU must be 0 or 1" >&2; exit 2 ;;
esac

if [[ "${EUID}" -ne 0 ]]; then
  SUDO=(sudo)
else
  SUDO=()
fi

"${SUDO[@]}" rm -f /etc/apt/sources.list.d/microsoft-prod.list \
  /etc/apt/sources.list.d/microsoft-prod.sources || true
"${SUDO[@]}" apt-get update
"${SUDO[@]}" apt-get install -y --no-install-recommends "${packages[@]}"
if [[ "${VTSIMNX_APT_CLEAN:-1}" == "1" ]]; then
  "${SUDO[@]}" rm -rf /var/lib/apt/lists/*
fi
