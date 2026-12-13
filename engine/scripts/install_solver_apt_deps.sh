#!/usr/bin/env bash
# C++ ソルバビルド用 apt 依存（CI / Dockerfile 共通）。
# Ubuntu 24.04 想定。packages.microsoft.com が apt update を壊す場合は除去する。
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  SUDO=(sudo)
else
  SUDO=()
fi

"${SUDO[@]}" rm -f /etc/apt/sources.list.d/microsoft-prod.list \
  /etc/apt/sources.list.d/microsoft-prod.sources || true
"${SUDO[@]}" apt-get update
"${SUDO[@]}" apt-get install -y --no-install-recommends \
  build-essential \
  cmake \
  libboost-dev \
  libeigen3-dev \
  libceres-dev \
  libsuitesparse-dev
if [[ "${VTSIMNX_APT_CLEAN:-1}" == "1" ]]; then
  "${SUDO[@]}" rm -rf /var/lib/apt/lists/*
fi
