# VTSimNX API + solver の再現用イメージ（Ubuntu 24.04）。
# ビルド: リポジトリルートで
#   docker build -f engine/Dockerfile -t vtsimnx-api .
# 起動例:
#   docker run --rm -p 8000:8000 -e VTSIMNX_API_KEY=... vtsimnx-api

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /opt/vtsimnx

COPY engine/scripts/install_solver_apt_deps.sh /tmp/install_solver_apt_deps.sh
RUN chmod +x /tmp/install_solver_apt_deps.sh \
    && /tmp/install_solver_apt_deps.sh \
    && apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY . /opt/vtsimnx
RUN python3 -m pip install --upgrade pip setuptools wheel \
    && python3 -m pip install --no-cache-dir ".[engine]" \
    && cmake -S engine/solver -B engine/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build engine/build -j"$(nproc)" \
    && chmod +x engine/build/vtsimnx_solver

WORKDIR /opt/vtsimnx/engine
EXPOSE 8000
CMD ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
