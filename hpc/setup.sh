#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

if [ ! -f .env ]; then
    cp .env.example .env
    echo "Đã tạo $ROOT/.env. Điền 5 key vào file đó rồi chạy lại: bash hpc/setup.sh"
    exit 1
fi
require_keys "HF_TOKEN"

if [ ! -x .venv/bin/python ]; then
    "$PYTHON_BIN" -m venv .venv
fi
.venv/bin/pip install -q --upgrade pip
if [ -n "${TORCH_INDEX_URL:-}" ]; then
    .venv/bin/pip install -q torch==2.13.0 torchvision==0.28.0 --index-url "$TORCH_INDEX_URL"
fi
.venv/bin/pip install -q -r requirements.txt
.venv/bin/pip install -q -e .

mkdir -p hpc/bin
if [ ! -x hpc/bin/cloudflared ]; then
    arch="amd64"
    [ "$(uname -m)" = aarch64 ] && arch="arm64"
    curl -fsSL -o hpc/bin/cloudflared \
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$arch"
    chmod +x hpc/bin/cloudflared
fi

"$PY" - <<'PYEOF'
from huggingface_hub import snapshot_download
from fcbench import data
from fcbench.backends import MOONDREAM_MODEL, MOONDREAM_REVISION
print("dataset:", len(data.load()), "rows")
snapshot_download(MOONDREAM_MODEL, revision=MOONDREAM_REVISION)
print("moondream: ok")
PYEOF

echo "SETUP OK"
