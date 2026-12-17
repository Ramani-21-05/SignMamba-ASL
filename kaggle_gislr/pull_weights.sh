#!/usr/bin/env bash
# Check and pull trained Kaggle SignMamba-ASL weights into checkpoints/ and hot-reload server.
set -euo pipefail

KERNEL_SLUG="${1:-ramanip/signmamba-asl-250-gislr-training}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT_DIR="$DIR/checkpoints"
mkdir -p "$CKPT_DIR"

STATUS=$(kaggle kernels status "$KERNEL_SLUG")
echo "$STATUS"

if [[ "$STATUS" == *"COMPLETE"* ]]; then
    echo "Pulling trained artifacts from $KERNEL_SLUG into $CKPT_DIR..."
    kaggle kernels output "$KERNEL_SLUG" -p "$CKPT_DIR"
    ls -lh "$CKPT_DIR"
    if curl -sf http://127.0.0.1:5055/health >/dev/null 2>&1; then
        curl -s -X POST http://127.0.0.1:5055/reload_models
        echo ""
    fi
fi
