#!/usr/bin/env bash
# SignMamba-ASL Standalone Product Launcher
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$DIR/..:${PYTHONPATH:-}"
PYTHON="$DIR/.venv/bin/python"
PORT="${PORT:-5055}"

echo "=========================================================================="
echo "🚀 SignMamba-ASL: Continuous + 250-Sign Isolated + Fingerspelling Studio"
echo "• Python       : $PYTHON"
echo "• Checkpoints  : $DIR/checkpoints"
echo "• Local URL    : http://localhost:$PORT"
echo "=========================================================================="

exec "$PYTHON" "$DIR/server/app.py"
