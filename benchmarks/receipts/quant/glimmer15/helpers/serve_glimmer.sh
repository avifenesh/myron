#!/bin/bash
# Serve the exact Glimmer 1.5 import from the oMLX build at ~/opt/omlx-glimmer. Settings live in BASE, not ~/.omlx.
set -e
ENGINE=${ENGINE:-$HOME/opt/omlx-glimmer}; BASE=${BASE:-$HOME/.omlx-glimmer}
MODEL_DIR=${MODEL_DIR:-$HOME/models/glimmer15/mlx-g128-bf16}; SERVE_DIR=${SERVE_DIR:-$HOME/models/omlx-serve-glimmer}
PORT=${PORT:-8017}; MAXC=${MAXC:-1}
mkdir -p "$SERVE_DIR" "$BASE"; ln -sfn "$MODEL_DIR" "$SERVE_DIR/glimmer15"
exec "$ENGINE/.venv/bin/omlx" serve --base-path "$BASE" --model-dir "$SERVE_DIR" --port "$PORT" --max-concurrent-requests "$MAXC" --memory-guard aggressive "$@"
