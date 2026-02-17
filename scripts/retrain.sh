#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENGINE_DIR="$PROJECT_ROOT/packages/engine-wasm"

echo "=== Retrain Script ==="
echo "Engine directory: $ENGINE_DIR"

# Step 1: Export feedback from localStorage (user runs this in browser console)
FEEDBACK_FILE="${1:-}"
EXTRA_FLAGS=""

if [ -n "$FEEDBACK_FILE" ]; then
    echo "Using feedback file: $FEEDBACK_FILE"
    EXTRA_FLAGS="--feedback $FEEDBACK_FILE"
fi

if [ "${HARD_NEGATIVES:-}" = "1" ]; then
    EXTRA_FLAGS="$EXTRA_FLAGS --hard-negatives"
    echo "Hard negative mining enabled"
fi

# Step 2: Run training
echo ""
echo "=== Running training ==="
cd "$ENGINE_DIR"
cargo run --bin train --release $EXTRA_FLAGS

# Step 3: Build WASM
echo ""
echo "=== Building WASM ==="
wasm-pack build --target web --release

echo ""
echo "=== Done ==="
echo "Model weights updated:"
echo "  - $ENGINE_DIR/model_weights.bin"
echo "  - $ENGINE_DIR/rewrite_weights.bin"
echo ""
echo "To test: cd $PROJECT_ROOT/apps/editor && pnpm dev"
