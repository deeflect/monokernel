#!/usr/bin/env bash
# faster_than_python.sh — Reproducible benchmark comparing `python3 -c "pass"` new
# interpreter startup against the standalone 304.3 KiB base M4 Swift + Metal
# reference for 32-token generation. Live mode measures the local configuration.
#
# Note: Never modifies the monokernel-swift repository (builds & stages in a temp dir).
#
# Usage:
#   bash demos/faster_than_python.sh
#   bash demos/faster_than_python.sh --iters 15
#   bash demos/faster_than_python.sh --replay-verified

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ITERS=15
REPLAY_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --iters)
      ITERS="$2"
      shift 2
      ;;
    --replay-verified)
      REPLAY_ONLY=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--iters N] [--replay-verified]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

measure_python_boot_ms() {
  local py_bin="$1"
  local runs="$2"
  "$py_bin" - "$py_bin" "$runs" <<'PY'
import statistics
import subprocess
import sys
import time

py_bin = sys.argv[1]
runs = int(sys.argv[2])
# 1 warmup spawn
subprocess.run([py_bin, "-c", "pass"], check=True)
samples = []
for _ in range(runs):
    t0 = time.perf_counter()
    subprocess.run([py_bin, "-c", "pass"], check=True)
    samples.append((time.perf_counter() - t0) * 1000.0)
print(f"{statistics.median(samples):.3f}")
PY
}

print_bar() {
  local val_ms="$1"
  local max_ms="$2"
  local width=38
  awk -v v="$val_ms" -v m="$max_ms" -v w="$width" 'BEGIN {
    n = int((v / m) * w + 0.5);
    if (n < 1) n = 1;
    if (n > w) n = w;
    for (i = 0; i < n; i++) printf "█";
    for (i = n; i < w; i++) printf "░";
  }'
}

echo "========================================================================"
echo "Swift + Metal Generation vs python3 -c \"pass\""
echo "========================================================================"

PY_BIN="$(command -v python3 || true)"
if [[ -z "$PY_BIN" ]]; then
  echo "Error: python3 not found on PATH." >&2
  exit 1
fi

echo ""
echo "[1/3] Timing a new empty Python process: time python3 -c \"pass\""
TIMEFORMAT="      bash builtin time -> real %3R s (user %3U s, sys %3S s)"
time "$PY_BIN" -c "pass"
LOCAL_HARDWARE="$(uname -m) $(uname -s)"
if [[ "$(uname -s)" == "Darwin" ]]; then
  LOCAL_HARDWARE="$(sysctl -n machdep.cpu.brand_string) ($(($(sysctl -n hw.memsize) / 1073741824)) GB)"
fi
echo "      Hardware: $LOCAL_HARDWARE"
PY_BOOT_MS="$(measure_python_boot_ms "$PY_BIN" "$ITERS")"
echo "      Median of $ITERS spawns (python3 -c \"pass\", 0 tokens): ${PY_BOOT_MS} ms"

# Locate monokernel-swift checkout (read-only)
SWIFT_REPO="${MONOKERNEL_SWIFT_DIR:-$SCRIPT_DIR/../../monokernel-swift}"

if [[ "$REPLAY_ONLY" -eq 1 || ! -f "$SWIFT_REPO/Package.swift" || "$(uname -s)" != "Darwin" ]] || ! command -v swift >/dev/null 2>&1; then
  echo ""
  echo "[2/3] Standalone Swift + Metal reference measured on Apple M4 (16 GB)"
  echo "      Source: monokernel-swift/README.md & TLDR.md (macOS arm64 -Osize + strip -x)"
  echo "      - Stripped monokernel-bench binary:         221.8 KiB (227,128 B)"
  echo "      - Precompiled Metal 3.2 default.metallib:    82.5 KiB ( 84,462 B)"
  echo "      - Combined zero-Python runtime:             304.3 KiB (311,590 B)"
  echo "      - Zero-copy .mkbin mmap load:               0.07–0.18 ms"
  echo "      - 32-token 4K generation (1 dispatch):      1.69 ms wall / 1.34 ms GPU"
  echo '      - python3 -c "pass" on the same M4:         14.05 ms (median of 15 spawns)'
  echo "      - Warm Swift generation vs Python startup:  8.3x faster"
  exit 0
else
  TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/monokernel_ftp.XXXXXX")"
  trap 'rm -rf "$TMP_DIR"' EXIT

  echo ""
  echo "[2/3] Staging standalone Swift + Metal runtime in temp dir (read-only on repo)"

  PREBUILT_BIN="${MONOKERNEL_BENCH_BIN:-}"
  if [[ -z "$PREBUILT_BIN" && -x "$SWIFT_REPO/.build/release/monokernel-bench" ]]; then
    PREBUILT_BIN="$SWIFT_REPO/.build/release/monokernel-bench"
  fi

  if [[ -n "$PREBUILT_BIN" && -x "$PREBUILT_BIN" ]]; then
    cp "$PREBUILT_BIN" "$TMP_DIR/monokernel-bench"
  else
    swift build -c release -Xswiftc -Osize \
      --product monokernel-bench \
      --package-path "$SWIFT_REPO" \
      --scratch-path "$TMP_DIR/swift-scratch" >/dev/null
    BUILT_DIR="$(swift build -c release -Xswiftc -Osize --package-path "$SWIFT_REPO" --scratch-path "$TMP_DIR/swift-scratch" --show-bin-path)"
    cp "$BUILT_DIR/monokernel-bench" "$TMP_DIR/monokernel-bench"
  fi
  strip -x "$TMP_DIR/monokernel-bench"
  BENCH_BYTES="$(stat -f%z "$TMP_DIR/monokernel-bench")"

  METALLIB_ARG=()
  METALLIB_BYTES=0
  if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
    xcrun -sdk macosx metal -std=metal3.2 -O3 -c \
      "$SWIFT_REPO/Sources/MonoKernelMetal/Resources/MonoKernelShaders.metal" \
      -o "$TMP_DIR/shaders.air"
    xcrun -sdk macosx metallib "$TMP_DIR/shaders.air" -o "$TMP_DIR/default.metallib"
    METALLIB_BYTES="$(stat -f%z "$TMP_DIR/default.metallib")"
    METALLIB_ARG=("$TMP_DIR/default.metallib")
  fi

  # Export 4K-vocab d_ff=2048 .mkbin (768.0 KiB) if numpy is available; else use checked-in fixture
  MODEL_PATH="$TMP_DIR/model_v4096_ff2048.mkbin"
  if "$PY_BIN" -c "import numpy" >/dev/null 2>&1; then
    "$PY_BIN" "$SWIFT_REPO/tools/export_mkbin.py" \
      --synthetic -o "$MODEL_PATH" --vocab-size 4096 --d-ff 2048 >/dev/null
  else
    MODEL_PATH="$SWIFT_REPO/Tests/Fixtures/parity_v512_ff512.mkbin"
  fi
  MODEL_BYTES="$(stat -f%z "$MODEL_PATH")"

  COMBINED_BYTES=$((BENCH_BYTES + METALLIB_BYTES))
  awk -v b="$BENCH_BYTES" -v m="$METALLIB_BYTES" -v c="$COMBINED_BYTES" -v w="$MODEL_BYTES" 'BEGIN {
    printf "      - Stripped monokernel-bench binary:       %6.1f KiB (%d B)\n", b/1024.0, b;
    if (m > 0) {
      printf "      - Precompiled Metal 3.2 default.metallib: %6.1f KiB (%d B)\n", m/1024.0, m;
      printf "      - Combined zero-Python runtime:           %6.1f KiB (%d B)\n", c/1024.0, c;
    } else {
      printf "      - Metal toolchain offline compiler not installed; using runtime shader compile\n";
    }
    printf "      - Zero-copy .mkbin model file:            %6.1f KiB (%d B)\n", w/1024.0, w;
  }'

  echo ""
  BENCH_OUT="$("$TMP_DIR/monokernel-bench" "$MODEL_PATH" 32 "$ITERS" 16 "${METALLIB_ARG[@]+"${METALLIB_ARG[@]}"}")"
  echo "$BENCH_OUT" | sed 's/^/      /'

  MMAP_MS="$(echo "$BENCH_OUT" | sed -nE 's/.*mmap=([0-9.]+) ms.*/\1/p')"
  GEN_WALL_MS="$(echo "$BENCH_OUT" | sed -nE 's/.*Persistent:[[:space:]]+[0-9]+ tok in ([0-9.]+) ms wall \/ ([0-9.]+) ms GPU.*/\1/p')"
  GEN_GPU_MS="$(echo "$BENCH_OUT" | sed -nE 's/.*Persistent:[[:space:]]+[0-9]+ tok in ([0-9.]+) ms wall \/ ([0-9.]+) ms GPU.*/\2/p')"
  TOTAL_SWIFT_MS="$(awk -v a="${MMAP_MS:-0}" -v b="${GEN_WALL_MS:-1}" 'BEGIN { printf "%.3f", a + b }')"
fi

echo ""
echo "[3/3] Head-to-Head Latency Comparison ($LOCAL_HARDWARE)"
BAR_PY="$(print_bar "$PY_BOOT_MS" "$PY_BOOT_MS")"
BAR_GEN="$(print_bar "$GEN_WALL_MS" "$PY_BOOT_MS")"
BAR_TOT="$(print_bar "$TOTAL_SWIFT_MS" "$PY_BOOT_MS")"
RATIO_WALL="$(awk -v p="$PY_BOOT_MS" -v s="$GEN_WALL_MS" 'BEGIN { printf "%.1f", p / s }')"
RATIO_TOT="$(awk -v p="$PY_BOOT_MS" -v s="$TOTAL_SWIFT_MS" 'BEGIN { printf "%.1f", p / s }')"

printf "      python3 -c \"pass\" (0 tokens, empty boot)   %s %7.3f ms\n" "$BAR_PY" "$PY_BOOT_MS"
printf "      Swift+Metal mmap + 32-tok 2L LLM (total)   %s %7.3f ms (%sx faster)\n" "$BAR_TOT" "$TOTAL_SWIFT_MS" "$RATIO_TOT"
printf "      Swift+Metal 1-dispatch 32-tok generation   %s %7.3f ms (%sx faster, %s ms GPU)\n" "$BAR_GEN" "$GEN_WALL_MS" "$RATIO_WALL" "$GEN_GPU_MS"
echo "========================================================================"
