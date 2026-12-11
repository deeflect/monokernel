#!/usr/bin/env python3
"""Replay a 100-rollout grid against an FP16 baseline.

The default replay estimates elapsed time from measured Apple M4 (16 GB)
TinyStories throughput and a 320-character target per completion.

With --live-mlx, the MonoKernel lane uses measured completion timestamps
from 100 pipelined dispatches using synthetic weights. The FP16 lane
measures 100 sequential rollouts with its synthetic weights.

Usage:
  python3 demos/grid_100_demo.py --replay-verified
  python3 demos/grid_100_demo.py --live-mlx
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time

from race_demo import (
    STORY_CHARS,
    VERIFIED_LANES,
    build_live_fp16_baseline_runner,
    build_live_monokernel_runner,
    pad_ansi,
)

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
GREEN = "\033[38;5;83m"
TEAL = "\033[38;5;44m"
CORAL = "\033[38;5;203m"

N_CELLS = 100
BUDGET_MS = 100.0


def measure_live_100_rollouts(d_res: int) -> tuple[str, list[float], list[float]]:
    """Record completion times for both synthetic rollout lanes on Apple Silicon."""
    try:
        import mlx.core as mx
    except ImportError as exc:
        raise SystemExit(
            "Error: 'mlx' is not installed in this Python environment.\n"
            "Run with '--replay-verified' (zero dependencies) or use an Apple Silicon MLX Python env."
        ) from exc

    device = mx.device_info()
    memory_gb = device["memory_size"] // (1024 ** 3)
    dev_name = f'{device["device_name"]} ({memory_gb} GB)'
    print(f"{DIM}Compiling persistent Metal megakernel & FP16 baseline on {dev_name}...{RESET}", flush=True)

    run_mono, active_b = build_live_monokernel_runner(d_res, STORY_CHARS)
    run_fp16, fp16_b, _ = build_live_fp16_baseline_runner(STORY_CHARS)
    assert fp16_b == 54_019_072
    assert active_b in (840_576, 1_653_504)

    for i in range(6):
        mx.eval(run_mono(i, i & 1))
    mx.eval(run_fp16())
    mx.synchronize()

    # Measure 100 real sequential 1-dispatch persistent megakernel completions
    # using 2-slot async command-buffer pipelining (hides macOS host wakeup gaps)
    finish_ms: list[float] = []
    mx.synchronize()
    t0 = time.perf_counter()
    cur = run_mono(0, 0)
    mx.async_eval(cur)
    for i in range(1, N_CELLS):
        nxt = run_mono(i, i & 1)
        mx.async_eval(nxt)
        mx.eval(cur)
        finish_ms.append((time.perf_counter() - t0) * 1000.0)
        cur = nxt
    mx.eval(cur)
    finish_ms.append((time.perf_counter() - t0) * 1000.0)
    mx.synchronize()

    fp16_finish_ms: list[float] = []
    t0 = time.perf_counter()
    for _ in range(N_CELLS):
        mx.eval(run_fp16())
        mx.synchronize()
        fp16_finish_ms.append((time.perf_counter() - t0) * 1000.0)
    return dev_name, finish_ms, fp16_finish_ms


def _render_10x10_grid(
    finish_times_ms: list[float],
    cur_ms: float,
    done_color: str,
) -> tuple[list[str], int, float]:
    """Return 10 formatted grid rows, completed cell count, and fractional progress."""
    rows: list[str] = []
    done_count = 0
    prev_t = 0.0
    partial_frac = 0.0
    for idx, t_end in enumerate(finish_times_ms):
        if cur_ms >= t_end:
            done_count += 1
        elif cur_ms > prev_t and done_count == idx:
            partial_frac = (cur_ms - prev_t) / max(1e-6, t_end - prev_t)
        prev_t = t_end

    for r in range(10):
        cells: list[str] = []
        for c in range(10):
            idx = r * 10 + c
            t_end = finish_times_ms[idx]
            t_start = 0.0 if idx == 0 else finish_times_ms[idx - 1]
            if cur_ms >= t_end:
                cells.append(f"{done_color}█{idx:02d}{RESET}")
            elif cur_ms > t_start:
                cells.append(f"\033[38;5;214m▒{idx:02d}{RESET}")
            else:
                cells.append(f"{DIM}·{idx:02d}{RESET}")
        rows.append(" ".join(cells))
    return rows, done_count, done_count + partial_frac


def render_grid_frame(
    cur_ms: float,
    window_ms: float,
    mono_finish_ms: list[float],
    fp16_finish_ms: list[float],
    mono_title: str,
    mono_color: str,
    mode_banner: str,
    phase_label: str,
    term_cols: int,
) -> list[str]:
    mono_total_ms = mono_finish_ms[-1]
    fp16_total_ms = fp16_finish_ms[-1]
    all_mono_done = cur_ms >= mono_total_ms

    mono_rows, mono_done, _ = _render_10x10_grid(
        mono_finish_ms, cur_ms, mono_color
    )
    fp16_rows, fp16_done, fp16_exact = _render_10x10_grid(
        fp16_finish_ms, cur_ms, CORAL
    )

    rule = "─" * min(term_cols, 112)
    lines: list[str] = [
        f"{BOLD}100 COMPLETIONS — MONOKERNEL VS FP16{RESET}",
        mode_banner,
        f"{phase_label}  |  Elapsed: {BOLD}{cur_ms:6.2f} ms{RESET} / {window_ms:.2f} ms",
        rule,
    ]

    left_hdr = f"{mono_color}{BOLD}{mono_title}{RESET}"
    right_hdr = f"{CORAL}{BOLD}54.02 MB FP16 Baseline (exp_00){RESET}"
    left_sub = (
        f"{BOLD}{mono_done:>3}/100{RESET} done | "
        f"100x={BOLD}{mono_total_ms:.2f}ms{RESET} ({mono_total_ms / N_CELLS:.3f}ms)"
    )
    right_sub = (
        f"{BOLD}{fp16_done:>3}/100{RESET} ({fp16_exact:4.2f}) | "
        f"100x={BOLD}{fp16_total_ms:,.0f}ms{RESET} ({fp16_total_ms / N_CELLS:.1f}ms)"
    )

    if term_cols >= 96:
        lines.append(f"  {pad_ansi(left_hdr, 43)}    {right_hdr}")
        lines.append(f"  {pad_ansi(left_sub, 43)}    {right_sub}")
        lines.append(f"  {DIM}{'┌' + '─' * 41 + '┐'}    {'┌' + '─' * 41 + '┐'}{RESET}")
        for r in range(10):
            lines.append(f"  {DIM}│{RESET} {mono_rows[r]} {DIM}│{RESET}    {DIM}│{RESET} {fp16_rows[r]} {DIM}│{RESET}")
        lines.append(f"  {DIM}{'└' + '─' * 41 + '┘'}    {'└' + '─' * 41 + '┘'}{RESET}")
    else:
        lines.extend([left_hdr, left_sub])
        for row in mono_rows:
            lines.append("  " + row)
        lines.extend(["", right_hdr, right_sub])
        for row in fp16_rows:
            lines.append("  " + row)

    if all_mono_done:
        lines.append(
            f"  MonoKernel finished all 100 rollouts at {mono_total_ms:.2f} ms "
            f"({fp16_total_ms / mono_total_ms:.1f}x faster than FP16 over 100 rollouts)."
        )
    lines.append(rule)
    return lines


def _animate_pass(
    window_ms: float,
    time_scale: float,
    mono_finish_ms: list[float],
    fp16_finish_ms: list[float],
    mono_title: str,
    mono_color: str,
    mode_banner: str,
    phase_label: str,
    term_cols: int,
    prev_lines: int,
) -> int:
    t0 = time.perf_counter()
    printed = prev_lines
    while True:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        cur_ms = min(window_ms, wall_ms / time_scale)
        frame = render_grid_frame(
            cur_ms, window_ms, mono_finish_ms, fp16_finish_ms,
            mono_title, mono_color, mode_banner, phase_label, term_cols,
        )
        if printed > 0:
            sys.stdout.write(f"\033[{printed}A")
        sys.stdout.write("\n".join(line + "\033[K" for line in frame) + "\n")
        sys.stdout.flush()
        printed = len(frame)
        if cur_ms >= window_ms:
            break
        time.sleep(0.014)
    return printed


def main() -> None:
    ap = argparse.ArgumentParser(description="100-rollout terminal benchmark and replay")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--replay-verified",
        action="store_true",
        help="Analytical replay derived from measured Apple M4 (16 GB) throughput (default)",
    )
    mode.add_argument(
        "--live-mlx",
        action="store_true",
        help="Measure 100 rollouts per lane on the local Apple Silicon GPU",
    )
    ap.add_argument(
        "--model",
        choices=["exp_15", "exp_13"],
        default="exp_15",
        help="MonoKernel variant: exp_15 (0.84 MB, 0.995 ms/story, default) or exp_13 (1.65 MB, 0.7718 BPB, 1.287 ms/story)",
    )
    ap.add_argument("--slowmo", type=float, default=12.0, help="Instant-replay slow-motion factor after 1.0x burst (0 to skip)")
    ap.add_argument("--no-slowmo", action="store_true", help="Run only the 1.0x real-time burst")
    ap.add_argument("--no-ansi", action="store_true", help="Print static 100 ms grid snapshot without cursor animation")
    args = ap.parse_args()

    fp16_spec = VERIFIED_LANES[0]
    mono_spec = VERIFIED_LANES[2] if args.model == "exp_15" else VERIFIED_LANES[1]
    d_res = 64 if args.model == "exp_15" else 128
    mono_color = GREEN if args.model == "exp_15" else TEAL

    if args.live_mlx:
        dev_name, mono_finish_ms, fp16_finish_ms = measure_live_100_rollouts(d_res)
        mode_banner = (
            f"{BOLD}\033[38;5;214m[MODE: LIVE-MLX on {dev_name}]{RESET} "
            f"{DIM}100 pipelined MonoKernel dispatches | 100 sequential FP16 rollouts{RESET}"
        )
    else:
        mono_one_ms = (STORY_CHARS / mono_spec.chars_per_sec) * 1000.0
        fp16_one_ms = (STORY_CHARS / fp16_spec.chars_per_sec) * 1000.0
        mono_finish_ms = [(i + 1) * mono_one_ms for i in range(N_CELLS)]
        fp16_finish_ms = [(i + 1) * fp16_one_ms for i in range(N_CELLS)]
        mode_banner = (
            f"{BOLD}\033[38;5;75m[MODE: ESTIMATED REPLAY — Apple M4 (16 GB) throughput]{RESET} "
            f"{DIM}{mono_spec.chars_per_sec:,.1f} ch/s ({mono_one_ms:.3f} ms/story) vs {fp16_spec.chars_per_sec:,.1f} ch/s ({fp16_one_ms:.2f} ms/story){RESET}"
        )

    window_ms = max(BUDGET_MS, mono_finish_ms[-1])
    term_cols = shutil.get_terminal_size((112, 32)).columns
    animate = sys.stdout.isatty() and not args.no_ansi

    if not animate:
        lines = render_grid_frame(
            window_ms, window_ms, mono_finish_ms, fp16_finish_ms,
            mono_spec.short_title, mono_color, mode_banner,
            f"{BOLD}Snapshot @ {window_ms:.2f} ms{RESET}", term_cols,
        )
        print("\n".join(lines))
        return

    sys.stdout.write("\033[?25l")
    printed = 0
    try:
        # Act 1: True 1.0x real wall-clock burst
        printed = _animate_pass(
            window_ms, 1.0, mono_finish_ms, fp16_finish_ms,
            mono_spec.short_title, mono_color, mode_banner,
            f"{BOLD}1.0x REPLAY{RESET}", term_cols, printed,
        )
        if not args.no_slowmo and args.slowmo > 0:
            time.sleep(0.35)
            # Act 2: Slow-motion instant replay so the human eye can follow the 0..100 ms wave
            _animate_pass(
                window_ms, args.slowmo, mono_finish_ms, fp16_finish_ms,
                mono_spec.short_title, mono_color, mode_banner,
                f"{BOLD}{args.slowmo:g}x SLOW-MOTION REPLAY{RESET}", term_cols, printed,
            )
    finally:
        sys.stdout.write("\033[?25h")


if __name__ == "__main__":
    main()
