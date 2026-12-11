# MonoKernel

MonoKernel runs a tiny transformer in one persistent Metal dispatch. The GPU handles prompt prefill, token selection, and stopping, reusing packed weights from cache without a CPU round trip between tokens.

![A conventional CPU-driven Metal loop submits about 150 dispatches at three kernels per token for 50 tokens. MonoKernel submits one dispatch and runs the whole loop on the GPU.](assets/architecture.svg)

## Benchmarks

All inference benchmarks below were measured on **Apple M4 (16 GB)**.

| Workload | Measured result |
| --- | --- |
| TinyStories greedy decode, `exp_15` (SubMB-2L-Turbo, 0.841 MB) | **321.6k ch/s**, **45,164 tok/s**, **73.8×** FP16 autoregressive throughput in characters. **0.8388 BPB**, **2.23 MB** peak Metal RAM. |
| TinyStories greedy decode, `exp_13` (Pareto King, 1.65 MB) | **248.7k ch/s**, **57.1×** FP16 autoregressive throughput in characters. **0.7718 BPB**, zero repetition loops. |
| Standalone live MLX demo, 48 tokens | **1.65 ms** (**29,169 tok/s**, **34.3 µs/tok**) vs **33.38 ms** (**1,438 tok/s**) unfused, **20.29×** faster. **48/48** tokens match. **20/20** runs are deterministic. |
| Live grid, 100 rollouts | **60.12 ms** (**0.601 ms/rollout**) with the 0.84 MB `exp_15` layout vs **8,455 ms** (**84.6 ms/rollout**) for 54.02 MB FP16, **140.6×** faster. FP16 was at **1/100** by **100 ms**. |
| Swift + Metal, warm 4K model, 32 tokens, one dispatch | **1.69 ms** wall (**1.34 ms** GPU, **18,913 tok/s**) vs **14.05 ms** for `python3 -c "pass"` (median of 15 spawns), **8.3×** faster. |
| BitNet-2B with `mlx-lm` | **4.73×** prefill (**127 → 603 tok/s**), **1.42×** decode (**58 → 82.4 tok/s**), **2.29×–4.23×** for zero-repack batched projections. |

![Measured token throughput on Apple M4 (16 GB) for exp_15, the standalone MLX demo, Swift 4K, and unfused MLX.](assets/benchmarks.svg)

![Slow-motion replay on Apple M4 (16 GB). Swift generates 32 tokens in 1.69 ms and an empty Python process takes 14.05 ms.](assets/demo-speed-race.gif)

![Slow-motion replay on Apple M4 (16 GB). MonoKernel completes all 100 rollouts in 60.12 ms and FP16 has completed 1 of 100 at 100 ms.](assets/demo-100-rollouts.gif)

[Benchmark methods and full results](docs/EXPLAINER.md) · [Interactive explainer](docs/explainer.html)

## Where it fits

- **Many short rollouts.** Lower launch overhead leaves room for ranking or search across more candidates. The grid measures generation alone.
- **Offline edge features.** The macOS arm64 executable and compiled shader total **304.3 KiB** on Apple M4 (16 GB), with weights stored separately. The receipt App Clip example shows how to package a local feature. [MonoKernel Swift](https://github.com/deeflect/monokernel-swift)
- **MIDI continuation.** Tresillo uses a small offline transformer to extend drum grooves and piano phrases. The sub-millisecond Metal target is a bandwidth estimate. Timing inside a DAW remains unmeasured. [Tresillo](https://github.com/deeflect/tresillo)
- **Speculative drafting.** A small drafter can reuse weights from cache when its working set fits. End-to-end throughput also depends on the verifier and its acceptance rate.

The trained text benchmarks target TinyStories. The standalone Metal demos use synthetic weights to exercise the execution path.

## Run the demos

Python 3 is enough for the recorded timing replays. Run commands from the checkout root.

```sh
bash demos/faster_than_python.sh --replay-verified --iters 3
python3 demos/grid_100_demo.py --replay-verified --no-slowmo
python3 demos/race_demo.py --replay-verified
open docs/explainer.html
```

The startup script measures local Python and presents the recorded Apple M4 (16 GB) comparison separately in replay mode. Clone [MonoKernel Swift](https://github.com/deeflect/monokernel-swift) beside this checkout as `monokernel-swift` and omit `--replay-verified` for a same-host comparison on macOS with Xcode and NumPy. Clone [Tresillo](https://github.com/deeflect/tresillo) beside this checkout as `tresillo` to play the explainer’s WAV samples locally. A sibling named `monokernel-midi` also works.

On Apple Silicon, install MLX to run the standalone parity demo or run the race and grid with `--live-mlx`. No checkpoint download is required.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'mlx==0.32.5'
python3 demos/demo.py --tokens 48 --reps 20
```

## License

[Apache License 2.0](LICENSE) · [NOTICE](NOTICE) · [Trademark policy](TRADEMARK.md)
