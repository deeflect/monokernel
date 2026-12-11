# Why one 0.84 MB Metal kernel beats a 54 MB Transformer by 73.8x

On a Mac mini with **Apple M4 (16 GB)** (`applegpu_g16g`, MLX `0.32.5`), a well-optimized 8-layer FP16 Transformer (`27.01M` parameters, `54.02 MB`, static KV cache, `mx.fast` attention/RoPE/RMSNorm, and `mx.async_eval` pipelining) generates English stories at **4,357.2 chars/sec** (`1,198.2 tok/sec`) with a held-out validation loss of **0.8450 bits/byte** (`BPB`) on `263 KB` of TinyStoriesV2-GPT4.

On the same machine, dataset split, and greedy (`T = 0`) prompts:

- `exp_15_submb_turbo_2l_m4` (`1.94M` parameters, **0.841 MB** / `840,576` packed weight bytes) generates **321,554.0 chars/sec** (`45,163.7 tok/sec`, `22.1 us/tok` end-to-end including prefill and tokenizer) at **0.8388 BPB** (`-0.0062 BPB` better than the 54 MB FP16 baseline). That is a **73.798x** (`73.8x`) wall-clock speedup inside **2.23 MB** of peak Metal RAM.
- `exp_13_monokernel_2l_turbo_m4` (`3.87M` parameters, **1.654 MB** / `1,653,504` packed weight bytes) generates **248,712.7 chars/sec** (`30,311.9 tok/sec`, **57.081x** over FP16) at **0.7718 BPB** (`-0.0732 BPB` better than the 54 MB baseline, with zero greedy repetition loops on either benchmark prompt).

The 54 MB baseline is no strawman. It sustains `64.03 GB/s` of effective weight bandwidth, which is `77.1%` of the M4's empirical `84.0 GB/s` streaming DRAM ceiling (`5,654.6 chars/sec` theoretical FP16 limit). Reaching `73.8x` required breaking two sequential hardware walls on Apple Silicon: first the **DRAM bandwidth wall**, and then the **Metal kernel-launch and CPU-GPU synchronization wall**.

## 1. Cache behavior on Apple M4 (16 GB)

Autoregressive decoding at batch size 1 reads every active model weight on every generated token. When a checkpoint exceeds Apple M4's `16 MB` GPU L2 cache and `8.4 MB` System-Level Cache (SLC) cliff, each token streams the entire model across the unified DRAM bus and evicts the previous pass.

```text
APPLE M4 MEMORY HIERARCHY DURING BATCH=1 AUTOREGRESSIVE DECODE

  [10 GPU Cores: Threadgroup SRAM (~32 KB/core, microsecond-scale barriers)]
         |
         |  Per-Tile SubLN + FlashFFN activations stay here (0 global ff[] bytes)
         v
  [GPU L2 (16 MB) & System-Level Cache (~8.4 MB effective cliff)]
  +-------------------------------------------------------------------------+
  | exp_15 (0.841 MB) : [##...............................................] |
  | exp_13 (1.654 MB) : [####.............................................] |
  | exp_05 (5.609 MB) : [##############...................................] |
  +-------------------------------------------------------------------------+
         |
         |  8.4 MB SLC / 16 MB L2 CLIFF  (84.0 GB/s empirical streaming wall)
         v
  [Unified LPDDR5X DRAM : 64.03 GB/s achieved by exp_00 (77.1% of ceiling)]
  +-------------------------------------------------------------------------+
  | exp_00 (54.02 MB FP16) : 15.024 MB read from DRAM per emitted character |
  | [#####################################################################] |
  +-------------------------------------------------------------------------+
```

Three co-designed compression steps moved the model from `15.024 MB/char` in DRAM down to `0.130 MB/char` inside L2:

1. Linear projections in the 2-layer Transformer trunk quantize during training to `{-1, 0, +1}` (`1.58`-bit BitNet straight-through estimator QAT) and pack 16 weights into a single 32-bit `uint32` word (2 bits per weight) with one FP16 scale per output row. Keeping SubLN normalization local to each `64`-dim attention head and each `128`-neuron FFN tile allows the GPU to normalize activations inside threadgroup SRAM without ever writing or reading a global `ff[2048]` intermediate buffer.
2. Transposing the `16,384`-token 4-bit (`group_size = 64`) tied embedding and LM head into `[V // 32, K_pack, 32]` layout eliminates the scattered row reads of standard row-major tables: all 32 lanes of an Apple GPU simdgroup read one contiguous `128`-byte cache line per step at `100+ GB/s`. Precomputing the activation group sums `tg_hsum[g] = sum(h[64g .. 64g+63])` once in SRAM reduces affine dequantization across all `16,384` vocabulary rows to `dot(h, q) * scale + tg_hsum * bias`. At `d_res = 64` (`exp_15`), each row of the `16,384`-way LM head fits in a single quantization group (`0.590 MB`) and scans in `7.71 us` on M4 (`18.07 us -> 5.82 us` in isolated `d_res = 128 -> 64` silicon probes).
3. Two-Stage Leading-Space SuperBPE-16384 (`data/train.txt` only, leading-space multi-word merges with lossless UTF-8 byte round-trip) raises payload density from BPE-4096's `3.60` characters per token to `7.72-8.21` characters per token. Distilling from a two-architecture teacher ensemble (`exp_05` + `exp_07`, `0.7224 BPB`) under 4-bit QAT-STE lets `1.65 MB` `exp_13` reach `0.7718 BPB`, beating the `54.02 MB` 8-layer FP16 baseline by `0.0732 BPB` with `32.7x` fewer weight bytes.

## 2. Why one persistent Metal dispatch eliminates the launch wall

Shrinking weights below `8.4 MB` exposed a second bottleneck. Once weights sit inside L2/SLC, GPU compute per token takes tens of microseconds, while macOS host-to-GPU scheduling costs hundreds of microseconds:

- Every synchronous `mx.eval()` round-trip across the host runtime and Metal command buffer incurs a `500-650 us` wakeup floor (`exp_03` pre-training hardware profile).
- Standard MLX token decoding launches `65+` separate Metal kernels per token (`exp_00`).
- Progressive kernel fusion steadily raised speed as launch counts fell: `19` kernels/token (`exp_04`, `40.8k ch/s`), `14` kernels/token (`exp_05`, `54.2k ch/s`), `9` kernels/token (`exp_06`, `57.4k ch/s`), `5` pure Metal kernels (`exp_08`, `108.1k ch/s`), and `3` pure Metal kernels (`exp_09`, `140.7k ch/s`, `56.2 us/tok`). Even at 3 kernels per token, inter-kernel dispatch and global buffer handoffs still consumed roughly `45%` of wall-clock time.

`MonoKernel` (`exp_10` through `exp_15`) collapses the entire generation into **one persistent cooperative `mx.fast.metal_kernel` launch per story**:

```text
STANDARD STEP-BY-STEP DECODE (65+ Metal launches * 45 tokens = ~3,000+ dispatches)
CPU: [queue T0]----[wake/sync]----[queue T1]----[wake/sync]----[queue T2]...
GPU:     [k1][k2]..[k65]   (idle)     [k1][k2]..[k65]   (idle)     [k1]...

MONOKERNEL PERSISTENT COOPERATIVE DISPATCH (1 Metal launch for the entire story)
CPU: [1 launch]......................................................[read tokens]
GPU: [SRAM Init + 1-Bar Prefill][Tok 0: L0->Bar->L1->Bar->LM->Bar][Tok 1]..[EOT]
```

Inside that single launch, **20 co-resident threadgroups** (`N_TG = 20`, each with `8` simdgroups = `160` simdgroups / `5,120` threads) stay alive on M4's 10 GPU cores from prompt prefill until exact `<|endoftext|>` or character-budget termination:

```text
       20 THREADGROUPS = EXACT 2 TGs PER CORE ON APPLE M4'S 10 GPU CORES
  +-----------------------------------+   +-------------------------------------+
  | TGs 0..3 : 4 FlashGQA Head Cores  |   | TGs 4..19 : 16 FlashFFN Tile Cores  |
  | - 1-wave ternary QKV (sg 0..5)    |   | - Parallel Gate (sg 0..3)           |
  | - Hoisted inv_freq RoPE + KV write|   |         || Up   (sg 4..7)           |
  | - 8-way Split-Time online GQA     |   | - Per-Tile SubLN(128) in <9 KB SRAM |
  | - Per-Head SubLN(64) in SRAM      |   | - 2-way or 4-way Split-K Down_proj  |
  | - Split-K O_proj + residual (h=0) |   |   (all 256 threads active, 0 idle)  |
  +-----------------+-----------------+   +------------------+------------------+
                    |                                        |
                    +-------------------+--------------------+
                                        v
     [Cache-Line-Separated Device Barrier: bar_cnt @ +0B, bar_gen @ +128B (1.26 us)]
     [atomic_thread_fence(mem_device, memory_order_seq_cst, thread_scope_device)]
                                        |
                                        v
     [Reduce 20 partials -> Layer 1 -> Final RMSNorm -> 160-SG 4b LM16384 -> Argmax]
```

Three Apple M4 hardware findings made this persistent loop deterministic and fast:

| Hardware finding | Measured effect on Apple M4 (16 GB) |
|---|---|
| **Exact 10-core balance (`N_TG = 20`)** | At `N_TG = 16` (`d_ff = 1536`, `exp_11`), 6 GPU cores ran 2 TGs while 4 cores ran 1 TG, stalling every barrier on the 2-TG cores. Expanding `d_ff` by `+33%` to `2048` (`N_TG = 20`, exact 2 TGs/core in `exp_13`) cut 45-token decode time from `1.441 ms` to `1.327 ms` (`8.6%` faster with a larger network). |
| **Metal 3 `seq_cst` device fences + split cache lines** | Metal 3 device atomics only expose `memory_order_relaxed`. Placing `atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)` before arrival and after wake guarantees L2 visibility (`50/50` identical runs), and separating `bar_cnt` (`+0 B`) from `bar_gen` (`+128 B`) eliminates L2 false sharing (`1.26 us` per barrier). |
| **Why L2-resident megakernels reject speculative trees (`exp_14`)** | `exp_14` embedded a 100% bit-exact (`12/12` prompts) `B = 4` Eagle-1 + SL5k speculative tree inside 1 persistent dispatch (`1.54 tok/pass`, `11.91 chars/pass`), yet ran at `138,861.3 ch/s` (`61.9 us/tok`) vs `exp_13`'s `248,712.7 ch/s` (`33.0 us/tok`). Holding 4 candidate branches in SRAM/registers lowered occupancy (`59.1 us` verify + `36.3 us` draft), proving that sub-2-MB M4 megakernels are register- and barrier-bound rather than memory-bound. Cutting register pressure and `d_res` to `64` directly produced `exp_15` (`321,554.0 ch/s`, `22.1 us/tok`). |

## 3. Live demos and Swift runtime on Apple M4 (16 GB)

| Run | Measured result | Scope |
| --- | --- | --- |
| [Standalone MLX demo](../demos/demo.py) | **1.65 ms** (**29,169 tok/s**, **34.3 µs/tok**) vs **33.38 ms** (**1,438 tok/s**) unfused, **20.29×** faster | 48/48 exact token match, 20/20 deterministic runs. |
| [100-rollout grid](../demos/grid_100_demo.py) | **60.12 ms** (**0.601 ms/rollout**) vs **8,455 ms** (**84.6 ms/rollout**) for 54.02 MB FP16, **140.6×** faster | Synthetic 320-character target. The 0.84 MB `exp_15` layout submits one dispatch per rollout with two slots of host-side pipelining. FP16 completes **1/100** by **100 ms**. |
| [Swift startup comparison](../demos/faster_than_python.sh) | **1.69 ms** Swift wall time vs **14.05 ms** Python startup, **8.3×** faster | Swift generates 32 tokens in one dispatch from the warmed 4K model. `python3 -c "pass"` measures an empty process through exit, median of 15 spawns. |
| BitNet-2B with `mlx-lm` | **4.73×** prefill (**127 → 603 tok/s**), **1.42×** decode (**58 → 82.4 tok/s**), **2.29×–4.23×** for zero-repack batched projections | Separate integration benchmark on the same hardware. |

The GIFs interpolate progress between the recorded comparison points. The terminal grid’s default replay estimates **99.52 ms** for 100 × 320 characters from the measured **321,554.0 ch/s** TinyStories rate. Run the grid with `--live-mlx` to collect fresh completion timestamps.

The [Swift runtime](https://github.com/deeflect/monokernel-swift) combines a stripped macOS arm64 executable (**227,128 B**, **221.8 KiB**) with a precompiled `.metallib` (**84,462 B**, **82.5 KiB**) for **311,590 B (304.3 KiB)**. Zero-copy `mmap` took **0.07–0.18 ms**. The 4K file is **768.0 KB** with **750.8 KB** active, and the 16K file is **1,680.0 KB** with **1,614.8 KB** active.

| Vocabulary | Mode | GPU | Wall | Throughput |
| --- | --- | ---: | ---: | ---: |
| 4K | One dispatch | 1.34 ms | 1.69 ms | 18,913 tok/s |
| 4K | `.chunkedSafe(16)` with ICB | 2.10 ms | 3.19 ms | 10,019 tok/s |
| 16K | One dispatch | 1.78 ms | 2.18 ms | 14,690 tok/s |
| 16K | `.chunkedSafe(16)` with ICB | 2.53 ms | 3.74 ms | 8,551 tok/s |

Each generation emitted 32 tokens. Peak process `phys_footprint` was **51.80 MB** for both vocabularies. The Swift suite passed **10/10** tests with **267/267** exact Python-to-Metal token checks.

## 4. Why a 512-token vocabulary unlocked a 1.31 MiB, 6-layer MIDI Transformer

In sub-2-MB English models, the `16,384`-token vocabulary table dominates the byte budget. In `exp_15` (`0.841 MB`), the 4-bit tied `LM16384` table consumes `0.590 MB` (`70.2%` of all weights), leaving `0.251 MB` for the two Transformer layers. At `d_model = 256`, an untied `V = 16,384` model spends **77.74%** of a `5.306 MiB` packed checkpoint (`4,325,376 B`) on embeddings and the output head alone.

Symbolic music needs no subword dictionary. `MonoKernel-MIDI` uses an exact **V = 512** REMI vocabulary (`88` piano pitches, `61` General MIDI drums, `32` bar positions, `8` velocity bins, `16` duration bins, `32` tempo bins, `145` chords, `24` keys, `24` styles, `16` micro-timing shifts, and `66` structural/mode tokens), cutting vocabulary storage by **32x**:

```text
PACKED WEIGHT BUDGET AT d_model = 256 (5-per-byte 1.58-bit body + 4-bit head)

English V = 16,384  (5.306 MiB / 5,563,982 B total)
  [22.3% 6L Body (1.18 MiB)] [========== 77.7% Vocab Emb + LM Head (4.13 MiB) ==========]

Symbolic MIDI V = 512  (1.310 MiB / 1,373,774 B total : 4.05x smaller)
  [==================== 90.2% 6-Layer Transformer Body (1.18 MiB) ====================][9.8%]
                                                                              Vocab (132 KiB)
```

Flipping `90.16%` of the cache budget back into attention and SwiGLU layers fits a **6-layer, 6.17M-parameter Transformer** (`d = 256, H = 4/2 GQA, d_ff = 1024, T = 512`) inside **1.310 MiB** (`1,373,774 B` packed 5-per-byte, or `1.591 MiB` / `1,668,668 B` in 2-bit Metal SIMD; `32.20%` learned ternary zeros).

Trained and evaluated on a **Colab NVIDIA L4** using Google Magenta Groove MIDI (`1,150` drum performances) and MAESTRO v3.0.0 (`520` concert piano performances), `1,800` steps of Stage 2 1.58-bit STE QAT recovered zero-shot quantization loss (`5.326` balanced PPL) and **beat the 11.771 MiB Stage 1 FP16 baseline** at `8.98x` smaller footprint:

- On the Groove MIDI held-out test split (`445` windows), the reloaded `1.310 MiB` `.mkmd` binary achieved `NLL 0.8525` (**PPL 2.346**) vs `NLL 0.8730` (`PPL 2.394`) in `11.771 MiB` FP16, with `99.78%` valid note syntax and `0.898` adjacent-bar groove similarity.
- On the MAESTRO v3 held-out test split (`2,837` windows), the `1.310 MiB` `.mkmd` binary achieved `NLL 1.6472` (**PPL 5.192**) vs `NLL 1.7053` (`PPL 5.503`) in `11.771 MiB` FP16, with `95.72%` in-scale notes, `82.21%` chord-tone match, and `4.43` mean polyphony.
- For real-time CoreAudio AUv3 deployment, `auv3_swift/` pairs a lock-free SPSC ring buffer (zero allocations or locks on `internalRenderBlock`) with a single `256`-thread persistent Metal kernel (`~11 KB` SRAM). The [Tresillo cache-bandwidth model](https://github.com/deeflect/tresillo/blob/master/EXPERIMENTS.md#6-latency-model-and-auv3--metal-verification) estimates **0.196 ms** per 32 tokens for the 2-bit checkpoint on Apple M4 (16 GB) at an assumed 400 GB/s. The 64-sample audio buffer lasts 1.333 ms at 48 kHz. DAW latency remains unmeasured.

## 5. Measured progression on Apple M4 (16 GB) (`exp_00` to `exp_15`)

Every row comes from `mlx-breakthrough/results.jsonl` on the same Apple M4 (16 GB) Mac mini.

| Exp | Architecture & Metal execution | Params | Active MB | Val BPB | Chars/sec | Tok/sec | MB/char | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `exp_00` | 8L FP16 AR baseline (`d=512`, static KV, `async_eval`) | 27.01M | 54.02 | 0.8450 | 4,357.2 | 1,198.2 | 15.024 | 1.00x |
| `exp_01` | 8L 1.58b QAT + V5 2b Metal + Eagle-3 `K=5` | 28.08M | 8.13 | 0.8108 | 8,349.0 | 2,191.6 | 0.600 | 1.92x |
| `exp_02` | 8L 1.58b V6 `simdgroup_half8x8` + DeltaNet + `B=16` diffusion | 27.16M | 7.77 | 1.1978 | 1,651.2 | 587.3 | 2.694 | 0.38x |
| `exp_03` | 4L Wide GQA 1.58b V5 + 2-Stage SuperBPE-8192 | 22.95M | 7.45 | 0.8009 | 21,962.2 | 3,213.1 | 1.085 | 5.04x |
| `exp_04` | 3L GQA + All-Fused V8 Metal (19k/tok) + SuperBPE-16k 3b + `PipeD2` | 18.62M | 6.28 | 0.7944 | 40,837.6 | 4,977.1 | 0.844 | 9.37x |
| `exp_05` | 2L Wide GQA + V8 Metal (14k/tok) + SuperBPE-16k 3b + `PipeD2` | 16.00M | 5.61 | 0.7792 | 54,205.1 | 6,436.9 | 0.741 | 12.44x |
| `exp_06` | Fused Conv4 induction + 1L GQA + V9 Metal (9k/tok) | 12.98M | 4.84 | 0.7762 | 57,418.8 | 8,539.1 | 0.739 | 13.18x |
| `exp_07` | 2L Parallel-Block V10 (3k/layer) + Conv4 (`d=256`) | 6.95M | 2.55 | 0.7803 | 80,064.2 | 9,474.2 | 0.379 | 18.38x |
| `exp_08` | 1L V12: 5 pure Metal kernels total (0 MLX ops in decode loop) | 5.97M | 2.30 | 0.8002 | 108,053.3 | 14,236.5 | 0.341 | 24.80x |
| `exp_09` | 1L TriKernel V14-KD: 3 pure Metal kernels + coalesced 4b LM16k | 3.38M | 1.52 | 0.7966 | 140,665.3 | 17,802.1 | 0.258 | 32.28x |
| `exp_10` | 1L MonoKernel V14b: **1 persistent Metal launch/story** + FlashFFN | 2.99M | 1.42 | 0.7933 | 244,134.0 | 33,944.0 | 0.193 | 56.03x |
| `exp_11` | 2L MonoKernel V15: 2-layer persistent megakernel (`N_TG=16`) | 3.48M | 1.55 | **0.7710** | 197,340.5 | 27,682.0 | 0.218 | 45.29x |
| `exp_12` | 2L Hourglass V16: `64x` hourglass (`d_res=64, d_ff=4096, 20x8-SG`) | 2.73M | 1.06 | 0.8300 | 288,602.4 | 43,064.0 | 0.155 | 66.24x |
| `exp_13` | **2L Turbo V17: full-rank `d_res=128`, `20x8-SG` (Pareto King)** | 3.87M | 1.65 | **0.7718** | **248,712.7** | 30,311.9 | 0.214 | **57.08x** |
| `exp_14` | 2L MonoSpec V18: 1-dispatch `B=4` self-speculative tree (diagnostic) | 4.20M | 1.97 | 0.7718 | 138,861.3 | 16,923.7 | 0.165 | 31.87x |
| `exp_15` | **2L SubMB-Turbo V18: sub-1-MB `d_res=64`, `20x8-SG` (Speed King)** | 1.94M | **0.84** | 0.8388 | **321,554.0** | **45,163.7** | **0.130** | **73.80x** |
