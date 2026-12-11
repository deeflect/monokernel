"""MonoKernel-M4 Standalone Reproducible Showcase Demo (Apache 2.0).

Demonstrates the core Apple Silicon persistent cooperative Metal megakernel
architecture behind MonoKernel-2L (`exp_11`..`exp_13`) in a single, readable,
self-contained script with ZERO external checkpoint downloads:

  - 2-Layer 1.58-bit Ternary FlashFFN (`d_res=128, d_ff=2048`, Per-Tile SubLN)
  - Coalesced 4-bit (`gs=64`) Tied Embedding + LM Head (`V=16,384`)
  - ONE SINGLE persistent Metal dispatch (`N_TG = 16` TGs × 4 simdgroups)
    generating `max_toks` autoregressive tokens end-to-end with lock-free
    device-memory barriers and ZERO inter-token CPU/MLX launches!

Verifies:
  1. 100% token-for-token exactness vs step-by-step MLX reference.
  2. 20/20 consecutive barrier determinism (zero race conditions).
  3. Live throughput (`tok/s`, `us/tok`, speedup vs unfused MLX decode).

Usage:
  python3 demos/demo.py
  python3 demos/demo.py --tokens 64 --reps 20
"""

from __future__ import annotations

import argparse
import time
import mlx.core as mx


# ---------------------------------------------------------------------------
# Weight Packers (1.58-bit Ternary + Coalesced 4-bit gs=64)
# ---------------------------------------------------------------------------
def pack_ternary_u32(trits: mx.array) -> mx.array:
    """Pack `(N, K)` int8 trits in `{-1, 0, +1}` into `(N, K // 16)` uint32."""
    n, k = trits.shape
    codes = (trits.astype(mx.int32) + 1).astype(mx.uint32).reshape(n, k // 16, 16)
    shifts = (mx.arange(16, dtype=mx.uint32) * 2).reshape(1, 1, 16)
    return mx.sum(codes << shifts, axis=-1).astype(mx.uint32)


def pack_emb4_coalesced(w_f16: mx.array):
    """Quantize `(V, 128)` FP16 -> MLX 4-bit (`gs=64`) + coalesced `[V//32, 16, 32]`."""
    wq, s, b = mx.quantize(w_f16, group_size=64, bits=4)
    v, kp = wq.shape
    w_c = mx.contiguous(wq.reshape(v // 32, 32, kp).transpose(0, 2, 1))
    s_c = mx.contiguous(s.reshape(v // 32, 32, kp // 8).transpose(0, 2, 1)).astype(mx.float16)
    b_c = mx.contiguous(b.reshape(v // 32, 32, kp // 8).transpose(0, 2, 1)).astype(mx.float16)
    return w_c, s_c, b_c, wq, s, b


# ---------------------------------------------------------------------------
# Persistent Cooperative 2-Layer Metal Megakernel (1 Dispatch Per Generation!)
#   Grid: N_TG = 16 TGs x 128 threads (4 simdgroups/TG = 64 simdgroups total)
#   Each TG owns 128 FlashFFN neurons (16 * 128 = 2048) + 1/16th of LM16384!
# ---------------------------------------------------------------------------
_DEMO_MONOKERNEL_SRC = r"""
threadgroup half tg_x[128];
threadgroup half tg_h[128];
threadgroup half tg_ff[128];
threadgroup float tg_inv_rms;
threadgroup float tg_hsum[2];
threadgroup float sg_sq[4];
threadgroup float sg_mv[4];
threadgroup uint sg_mi[4];

uint lane  = thread_position_in_threadgroup.x;
uint sg_id = thread_position_in_threadgroup.y;
uint tid   = sg_id * 32u + lane;
uint tg_id = threadgroup_position_in_grid.x;
const uint n_tgs = N_TG;
const uint n_blocks = emb_w_shape[0];
const threadgroup half4* h4 = (const threadgroup half4*)tg_h;

device atomic_uint* bar_cnt = (device atomic_uint*)state_buf;
device atomic_uint* bar_gen = (device atomic_uint*)(state_buf + 1u);
device uint* cur_tok_ptr    = (device uint*)(state_buf + 2u);
device float* s1_v          = (device float*)(state_buf + 64u);
device uint* s1_i           = (device uint*)(state_buf + 128u);
device half* partials       = (device half*)(state_buf + 256u); // 2 layers x n_tgs x 128 halves

const uint max_toks = uint(meta[0]);
const uint start_tok = uint(meta[1]);

if (tg_id == 0u && tid == 0u) {
    cur_tok_ptr[0] = start_tok;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Persistent device-memory barrier helper (Metal only has memory_order_relaxed on atomics,
// so seq_cst device-scope fences before arrival and after wake enforce full L2 visibility!)
#define DEVICE_BARRIER() do { \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (tid == 0u) { \
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); \
        uint g = atomic_load_explicit(bar_gen, memory_order_relaxed); \
        uint c = atomic_fetch_add_explicit(bar_cnt, 1u, memory_order_relaxed) + 1u; \
        if (c == n_tgs) { \
            atomic_store_explicit(bar_cnt, 0u, memory_order_relaxed); \
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); \
            atomic_store_explicit(bar_gen, g + 1u, memory_order_relaxed); \
        } else { \
            while (atomic_load_explicit(bar_gen, memory_order_relaxed) == g) {} \
        } \
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
} while (0)

// =============== PERSISTENT AUTOREGRESSIVE DECODE LOOP ===============
for (uint step = 0u; step < max_toks; ++step) {
    uint tok_id = (step == 0u) ? start_tok : cur_tok_ptr[0];

    // 1. Cooperative 16-thread 4-bit Embedding Lookup (gs=64) directly into SRAM
    if (tid < 16u) {
        uint blk = tok_id >> 5;
        uint sub = tok_id & 31u;
        uint p = emb_w[blk * (16u * 32u) + tid * 32u + sub];
        uint gi = tid >> 3;
        uint sb = blk * (2u * 32u) + gi * 32u + sub;
        half sc = emb_s[sb];
        half bi = emb_b[sb];
        uint base = tid * 8u;
        for (uint j = 0u; j < 8u; ++j) {
            tg_x[base + j] = half(float((p >> (j * 4u)) & 15u)) * sc + bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Execute BOTH Transformer FlashFFN Layers Inside the Same Megakernel!
    for (uint layer = 0u; layer < 2u; ++layer) {
        // 2a. Cooperative SRAM RMSNorm over tg_x[128]
        float sq = float(tg_x[tid]) * float(tg_x[tid]);
        sq = simd_sum(sq);
        if (lane == 0u) sg_sq[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_h[tid] = half(float(tg_x[tid]) * tg_inv_rms * float(rn_w[layer * 128u + tid]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. FlashFFN: 1 thread/neuron computes Gate(128) & Up(128) -> SiLU*Up in SRAM!
        //     ZERO global ff[2048] tensor ever written to DRAM!
        uint neuron = tg_id * 128u + tid;
        uint row_g = (layer * (N_TG * 128u) + neuron) * 8u; // K_pack = 128 / 16 = 8
        float ag = 0.0f, au = 0.0f;
        for (uint kp = 0u; kp < 8u; ++kp) {
            uint pg = w_gate[row_g + kp];
            uint pu = w_up[row_g + kp];
            uint xb = kp * 4u;
            half4 x0 = h4[xb], x1 = h4[xb + 1u], x2 = h4[xb + 2u], x3 = h4[xb + 3u];
            ag += metal::dot(float4(x0), float4(ushort4(pg & 3u, (pg >> 2) & 3u, (pg >> 4) & 3u, (pg >> 6) & 3u)) - 1.0f)
                + metal::dot(float4(x1), float4(ushort4((pg >> 8) & 3u, (pg >> 10) & 3u, (pg >> 12) & 3u, (pg >> 14) & 3u)) - 1.0f)
                + metal::dot(float4(x2), float4(ushort4((pg >> 16) & 3u, (pg >> 18) & 3u, (pg >> 20) & 3u, (pg >> 22) & 3u)) - 1.0f)
                + metal::dot(float4(x3), float4(ushort4((pg >> 24) & 3u, (pg >> 26) & 3u, (pg >> 28) & 3u, (pg >> 30) & 3u)) - 1.0f);
            au += metal::dot(float4(x0), float4(ushort4(pu & 3u, (pu >> 2) & 3u, (pu >> 4) & 3u, (pu >> 6) & 3u)) - 1.0f)
                + metal::dot(float4(x1), float4(ushort4((pu >> 8) & 3u, (pu >> 10) & 3u, (pu >> 12) & 3u, (pu >> 14) & 3u)) - 1.0f)
                + metal::dot(float4(x2), float4(ushort4((pu >> 16) & 3u, (pu >> 18) & 3u, (pu >> 20) & 3u, (pu >> 22) & 3u)) - 1.0f)
                + metal::dot(float4(x3), float4(ushort4((pu >> 24) & 3u, (pu >> 26) & 3u, (pu >> 28) & 3u, (pu >> 30) & 3u)) - 1.0f);
        }
        float gv = ag * float(s_gate[layer * (N_TG * 128u) + neuron]);
        float uv = au * float(s_up[layer * (N_TG * 128u) + neuron]);
        float act = (gv / (1.0f + metal::exp(-gv))) * uv;

        // 2c. Exact Per-Tile SubLN(128) strictly in SRAM (ZERO cross-TG sync!)
        float fsq = simd_sum(act * act);
        if (lane == 0u) sg_sq[sg_id] = fsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_ff[tid] = half(act * tg_inv_rms);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2d. Down_proj tile: 128 threads -> 128 output dims for this TG's 128 neurons
        const threadgroup half4* ff4 = (const threadgroup half4*)tg_ff;
        uint d_base = ((layer * N_TG + tg_id) * 128u + tid) * 8u;
        float ad = 0.0f;
        for (uint kp = 0u; kp < 8u; ++kp) {
            uint pd = w_down[d_base + kp];
            uint xb = kp * 4u;
            ad += metal::dot(float4(ff4[xb]),      float4(ushort4(pd & 3u, (pd >> 2) & 3u, (pd >> 4) & 3u, (pd >> 6) & 3u)) - 1.0f)
                + metal::dot(float4(ff4[xb + 1u]), float4(ushort4((pd >> 8) & 3u, (pd >> 10) & 3u, (pd >> 12) & 3u, (pd >> 14) & 3u)) - 1.0f)
                + metal::dot(float4(ff4[xb + 2u]), float4(ushort4((pd >> 16) & 3u, (pd >> 18) & 3u, (pd >> 20) & 3u, (pd >> 22) & 3u)) - 1.0f)
                + metal::dot(float4(ff4[xb + 3u]), float4(ushort4((pd >> 24) & 3u, (pd >> 26) & 3u, (pd >> 28) & 3u, (pd >> 30) & 3u)) - 1.0f);
        }
        float out_p = ad * float(s_down[layer * 128u + tid]);
        if (tg_id == 0u) out_p += float(tg_x[tid]); // fold residual into TG 0's partial
        device half* p_layer = partials + layer * (n_tgs * 128u);
        p_layer[tg_id * 128u + tid] = half(out_p);

        DEVICE_BARRIER();

        // 2e. Reduce all N_TG partials directly into tg_x[128] for next layer / LM head!
        float sum = 0.0f;
        for (uint t = 0u; t < n_tgs; ++t) {
            sum += float(p_layer[t * 128u + tid]);
        }
        tg_x[tid] = half(sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Final SRAM RMSNorm + Group-Sum Precompute for Coalesced 4-bit LM16384
    float fsq = simd_sum(float(tg_x[tid]) * float(tg_x[tid]));
    if (lane == 0u) sg_sq[sg_id] = fsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    half nh = half(float(tg_x[tid]) * tg_inv_rms * float(nf_w[tid]));
    tg_h[tid] = nh;
    float gsum = simd_sum(float(nh));
    if (lane == 0u) sg_sq[sg_id] = gsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        tg_hsum[0] = sg_sq[0] + sg_sq[1];
        tg_hsum[1] = sg_sq[2] + sg_sq[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Coalesced 4-bit LM16384 (128-byte aligned!) + Fused Stage-1 Argmax
    float best_v = -INFINITY;
    uint best_i = 0u;
    uint total_sgs = n_tgs * 4u;
    for (uint blk = tg_id * 4u + sg_id; blk < n_blocks; blk += total_sgs) {
        const device uint* wp = emb_w + blk * (16u * 32u) + lane;
        const device half* sp = emb_s + blk * (2u * 32u) + lane;
        const device half* bp = emb_b + blk * (2u * 32u) + lane;
        float acc = 0.0f;
        for (uint g = 0u; g < 2u; ++g) {
            float4 ga = float4(0.0f);
            uint hbase = g * 16u;
            uint wbase = g * 8u;
            for (uint j = 0u; j < 8u; ++j) {
                uint p = wp[(wbase + j) * 32u];
                ga += float4(h4[hbase + j * 2u])      * float4(ushort4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u));
                ga += float4(h4[hbase + j * 2u + 1u]) * float4(ushort4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, (p >> 28) & 15u));
            }
            float gdot = ga.x + ga.y + ga.z + ga.w;
            acc += gdot * float(sp[g * 32u]) + tg_hsum[g] * float(bp[g * 32u]);
        }
        uint row = blk * 32u + lane;
        if (acc > best_v || (acc == best_v && row < best_i)) {
            best_v = acc;
            best_i = row;
        }
    }
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sg_mv[sg_id] = best_v; sg_mi[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sg_mv[0]; uint bi = sg_mi[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sg_mv[s] > bv || (sg_mv[s] == bv && sg_mi[s] < bi)) { bv = sg_mv[s]; bi = sg_mi[s]; }
        }
        s1_v[tg_id] = bv;
        s1_i[tg_id] = bi;
    }

    // 5. Barrier + Stage-2 Argmax -> Emit Token & Feed Directly Into Step + 1!
    DEVICE_BARRIER();
    if (tg_id == 0u && tid == 0u) {
        float bv = s1_v[0]; uint bi = s1_i[0];
        for (uint t = 1u; t < n_tgs; ++t) {
            if (s1_v[t] > bv || (s1_v[t] == bv && s1_i[t] < bi)) { bv = s1_v[t]; bi = s1_i[t]; }
        }
        out_toks[step] = bi;
        cur_tok_ptr[0] = bi;
    }
    DEVICE_BARRIER();
}
#undef DEVICE_BARRIER
"""

_K_DEMO_MONO = mx.fast.metal_kernel(
    name="monokernel_showcase_2l_demo",
    input_names=[
        "emb_w", "emb_s", "emb_b",
        "rn_w", "nf_w",
        "w_gate", "s_gate", "w_up", "s_up", "w_down", "s_down",
        "meta", "state_buf",
    ],
    output_names=["out_toks"],
    source=_DEMO_MONOKERNEL_SRC,
)


def _rms_norm_ref(x: mx.array, w: mx.array | None = None, eps: float = 1e-5) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv
    if w is not None:
        y = y * w.astype(mx.float32)
    return y.astype(mx.float16)


def _ref_generate_mlx(
    start_tok: int,
    max_toks: int,
    emb_wq: mx.array,
    emb_s: mx.array,
    emb_b: mx.array,
    rn_w: mx.array,
    nf_w: mx.array,
    wg_f16: mx.array,
    sg_f16: mx.array,
    wu_f16: mx.array,
    su_f16: mx.array,
    wd_f16: mx.array,
    sd_f16: mx.array,
) -> list[int]:
    """Standard step-by-step MLX decode reference (same weights, unfused ops)."""
    tok = mx.array([start_tok], dtype=mx.uint32)
    out = []
    for _ in range(max_toks):
        x = mx.dequantize(emb_wq[tok], emb_s[tok], emb_b[tok], group_size=64, bits=4)[0]
        for l in range(2):
            h = _rms_norm_ref(x, rn_w[l])
            g = (h.astype(mx.float32) @ wg_f16[l].astype(mx.float32).T) * sg_f16[l].astype(mx.float32)
            u = (h.astype(mx.float32) @ wu_f16[l].astype(mx.float32).T) * su_f16[l].astype(mx.float32)
            act = (g * mx.sigmoid(g) * u).reshape(16, 128)
            ff = _rms_norm_ref(act, None).reshape(16, 128)
            partials = mx.einsum("tk,tok->to", ff.astype(mx.float32), wd_f16[l].astype(mx.float32)) * sd_f16[l].astype(mx.float32)
            partials = mx.concatenate([partials[:1] + x.astype(mx.float32)[None, :], partials[1:]], axis=0).astype(mx.float16)
            x = mx.sum(partials.astype(mx.float32), axis=0).astype(mx.float16)
        nh = _rms_norm_ref(x, nf_w)
        logits = mx.quantized_matmul(nh[None, :], emb_wq, emb_s, emb_b, transpose=True, group_size=64, bits=4)[0]
        tok = mx.argmax(logits).reshape(1).astype(mx.uint32)
        mx.eval(tok)
        out.append(int(tok[0].item()))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="MonoKernel-M4 standalone 1-dispatch 2-layer megakernel demo")
    p.add_argument("--tokens", type=int, default=48, help="Tokens per single megakernel launch")
    p.add_argument("--reps", type=int, default=20, help="Benchmark repetitions")
    args = p.parse_args()

    mx.random.seed(42)
    n_tg = 16
    d_res = 128
    d_ff = n_tg * 128  # 2048
    vocab = 16384

    print(f"=== MonoKernel-M4 Standalone Demo (2L, d={d_res}, d_ff={d_ff}, V={vocab}, N_TG={n_tg}) ===")
    device = mx.device_info()
    memory_gb = device["memory_size"] // (1024 ** 3)
    print(f'Measured on {device["device_name"]} ({memory_gb} GB)')

    # Create synthetic weights (1.58-bit ternary trunk + 4-bit tied LM16384)
    emb_f16 = (mx.random.normal((vocab, d_res)) * 0.25).astype(mx.float16)
    emb_wc, emb_sc, emb_bc, emb_wq, emb_s, emb_b = pack_emb4_coalesced(emb_f16)
    rn_w = (mx.ones((2, d_res)) + mx.random.normal((2, d_res)) * 0.05).astype(mx.float16)
    nf_w = (mx.ones((d_res,)) + mx.random.normal((d_res,)) * 0.05).astype(mx.float16)

    wg_trits = mx.random.randint(-1, 2, shape=(2, d_ff, d_res)).astype(mx.int8)
    wu_trits = mx.random.randint(-1, 2, shape=(2, d_ff, d_res)).astype(mx.int8)
    wd_trits = mx.random.randint(-1, 2, shape=(2, n_tg, d_res, 128)).astype(mx.int8)

    wg_u32 = pack_ternary_u32(wg_trits.reshape(-1, d_res))
    wu_u32 = pack_ternary_u32(wu_trits.reshape(-1, d_res))
    wd_u32 = pack_ternary_u32(wd_trits.reshape(-1, 128))

    s_gate = (mx.ones((2, d_ff)) * 0.04).astype(mx.float16)
    s_up = (mx.ones((2, d_ff)) * 0.04).astype(mx.float16)
    s_down = (mx.ones((2, d_res)) * 0.03).astype(mx.float16)

    wg_f16 = wg_trits.astype(mx.float16)
    wu_f16 = wu_trits.astype(mx.float16)
    wd_f16 = wd_trits.astype(mx.float16)

    state_buf = mx.zeros((256 + 2 * n_tg * d_res,), dtype=mx.uint32)
    meta = mx.array([args.tokens, 137], dtype=mx.uint32)
    mx.eval(emb_wc, emb_sc, emb_bc, emb_wq, emb_s, emb_b, rn_w, nf_w, wg_u32, wu_u32, wd_u32, s_gate, s_up, s_down, state_buf, meta)

    active_mb = (emb_wc.nbytes + emb_sc.nbytes + emb_bc.nbytes + wg_u32.nbytes + wu_u32.nbytes + wd_u32.nbytes) / 1e6
    print(f"Active packed weights: {active_mb:.2f} MB (L2/SLC resident)")

    def run_mono() -> mx.array:
        return _K_DEMO_MONO(
            inputs=[
                emb_wc, emb_sc, emb_bc,
                rn_w.reshape(-1), nf_w,
                wg_u32.reshape(-1), s_gate.reshape(-1),
                wu_u32.reshape(-1), s_up.reshape(-1),
                wd_u32.reshape(-1), s_down.reshape(-1),
                meta, state_buf,
            ],
            template=[("N_TG", n_tg)],
            grid=(n_tg * 32, 4, 1),
            threadgroup=(32, 4, 1),
            output_shapes=[(args.tokens,)],
            output_dtypes=[mx.uint32],
        )[0]

    # 1. Exactness vs unfused MLX reference
    ref_toks = _ref_generate_mlx(137, args.tokens, emb_wq, emb_s, emb_b, rn_w, nf_w, wg_f16, s_gate, wu_f16, s_up, wd_f16, s_down)
    mono_out = run_mono()
    mx.eval(mono_out)
    mono_toks = [int(x) for x in mono_out.tolist()]
    n_match = sum(a == b for a, b in zip(ref_toks, mono_toks))
    print(f"[1/3] Exactness vs unfused MLX ref: {n_match}/{args.tokens} exact token match")
    assert n_match == args.tokens, f"Token mismatch! ref={ref_toks[:8]} mono={mono_toks[:8]}"

    # 2. Determinism check (20 consecutive persistent runs -> zero barrier races)
    det_ok = True
    for _ in range(20):
        r = run_mono()
        mx.eval(r)
        if r.tolist() != mono_toks:
            det_ok = False
            break
    print(f"[2/3] Barrier determinism (20/20 runs): {'PASS (100% identical)' if det_ok else 'FAIL'}")
    assert det_ok

    # 3. Live Throughput Benchmark: 1-Dispatch MonoKernel vs Unfused MLX
    for _ in range(3):
        mx.eval(run_mono())

    mono_ts = []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        out = run_mono()
        mx.eval(out)
        mono_ts.append((time.perf_counter() - t0) * 1e3)
    mono_ts.sort()
    mono_ms = mono_ts[len(mono_ts) // 2]

    ref_ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ref_generate_mlx(137, args.tokens, emb_wq, emb_s, emb_b, rn_w, nf_w, wg_f16, s_gate, wu_f16, s_up, wd_f16, s_down)
        ref_ts.append((time.perf_counter() - t0) * 1e3)
    ref_ts.sort()
    ref_ms = ref_ts[len(ref_ts) // 2]

    mono_tps = args.tokens / (mono_ms / 1e3)
    ref_tps = args.tokens / (ref_ms / 1e3)
    print(f"[3/3] Live Benchmark ({args.tokens} tokens generated end-to-end):")
    print(f"  Unfused MLX step-by-step:   {ref_ms:7.2f} ms | {ref_tps:9.1f} tok/s | {ref_ms/args.tokens*1e3:6.1f} us/tok")
    print(f"  1-Dispatch MonoKernel-M4:   {mono_ms:7.2f} ms | {mono_tps:9.1f} tok/s | {mono_ms/args.tokens*1e3:6.1f} us/tok")
    print(f"  Speedup (1 dispatch vs AR): {ref_ms / mono_ms:6.2f}x faster!")


if __name__ == "__main__":
    main()
