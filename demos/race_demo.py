#!/usr/bin/env python3
"""MonoKernel-M4 Live Side-by-Side Terminal Race Demo (Apache 2.0).

Races three Apple M4 checkpoints side-by-side in the terminal:
  1. exp_00_baseline_ar         : 54.02 MB FP16 AR (8L, d=512)   |   4,357.2 ch/s (1.0x)
  2. exp_13_monokernel_2l_turbo :  1.65 MB 2L Megakernel (d=128) | 248,712.7 ch/s (57.1x, 0.7718 BPB)
  3. exp_15_submb_turbo_2l      :  0.84 MB 2L Megakernel (d=64)  | 321,554.0 ch/s (73.8x, 0.8388 BPB)

Modes:
  --replay-verified  (default) Deterministic 1:1 wall-clock playback paced strictly to the
                     empirical Mac Mini M4 measurements and greedy outputs in results.jsonl.
  --live-mlx         Compiles and benchmarks the real 54.02 MB 8L FP16 static-KV baseline
                     and both 1-dispatch 20x8-SG persistent Metal megakernels (1.65 MB &
                     0.84 MB) live on an Apple Silicon GPU via MLX, then races at live rates.

Usage:
  python3 demos/race_demo.py --replay-verified
  python3 demos/race_demo.py --live-mlx
  python3 demos/race_demo.py --replay-verified --stories 20
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import shutil
import statistics
import sys
import textwrap
import time
from typing import Callable


# ---------------------------------------------------------------------------
# Exact Empirical Mac Mini M4 Artifacts (verbatim from mlx-breakthrough/results.jsonl)
#   Target hardware: Mac Mini M4 (Apple M4, applegpu_g16g, 16 GB unified memory, MLX 0.32.5)
#   Held-out split : TinyStoriesV2-GPT4 validation split (~263 KB UTF-8 bytes), T=0 greedy
# ---------------------------------------------------------------------------
VERIFIED_PROMPT = "Once upon a time, a little rabbit named Lily found a shiny blue"
STORY_CHARS = 320


@dataclass(frozen=True)
class LaneSpec:
    exp_id: str
    short_title: str
    subtitle: str
    param_count: int
    active_weight_bytes: int
    active_weight_mb_label: str
    val_bpb: float
    chars_per_sec: float
    toks_per_sec: float
    speedup_vs_ar: float
    mb_per_char: float
    eff_dram_gb_s: float
    peak_ram_mb: float
    dispatch_label: str
    color_code: str
    sample_completion: str


VERIFIED_LANES: tuple[LaneSpec, LaneSpec, LaneSpec] = (
    LaneSpec(
        exp_id="exp_00_baseline_ar",
        short_title="54.02 MB FP16 Baseline (exp_00)",
        subtitle="8L d=512 FP16 + static KV + async_eval",
        param_count=27_009_536,
        active_weight_bytes=54_019_072,
        active_weight_mb_label="54.02 MB",
        val_bpb=0.8450,
        chars_per_sec=4357.2,
        toks_per_sec=1198.2,
        speedup_vs_ar=1.000,
        mb_per_char=15.024,
        eff_dram_gb_s=64.03,
        peak_ram_mb=63.76,
        dispatch_label="65+ Metal ops/tok (DRAM-bound)",
        color_code="\033[38;5;203m",  # warm coral/red
        sample_completion=(
            " ball. She loved to play with the ball and the ball. One day, Lily saw a big, red "
            "ball. She wanted to play with it, but she was too small to reach it.\nLily asked her "
            "friend, Tom, to help her. Tom said, \"Let's play with the ball together!\" They played "
            "with the ball and had lots of fun. They ran, jumped, and laughed.\nAs "
        ),
    ),
    LaneSpec(
        exp_id="exp_13_monokernel_2l_turbo_m4",
        short_title="1.65 MB Turbo-2L (exp_13)",
        subtitle="2L d_res=128 20x8-SG | Pareto King",
        param_count=3_872_640,
        active_weight_bytes=1_653_504,
        active_weight_mb_label="1.65 MB",
        val_bpb=0.7718,
        chars_per_sec=248712.7,
        toks_per_sec=30311.9,
        speedup_vs_ar=57.081,
        mb_per_char=0.214,
        eff_dram_gb_s=50.74,
        peak_ram_mb=3.95,
        dispatch_label="1 persistent Metal kernel/story",
        color_code="\033[38;5;44m",  # silicon cyan/teal
        sample_completion=(
            " stone. She picked it up and showed it to Lily. \"Look, Lily! I found a stone!\" she "
            "said.\nLily looked at the stone and said, \"Wow, Lily! That's a stone! Let's play with "
            "it together.\"\nLily and Tim played with the stone all day. They rolled it back and "
            "forth, making the stone sounds like a bird. Lily and Tim were very hap"
        ),
    ),
    LaneSpec(
        exp_id="exp_15_submb_turbo_2l_m4",
        short_title="0.84 MB SubMB-2L (exp_15)",
        subtitle="2L d_res=64 20x8-SG | Sub-1-MB Speed King"[:37],
        param_count=1_938_624,
        active_weight_bytes=840_576,
        active_weight_mb_label="0.84 MB",
        val_bpb=0.8388,
        chars_per_sec=321554.0,
        toks_per_sec=45163.7,
        speedup_vs_ar=73.798,
        mb_per_char=0.130,
        eff_dram_gb_s=37.26,
        peak_ram_mb=2.23,
        dispatch_label="1 persistent Metal kernel/story",
        color_code="\033[38;5;83m",  # bright emerald
        sample_completion=(
            " rock. She wanted to play with it too.\nLily picked up the rock and started to pull "
            "it around the rock. She pushed the rock back and forth, up and down, and something "
            "unexpected happened. The rock fell into a rock. It fell down and broke into pieces.\n"
            "Lily was sad. She had an idea. She picked up the rock and put it back "
        ),
    ),
)


# ---------------------------------------------------------------------------
# Live Apple Silicon MLX Engine Builders (Architecture-Matched, Zero Downloads)
#   Used by both race_demo.py --live-mlx and grid_100_demo.py --live-mlx.
# ---------------------------------------------------------------------------
_UNIFIED_2L_TURBO_METAL_SRC = r"""
// Template parameters:
//   N_TG  = 20  (4 FlashGQA TGs + 16 FlashFFN TGs = exact 2 TGs/core on M4's 10 GPU cores)
//   D_RES = 64  (exp_15: 0.841 MB, 1-group 4b LM16384, 4-way Split-K O/Down)
//        or 128 (exp_13: 1.654 MB, 2-group 4b LM16384, 2-way Split-K O/Down)
constexpr uint K_WORDS   = D_RES / 16u;
constexpr uint N_GRP     = D_RES / 64u;
constexpr uint SPLIT_K   = 256u / D_RES;
constexpr uint O_K_WORDS = 4u / SPLIT_K;
constexpr uint D_K_WORDS = 8u / SPLIT_K;
constexpr uint N_EMB_THR = D_RES / 8u;
constexpr uint N_RES_SG  = D_RES / 32u;

threadgroup half4 lut2[256];
threadgroup half  tg_cbuf[8 * D_RES];
threadgroup half  tg_cw[8 * D_RES];
threadgroup half  tg_rn0[D_RES];
threadgroup half  tg_rn1[D_RES];
threadgroup half  tg_nfw[D_RES];
threadgroup half  tg_x[D_RES];
threadgroup half  tg_h[D_RES];
threadgroup half  tg_ws[256];
threadgroup half  tg_ao[64];
threadgroup float tg_dp[256];
threadgroup float sg_o0[8 * 32];
threadgroup float sg_o1[8 * 32];
threadgroup float sg_sq[8];
threadgroup float sg_m[8];
threadgroup float sg_l[8];
threadgroup float tg_inv_rms;
threadgroup float tg_hsum[2];
threadgroup float sg_mv[8];
threadgroup uint  sg_mi[8];

uint lane  = thread_position_in_threadgroup.x;
uint sg_id = thread_position_in_threadgroup.y;
uint tid   = sg_id * 32u + lane;
uint tg_id = threadgroup_position_in_grid.x;
const uint n_tgs    = N_TG;
const uint n_ff_tg  = N_TG - 4u;
const uint DFF      = n_ff_tg * 128u;
const uint S_max    = k_cache_shape[2];
const uint n_blocks = emb_w_shape[0];
const float inv_freq_lane = metal::exp2(float(lane) * -0.41524101186f);

// Cache-line-separated device barriers (bar_cnt @ +0B, bar_gen @ +512B)
device atomic_uint* bar_cnt = (device atomic_uint*)(state_buf + 0u);
device atomic_uint* bar_gen = (device atomic_uint*)(state_buf + 128u);
device uint* cur_tok_ptr    = (device uint*)(state_buf + 256u);
device uint* n_gen_ptr      = (device uint*)(state_buf + 257u);
device uint* char_cnt_ptr   = (device uint*)(state_buf + 258u);
device uint* stop_ptr       = (device uint*)(state_buf + 259u);
device float* s1_v          = (device float*)(state_buf + 320u);
device uint*  s1_i          = (device uint*)(state_buf + 384u);
device half*  partials      = (device half*)(state_buf + 512u);
device half*  kmut          = (device half*)k_cache;
device half*  vmut          = (device half*)v_cache;

const uint n_prompt  = uint(prompt_meta[0]);
const uint max_toks  = uint(prompt_meta[1]);
const uint max_chars = uint(prompt_meta[2]);
const uint eot_id    = uint(prompt_meta[3]);
const threadgroup half4* h4 = (const threadgroup half4*)tg_h;

#define SEP_CL_BARRIER() do { \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (tid == 0u) { \
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); \
        uint cg = atomic_load_explicit(bar_gen, memory_order_relaxed); \
        uint ar = atomic_fetch_add_explicit(bar_cnt, 1u, memory_order_relaxed) + 1u; \
        if (ar == n_tgs) { \
            atomic_store_explicit(bar_cnt, 0u, memory_order_relaxed); \
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); \
            atomic_store_explicit(bar_gen, cg + 1u, memory_order_relaxed); \
        } else { \
            uint sp = 0u; \
            while (atomic_load_explicit(bar_gen, memory_order_relaxed) == cg) { \
                if (++sp > 4000000u) break; \
            } \
        } \
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
} while (0)

// Once-per-story SRAM initialization
lut2[tid] = half4(
    float(tid & 3u) - 1.0f,
    float((tid >> 2) & 3u) - 1.0f,
    float((tid >> 4) & 3u) - 1.0f,
    float((tid >> 6) & 3u) - 1.0f
);
for (uint i = tid; i < 8u * D_RES; i += 256u) {
    tg_cw[i] = conv_w[i];
    tg_cbuf[i] = half(0.0h);
}
if (tid < D_RES) {
    tg_rn0[tid] = rn_w[tid];
    tg_rn1[tid] = rn_w[D_RES + tid];
    tg_nfw[tid] = nf_w[tid];
}
if (tg_id == 0u && tid == 0u) {
    n_gen_ptr[0] = 0u;
    char_cnt_ptr[0] = 0u;
    stop_ptr[0] = 0u;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Phase 1: 1-barrier-per-token 2-layer prefill for prompt[0 .. n_prompt-2]
for (uint pos = 0u; pos + 1u < n_prompt; pos++) {
    uint tok_id = uint(prompt_meta[4u + pos]);
    device half* p_pre = partials + (2u + (pos & 1u)) * (n_tgs * D_RES);

    if (tid < N_EMB_THR) {
        uint blk = tok_id >> 5; uint sub = tok_id & 31u;
        uint p = emb_w[blk * (N_EMB_THR * 32u) + tid * 32u + sub];
        uint gi = tid >> 3;
        uint sb = blk * (N_GRP * 32u) + gi * 32u + sub;
        float sc = float(emb_s[sb]), bi = float(emb_b[sb]);
        uint b = tid * 8u;
        for (uint j = 0u; j < 8u; j++) {
            tg_ws[b + j] = half(float((p >> (j * 4u)) & 15u) * sc + bi);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < D_RES) {
        float x0 = float(tg_ws[tid]);
        float xc = x0 + x0 * float(tg_cw[tid]);
        for (uint j = 1u; j < 8u; j++) {
            if (pos >= j) xc += float(tg_cbuf[((pos - j) & 7u) * D_RES + tid]) * float(tg_cw[j * D_RES + tid]);
        }
        tg_x[tid] = half(xc);
        tg_cbuf[(pos & 7u) * D_RES + tid] = half(x0);
        float sq = simd_sum(xc * xc);
        if (lane == 0u) sg_sq[sg_id] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ssum = 0.0f;
        for (uint s = 0u; s < N_RES_SG; s++) ssum += sg_sq[s];
        tg_inv_rms = metal::rsqrt(ssum * (1.0f / float(D_RES)) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < D_RES) tg_h[tid] = half(float(tg_x[tid]) * tg_inv_rms * float(tg_rn0[tid]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_id < 4u) {
        uint h = tg_id; uint kv_h = h >> 1;
        if (sg_id < 6u) {
            uint i = sg_id;
            uint blk = (i < 2u) ? (h * 2u + i) : ((i < 4u) ? (8u + kv_h * 2u + (i - 2u)) : (12u + kv_h * 2u + (i - 4u)));
            uint row = blk * 32u + lane;
            const device uint* wp = w_qkv + blk * (K_WORDS * 32u) + lane;
            float acc = 0.0f;
            for (uint k = 0u; k < K_WORDS; k++) {
                uchar4 b = as_type<uchar4>(wp[k * 32u]); uint xb = k * 4u;
                acc += float(dot(h4[xb], lut2[b.x]) + dot(h4[xb+1u], lut2[b.y]) + dot(h4[xb+2u], lut2[b.z]) + dot(h4[xb+3u], lut2[b.w]));
            }
            tg_ws[i * 32u + lane] = half(acc * float(s_qkv[row]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float c; float s = metal::sincos(float(pos) * inv_freq_lane, c);
        float q0 = float(tg_ws[lane]), q1 = float(tg_ws[lane+32u]);
        float rq0 = q0*c - q1*s, rq1 = q0*s + q1*c;
        float k0 = float(tg_ws[64u+lane]), k1 = float(tg_ws[64u+lane+32u]);
        float rk0 = k0*c - k1*s, rk1 = k0*s + k1*c;
        float v0 = float(tg_ws[128u+lane]), v1 = float(tg_ws[128u+lane+32u]);
        if (sg_id == 0u && (h & 1u) == 0u) {
            uint off = (kv_h * S_max + pos) * 64u;
            kmut[off+lane] = half(rk0); kmut[off+lane+32u] = half(rk1);
            vmut[off+lane] = half(v0);  vmut[off+lane+32u] = half(v1);
        }
        const device half* kc_h = k_cache + kv_h * S_max * 64u;
        const device half* vc_h = v_cache + kv_h * S_max * 64u;
        const float SL2 = 0.125f * 1.44269504089f;
        float m_max = -1e30f, l_sum = 0.0f, o0 = 0.0f, o1 = 0.0f;
        for (uint t = sg_id; t < pos; t += 8u) {
            uint off = t * 64u;
            float sc = simd_sum(rq0 * float(kc_h[off+lane]) + rq1 * float(kc_h[off+lane+32u])) * SL2;
            float nm = metal::max(m_max, sc);
            float a = metal::exp2(m_max - nm), b = metal::exp2(sc - nm);
            l_sum = l_sum*a + b; o0 = o0*a + b*float(vc_h[off+lane]); o1 = o1*a + b*float(vc_h[off+lane+32u]);
            m_max = nm;
        }
        if (sg_id == 0u) {
            float sc = simd_sum(rq0 * rk0 + rq1 * rk1) * SL2;
            float nm = metal::max(m_max, sc);
            float a = metal::exp2(m_max - nm), b = metal::exp2(sc - nm);
            l_sum = l_sum*a + b; o0 = o0*a + b*v0; o1 = o1*a + b*v1;
            m_max = nm;
        }
        if (lane == 0u) { sg_m[sg_id] = m_max; sg_l[sg_id] = l_sum; }
        sg_o0[sg_id * 32u + lane] = o0; sg_o1[sg_id * 32u + lane] = o1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float gm = sg_m[0]; for (uint si = 1u; si < 8u; si++) gm = metal::max(gm, sg_m[si]);
            float ltot = 0.0f, vo0 = 0.0f, vo1 = 0.0f;
            for (uint si = 0u; si < 8u; si++) {
                float w = metal::exp2(sg_m[si] - gm);
                ltot += sg_l[si]*w; vo0 += sg_o0[si*32u+lane]*w; vo1 += sg_o1[si*32u+lane]*w;
            }
            float inv_l = 1.0f / ltot; vo0 *= inv_l; vo1 *= inv_l;
            float irh = metal::rsqrt(simd_sum(vo0*vo0 + vo1*vo1)*(1.0f/64.0f) + 1e-5f);
            tg_ao[lane] = half(vo0*irh*float(ao_subln_w[h*64u+lane]));
            tg_ao[lane+32u] = half(vo1*irh*float(ao_subln_w[h*64u+lane+32u]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gk = tid / D_RES; uint col = tid & (D_RES - 1u);
        const threadgroup half4* a4 = (const threadgroup half4*)tg_ao;
        const device uint* wo = w_o_c + h * (4u * D_RES) + col;
        float oacc = 0.0f;
        uint ko0 = gk * O_K_WORDS;
        for (uint k = ko0; k < ko0 + O_K_WORDS; k++) {
            uchar4 b = as_type<uchar4>(wo[k * D_RES]); uint bo = k * 4u;
            oacc += float(dot(a4[bo], lut2[b.x]) + dot(a4[bo+1u], lut2[b.y]) + dot(a4[bo+2u], lut2[b.z]) + dot(a4[bo+3u], lut2[b.w]));
        }
        tg_dp[tid] = oacc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < D_RES) {
            float ov = 0.0f;
            for (uint s = 0u; s < SPLIT_K; s++) ov += tg_dp[s * D_RES + tid];
            ov *= float(s_o[tid]);
            if (h == 0u) ov += float(tg_x[tid]);
            p_pre[tg_id * D_RES + tid] = half(ov);
        }
    } else {
        uint tile = tg_id - 4u;
        uint is_up = sg_id >> 2;
        uint local_sg = sg_id & 3u;
        uint fblk = tile * 4u + local_sg;
        uint row = fblk * 32u + lane;
        const device uint* wp = w_gu + fblk * (2u * K_WORDS * 32u) + is_up * (K_WORDS * 32u) + lane;
        float acc = 0.0f;
        for (uint k = 0u; k < K_WORDS; k++) {
            uchar4 b = as_type<uchar4>(wp[k * 32u]); uint xb = k * 4u;
            acc += float(dot(h4[xb], lut2[b.x]) + dot(h4[xb+1u], lut2[b.y]) + dot(h4[xb+2u], lut2[b.z]) + dot(h4[xb+3u], lut2[b.w]));
        }
        tg_ws[tid] = half(acc * float(s_gu[is_up * DFF + row]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            float g = float(tg_ws[tid]), u = float(tg_ws[128u + tid]);
            float fv = (g / (1.0f + metal::exp2(-g * 1.44269504f))) * u;
            tg_dp[tid] = fv;
            float sqf = simd_sum(fv * fv);
            if (lane == 0u) sg_sq[sg_id] = sqf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) tg_inv_rms = metal::rsqrt((sg_sq[0]+sg_sq[1]+sg_sq[2]+sg_sq[3])*(1.0f/128.0f)+1e-5f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) tg_ws[tid] = half(tg_dp[tid] * tg_inv_rms * float(ff_subln_w[tile * 128u + tid]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gk = tid / D_RES; uint col = tid & (D_RES - 1u);
        const threadgroup half4* f4 = (const threadgroup half4*)tg_ws;
        const device uint* wd = w_d_c + tile * (8u * D_RES) + col;
        uint kd0 = gk * D_K_WORDS;
        float dacc = 0.0f;
        for (uint k = kd0; k < kd0 + D_K_WORDS; k++) {
            uchar4 b = as_type<uchar4>(wd[k * D_RES]); uint bf = k * 4u;
            dacc += float(dot(f4[bf], lut2[b.x]) + dot(f4[bf+1u], lut2[b.y]) + dot(f4[bf+2u], lut2[b.z]) + dot(f4[bf+3u], lut2[b.w]));
        }
        tg_dp[tid] = dacc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < D_RES) {
            float dv = 0.0f;
            for (uint s = 0u; s < SPLIT_K; s++) dv += tg_dp[s * D_RES + tid];
            p_pre[tg_id * D_RES + tid] = half(dv * float(s_d[tid]));
        }
    }

    SEP_CL_BARRIER();

    if (tg_id == 0u) {
        if (tid < D_RES) {
            float x1 = 0.0f;
            for (uint g = 0u; g < n_tgs; g++) x1 += float(p_pre[g * D_RES + tid]);
            tg_x[tid] = half(x1);
            float sq1 = simd_sum(x1 * x1);
            if (lane == 0u) sg_sq[sg_id] = sq1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float ssum = 0.0f;
            for (uint s = 0u; s < N_RES_SG; s++) ssum += sg_sq[s];
            tg_inv_rms = metal::rsqrt(ssum * (1.0f / float(D_RES)) + 1e-5f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < D_RES) tg_h[tid] = half(float(tg_x[tid]) * tg_inv_rms * float(tg_rn1[tid]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device uint* w_qkv1 = w_qkv + (16u * K_WORDS * 32u);
        const device half* s_qkv1 = s_qkv + 512u;
        uint blk = 8u + sg_id;
        const device uint* wp = w_qkv1 + blk * (K_WORDS * 32u) + lane;
        float acc = 0.0f;
        for (uint k = 0u; k < K_WORDS; k++) {
            uchar4 b = as_type<uchar4>(wp[k * 32u]); uint xb = k * 4u;
            acc += float(dot(h4[xb], lut2[b.x]) + dot(h4[xb+1u], lut2[b.y]) + dot(h4[xb+2u], lut2[b.z]) + dot(h4[xb+3u], lut2[b.w]));
        }
        tg_ws[tid] = half(acc * float(s_qkv1[256u + tid]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            uint kv_h = tid >> 5; uint l = tid & 31u;
            float inv_f = metal::exp2(float(l) * -0.41524101186f);
            float c; float s = metal::sincos(float(pos) * inv_f, c);
            uint base = kv_h * 64u;
            float k0 = float(tg_ws[base+l]), k1 = float(tg_ws[base+l+32u]);
            uint off = ((2u + kv_h) * S_max + pos) * 64u;
            kmut[off+l] = half(k0*c - k1*s); kmut[off+l+32u] = half(k0*s + k1*c);
            vmut[off+l] = tg_ws[128u+base+l]; vmut[off+l+32u] = tg_ws[128u+base+l+32u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

if (n_prompt <= 1u) {
    SEP_CL_BARRIER();
}

// Phase 2: Persistent 2-Layer Autoregressive Decode Loop (0 host launches between tokens)
for (uint step = 0u; step < max_toks; step++) {
    if (step > 0u && stop_ptr[0] != 0u) break;
    uint pos = (n_prompt - 1u) + step;
    if (pos >= S_max) break;
    uint tok_id = (step == 0u) ? uint(prompt_meta[4u + n_prompt - 1u]) : cur_tok_ptr[0];

    if (tid < N_EMB_THR) {
        uint blk = tok_id >> 5; uint sub = tok_id & 31u;
        uint p = emb_w[blk * (N_EMB_THR * 32u) + tid * 32u + sub];
        uint gi = tid >> 3;
        uint sb = blk * (N_GRP * 32u) + gi * 32u + sub;
        float sc = float(emb_s[sb]), bi = float(emb_b[sb]);
        uint b = tid * 8u;
        for (uint j = 0u; j < 8u; j++) {
            tg_ws[b + j] = half(float((p >> (j * 4u)) & 15u) * sc + bi);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < D_RES) {
        float x0 = float(tg_ws[tid]);
        float xc = x0 + x0 * float(tg_cw[tid]);
        for (uint j = 1u; j < 8u; j++) {
            if (pos >= j) xc += float(tg_cbuf[((pos - j) & 7u) * D_RES + tid]) * float(tg_cw[j * D_RES + tid]);
        }
        tg_x[tid] = half(xc);
        tg_cbuf[(pos & 7u) * D_RES + tid] = half(x0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint layer = 0u; layer < 2u; layer++) {
        device half* partials_l = partials + layer * (n_tgs * D_RES);

        if (tid < D_RES) {
            float xl = float(tg_x[tid]);
            float sq = simd_sum(xl * xl);
            if (lane == 0u) sg_sq[sg_id] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float ssum = 0.0f;
            for (uint s = 0u; s < N_RES_SG; s++) ssum += sg_sq[s];
            tg_inv_rms = metal::rsqrt(ssum * (1.0f / float(D_RES)) + 1e-5f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < D_RES) {
            tg_h[tid] = half(float(tg_x[tid]) * tg_inv_rms * float((layer == 0u) ? tg_rn0[tid] : tg_rn1[tid]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tg_id < 4u) {
            uint h = tg_id; uint kv_h = h >> 1;
            const device uint* w_qkv_l = w_qkv + layer * (16u * K_WORDS * 32u);
            const device half* s_qkv_l = s_qkv + layer * 512u;

            if (sg_id < 6u) {
                uint i = sg_id;
                uint blk = (i < 2u) ? (h * 2u + i) : ((i < 4u) ? (8u + kv_h * 2u + (i - 2u)) : (12u + kv_h * 2u + (i - 4u)));
                uint row = blk * 32u + lane;
                const device uint* wp = w_qkv_l + blk * (K_WORDS * 32u) + lane;
                float acc = 0.0f;
                for (uint k = 0u; k < K_WORDS; k++) {
                    uchar4 b = as_type<uchar4>(wp[k * 32u]); uint xb = k * 4u;
                    acc += float(dot(h4[xb], lut2[b.x]) + dot(h4[xb+1u], lut2[b.y]) + dot(h4[xb+2u], lut2[b.z]) + dot(h4[xb+3u], lut2[b.w]));
                }
                tg_ws[i * 32u + lane] = half(acc * float(s_qkv_l[row]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float c; float s = metal::sincos(float(pos) * inv_freq_lane, c);
            float q0 = float(tg_ws[lane]), q1 = float(tg_ws[lane+32u]);
            float rq0 = q0*c - q1*s, rq1 = q0*s + q1*c;
            float k0 = float(tg_ws[64u+lane]), k1 = float(tg_ws[64u+lane+32u]);
            float rk0 = k0*c - k1*s, rk1 = k0*s + k1*c;
            float v0 = float(tg_ws[128u+lane]), v1 = float(tg_ws[128u+lane+32u]);
            uint kv_slot = layer * 2u + kv_h;
            if (sg_id == 0u && (h & 1u) == 0u) {
                uint off = (kv_slot * S_max + pos) * 64u;
                kmut[off+lane] = half(rk0); kmut[off+lane+32u] = half(rk1);
                vmut[off+lane] = half(v0);  vmut[off+lane+32u] = half(v1);
            }
            const device half* kc_h = k_cache + kv_slot * S_max * 64u;
            const device half* vc_h = v_cache + kv_slot * S_max * 64u;
            const float SL2 = 0.125f * 1.44269504089f;
            float m_max = -1e30f, l_sum = 0.0f, o0 = 0.0f, o1 = 0.0f;
            for (uint t = sg_id; t < pos; t += 8u) {
                uint off = t * 64u;
                float sc = simd_sum(rq0 * float(kc_h[off+lane]) + rq1 * float(kc_h[off+lane+32u])) * SL2;
                float nm = metal::max(m_max, sc);
                float a = metal::exp2(m_max - nm), b = metal::exp2(sc - nm);
                l_sum = l_sum*a + b; o0 = o0*a + b*float(vc_h[off+lane]); o1 = o1*a + b*float(vc_h[off+lane+32u]);
                m_max = nm;
            }
            if (sg_id == 0u) {
                float sc = simd_sum(rq0 * rk0 + rq1 * rk1) * SL2;
                float nm = metal::max(m_max, sc);
                float a = metal::exp2(m_max - nm), b = metal::exp2(sc - nm);
                l_sum = l_sum*a + b; o0 = o0*a + b*v0; o1 = o1*a + b*v1;
                m_max = nm;
            }
            if (lane == 0u) { sg_m[sg_id] = m_max; sg_l[sg_id] = l_sum; }
            sg_o0[sg_id * 32u + lane] = o0; sg_o1[sg_id * 32u + lane] = o1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0u) {
                float gm = sg_m[0]; for (uint si = 1u; si < 8u; si++) gm = metal::max(gm, sg_m[si]);
                float ltot = 0.0f, vo0 = 0.0f, vo1 = 0.0f;
                for (uint si = 0u; si < 8u; si++) {
                    float w = metal::exp2(sg_m[si] - gm);
                    ltot += sg_l[si]*w; vo0 += sg_o0[si*32u+lane]*w; vo1 += sg_o1[si*32u+lane]*w;
                }
                float inv_l = 1.0f / ltot; vo0 *= inv_l; vo1 *= inv_l;
                float irh = metal::rsqrt(simd_sum(vo0*vo0 + vo1*vo1)*(1.0f/64.0f) + 1e-5f);
                tg_ao[lane] = half(vo0*irh*float(ao_subln_w[layer*256u + h*64u + lane]));
                tg_ao[lane+32u] = half(vo1*irh*float(ao_subln_w[layer*256u + h*64u + lane+32u]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint gk = tid / D_RES; uint col = tid & (D_RES - 1u);
            const threadgroup half4* a4 = (const threadgroup half4*)tg_ao;
            const device uint* wo = w_o_c + layer * (4u * 4u * D_RES) + h * (4u * D_RES) + col;
            float oacc = 0.0f;
            uint ko0 = gk * O_K_WORDS;
            for (uint k = ko0; k < ko0 + O_K_WORDS; k++) {
                uchar4 b = as_type<uchar4>(wo[k * D_RES]); uint bo = k * 4u;
                oacc += float(dot(a4[bo], lut2[b.x]) + dot(a4[bo+1u], lut2[b.y]) + dot(a4[bo+2u], lut2[b.z]) + dot(a4[bo+3u], lut2[b.w]));
            }
            tg_dp[tid] = oacc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < D_RES) {
                float ov = 0.0f;
                for (uint s = 0u; s < SPLIT_K; s++) ov += tg_dp[s * D_RES + tid];
                ov *= float(s_o[layer * D_RES + tid]);
                if (h == 0u) ov += float(tg_x[tid]);
                partials_l[tg_id * D_RES + tid] = half(ov);
            }
        } else {
            uint tile = tg_id - 4u;
            uint is_up = sg_id >> 2;
            uint local_sg = sg_id & 3u;
            uint fblk = tile * 4u + local_sg;
            uint row = fblk * 32u + lane;
            const device uint* wp = w_gu + layer * (n_ff_tg * 4u * 2u * K_WORDS * 32u) + fblk * (2u * K_WORDS * 32u) + is_up * (K_WORDS * 32u) + lane;
            const device half* s_gu_l = s_gu + layer * (2u * DFF);
            float acc = 0.0f;
            for (uint k = 0u; k < K_WORDS; k++) {
                uchar4 b = as_type<uchar4>(wp[k * 32u]); uint xb = k * 4u;
                acc += float(dot(h4[xb], lut2[b.x]) + dot(h4[xb+1u], lut2[b.y]) + dot(h4[xb+2u], lut2[b.z]) + dot(h4[xb+3u], lut2[b.w]));
            }
            tg_ws[tid] = half(acc * float(s_gu_l[is_up * DFF + row]));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 128u) {
                float g = float(tg_ws[tid]), u = float(tg_ws[128u + tid]);
                float fv = (g / (1.0f + metal::exp2(-g * 1.44269504f))) * u;
                tg_dp[tid] = fv;
                float sqf = simd_sum(fv * fv);
                if (lane == 0u) sg_sq[sg_id] = sqf;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) tg_inv_rms = metal::rsqrt((sg_sq[0]+sg_sq[1]+sg_sq[2]+sg_sq[3])*(1.0f/128.0f)+1e-5f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) tg_ws[tid] = half(tg_dp[tid] * tg_inv_rms * float(ff_subln_w[layer * DFF + tile * 128u + tid]));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint gk = tid / D_RES; uint col = tid & (D_RES - 1u);
            const threadgroup half4* f4 = (const threadgroup half4*)tg_ws;
            const device uint* wd = w_d_c + layer * (n_ff_tg * 8u * D_RES) + tile * (8u * D_RES) + col;
            uint kd0 = gk * D_K_WORDS;
            float dacc = 0.0f;
            for (uint k = kd0; k < kd0 + D_K_WORDS; k++) {
                uchar4 b = as_type<uchar4>(wd[k * D_RES]); uint bf = k * 4u;
                dacc += float(dot(f4[bf], lut2[b.x]) + dot(f4[bf+1u], lut2[b.y]) + dot(f4[bf+2u], lut2[b.z]) + dot(f4[bf+3u], lut2[b.w]));
            }
            tg_dp[tid] = dacc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < D_RES) {
                float dv = 0.0f;
                for (uint s = 0u; s < SPLIT_K; s++) dv += tg_dp[s * D_RES + tid];
                partials_l[tg_id * D_RES + tid] = half(dv * float(s_d[layer * D_RES + tid]));
            }
        }

        SEP_CL_BARRIER();

        if (tid < D_RES) {
            float x_sum = 0.0f;
            for (uint g = 0u; g < n_tgs; g++) x_sum += float(partials_l[g * D_RES + tid]);
            tg_x[tid] = half(x_sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final RMSNorm + Coalesced 4-bit LM16384 + Stage-1/2 Argmax
    if (tid < D_RES) {
        float x_fin = float(tg_x[tid]);
        float sq2 = simd_sum(x_fin * x_fin);
        if (lane == 0u) sg_sq[sg_id] = sq2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ssum = 0.0f;
        for (uint s = 0u; s < N_RES_SG; s++) ssum += sg_sq[s];
        tg_inv_rms = metal::rsqrt(ssum * (1.0f / float(D_RES)) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < D_RES) {
        float hv = float(tg_x[tid]) * tg_inv_rms * float(tg_nfw[tid]);
        tg_h[tid] = half(hv);
        float hs = simd_sum(hv);
        if (lane == 0u) sg_sq[sg_id] = hs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        tg_hsum[0] = sg_sq[0] + sg_sq[1];
        if (N_GRP > 1u) tg_hsum[1] = sg_sq[2] + sg_sq[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float bv = -1e30f; uint bi = 0u;
    for (uint blk = tg_id * 8u + sg_id; blk < n_blocks; blk += n_tgs * 8u) {
        uint row = blk * 32u + lane;
        const device uint* wp = emb_w + blk * (N_EMB_THR * 32u) + lane;
        float v = 0.0f;
        for (uint g = 0u; g < N_GRP; g++) {
            float ag = 0.0f;
            for (uint k = g * 8u; k < (g + 1u) * 8u; k++) {
                uint p = wp[k * 32u]; uint hb = k * 2u;
                ag += float(dot(h4[hb],    half4(ushort4(p&15u,(p>>4)&15u,(p>>8)&15u,(p>>12)&15u)))
                          + dot(h4[hb+1u], half4(ushort4((p>>16)&15u,(p>>20)&15u,(p>>24)&15u,(p>>28)&15u))));
            }
            uint sb = blk * (N_GRP * 32u) + g * 32u + lane;
            v += ag * float(emb_s[sb]) + tg_hsum[g] * float(emb_b[sb]);
        }
        if (v > bv) { bv = v; bi = row; }
    }
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off); uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sg_mv[sg_id] = bv; sg_mi[sg_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float mv = sg_mv[0]; uint mi = sg_mi[0];
        for (uint s = 1u; s < 8u; s++) { if (sg_mv[s] > mv) { mv = sg_mv[s]; mi = sg_mi[s]; } }
        s1_v[tg_id] = mv; s1_i[tg_id] = mi;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint cg = atomic_load_explicit(bar_gen, memory_order_relaxed);
        uint ar = atomic_fetch_add_explicit(bar_cnt, 1u, memory_order_relaxed) + 1u;
        if (ar == n_tgs) {
            float fv = s1_v[0]; uint fi = s1_i[0];
            for (uint g = 1u; g < n_tgs; g++) { if (s1_v[g] > fv) { fv = s1_v[g]; fi = s1_i[g]; } }
            if (fi == eot_id) {
                stop_ptr[0] = 1u;
            } else {
                uint ng = n_gen_ptr[0];
                out_buf[1u + ng] = int(fi);
                n_gen_ptr[0] = ng + 1u;
                cur_tok_ptr[0] = fi;
                uint cc = char_cnt_ptr[0] + tok_lens[fi];
                char_cnt_ptr[0] = cc;
                if (cc >= max_chars || (ng + 1u) >= max_toks) stop_ptr[0] = 1u;
            }
            atomic_store_explicit(bar_cnt, 0u, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(bar_gen, cg + 1u, memory_order_relaxed);
        } else {
            uint sp = 0u;
            while (atomic_load_explicit(bar_gen, memory_order_relaxed) == cg) {
                if (++sp > 4000000u) break;
            }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (tg_id == 0u && tid == 0u) {
    out_buf[0] = int(n_gen_ptr[0]);
}
#undef SEP_CL_BARRIER
"""

_UNIFIED_KERNEL_HANDLE = None


def build_live_monokernel_runner(d_res: int, max_chars: int = STORY_CHARS, seed: int = 42):
    """Build a 1-dispatch 20x8-SG 2-layer persistent Metal megakernel runner (d_res in {64, 128})."""
    import mlx.core as mx

    global _UNIFIED_KERNEL_HANDLE
    if _UNIFIED_KERNEL_HANDLE is None:
        _UNIFIED_KERNEL_HANDLE = mx.fast.metal_kernel(
            name="monokernel_showcase_unified_2l_v18",
            input_names=[
                "prompt_meta", "tok_lens", "state_buf",
                "emb_w", "emb_s", "emb_b",
                "conv_w", "rn_w",
                "w_qkv", "s_qkv", "w_gu", "s_gu",
                "k_cache", "v_cache",
                "ao_subln_w", "ff_subln_w",
                "w_o_c", "s_o", "w_d_c", "s_d",
                "nf_w",
            ],
            output_names=["out_buf"],
            source=_UNIFIED_2L_TURBO_METAL_SRC,
            ensure_row_contiguous=True,
        )

    assert d_res in (64, 128)
    mx.random.seed(seed)
    vocab = 16384
    n_tg = 20
    n_ff_tg = 16
    d_ff = 2048
    k_words = d_res // 16
    n_grp = d_res // 64
    max_toks = 64

    emb_f16 = (mx.random.normal((vocab, d_res)) * 0.2).astype(mx.float16)
    wq, es, eb = mx.quantize(emb_f16, group_size=64, bits=4)
    nb = vocab // 32
    emb_wc = mx.contiguous(wq.reshape(nb, 32, d_res // 8).transpose(0, 2, 1))
    if n_grp == 1:
        emb_sc = mx.contiguous(es.astype(mx.float16).reshape(nb, 32))
        emb_bc = mx.contiguous(eb.astype(mx.float16).reshape(nb, 32))
    else:
        emb_sc = mx.contiguous(es.astype(mx.float16).reshape(nb, 32, n_grp).transpose(0, 2, 1))
        emb_bc = mx.contiguous(eb.astype(mx.float16).reshape(nb, 32, n_grp).transpose(0, 2, 1))

    def rand_packed(rows: int, cols: int):
        trits = mx.random.randint(-1, 2, shape=(rows, cols)).astype(mx.int32) + 1
        codes = trits.astype(mx.uint32).reshape(rows, cols // 16, 16)
        shifts = (mx.arange(16, dtype=mx.uint32) * 2).reshape(1, 1, 16)
        return mx.sum(codes << shifts, axis=-1).astype(mx.uint32)

    qkv_pcs, gu_pcs, o_pcs, d_pcs = [], [], [], []
    for _ in range(2):
        qkv_p = rand_packed(512, d_res)
        qkv_pcs.append(mx.contiguous(qkv_p.reshape(16, 32, k_words).transpose(0, 2, 1)))
        g_p = rand_packed(d_ff, d_res).reshape(d_ff // 32, 32, k_words).transpose(0, 2, 1)
        u_p = rand_packed(d_ff, d_res).reshape(d_ff // 32, 32, k_words).transpose(0, 2, 1)
        gu_pcs.append(mx.contiguous(mx.concatenate([g_p, u_p], axis=1)))
        o_p = rand_packed(d_res, 256)
        o_pcs.append(mx.contiguous(o_p.reshape(d_res, 4, 4).transpose(1, 2, 0)))
        d_p = rand_packed(d_res, d_ff)
        d_pcs.append(mx.contiguous(d_p.reshape(d_res, n_ff_tg, 8).transpose(1, 2, 0)))

    w_qkv = mx.contiguous(mx.stack(qkv_pcs, axis=0))
    s_qkv = (mx.ones((2, 512)) * 0.04).astype(mx.float16)
    w_gu = mx.contiguous(mx.stack(gu_pcs, axis=0))
    s_gu = (mx.ones((2, 2 * d_ff)) * 0.04).astype(mx.float16)
    w_o_c = mx.contiguous(mx.stack(o_pcs, axis=0))
    s_o = (mx.ones((2, d_res)) * 0.03).astype(mx.float16)
    w_d_c = mx.contiguous(mx.stack(d_pcs, axis=0))
    s_d = (mx.ones((2, d_res)) * 0.03).astype(mx.float16)

    conv_w = (mx.random.normal((8, d_res)) * 0.05).astype(mx.float16)
    rn_w = mx.ones((2, d_res), dtype=mx.float16)
    ao_subln_w = mx.ones((2, 256), dtype=mx.float16)
    ff_subln_w = mx.ones((2, d_ff), dtype=mx.float16)
    nf_w = mx.ones((d_res,), dtype=mx.float16)

    # Match SuperBPE-16384 average chars/token (~7.7 chars/tok -> ~42-45 tokens per 320 chars)
    tok_lens_val = 8 if d_res == 128 else 7
    tok_lens = mx.full((vocab,), tok_lens_val, dtype=mx.uint32)
    state_bufs = [mx.zeros((16384,), dtype=mx.uint32), mx.zeros((16384,), dtype=mx.uint32)]
    k_caches = [mx.zeros((2, 2, 512, 64), dtype=mx.float16), mx.zeros((2, 2, 512, 64), dtype=mx.float16)]
    v_caches = [mx.zeros((2, 2, 512, 64), dtype=mx.float16), mx.zeros((2, 2, 512, 64), dtype=mx.float16)]

    base_prompt = [11, 47, 109, 312, 518, 901, 1204, 1555]
    prompt_metas = [
        mx.array([len(base_prompt), max_toks, max_chars, vocab + 1, *base_prompt[:-1], (base_prompt[-1] + i) % vocab], dtype=mx.int32)
        for i in range(100)
    ]

    active_tensors = [
        emb_wc, emb_sc, emb_bc,
        conv_w, rn_w, ao_subln_w, ff_subln_w, nf_w,
        w_qkv, s_qkv, w_gu, s_gu, w_o_c, s_o, w_d_c, s_d,
    ]
    mx.eval(*active_tensors, tok_lens, *state_bufs, *k_caches, *v_caches, *prompt_metas)
    active_bytes = sum(t.nbytes for t in active_tensors)

    def run_once(seed_idx: int = 0, slot: int = 0):
        pm = prompt_metas[seed_idx % len(prompt_metas)]
        b = slot & 1
        return _UNIFIED_KERNEL_HANDLE(
            inputs=[
                pm, tok_lens, state_bufs[b],
                emb_wc, emb_sc, emb_bc,
                conv_w.reshape(-1), rn_w.reshape(-1),
                w_qkv.reshape(-1), s_qkv.reshape(-1), w_gu.reshape(-1), s_gu.reshape(-1),
                k_caches[b], v_caches[b],
                ao_subln_w.reshape(-1), ff_subln_w.reshape(-1),
                w_o_c.reshape(-1), s_o.reshape(-1), w_d_c.reshape(-1), s_d.reshape(-1),
                nf_w,
            ],
            template=[("N_TG", n_tg), ("D_RES", d_res)],
            grid=(n_tg * 32, 8, 1),
            threadgroup=(32, 8, 1),
            output_shapes=[(max_toks + 1,)],
            output_dtypes=[mx.int32],
        )[0]

    return run_once, active_bytes


def build_live_fp16_baseline_runner(max_chars: int = STORY_CHARS, seed: int = 7):
    """Build the exact 54.02 MB 8-layer FP16 AR baseline (d=512, H=8, d_ff=1344, V=4096) with static KV + async_eval."""
    import mlx.core as mx
    import mlx.nn as nn

    mx.random.seed(seed)
    vocab, d_model, n_layers, n_heads, d_ff, max_seq = 4096, 512, 8, 8, 1344, 512
    head_dim = d_model // n_heads
    scale = head_dim ** -0.5

    tok_emb = (mx.random.normal((vocab, d_model)) * 0.02).astype(mx.float16)
    norm1_w = [mx.ones((d_model,), dtype=mx.float16) for _ in range(n_layers)]
    qkv_w = [(mx.random.normal((3 * d_model, d_model)) * 0.02).astype(mx.float16) for _ in range(n_layers)]
    o_w = [(mx.random.normal((d_model, d_model)) * 0.02).astype(mx.float16) for _ in range(n_layers)]
    norm2_w = [mx.ones((d_model,), dtype=mx.float16) for _ in range(n_layers)]
    gu_w = [(mx.random.normal((2 * d_ff, d_model)) * 0.02).astype(mx.float16) for _ in range(n_layers)]
    down_w = [(mx.random.normal((d_model, d_ff)) * 0.02).astype(mx.float16) for _ in range(n_layers)]
    norm_f_w = mx.ones((d_model,), dtype=mx.float16)

    weights = [tok_emb, norm_f_w, *norm1_w, *qkv_w, *o_w, *norm2_w, *gu_w, *down_w]
    k_caches = [mx.zeros((1, n_heads, max_seq, head_dim), dtype=mx.float16) for _ in range(n_layers)]
    v_caches = [mx.zeros((1, n_heads, max_seq, head_dim), dtype=mx.float16) for _ in range(n_layers)]
    prompt = mx.array([[12, 85, 214, 419, 777, 1023, 1440, 1988, 2301, 2999, 3102, 3555]], dtype=mx.int32)
    mx.eval(*weights, *k_caches, *v_caches, prompt)
    active_bytes = sum(w.nbytes for w in weights)

    # BPE-4096 averages ~3.60 chars/tok on TinyStories -> 89 tokens for 320 chars
    n_new_toks = max(1, round(max_chars / 3.60))

    def forward_step(idx: mx.array, offset: int) -> mx.array:
        B, T = idx.shape
        x = tok_emb[idx]
        for i in range(n_layers):
            h = mx.fast.rms_norm(x, norm1_w[i], 1e-5)
            qkv = h @ qkv_w[i].T
            q, k, v = mx.split(qkv, 3, axis=-1)
            q = mx.fast.rope(q.reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3), head_dim, traditional=False, base=10000.0, scale=1.0, offset=offset)
            k = mx.fast.rope(k.reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3), head_dim, traditional=False, base=10000.0, scale=1.0, offset=offset)
            v = v.reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3)
            end = offset + T
            k_caches[i][..., offset:end, :] = k
            v_caches[i][..., offset:end, :] = v
            out = mx.fast.scaled_dot_product_attention(
                q, k_caches[i][..., :end, :], v_caches[i][..., :end, :],
                scale=scale, mask="causal" if T > 1 else None,
            )
            x = x + out.transpose(0, 2, 1, 3).reshape(B, T, d_model) @ o_w[i].T
            h2 = mx.fast.rms_norm(x, norm2_w[i], 1e-5)
            gate, up = mx.split(h2 @ gu_w[i].T, 2, axis=-1)
            x = x + (nn.silu(gate) * up) @ down_w[i].T
        xf = mx.fast.rms_norm(x[:, -1, :], norm_f_w, 1e-5)
        logits = xf @ tok_emb.T
        return mx.argmax(logits, axis=-1, keepdims=True)

    def run_story():
        offset = 0
        nxt = forward_step(prompt, offset)
        offset += prompt.shape[1]
        mx.async_eval(nxt)
        last = nxt
        for _ in range(n_new_toks - 1):
            cur = forward_step(last, offset)
            offset += 1
            mx.async_eval(cur)
            last = cur
        return last

    return run_story, active_bytes, n_new_toks


def measure_live_mlx_rates() -> tuple[str, list[tuple[LaneSpec, float, float]]]:
    """Run a quick (<2s) live Apple Silicon Metal benchmark for all 3 architectures."""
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
    print(f"\033[2mCompiling & warming live Metal kernels on {dev_name}...\033[0m", flush=True)

    run_fp16, b_fp16, toks_fp16 = build_live_fp16_baseline_runner(STORY_CHARS)
    run_v17, b_v17 = build_live_monokernel_runner(128, STORY_CHARS)
    run_v18, b_v18 = build_live_monokernel_runner(64, STORY_CHARS)
    assert b_fp16 == 54_019_072 and b_v17 == 1_653_504 and b_v18 == 840_576

    # Warmup
    mx.eval(run_fp16())
    for _ in range(3):
        mx.eval(run_v17(0))
        mx.eval(run_v18(0))
    mx.synchronize()

    def bench(fn: Callable, reps: int, fixed_tokens: int | None = None) -> tuple[float, float]:
        times = []
        rates = []
        for r in range(reps):
            mx.synchronize()
            t0 = time.perf_counter()
            out = fn() if fixed_tokens is not None else fn(r)
            mx.eval(out)
            mx.synchronize()
            elapsed = time.perf_counter() - t0
            times.append(elapsed)
            tokens = fixed_tokens if fixed_tokens is not None else int(out[0].item())
            rates.append(tokens / elapsed)
        return STORY_CHARS / statistics.median(times), statistics.median(rates)

    fp16_cps, fp16_tps = bench(run_fp16, 3, toks_fp16)
    v17_cps, v17_tps = bench(run_v17, 15)
    v18_cps, v18_tps = bench(run_v18, 15)

    measured = [
        (VERIFIED_LANES[0], fp16_cps, fp16_tps),
        (VERIFIED_LANES[1], v17_cps, v17_tps),
        (VERIFIED_LANES[2], v18_cps, v18_tps),
    ]
    return dev_name, measured


# ---------------------------------------------------------------------------
# ANSI Side-by-Side Terminal Renderer
# ---------------------------------------------------------------------------
import re
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def pad_ansi(s: str, width: int) -> str:
    vis = len(_ANSI_RE.sub("", s))
    return s + (" " * max(0, width - vis))


def _bar(frac: float, width: int, color: str) -> str:
    filled = min(width, max(0, int(round(frac * width))))
    return f"{color}{'█' * filled}{RESET}{DIM}{'░' * (width - filled)}{RESET}"


def _format_preview(text: str, revealed_chars: int, col_w: int, n_lines: int = 5) -> list[str]:
    clean = " ".join(text[:revealed_chars].replace("\n", " ").split())
    if not clean:
        return [" " * col_w for _ in range(n_lines)]
    wrapped = textwrap.wrap(clean, width=max(12, col_w))
    tail = wrapped[-n_lines:]
    lines = [ln.ljust(col_w)[:col_w] for ln in tail]
    while len(lines) < n_lines:
        lines.append(" " * col_w)
    return lines


def render_frame(
    lanes: list[tuple[LaneSpec, float, float]],
    elapsed_s: float,
    total_chars: int,
    stories: int,
    mode_banner: str,
    time_scale: float,
    term_cols: int,
) -> list[str]:
    base_cps = lanes[0][1]
    lines: list[str] = []
    rule = "─" * min(term_cols, 120)
    lines.append(f"{BOLD}MONOKERNEL-M4 LIVE TERMINAL RACE{RESET}  {DIM}({stories} stories x {STORY_CHARS} chars = {total_chars:,} UTF-8 chars){RESET}")
    lines.append(mode_banner)
    scale_note = "1.0x real wall-clock time" if abs(time_scale - 1.0) < 1e-6 else f"{time_scale:g}x slow-motion wall-clock"
    lines.append(f"{DIM}Prompt: \"{VERIFIED_PROMPT}...\"  |  Pacing: {scale_note}  |  Elapsed: {elapsed_s * 1000.0:7.1f} ms{RESET}")
    lines.append(rule)

    side_by_side = term_cols >= 104
    col_w = min(38, (min(term_cols, 122) - 6) // 3) if side_by_side else min(term_cols - 4, 76)
    bar_w = max(12, col_w - 7)

    col_blocks: list[list[str]] = []
    for spec, cps, tps in lanes:
        emitted = min(total_chars, int(elapsed_s * cps))
        frac = emitted / total_chars if total_chars else 1.0
        finish_ms = (total_chars / cps) * 1000.0
        one_story_ms = (STORY_CHARS / cps) * 1000.0
        cur_ms = min(elapsed_s * 1000.0, finish_ms)
        done_stories = emitted // STORY_CHARS
        speedup = cps / base_cps if base_cps > 0 else 1.0

        status = (
            f"{spec.color_code}{BOLD}DONE {finish_ms:6.2f} ms ({speedup:4.1f}x){RESET}"
            if emitted >= total_chars
            else f"{DIM}RUN  {cur_ms:6.1f} ms ({frac * 100:4.1f}%){RESET}"
        )
        sample_window = STORY_CHARS if emitted >= STORY_CHARS else (emitted % (STORY_CHARS + 1))
        preview_lines = _format_preview(spec.sample_completion, sample_window, col_w - 2, n_lines=5)

        b: list[str] = [
            pad_ansi(f"{spec.color_code}{BOLD}{spec.short_title[:col_w]}{RESET}", col_w),
            pad_ansi(f"{DIM}{spec.subtitle[:col_w]}{RESET}", col_w),
            pad_ansi(f"Wt: {spec.active_weight_mb_label} | BPB: {spec.val_bpb:.4f}"[:col_w], col_w),
            pad_ansi(f"{cps:,.0f} ch/s | {tps:,.0f} tok/s"[:col_w], col_w),
            pad_ansi(f"1 story: {one_story_ms:.3f} ms | RAM: {spec.peak_ram_mb:.1f}M"[:col_w], col_w),
            pad_ansi(f"{_bar(frac, bar_w, spec.color_code)} {frac * 100:5.1f}%", col_w),
            pad_ansi(f"Stories: {done_stories:>2}/{stories} ({emitted:,}/{total_chars:,} ch)"[:col_w], col_w),
            pad_ansi(status, col_w),
            f"{DIM}{'┌' + '─' * (col_w - 2) + '┐'}{RESET}",
        ]
        for pl in preview_lines:
            b.append(f"{DIM}│{RESET}{pl}{DIM}│{RESET}")
        b.append(f"{DIM}{'└' + '─' * (col_w - 2) + '┘'}{RESET}")
        col_blocks.append(b)

    if side_by_side:
        n_rows = len(col_blocks[0])
        for r in range(n_rows):
            lines.append(f"{col_blocks[0][r]}  {col_blocks[1][r]}  {col_blocks[2][r]}")
    else:
        for idx, blk in enumerate(col_blocks):
            lines.extend(blk)
            if idx + 1 < len(col_blocks):
                lines.append("")

    lines.append(rule)
    # Live counter comparing what exp_15 could produce in the elapsed baseline time
    equiv_stories = int((elapsed_s * lanes[2][1]) // STORY_CHARS)
    lines.append(
        f"While {VERIFIED_LANES[0].active_weight_mb_label} FP16 baseline ran {elapsed_s * 1000.0:6.1f} ms, "
        f"{VERIFIED_LANES[2].color_code}{BOLD}0.84 MB exp_15{RESET} throughput equals "
        f"{BOLD}{equiv_stories:,} full 320-char stories{RESET} ({int(elapsed_s * lanes[2][1]):,} chars)."
    )
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Side-by-side ANSI terminal race: 54.02 MB FP16 vs 1.65 MB exp_13 vs 0.84 MB exp_15")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--replay-verified",
        action="store_true",
        help="Deterministic real-time playback of verified Apple M4 (16 GB) timings from results.jsonl (default)",
    )
    mode.add_argument(
        "--live-mlx",
        action="store_true",
        help="Measure and race live on local Apple Silicon GPU with MLX",
    )
    ap.add_argument("--stories", type=int, default=20, help="Number of 320-char stories to race (default: 20 = 6,400 chars)")
    ap.add_argument("--time-scale", type=float, default=1.0, help="Wall-clock slowdown factor (1.0 = strict real time)")
    ap.add_argument("--no-ansi", action="store_true", help="Print static final scoreboard without live cursor animation")
    args = ap.parse_args()

    stories = max(1, args.stories)
    time_scale = max(0.05, args.time_scale)
    total_chars = stories * STORY_CHARS

    if args.live_mlx:
        dev_name, lanes = measure_live_mlx_rates()
        mode_banner = (
            f"{BOLD}\033[38;5;214m[MODE: LIVE-MLX on {dev_name}]{RESET} "
            f"{DIM}Live synthetic timings and token counts. ch/s is a 320-character equivalent. BPB, RAM and text are from Apple M4 (16 GB).{RESET}"
        )
    else:
        lanes = [(s, s.chars_per_sec, s.toks_per_sec) for s in VERIFIED_LANES]
        mode_banner = (
            f"{BOLD}\033[38;5;75m[MODE: REPLAY-VERIFIED — Apple M4 (16 GB) results.jsonl]{RESET} "
            f"{DIM}Measured rates on Apple M4 (16 GB), MLX 0.32.5, TinyStoriesV2-GPT4. Replay duration is derived from those rates.{RESET}"
        )

    slowest_cps = min(cps for _, cps, _ in lanes)
    total_sim_s = total_chars / slowest_cps
    term_cols = shutil.get_terminal_size((120, 36)).columns
    animate = sys.stdout.isatty() and not args.no_ansi

    if not animate:
        final_lines = render_frame(lanes, total_sim_s, total_chars, stories, mode_banner, time_scale, term_cols)
        print("\n".join(final_lines))
        return

    sys.stdout.write("\033[?25l")  # hide cursor
    printed_lines = 0
    try:
        t0 = time.perf_counter()
        while True:
            wall_s = time.perf_counter() - t0
            sim_s = min(total_sim_s, wall_s / time_scale)
            frame = render_frame(lanes, sim_s, total_chars, stories, mode_banner, time_scale, term_cols)
            if printed_lines > 0:
                sys.stdout.write(f"\033[{printed_lines}A")
            sys.stdout.write("\n".join(line + "\033[K" for line in frame) + "\n")
            sys.stdout.flush()
            printed_lines = len(frame)
            if sim_s >= total_sim_s:
                break
            time.sleep(0.016)
    finally:
        sys.stdout.write("\033[?25h")  # restore cursor


if __name__ == "__main__":
    main()
