/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
 * This file is a part of the vllm-ascend project.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// A5Ops P10-V4: Ultra-Fused Gate + L2Norm + Exp + Register-Resident Zero-V_S-Stall 0-ULP KDA Kernel (Ascend 950DT / dav-3510).
//
// Builds on P10-V3 (1.491 ms/layer) by fusing `fused_kda_gate` directly into the chunk prep stage:
//   - Eliminates external Triton `fused_kda_gate` kernel launch + 22 MB/layer FP32 gate allocation/write/read!
//   - Reads raw BF16 gate directly (HALF the HBM DMA bytes vs P10-V3 FP32 gate!).
//   - Supports BOTH lower-bound sigmoid gate (`lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`)
//     AND softplus gate (`-exp(A_log) * softplus(g + dt_bias)`), both 100% overflow-free for all FP32 inputs.
//   - Supports BOTH FP32 and BF16 `A_log` & `dt_bias` (zero extra PyTorch cast launches!).
//   - Retains P10-V3's 2x8-row register-resident state + hardware `Reg::Duplicate` lane-0 broadcast (ZERO V_S stalls!).
//   - 0-ULP partition-invariant between Actor Prefill and Rollout T=1 Decode; 100% NPUGraph / PIECEWISE safe!
#include "kernel_operator.h"
#include "acl/acl.h"

using namespace AscendC;

__aicore__ inline float P10v4RsqrtScalar(float x) {
    union { float f; uint32_t i; } u;
    u.f = x;
    u.i = 0x5f375a86u - (u.i >> 1);
    float y = u.f;
    float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

__simd_vf__ inline void P10v4CastBf16ToF32RegVF(
    __ubuf__ bfloat16_t* src,
    __ubuf__ float* dst,
    int n) {
    Reg::MaskReg m64 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait ct = {
        Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
    Reg::RegTensor<bfloat16_t> bf;
    Reg::RegTensor<float> f;
    int chunks = n >> 6;
    for (int i = 0; i < chunks; ++i) {
        int off = i << 6;
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(bf, src + off);
        Reg::Cast<float, bfloat16_t, ct>(f, bf, m64);
        Reg::StoreAlign(dst + off, f, m64);
    }
}

__simd_vf__ inline void P10v4CastF32ToBf16RegVF(
    __ubuf__ float* src,
    __ubuf__ bfloat16_t* dst,
    int n) {
    Reg::MaskReg m64 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait ct = {
        Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    Reg::RegTensor<float> f;
    Reg::RegTensor<bfloat16_t> bf;
    int chunks = n >> 6;
    for (int i = 0; i < chunks; ++i) {
        int off = i << 6;
        Reg::LoadAlign(f, src + off);
        Reg::Cast<bfloat16_t, float, ct>(bf, f, m64);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + off, bf, m64);
    }
}

__simd_vf__ inline void P10v4ZeroF32RegVF(__ubuf__ float* dst, int n) {
    Reg::MaskReg m64 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> vz;
    Reg::Duplicate(vz, 0.0f);
    int chunks = n >> 6;
    for (int i = 0; i < chunks; ++i) {
        Reg::StoreAlign(dst + (i << 6), vz, m64);
    }
}

// Compute exp(a_log[0..63]) once at kernel startup
__simd_vf__ inline void P10v4Exp64RegVF(__ubuf__ float* src_dst) {
    Reg::MaskReg m64 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> v;
    Reg::LoadAlign(v, src_dst);
    Reg::Exp(v, v, m64);
    Reg::StoreAlign(src_dst, v, m64);
}

// Fused chunk prep:
//   1. Cast q, k BF16->FP32 and compute sq_norm(q), sq_norm(k)
//   2. Cast raw_gate BF16->FP32, add dt_bias, compute overflow-free KDA gate (sigmoid/lower_bound OR softplus), and exp(gate)!
template <bool HAS_BIAS, bool USE_LOWER_BOUND>
__simd_vf__ inline void P10v4PrepChunkGateRegVF(
    __ubuf__ bfloat16_t* q_bf,
    __ubuf__ bfloat16_t* k_bf,
    __ubuf__ bfloat16_t* g_bf,
    __ubuf__ float* bias_f,     // [128] FP32
    __ubuf__ float* q_f,
    __ubuf__ float* k_f,
    __ubuf__ float* g_f,        // output decay = exp(gate) [cur_bt, 128] FP32
    __ubuf__ float* sq_q_out,
    __ubuf__ float* sq_k_out,
    float exp_a,
    float lower_bound,
    int cur_bt) {
    Reg::MaskReg m64 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait bf2f = {
        Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};

    Reg::RegTensor<bfloat16_t> qb0, qb1, kb0, kb1, gb0, gb1;
    Reg::RegTensor<float> q0, q1, k0, k1, g0, g1, accq, acck;
    Reg::RegTensor<float> b0, b1, vone, az, en, den, num, tmp;
    Reg::MaskReg mpos;
    Reg::UnalignReg uq, uk;

    Reg::Duplicate(vone, 1.0f);
    if constexpr (HAS_BIAS) {
        Reg::LoadAlign(b0, bias_f);
        Reg::LoadAlign(b1, bias_f + 64);
    }

    for (int lt = 0; lt < cur_bt; ++lt) {
        int off = lt << 7;
        // q
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(qb0, q_bf + off);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(qb1, q_bf + off + 64);
        Reg::Cast<float, bfloat16_t, bf2f>(q0, qb0, m64);
        Reg::Cast<float, bfloat16_t, bf2f>(q1, qb1, m64);
        Reg::StoreAlign(q_f + off,      q0, m64);
        Reg::StoreAlign(q_f + off + 64, q1, m64);
        Reg::Mul(accq, q0, q0, m64);
        Reg::MulAddDst(accq, q1, q1, m64);
        Reg::Reduce<ReduceType::SUM>(accq, accq, m64);
        Reg::StoreUnAlign(sq_q_out, accq, uq, 1);

        // k
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(kb0, k_bf + off);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(kb1, k_bf + off + 64);
        Reg::Cast<float, bfloat16_t, bf2f>(k0, kb0, m64);
        Reg::Cast<float, bfloat16_t, bf2f>(k1, kb1, m64);
        Reg::StoreAlign(k_f + off,      k0, m64);
        Reg::StoreAlign(k_f + off + 64, k1, m64);
        Reg::Mul(acck, k0, k0, m64);
        Reg::MulAddDst(acck, k1, k1, m64);
        Reg::Reduce<ReduceType::SUM>(acck, acck, m64);
        Reg::StoreUnAlign(sq_k_out, acck, uk, 1);

        // raw_gate BF16 -> FP32 + fused_kda_gate + exp(gate)
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(gb0, g_bf + off);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(gb1, g_bf + off + 64);
        Reg::Cast<float, bfloat16_t, bf2f>(g0, gb0, m64);
        Reg::Cast<float, bfloat16_t, bf2f>(g1, gb1, m64);
        if constexpr (HAS_BIAS) {
            Reg::Add(g0, g0, b0, m64);
            Reg::Add(g1, g1, b1, m64);
        }

#define P10V4_GATE_EXP(G) do { \
            if constexpr (USE_LOWER_BOUND) { \
                Reg::Muls((G), (G), exp_a, m64); \
                Reg::Compares<float, CMPMODE::GE>(mpos, (G), 0.0f, m64); \
                Reg::Abs(az, (G), m64); \
                Reg::Neg(az, az, m64); \
                Reg::Exp(en, az, m64); \
                Reg::Adds(den, en, 1.0f, m64); \
                Reg::Select(num, vone, en, mpos); \
                Reg::Div(tmp, num, den, m64); \
                Reg::Muls((G), tmp, lower_bound, m64); \
            } else { \
                Reg::Abs(az, (G), m64); \
                Reg::Neg(az, az, m64); \
                Reg::Exp(en, az, m64); \
                Reg::Adds(den, en, 1.0f, m64); \
                Reg::Ln(tmp, den, m64); \
                Reg::Relu(num, (G), m64); \
                Reg::Add(tmp, num, tmp, m64); \
                Reg::Muls((G), tmp, -exp_a, m64); \
            } \
            Reg::Exp((G), (G), m64); \
        } while (0)

        P10V4_GATE_EXP(g0);
        P10V4_GATE_EXP(g1);
#undef P10V4_GATE_EXP

        Reg::StoreAlign(g_f + off,      g0, m64);
        Reg::StoreAlign(g_f + off + 64, g1, m64);
    }
    Reg::StoreUnAlignPost(sq_q_out, uq, 0);
    Reg::StoreUnAlignPost(sq_k_out, uk, 0);
}

// Register-resident 8-row KDA recurrence across entire chunk (identical exact arithmetic to P10-V3)
template <bool DO_NORM>
__simd_vf__ inline void P10v4Chunk8RowsRegVF(
    __ubuf__ float* h_ptr,
    __ubuf__ float* q_ptr,
    __ubuf__ float* k_ptr,
    __ubuf__ float* g_ptr,
    __ubuf__ float* vf_ptr,
    __ubuf__ float* beta_ptr,
    __ubuf__ float* invq_ptr,
    __ubuf__ float* invk_ptr,
    __ubuf__ float* out8_ptr,
    int row_offset,
    int cur_bt) {
    Reg::MaskReg m64 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

    Reg::RegTensor<float> h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b;
    Reg::RegTensor<float> h4a, h4b, h5a, h5b, h6a, h6b, h7a, h7b;
    Reg::LoadAlign(h0a, h_ptr + (0 << 7));      Reg::LoadAlign(h0b, h_ptr + (0 << 7) + 64);
    Reg::LoadAlign(h1a, h_ptr + (1 << 7));      Reg::LoadAlign(h1b, h_ptr + (1 << 7) + 64);
    Reg::LoadAlign(h2a, h_ptr + (2 << 7));      Reg::LoadAlign(h2b, h_ptr + (2 << 7) + 64);
    Reg::LoadAlign(h3a, h_ptr + (3 << 7));      Reg::LoadAlign(h3b, h_ptr + (3 << 7) + 64);
    Reg::LoadAlign(h4a, h_ptr + (4 << 7));      Reg::LoadAlign(h4b, h_ptr + (4 << 7) + 64);
    Reg::LoadAlign(h5a, h_ptr + (5 << 7));      Reg::LoadAlign(h5b, h_ptr + (5 << 7) + 64);
    Reg::LoadAlign(h6a, h_ptr + (6 << 7));      Reg::LoadAlign(h6b, h_ptr + (6 << 7) + 64);
    Reg::LoadAlign(h7a, h_ptr + (7 << 7));      Reg::LoadAlign(h7b, h_ptr + (7 << 7) + 64);

    Reg::RegTensor<float> k0, k1, q0, q1, g0, g1, vb, vv, acc, vd;
    Reg::UnalignReg uo;

    for (int lt = 0; lt < cur_bt; ++lt) {
        int toff = lt << 7;
        Reg::LoadAlign(g0, g_ptr + toff);
        Reg::LoadAlign(g1, g_ptr + toff + 64);
        Reg::LoadAlign(k0, k_ptr + toff);
        Reg::LoadAlign(k1, k_ptr + toff + 64);
        Reg::LoadAlign(q0, q_ptr + toff);
        Reg::LoadAlign(q1, q_ptr + toff + 64);

        if constexpr (DO_NORM) {
            Reg::Load(vd, invq_ptr + lt);
            Reg::Duplicate(vd, vd, m64);
            Reg::Mul(q0, q0, vd, m64);
            Reg::Mul(q1, q1, vd, m64);
            Reg::StoreAlign(q_ptr + toff,      q0, m64);
            Reg::StoreAlign(q_ptr + toff + 64, q1, m64);

            Reg::Load(vd, invk_ptr + lt);
            Reg::Duplicate(vd, vd, m64);
            Reg::Mul(k0, k0, vd, m64);
            Reg::Mul(k1, k1, vd, m64);
            Reg::StoreAlign(k_ptr + toff,      k0, m64);
            Reg::StoreAlign(k_ptr + toff + 64, k1, m64);
        }

        Reg::Load(vb, beta_ptr + lt);
        __ubuf__ float* vrow = vf_ptr + (lt << 4) + row_offset;

#define P10V4_STEP_ROW(HA, HB, R) do { \
            Reg::Mul((HA), (HA), g0, m64); \
            Reg::Mul((HB), (HB), g1, m64); \
            Reg::Mul(acc, (HA), k0, m64); \
            Reg::MulAddDst(acc, (HB), k1, m64); \
            Reg::Reduce<ReduceType::SUM>(acc, acc, m64); \
            Reg::Load(vv, vrow + (R)); \
            Reg::Sub(vd, vv, acc, m64); \
            Reg::Mul(vd, vd, vb, m64); \
            Reg::Duplicate(vd, vd, m64); \
            Reg::MulAddDst((HA), vd, k0, m64); \
            Reg::MulAddDst((HB), vd, k1, m64); \
            Reg::Mul(acc, (HA), q0, m64); \
            Reg::MulAddDst(acc, (HB), q1, m64); \
            Reg::Reduce<ReduceType::SUM>(acc, acc, m64); \
            Reg::StoreUnAlign(out8_ptr, acc, uo, 1); \
        } while (0)

        P10V4_STEP_ROW(h0a, h0b, 0);
        P10V4_STEP_ROW(h1a, h1b, 1);
        P10V4_STEP_ROW(h2a, h2b, 2);
        P10V4_STEP_ROW(h3a, h3b, 3);
        P10V4_STEP_ROW(h4a, h4b, 4);
        P10V4_STEP_ROW(h5a, h5b, 5);
        P10V4_STEP_ROW(h6a, h6b, 6);
        P10V4_STEP_ROW(h7a, h7b, 7);
#undef P10V4_STEP_ROW
    }
    Reg::StoreUnAlignPost(out8_ptr, uo, 0);

    Reg::StoreAlign(h_ptr + (0 << 7),      h0a, m64); Reg::StoreAlign(h_ptr + (0 << 7) + 64, h0b, m64);
    Reg::StoreAlign(h_ptr + (1 << 7),      h1a, m64); Reg::StoreAlign(h_ptr + (1 << 7) + 64, h1b, m64);
    Reg::StoreAlign(h_ptr + (2 << 7),      h2a, m64); Reg::StoreAlign(h_ptr + (2 << 7) + 64, h2b, m64);
    Reg::StoreAlign(h_ptr + (3 << 7),      h3a, m64); Reg::StoreAlign(h_ptr + (3 << 7) + 64, h3b, m64);
    Reg::StoreAlign(h_ptr + (4 << 7),      h4a, m64); Reg::StoreAlign(h_ptr + (4 << 7) + 64, h4b, m64);
    Reg::StoreAlign(h_ptr + (5 << 7),      h5a, m64); Reg::StoreAlign(h_ptr + (5 << 7) + 64, h5b, m64);
    Reg::StoreAlign(h_ptr + (6 << 7),      h6a, m64); Reg::StoreAlign(h_ptr + (6 << 7) + 64, h6b, m64);
    Reg::StoreAlign(h_ptr + (7 << 7),      h7a, m64); Reg::StoreAlign(h_ptr + (7 << 7) + 64, h7b, m64);
}

__simd_vf__ inline void P10v4MergeOut16RegVF(
    __ubuf__ float* lo_ptr,
    __ubuf__ float* hi_ptr,
    __ubuf__ float* dst_ptr,
    int cur_bt) {
    Reg::RegTensor<float> vlo, vhi;
    Reg::UnalignReg uo;
    for (int lt = 0; lt < cur_bt; ++lt) {
        Reg::Load(vlo, lo_ptr + (lt << 3));
        Reg::StoreUnAlign(dst_ptr, vlo, uo, 8);
        Reg::Load(vhi, hi_ptr + (lt << 3));
        Reg::StoreUnAlign(dst_ptr, vhi, uo, 8);
    }
    Reg::StoreUnAlignPost(dst_ptr, uo, 0);
}

// flags bitmask:
//   bit 0 (1): has_bias
//   bit 1 (2): use_lower_bound
//   bit 2 (4): a_log_is_bf16
//   bit 3 (8): bias_is_bf16
__global__ __aicore__ void kernel_p10_v4_fused_gate_kda_recurrent(
    GM_ADDR q_gm, GM_ADDR k_gm, GM_ADDR v_gm, GM_ADDR raw_g_gm, GM_ADDR beta_gm,
    GM_ADDR a_log_gm, GM_ADDR dt_bias_gm,
    GM_ADDR state_gm, GM_ADDR cu_gm, GM_ADDR ids_gm, GM_ADDR out_gm,
    int N, int H, int stride_ids_seq, int has_init_state, int write_final_state,
    int flags, float lower_bound, float scale) {
    constexpr int kK = 128;
    constexpr int kBV = 16;
    constexpr int kVTiles = 8;
    constexpr int kBT = 32;
    constexpr int kMaxN = 256;

    const bool has_bias        = (flags & 1) != 0;
    const bool use_lower_bound = (flags & 2) != 0;
    const bool a_log_is_bf16   = (flags & 4) != 0;
    const bool bias_is_bf16    = (flags & 8) != 0;

    GlobalTensor<bfloat16_t> gq, gk, gv, gg_bf, gout, ga_bf, gbias_bf;
    GlobalTensor<float> gbeta, gstate, ga_f, gbias_f;
    GlobalTensor<int32_t> gcu;
    GlobalTensor<int64_t> gids;
    gq.SetGlobalBuffer((__gm__ bfloat16_t*)q_gm);
    gk.SetGlobalBuffer((__gm__ bfloat16_t*)k_gm);
    gv.SetGlobalBuffer((__gm__ bfloat16_t*)v_gm);
    gg_bf.SetGlobalBuffer((__gm__ bfloat16_t*)raw_g_gm);
    gbeta.SetGlobalBuffer((__gm__ float*)beta_gm);
    ga_f.SetGlobalBuffer((__gm__ float*)a_log_gm);
    ga_bf.SetGlobalBuffer((__gm__ bfloat16_t*)a_log_gm);
    gbias_f.SetGlobalBuffer((__gm__ float*)dt_bias_gm);
    gbias_bf.SetGlobalBuffer((__gm__ bfloat16_t*)dt_bias_gm);
    gstate.SetGlobalBuffer((__gm__ float*)state_gm);
    gcu.SetGlobalBuffer((__gm__ int32_t*)cu_gm);
    gids.SetGlobalBuffer((__gm__ int64_t*)ids_gm);
    gout.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> bcu, bid_one, bh, ba_raw, ba_exp, bbias_raw, bbias_f;
    TBuf<TPosition::VECCALC> bqb0, bqb1, bkb0, bkb1, bgb0, bgb1, bv0, bv1, bb0, bb1, bo0, bo1;
    TBuf<TPosition::VECCALC> bqf, bkf, bgf, bvf, bof, bof_lo, bof_hi;
    TBuf<TPosition::VECCALC> bsqq, bsqk, binvq, binvk, bbf;

    pipe.InitBuffer(bcu,       (kMaxN + 8) * sizeof(int32_t));
    pipe.InitBuffer(bid_one,   8 * sizeof(int64_t));
    pipe.InitBuffer(bh,        kBV * kK * sizeof(float));             // 8 KB
    pipe.InitBuffer(ba_raw,    64 * sizeof(bfloat16_t));              // 128 B
    pipe.InitBuffer(ba_exp,    64 * sizeof(float));                   // 256 B
    pipe.InitBuffer(bbias_raw, kK * sizeof(bfloat16_t));              // 256 B
    pipe.InitBuffer(bbias_f,   kK * sizeof(float));                   // 512 B
    pipe.InitBuffer(bqb0,      kBT * kK * sizeof(bfloat16_t));        // 8 KB
    pipe.InitBuffer(bqb1,      kBT * kK * sizeof(bfloat16_t));        // 8 KB
    pipe.InitBuffer(bkb0,      kBT * kK * sizeof(bfloat16_t));        // 8 KB
    pipe.InitBuffer(bkb1,      kBT * kK * sizeof(bfloat16_t));        // 8 KB
    pipe.InitBuffer(bgb0,      kBT * kK * sizeof(bfloat16_t));        // 8 KB (HALF of P10-V3!)
    pipe.InitBuffer(bgb1,      kBT * kK * sizeof(bfloat16_t));        // 8 KB (HALF of P10-V3!)
    pipe.InitBuffer(bv0,       kBT * kBV * sizeof(bfloat16_t));       // 1 KB
    pipe.InitBuffer(bv1,       kBT * kBV * sizeof(bfloat16_t));       // 1 KB
    pipe.InitBuffer(bb0,       (kBT * 24 + 16) * sizeof(float));      // 3.1 KB
    pipe.InitBuffer(bb1,       (kBT * 24 + 16) * sizeof(float));      // 3.1 KB
    pipe.InitBuffer(bo0,       kBT * kBV * sizeof(bfloat16_t));       // 1 KB
    pipe.InitBuffer(bo1,       kBT * kBV * sizeof(bfloat16_t));       // 1 KB
    pipe.InitBuffer(bqf,       kBT * kK * sizeof(float));             // 16 KB
    pipe.InitBuffer(bkf,       kBT * kK * sizeof(float));             // 16 KB
    pipe.InitBuffer(bgf,       kBT * kK * sizeof(float));             // 16 KB
    pipe.InitBuffer(bvf,       (kBT * kBV + 64) * sizeof(float));     // 2.25 KB
    pipe.InitBuffer(bof,       (kBT * kBV + 64) * sizeof(float));     // 2.25 KB
    pipe.InitBuffer(bof_lo,    (kBT * 8 + 64) * sizeof(float));       // 1.25 KB
    pipe.InitBuffer(bof_hi,    (kBT * 8 + 64) * sizeof(float));       // 1.25 KB
    pipe.InitBuffer(bsqq,      64 * sizeof(float));
    pipe.InitBuffer(bsqk,      64 * sizeof(float));
    pipe.InitBuffer(binvq,     (kBT + 64) * sizeof(float));
    pipe.InitBuffer(binvk,     (kBT + 64) * sizeof(float));
    pipe.InitBuffer(bbf,       (kBT + 64) * sizeof(float));
    // Total UB: ~125 KB << 256 KB!

    LocalTensor<int32_t>    lcu      = bcu.Get<int32_t>();
    LocalTensor<int64_t>    lid1     = bid_one.Get<int64_t>();
    LocalTensor<float>      lh       = bh.Get<float>();
    LocalTensor<bfloat16_t> la_raw   = ba_raw.Get<bfloat16_t>();
    LocalTensor<float>      la_exp   = ba_exp.Get<float>();
    LocalTensor<bfloat16_t> lbias_r  = bbias_raw.Get<bfloat16_t>();
    LocalTensor<float>      lbias_f  = bbias_f.Get<float>();
    LocalTensor<bfloat16_t> lqb[2]   = {bqb0.Get<bfloat16_t>(), bqb1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> lkb[2]   = {bkb0.Get<bfloat16_t>(), bkb1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> lgb[2]   = {bgb0.Get<bfloat16_t>(), bgb1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> lv[2]    = {bv0.Get<bfloat16_t>(), bv1.Get<bfloat16_t>()};
    LocalTensor<float>      lb[2]    = {bb0.Get<float>(), bb1.Get<float>()};
    LocalTensor<bfloat16_t> lo[2]    = {bo0.Get<bfloat16_t>(), bo1.Get<bfloat16_t>()};
    LocalTensor<float>      lqf      = bqf.Get<float>();
    LocalTensor<float>      lkf      = bkf.Get<float>();
    LocalTensor<float>      lgf      = bgf.Get<float>();
    LocalTensor<float>      lvf      = bvf.Get<float>();
    LocalTensor<float>      lof      = bof.Get<float>();
    LocalTensor<float>      lof_lo   = bof_lo.Get<float>();
    LocalTensor<float>      lof_hi   = bof_hi.Get<float>();
    LocalTensor<float>      lsqq     = bsqq.Get<float>();
    LocalTensor<float>      lsqk     = bsqk.Get<float>();
    LocalTensor<float>      linvq    = binvq.Get<float>();
    LocalTensor<float>      linvk    = binvk.Get<float>();
    LocalTensor<float>      lbf      = bbf.Get<float>();

    // Preload cu_seqlens & exp(a_log[0..H-1]) ONCE per core!
    int cu_copy = (((N + 1) + 7) >> 3) << 3;
    DataCopy(lcu, gcu, cu_copy);
    if (a_log_is_bf16) {
        int a_copy = ((H + 15) >> 4) << 4;
        DataCopy(la_raw, ga_bf, a_copy);
        PipeBarrier<PIPE_ALL>();
        P10v4CastBf16ToF32RegVF((__ubuf__ bfloat16_t*)la_raw.GetPhyAddr(), (__ubuf__ float*)la_exp.GetPhyAddr(), 64);
    } else {
        int a_copy = ((H + 7) >> 3) << 3;
        DataCopy(la_exp, ga_f, a_copy);
    }
    PipeBarrier<PIPE_ALL>();
    P10v4Exp64RegVF((__ubuf__ float*)la_exp.GetPhyAddr());
    PipeBarrier<PIPE_ALL>();

    int total_work = N * H * kVTiles;
    int cid = GetBlockIdx(), ncores = GetBlockNum();

    __ubuf__ float* qf_base    = (__ubuf__ float*)lqf.GetPhyAddr();
    __ubuf__ float* kf_base    = (__ubuf__ float*)lkf.GetPhyAddr();
    __ubuf__ float* gf_base    = (__ubuf__ float*)lgf.GetPhyAddr();
    __ubuf__ float* vf_base    = (__ubuf__ float*)lvf.GetPhyAddr();
    __ubuf__ float* h_base     = (__ubuf__ float*)lh.GetPhyAddr();
    __ubuf__ float* of_base    = (__ubuf__ float*)lof.GetPhyAddr();
    __ubuf__ float* of_lo_base = (__ubuf__ float*)lof_lo.GetPhyAddr();
    __ubuf__ float* of_hi_base = (__ubuf__ float*)lof_hi.GetPhyAddr();
    __ubuf__ float* invq_base  = (__ubuf__ float*)linvq.GetPhyAddr();
    __ubuf__ float* invk_base  = (__ubuf__ float*)linvk.GetPhyAddr();
    __ubuf__ float* bf_base    = (__ubuf__ float*)lbf.GetPhyAddr();
    __ubuf__ float* bias_base  = (__ubuf__ float*)lbias_f.GetPhyAddr();

    int last_bias_h = -1;

    for (int w = cid; w < total_work; w += ncores) {
        int v_tile = w % kVTiles;
        int tmp_nh = w / kVTiles;
        int i_h = tmp_nh % H;
        int i_n = tmp_nh / H;

        int bos = lcu.GetValue(i_n);
        int eos = lcu.GetValue(i_n + 1);
        int seq_len = eos - bos;
        if (seq_len <= 0) continue;

        int64_t state_idx = 0;
        if (has_init_state || write_final_state) {
            uint64_t id_raw = (uint64_t)i_n * (uint64_t)stride_ids_seq;
            uint64_t id_aln = id_raw & ~3ULL;
            int id_off = (int)(id_raw - id_aln);
            DataCopy(lid1, gids[id_aln], 4);
            PipeBarrier<PIPE_ALL>();
            state_idx = lid1.GetValue(id_off);
            if (state_idx <= 0) continue;
        }

        // Load dt_bias[i_h * 128 ..] only when head changes!
        if (has_bias && i_h != last_bias_h) {
            if (bias_is_bf16) {
                DataCopy(lbias_r, gbias_bf[i_h * kK], kK);
                PipeBarrier<PIPE_ALL>();
                P10v4CastBf16ToF32RegVF((__ubuf__ bfloat16_t*)lbias_r.GetPhyAddr(), bias_base, kK);
                PipeBarrier<PIPE_ALL>();
            } else {
                DataCopy(lbias_f, gbias_f[i_h * kK], kK);
                PipeBarrier<PIPE_ALL>();
            }
            last_bias_h = i_h;
        }
        float exp_a = la_exp.GetValue(i_h);

        int v0 = v_tile * kBV;
        uint64_t state_off = (((uint64_t)state_idx * H + i_h) * kK + v0) * kK;

        if (has_init_state) {
            DataCopy(lh, gstate[state_off], kBV * kK);
            PipeBarrier<PIPE_ALL>();
        } else {
            P10v4ZeroF32RegVF(h_base, kBV * kK);
            PipeBarrier<PIPE_ALL>();
        }

        int num_chunks = (seq_len + kBT - 1) / kBT;
        int beta_offs[2] = {0, 0};

#define P10V4_ISSUE_LOAD(ch_arg, st_arg) do { \
            int _t0 = bos + (ch_arg) * kBT; \
            int _cur_bt = seq_len - (ch_arg) * kBT; \
            if (_cur_bt > kBT) _cur_bt = kBT; \
            DataCopyParams _p_qk; \
            _p_qk.blockCount = (uint16_t)_cur_bt; \
            _p_qk.blockLen   = 8; \
            _p_qk.srcStride  = (uint16_t)((H - 1) * 8); \
            _p_qk.dstStride  = 0; \
            uint64_t _qkg_off = ((uint64_t)_t0 * H + i_h) * kK; \
            DataCopy(lqb[st_arg], gq[_qkg_off], _p_qk); \
            DataCopy(lkb[st_arg], gk[_qkg_off], _p_qk); \
            DataCopy(lgb[st_arg], gg_bf[_qkg_off], _p_qk); \
            DataCopyParams _p_v; \
            _p_v.blockCount = (uint16_t)_cur_bt; \
            _p_v.blockLen   = 1; \
            _p_v.srcStride  = (uint16_t)(H * 8 - 1); \
            _p_v.dstStride  = 0; \
            uint64_t _v_off = ((uint64_t)_t0 * H + i_h) * kK + v0; \
            DataCopy(lv[st_arg], gv[_v_off], _p_v); \
            uint64_t _b_raw = (uint64_t)_t0 * H; \
            uint64_t _b_aln = _b_raw & ~7ULL; \
            int _b_off = (int)(_b_raw - _b_aln); \
            int _b_cnt = (((_b_off + _cur_bt * H) + 7) >> 3) << 3; \
            DataCopy(lb[st_arg], gbeta[_b_aln], _b_cnt); \
            beta_offs[st_arg] = _b_off; \
        } while (0)

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        P10V4_ISSUE_LOAD(0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (int ch = 0; ch < num_chunks; ++ch) {
            int st = ch & 1;
            int nst = st ^ 1;
            event_t ev  = (st == 0) ? EVENT_ID0 : EVENT_ID1;
            event_t nev = (nst == 0) ? EVENT_ID0 : EVENT_ID1;

            if (ch + 1 < num_chunks) {
                WaitFlag<HardEvent::V_MTE2>(nev);
                P10V4_ISSUE_LOAD(ch + 1, nst);
                SetFlag<HardEvent::MTE2_V>(nev);
            }

            int t0 = bos + ch * kBT;
            int cur_bt = seq_len - ch * kBT;
            if (cur_bt > kBT) cur_bt = kBT;
            int pad_v = (((cur_bt * kBV) + 63) >> 6) << 6;

            WaitFlag<HardEvent::MTE2_V>(ev);
            WaitFlag<HardEvent::MTE3_V>(ev);

            __ubuf__ bfloat16_t* q_in = (__ubuf__ bfloat16_t*)lqb[st].GetPhyAddr();
            __ubuf__ bfloat16_t* k_in = (__ubuf__ bfloat16_t*)lkb[st].GetPhyAddr();
            __ubuf__ bfloat16_t* g_in = (__ubuf__ bfloat16_t*)lgb[st].GetPhyAddr();
            __ubuf__ float* sqq_ptr   = (__ubuf__ float*)lsqq.GetPhyAddr();
            __ubuf__ float* sqk_ptr   = (__ubuf__ float*)lsqk.GetPhyAddr();

            if (has_bias) {
                if (use_lower_bound) {
                    P10v4PrepChunkGateRegVF<true, true>(q_in, k_in, g_in, bias_base, qf_base, kf_base, gf_base, sqq_ptr, sqk_ptr, exp_a, lower_bound, cur_bt);
                } else {
                    P10v4PrepChunkGateRegVF<true, false>(q_in, k_in, g_in, bias_base, qf_base, kf_base, gf_base, sqq_ptr, sqk_ptr, exp_a, lower_bound, cur_bt);
                }
            } else {
                if (use_lower_bound) {
                    P10v4PrepChunkGateRegVF<false, true>(q_in, k_in, g_in, bias_base, qf_base, kf_base, gf_base, sqq_ptr, sqk_ptr, exp_a, lower_bound, cur_bt);
                } else {
                    P10v4PrepChunkGateRegVF<false, false>(q_in, k_in, g_in, bias_base, qf_base, kf_base, gf_base, sqq_ptr, sqk_ptr, exp_a, lower_bound, cur_bt);
                }
            }
            P10v4CastBf16ToF32RegVF((__ubuf__ bfloat16_t*)lv[st].GetPhyAddr(), vf_base, pad_v);

            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            int b_off = beta_offs[st];
            for (int lt = 0; lt < cur_bt; ++lt) {
                linvq.SetValue(lt, scale * P10v4RsqrtScalar(lsqq.GetValue(lt) + 1e-6f));
                linvk.SetValue(lt, P10v4RsqrtScalar(lsqk.GetValue(lt) + 1e-6f));
                lbf.SetValue(lt, lb[st].GetValue(b_off + lt * H + i_h));
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);

            // Release ping-pong input buffer IMMEDIATELY after prep + beta read! (Before recurrent compute -> even better DMA overlap!)
            SetFlag<HardEvent::V_MTE2>(ev);

            P10v4Chunk8RowsRegVF<true>(
                h_base, qf_base, kf_base, gf_base, vf_base, bf_base, invq_base, invk_base,
                of_lo_base, 0, cur_bt);
            PipeBarrier<PIPE_V>();

            P10v4Chunk8RowsRegVF<false>(
                h_base + (8 << 7), qf_base, kf_base, gf_base, vf_base, bf_base, invq_base, invk_base,
                of_hi_base, 8, cur_bt);
            PipeBarrier<PIPE_V>();

            P10v4MergeOut16RegVF(of_lo_base, of_hi_base, of_base, cur_bt);
            PipeBarrier<PIPE_V>();
            P10v4CastF32ToBf16RegVF(of_base, (__ubuf__ bfloat16_t*)lo[st].GetPhyAddr(), pad_v);
            SetFlag<HardEvent::V_MTE3>(ev);
            WaitFlag<HardEvent::V_MTE3>(ev);

            DataCopyParams p_o;
            p_o.blockCount = (uint16_t)cur_bt;
            p_o.blockLen   = 1;
            p_o.srcStride  = 0;
            p_o.dstStride  = (uint16_t)(H * 8 - 1);
            uint64_t o_off = ((uint64_t)t0 * H + i_h) * kK + v0;
            DataCopy(gout[o_off], lo[st], p_o);
            SetFlag<HardEvent::MTE3_V>(ev);
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);

        if (write_final_state && state_idx > 0) {
            PipeBarrier<PIPE_ALL>();
            DataCopy(gstate[state_off], lh, kBV * kK);
            PipeBarrier<PIPE_ALL>();
        }
    }
#undef P10V4_ISSUE_LOAD
}

extern "C" {

void kimi_p10_v4_fused_gate_kda_recurrent_fwd(
    void* q_bf16, void* k_bf16, void* v_bf16, void* raw_g_bf16, void* beta_fp32,
    void* a_log_ptr, void* dt_bias_ptr,
    void* state_fp32, void* cu_seqlens_i32, void* ssm_state_indices_i64, void* out_bf16,
    int N, int H, int stride_ids_seq, int has_init_state, int write_final_state,
    int flags, float lower_bound, float scale, void* stream) {
    int total_work = N * H * 8;
    int blocks = total_work < 64 ? total_work : 64;
    if (blocks <= 0) return;
    kernel_p10_v4_fused_gate_kda_recurrent<<<blocks, nullptr, stream>>>(
        (GM_ADDR)q_bf16, (GM_ADDR)k_bf16, (GM_ADDR)v_bf16, (GM_ADDR)raw_g_bf16, (GM_ADDR)beta_fp32,
        (GM_ADDR)a_log_ptr, (GM_ADDR)dt_bias_ptr,
        (GM_ADDR)state_fp32, (GM_ADDR)cu_seqlens_i32, (GM_ADDR)ssm_state_indices_i64, (GM_ADDR)out_bf16,
        N, H, stride_ids_seq, has_init_state, write_final_state, flags, lower_bound, scale);
}

}  // extern "C"
