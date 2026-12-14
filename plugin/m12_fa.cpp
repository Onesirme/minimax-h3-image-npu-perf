#define K_MAX_SHAPE_DIM 0
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/kernel/matmul_activation.hpp"
#include "tiling/platform/platform_ascendc.h"
#include <kernel_common.hpp>
#include "pv_matmul_m12c.hpp"
#include "qk_matmul_m12.hpp"

using namespace Catlass;
using namespace AscendC;
using B = bfloat16_t;
using Row = layout::RowMajor;
using Col = layout::ColumnMajor;
using HF = Gemm::GemmType<half, Row>;
using BF = Gemm::GemmType<B, Row>;
using FP = Gemm::GemmType<float, Row>;
using Res = Arch::Resource<Arch::AtlasA2>;
using F = LocalTensor<float>;
using H = LocalTensor<half>;

constexpr uint32_t D = 128, R = 64, RH = 32, Lead = 2, Slots = Lead + 1;
constexpr float NEG = -__builtin_inff();
#define VBAR PipeBarrier<PIPE_V>()
#define ALLBAR PipeBarrier<PIPE_ALL>()

template<HardEvent E>
__aicore__ inline void fence(int id = 0) {
    SetFlag<E>(id);
    WaitFlag<E>(id);
}

using HmQK = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2FAIQKT<false, false, true>,
    GemmShape<128, 128, 128>, GemmShape<128, 128, 128>, BF, Gemm::GemmType<B, Col>, HF>;

template<class PartialT>
using HmPVT = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2FAIPVT<false, false>,
    GemmShape<128, 128, 128>, GemmShape<128, 128, 128>, HF, HF, Gemm::GemmType<PartialT, Row>>;

template<int W, bool maximum>
__aicore__ inline void reduceRows32(H dst, H x, H tmp) {
    constexpr int T = W / 128;
    if constexpr (maximum) Max(tmp, x, x[RH * D], RH * D);
    else Add(tmp, x, x[RH * D], RH * D);
    VBAR;
    for (int t = 2; t < T; ++t) {
        if constexpr (maximum) Max(tmp, tmp, x[t * RH * D], RH * D);
        else Add(tmp, tmp, x[t * RH * D], RH * D);
        VBAR;
    }
    if constexpr (maximum) WholeReduceMax(dst, tmp, 128, RH, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    else WholeReduceSum(dst, tmp, 128, RH, 1, 1, 8);
    VBAR;
}

template<int W>
__aicore__ inline void loadChunk32(H xSlot, GlobalTensor<half> scBase, uint32_t qi, uint32_t sub, uint32_t hi) {
    constexpr int T = W / 128;
    constexpr uint32_t L1 = D * W;
    uint32_t rowOff = (sub * R + hi * RH) * D;
    auto src = scBase[qi * L1 + rowOff];
    for (int t = 0; t < T; ++t) {
        DataCopy(xSlot[t * RH * D], src[t * D * D], RH * D);
    }
}

template<int W>
__aicore__ inline void storeChunk32(GlobalTensor<half> prBase, H xSlot, uint32_t qi, uint32_t sub, uint32_t hi) {
    constexpr int T = W / 128;
    constexpr uint32_t L1 = D * W;
    uint32_t rowOff = (sub * R + hi * RH) * D;
    auto dst = prBase[qi * L1 + rowOff];
    for (int t = 0; t < T; ++t) {
        DataCopy(dst[t * D * D], xSlot[t * RH * D], RH * D);
    }
}

template<int W, class PartialT, bool OutBSND = true>
__global__ __aicore__ void m12d_2q_pp(GM_ADDR q_addr, GM_ADDR k_addr, GM_ADDR v_addr,
                                      GM_ADDR out_addr, GM_ADDR ws, uint32_t s, uint32_t stride_s, uint32_t heads) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    Res res;
    uint32_t core = GetBlockIdx(), sub = 0;
    if constexpr (g_coreType == AscendC::AIV) {
        core /= GetSubBlockNum();
        sub = GetSubBlockIdx();
    }
    constexpr uint32_t M_BLK = 2 * D;
    constexpr uint32_t L1 = D * W, L2 = 2 * L1;
    constexpr uint32_t O1 = D * D, O2 = 2 * O1;
    auto base = ws + core * Slots * (4 * L2 + 4 * O2);
    GlobalTensor<half> scores, probs, V;
    GlobalTensor<PartialT> partial;
    GlobalTensor<B> Q, K, Y;
    scores.SetGlobalBuffer((__gm__ half*)base);
    probs.SetGlobalBuffer((__gm__ half*)(base + 2 * Slots * L2));
    partial.SetGlobalBuffer((__gm__ PartialT*)(base + 4 * Slots * L2));
    Q.SetGlobalBuffer((__gm__ B*)q_addr);
    K.SetGlobalBuffer((__gm__ B*)k_addr);
    V.SetGlobalBuffer((__gm__ half*)v_addr);
    Y.SetGlobalBuffer((__gm__ B*)out_addr);

    uint32_t nq2 = (s + M_BLK - 1) / M_BLK;
    uint32_t nk = (s + W - 1) / W;

    if constexpr (g_coreType == AscendC::AIC) {
        for (int i = 0; i < 8; ++i) {
            SetFlag<HardEvent::M_MTE1>(i);
            SetFlag<HardEvent::MTE1_MTE2>(i);
        }
        for (int i = 0; i < 2; ++i) SetFlag<HardEvent::FIX_M>(i);
        Gemm::Block::BlockPingPongState state;
        HmQK qk;
        HmPVT<PartialT> pv;
        qk.SetPingPongState(&state);
        pv.SetPingPongState(&state);
        qk.init(res, D, D, M_BLK, D, W, 0);
        pv.init(res, D, D, W, 65536, 2, W, D);
        GlobalTensor<int32_t> table;
        Arch::CrossCoreFlag ready{1};
        uint32_t page = W, group = 1;
        for (uint32_t task = core; task < heads * nq2; task += GetBlockNum()) {
            uint32_t head = task / nq2;
            uint32_t row = (task % nq2) * M_BLK;
            uint32_t start = head * stride_s * D;
            uint32_t m = min(M_BLK, s - row);
            auto q = Q[start + row * D];
            qk.loadQGM(q, Row(m, D), m, group, s * D, D);
            for (uint32_t j = 0; j < nk + KernelCommon::PRE_LAUNCH; ++j) {
                if (j < nk) {
                    uint32_t n = min(uint32_t(W), s - j * W);
                    qk(q, K[start], scores[j % Slots * L2], table, Row(m, D), Col(D, n), Row(m, n, W),
                       GemmCoord{m, n, D}, j, nk, page, D);
                    if (j + 1 == nk) SetFlag<HardEvent::MTE1_MTE2>(3);
                    CrossCoreSetFlag<2, PIPE_FIX>(0);
                }
                if (j >= KernelCommon::PRE_LAUNCH) {
                    uint32_t a = j - KernelCommon::PRE_LAUNCH;
                    uint32_t n = min(uint32_t(W), s - a * W);
                    pv(probs[a % Slots * L2], V[start], partial[a % Slots * O2], table, Row(m, n, W), Row(n, D),
                       Row(m, D), GemmCoord{m, D, n}, a, nk, page, s, D, 1, ready);
                    CrossCoreSetFlag<2, PIPE_FIX>(2);
                }
            }
        }
        for (int i = 0; i < 8; ++i) {
            WaitFlag<HardEvent::M_MTE1>(i);
            WaitFlag<HardEvent::MTE1_MTE2>(i);
        }
        for (int i = 0; i < 2; ++i) WaitFlag<HardEvent::FIX_M>(i);
    } else {
        // UB layout (192 KB total):
        //   0..32KB:     acc0 (64x128 float)
        //   32..64KB:    acc1 (64x128 float)
        //   64..96KB:    xBuf[0] (32x512 half = 32KB)
        //   96..128KB:   xBuf[1] (32x512 half = 32KB)
        //   128..160KB:  tmp_o (64x128 float = 32KB) / tmp (32x128 half = 8KB)
        //   160..164KB:  row (32 half), broadcast (32*8 half), cur (32 float), broad (64*8 float)
        //   166..170KB:  mx0(64), mx1(64), sum0(64), sum1(64), alpha0[2](128), alpha1[2](128)
        auto acc0 = res.ubBuf.GetBufferByByte<float>(0);
        auto acc1 = res.ubBuf.GetBufferByByte<float>(32768);
        auto x0 = res.ubBuf.GetBufferByByte<half>(65536);
        auto x1 = res.ubBuf.GetBufferByByte<half>(98304);
        auto tmp_o = res.ubBuf.GetBufferByByte<float>(131072);
        auto tmp_h = res.ubBuf.GetBufferByByte<half>(131072);
        auto row_h = res.ubBuf.GetBufferByByte<half>(163840);
        auto bcast_h = row_h[RH];
        auto cur_f = res.ubBuf.GetBufferByByte<float>(164864);
        auto broad = res.ubBuf.GetBufferByByte<float>(165376);
        auto st = res.ubBuf.GetBufferByByte<float>(167424);
        auto mx0 = st[0], mx1 = st[R], sum0 = st[2 * R], sum1 = st[3 * R];
        auto alpha0 = st[4 * R], alpha1 = st[6 * R];

        constexpr int T = W / 128;

        for (uint32_t task = core; task < heads * nq2; task += GetBlockNum()) {
            uint32_t head = task / nq2;
            uint32_t row = (task % nq2) * M_BLK;
            uint32_t start = head * stride_s * D;
            uint32_t m = min(M_BLK, s - row);
            uint32_t qCount = (m > D) ? 2U : 1U;
            uint32_t chunks = qCount * 2U;
            Duplicate(mx0, NEG, R);
            Duplicate(sum0, 0.f, R);
            Duplicate(acc0, 0.f, R * D);
            if (qCount == 2U) {
                Duplicate(mx1, NEG, R);
                Duplicate(sum1, 0.f, R);
                Duplicate(acc1, 0.f, R * D);
            }
            ALLBAR;
            for (uint32_t j = 0; j <= nk; ++j) {
                if (j < nk) {
                    CrossCoreWaitFlag(0);
                    uint32_t valid = min(uint32_t(W), s - j * W);
                    auto scBase = scores[j % Slots * L2];
                    auto prBase = probs[j % Slots * L2];

                    // Preload chunk 0 into x0
                    loadChunk32<W>(x0, scBase, 0, sub, 0);
                    SetFlag<HardEvent::MTE2_V>(0);

                    for (uint32_t c = 0; c < chunks; ++c) {
                        uint32_t sl = c & 1U;
                        uint32_t nx = sl ^ 1U;
                        uint32_t qi = c >> 1U;
                        uint32_t hi = c & 1U;
                        auto xCur = sl ? x1 : x0;
                        auto xNxt = nx ? x1 : x0;

                        // Overlap MTE2 load of chunk c+1 with Vector compute of chunk c!
                        if (c + 1U < chunks) {
                            if (c >= 1U) {
                                WaitFlag<HardEvent::MTE3_MTE2>(nx);
                                WaitFlag<HardEvent::V_MTE2>(nx);
                            }
                            loadChunk32<W>(xNxt, scBase, (c + 1U) >> 1U, sub, (c + 1U) & 1U);
                            SetFlag<HardEvent::MTE2_V>(nx);
                        }

                        WaitFlag<HardEvent::MTE2_V>(sl);
                        if (valid < W) {
                            for (uint32_t t = valid / 128; t < T; ++t) {
                                uint32_t col = t * 128;
                                uint32_t d = valid > col ? valid - col : 0;
                                uint64_t mask[2] = {d < 64 ? ~uint64_t(0) << d : 0,
                                                    d < 64 ? ~uint64_t(0) : ~uint64_t(0) << (d - 64)};
                                Duplicate(xCur[t * RH * D], half(NEG), mask, RH, 1, 8);
                            }
                            VBAR;
                        }
                        auto mxCur = (qi == 0U ? mx0 : mx1)[hi * RH];
                        auto sumCur = (qi == 0U ? sum0 : sum1)[hi * RH];
                        auto alCur = (qi == 0U ? alpha0 : alpha1)[(j % 2) * R + hi * RH];

                        reduceRows32<W, true>(row_h, xCur, tmp_h);
                        Cast(cur_f, row_h, RoundMode::CAST_NONE, RH); VBAR;
                        Max(cur_f, cur_f, mxCur, RH); VBAR;
                        Sub(alCur, mxCur, cur_f, RH);
                        Cast(row_h, cur_f, RoundMode::CAST_RINT, RH); VBAR;
                        Exp(alCur, alCur, RH);
                        Adds(mxCur, cur_f, 0.f, RH);
                        Brcb(bcast_h, row_h, 4, {1, 8}); VBAR;
                        for (int t = 0; t < T; ++t)
                            Sub(xCur[t * RH * D], xCur[t * RH * D], bcast_h, 128, RH, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
                        VBAR;
                        Exp(xCur, xCur, RH * W); VBAR;

                        SetFlag<HardEvent::V_MTE3>(sl);
                        WaitFlag<HardEvent::V_MTE3>(sl);
                        storeChunk32<W>(prBase, xCur, qi, sub, hi);
                        SetFlag<HardEvent::MTE3_MTE2>(sl);

                        reduceRows32<W, false>(row_h, xCur, tmp_h);
                        Cast(cur_f, row_h, RoundMode::CAST_NONE, RH);
                        Mul(sumCur, sumCur, alCur, RH); VBAR;
                        Add(sumCur, sumCur, cur_f, RH); VBAR;
                        SetFlag<HardEvent::V_MTE2>(sl);
                    }
                    // Drain final two slots (always chunks == 2 or 4, so both 0 and 1 were used!)
                    WaitFlag<HardEvent::MTE3_MTE2>(0);
                    WaitFlag<HardEvent::V_MTE2>(0);
                    WaitFlag<HardEvent::MTE3_MTE2>(1);
                    WaitFlag<HardEvent::V_MTE2>(1);
                    CrossCoreSetFlag<2, PIPE_MTE3>(1);
                }
                if (j > 0) {
                    uint32_t prev = (j - 1) % 2;
                    Brcb(broad, alpha0[prev * R], 8, {1, 8}); VBAR;
                    for (int c = 0; c < 128; c += 64)
                        Mul(acc0[c], acc0[c], broad, 64, R, BinaryRepeatParams{1, 1, 0, 16, 16, 1});
                    if (qCount == 2U) {
                        VBAR;
                        Brcb(broad, alpha1[prev * R], 8, {1, 8}); VBAR;
                        for (int c = 0; c < 128; c += 64)
                            Mul(acc1[c], acc1[c], broad, 64, R, BinaryRepeatParams{1, 1, 0, 16, 16, 1});
                    }
                    VBAR;
                    CrossCoreWaitFlag(2);
                    auto pBase = partial[(j - 1) % Slots * O2];
                    if constexpr (std::is_same_v<PartialT, float>) {
                        DataCopy(tmp_o, pBase[sub * R * D], R * D);
                        fence<HardEvent::MTE2_V>();
                        Add(acc0, acc0, tmp_o, R * D); VBAR;
                        if (qCount == 2U) {
                            fence<HardEvent::V_MTE2>();
                            DataCopy(tmp_o, pBase[O1 + sub * R * D], R * D);
                            fence<HardEvent::MTE2_V>();
                            Add(acc1, acc1, tmp_o, R * D); VBAR;
                        }
                    } else {
                        auto pIn0 = res.ubBuf.GetBufferByByte<PartialT>(65536);
                        auto pIn1 = res.ubBuf.GetBufferByByte<PartialT>(81920);
                        DataCopy(pIn0, pBase[sub * R * D], R * D);
                        if (qCount == 2U) DataCopy(pIn1, pBase[O1 + sub * R * D], R * D);
                        fence<HardEvent::MTE2_V>();
                        Cast(tmp_o, pIn0, RoundMode::CAST_NONE, R * D); VBAR;
                        Add(acc0, acc0, tmp_o, R * D); VBAR;
                        if (qCount == 2U) {
                            Cast(tmp_o, pIn1, RoundMode::CAST_NONE, R * D); VBAR;
                            Add(acc1, acc1, tmp_o, R * D); VBAR;
                        }
                    }
                    fence<HardEvent::V_MTE2>();
                }
            }
            auto dst = res.ubBuf.GetBufferByByte<B>(65536);
            Brcb(broad, sum0, 8, {1, 8}); VBAR;
            for (int c = 0; c < 128; c += 64)
                Div(acc0[c], acc0[c], broad, 64, R, BinaryRepeatParams{1, 1, 0, 16, 16, 1});
            VBAR;
            Cast(dst, acc0, RoundMode::CAST_RINT, R * D); fence<HardEvent::V_MTE3>();
            if (m > sub * R) {
                uint32_t nr = min(R, m - sub * R);
                if constexpr (OutBSND) {
                    DataCopyParams cfg{uint16_t(nr), uint16_t(D / 16), 0, uint16_t((heads - 1) * (D / 16))};
                    DataCopy(Y[(row + sub * R) * heads * D + head * D], dst, cfg);
                } else {
                    DataCopy(Y[start + (row + sub * R) * D], dst, nr * D);
                }
            }
            fence<HardEvent::MTE3_V>();
            if (qCount == 2U) {
                Brcb(broad, sum1, 8, {1, 8}); VBAR;
                for (int c = 0; c < 128; c += 64)
                    Div(acc1[c], acc1[c], broad, 64, R, BinaryRepeatParams{1, 1, 0, 16, 16, 1});
                VBAR;
                Cast(dst, acc1, RoundMode::CAST_RINT, R * D); fence<HardEvent::V_MTE3>();
                if (m > D + sub * R) {
                    uint32_t nr = min(R, m - D - sub * R);
                    if constexpr (OutBSND) {
                        DataCopyParams cfg{uint16_t(nr), uint16_t(D / 16), 0, uint16_t((heads - 1) * (D / 16))};
                        DataCopy(Y[(row + D + sub * R) * heads * D + head * D], dst, cfg);
                    } else {
                        DataCopy(Y[start + (row + D + sub * R) * D], dst, nr * D);
                    }
                }
                fence<HardEvent::MTE3_V>();
            }
            fence<HardEvent::MTE3_MTE2>();
        }
    }
    ALLBAR;
}

namespace m14 {
constexpr uint32_t Slots = 4;
template<int W, bool maximum>
__aicore__ inline void reduceTree32(H dst, H x, H tmp) {
    constexpr int T = W / 128;
    constexpr int count = (T - 2) * RH * D;
    if constexpr (maximum) Max(tmp, x, x[2 * RH * D], count);
    else Add(tmp, x, x[2 * RH * D], count);
    VBAR;
    auto other = tmp[RH * D];
    if constexpr (maximum) Max(tmp, tmp, other, RH * D);
    else Add(tmp, tmp, other, RH * D);
    VBAR;
    if constexpr (maximum) WholeReduceMax(dst, tmp, 128, RH, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    else WholeReduceSum(dst, tmp, 128, RH, 1, 1, 8);
    VBAR;
}

template<int W>
__aicore__ inline void loadStrided32(H xSlot, GlobalTensor<half> scBase, uint32_t qi, uint32_t sub, uint32_t hi) {
    constexpr int T = W / 128;
    constexpr uint32_t L1 = D * W;
    uint32_t rowOff = (sub * R + hi * RH) * D;
    auto src = scBase[qi * L1 + rowOff];
    DataCopy(xSlot, src, DataCopyParams{T, 256, 768, 0});

}

template<int W>
__aicore__ inline void storeStrided32(GlobalTensor<half> prBase, H xSlot, uint32_t qi, uint32_t sub, uint32_t hi) {
    constexpr int T = W / 128;
    constexpr uint32_t L1 = D * W;
    uint32_t rowOff = (sub * R + hi * RH) * D;
    auto dst = prBase[qi * L1 + rowOff];
    DataCopy(dst, xSlot, DataCopyParams{T, 256, 0, 768});

}

template<int W, class PartialT>
__global__ __aicore__ void m14_3q(GM_ADDR q_addr, GM_ADDR k_addr, GM_ADDR v_addr,
                                      GM_ADDR out_addr, GM_ADDR ws, uint32_t s, uint32_t stride_s, uint32_t heads) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    Res res;
    uint32_t core = GetBlockIdx(), sub = 0;
    if constexpr (g_coreType == AscendC::AIV) {
        core /= GetSubBlockNum();
        sub = GetSubBlockIdx();
    }
    constexpr uint32_t M_BLK = 3 * D;
    constexpr uint32_t L1 = D * W, L2 = 3 * L1;
    constexpr uint32_t O1 = D * D, O2 = 3 * O1;
    auto base = ws + core * Slots * (4 * L2 + 4 * O2);
    GlobalTensor<half> scores, probs, V;
    GlobalTensor<PartialT> partial;
    GlobalTensor<B> Q, K, Y;
    scores.SetGlobalBuffer((__gm__ half*)base);
    probs.SetGlobalBuffer((__gm__ half*)(base + 2 * Slots * L2));
    partial.SetGlobalBuffer((__gm__ PartialT*)(base + 4 * Slots * L2));
    Q.SetGlobalBuffer((__gm__ B*)q_addr);
    K.SetGlobalBuffer((__gm__ B*)k_addr);
    V.SetGlobalBuffer((__gm__ half*)v_addr);
    Y.SetGlobalBuffer((__gm__ B*)out_addr);

    uint32_t nq2 = (s + M_BLK - 1) / M_BLK;
    // Split the incomplete final core round into individual 128-row Q tiles.
    uint32_t first = heads * nq2 / GetBlockNum() * GetBlockNum();
    uint32_t last = first + (heads * nq2 - first) * 3;
    uint32_t nk = (s + W - 1) / W;

    if constexpr (g_coreType == AscendC::AIC) {
        for (int i = 0; i < 8; ++i) {
            SetFlag<HardEvent::M_MTE1>(i);
            SetFlag<HardEvent::MTE1_MTE2>(i);
        }
        for (int i = 0; i < 2; ++i) SetFlag<HardEvent::FIX_M>(i);
        Gemm::Block::BlockPingPongState state;
        HmQK qk;
        HmPVT<PartialT> pv;
        qk.SetPingPongState(&state);
        pv.SetPingPongState(&state);
        qk.init(res, D, D, M_BLK, D, W, 0);
        pv.init(res, D, D, W, 98304, 2, W, D);
        GlobalTensor<int32_t> table;
        Arch::CrossCoreFlag ready{1};
        uint32_t page = W, group = 1;
        for (uint32_t task = core; task < last; task += GetBlockNum()) {
            bool split = task >= first;
            uint32_t idx = split ? first + (task - first) / 3 : task;
            uint32_t head = idx / nq2;
            uint32_t row = idx % nq2 * M_BLK + (split ? (task - first) % 3 * D : 0);
            if (row >= s) continue;
            uint32_t start = head * stride_s * D;
            uint32_t m = min(split ? D : M_BLK, s - row);
            auto q = Q[start + row * D];
            qk.loadQGM(q, Row(m, D), m, group, s * D, D);
            for (uint32_t j = 0; j < nk + Lead; ++j) {
                if (j < nk) {
                    uint32_t n = min(uint32_t(W), s - j * W);
                    qk(q, K[start], scores[j % Slots * L2], table, Row(m, D), Col(D, n), Row(m, n, W),
                       GemmCoord{m, n, D}, j, nk, page, D);
                    if (j + 1 == nk) SetFlag<HardEvent::MTE1_MTE2>(3);
                    CrossCoreSetFlag<2, PIPE_FIX>(0);
                }
                if (j >= Lead) {
                    uint32_t a = j - Lead;
                    uint32_t n = min(uint32_t(W), s - a * W);
                    pv(probs[a % Slots * L2], V[start], partial[a % Slots * O2], table, Row(m, n, W), Row(n, D),
                       Row(m, D), GemmCoord{m, D, n}, a, nk, page, s, D, 1, ready);
                    CrossCoreSetFlag<2, PIPE_FIX>(2);
                }
            }
        }
        for (int i = 0; i < 8; ++i) {
            WaitFlag<HardEvent::M_MTE1>(i);
            WaitFlag<HardEvent::MTE1_MTE2>(i);
        }
        for (int i = 0; i < 2; ++i) WaitFlag<HardEvent::FIX_M>(i);
    } else {
        // UB: 96 KiB accumulators, ping-pong scores reused for partials and FP32 cast.
        auto acc = res.ubBuf.GetBufferByByte<float>(0);
        auto x0 = res.ubBuf.GetBufferByByte<half>(98304);
        auto x1 = res.ubBuf.GetBufferByByte<half>(131072);
        auto tmp_o = res.ubBuf.GetBufferByByte<float>(147456);
        auto tmp_h = res.ubBuf.GetBufferByByte<half>(163840);
        auto row_h = res.ubBuf.GetBufferByByte<half>(180224);
        auto bcast_h = row_h[RH];
        auto cur_f = res.ubBuf.GetBufferByByte<float>(184384);
        auto broad = res.ubBuf.GetBufferByByte<float>(189184);
        auto st = res.ubBuf.GetBufferByByte<float>(184576);

        constexpr int T = W / 128;

        for (uint32_t task = core; task < last; task += GetBlockNum()) {
            bool split = task >= first;
            uint32_t idx = split ? first + (task - first) / 3 : task;
            uint32_t head = idx / nq2;
            uint32_t row = idx % nq2 * M_BLK + (split ? (task - first) % 3 * D : 0);
            if (row >= s) continue;
            uint32_t start = head * stride_s * D;
            uint32_t m = min(split ? D : M_BLK, s - row);
            uint32_t qCount = (m+D-1)/D;
            uint32_t chunks = qCount * 2U;
            Duplicate(st, NEG, 3*R); Duplicate(st[3*R], 0.f, 3*R); Duplicate(acc, 0.f, 3*R*D);
            ALLBAR;
            for (uint32_t j = 0; j < nk + Lead; ++j) {
                if (j < nk) {
                    CrossCoreWaitFlag(0);
                    uint32_t valid = min(uint32_t(W), s - j * W);
                    auto scBase = scores[j % Slots * L2];
                    auto prBase = probs[j % Slots * L2];

                    // Preload chunk 0 into x0
                    loadStrided32<W>(x0, scBase, 0, sub, 0);
                    SetFlag<HardEvent::MTE2_V>(0);

                    for (uint32_t c = 0; c < chunks; ++c) {
                        uint32_t sl = c & 1U;
                        uint32_t nx = sl ^ 1U;
                        uint32_t qi = c >> 1U;
                        uint32_t hi = c & 1U;
                        auto xCur = sl ? x1 : x0;
                        auto xNxt = nx ? x1 : x0;

                        // Overlap MTE2 load of chunk c+1 with Vector compute of chunk c!
                        if (c + 1U < chunks) {
                            if (c >= 1U) {
                                WaitFlag<HardEvent::MTE3_MTE2>(nx);
                                WaitFlag<HardEvent::V_MTE2>(nx);
                            }
                            loadStrided32<W>(xNxt, scBase, (c + 1U) >> 1U, sub, (c + 1U) & 1U);
                            SetFlag<HardEvent::MTE2_V>(nx);
                        }

                        WaitFlag<HardEvent::MTE2_V>(sl);
                        if (valid < W) {
                            for (uint32_t t = valid / 128; t < T; ++t) {
                                uint32_t col = t * 128;
                                uint32_t d = valid > col ? valid - col : 0;
                                uint64_t mask[2] = {d < 64 ? ~uint64_t(0) << d : 0,
                                                    d < 64 ? ~uint64_t(0) : ~uint64_t(0) << (d - 64)};
                                Duplicate(xCur[t * RH * D], half(NEG), mask, RH, 1, 8);
                            }
                            VBAR;
                        }
                        auto mxCur = st[((j & 1) ? 15 : 0) * R + qi * R + hi * RH];
                        auto mxNext = st[((j & 1) ? 0 : 15) * R + qi * R + hi * RH];
                        auto sumCur = st[(3+qi)*R][hi * RH];
                        auto alCur = st[(6+qi*3)*R][(j % 3) * R + hi * RH];

                        reduceTree32<W, true>(row_h, xCur, tmp_h);
                        Cast(cur_f, row_h, RoundMode::CAST_NONE, RH); VBAR;
                        Max(mxNext, cur_f, mxCur, RH); VBAR;
                        Sub(alCur, mxCur, mxNext, RH);
                        Cast(row_h, mxNext, RoundMode::CAST_RINT, RH); VBAR;
                        Exp(alCur, alCur, RH);
                        Brcb(bcast_h, row_h, 4, {1, 8}); VBAR;
                        for (int t = 0; t < T; ++t)
                            Sub(xCur[t * RH * D], xCur[t * RH * D], bcast_h, 128, RH, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
                        VBAR;
                        Exp(xCur, xCur, RH * W); VBAR;

                        SetFlag<HardEvent::V_MTE3>(sl);
                        WaitFlag<HardEvent::V_MTE3>(sl);
                        storeStrided32<W>(prBase, xCur, qi, sub, hi);
                        SetFlag<HardEvent::MTE3_MTE2>(sl);

                        reduceTree32<W, false>(row_h, xCur, tmp_h);
                        Cast(cur_f, row_h, RoundMode::CAST_NONE, RH);
                        Mul(sumCur, sumCur, alCur, RH); VBAR;
                        Add(sumCur, sumCur, cur_f, RH); VBAR;
                        SetFlag<HardEvent::V_MTE2>(sl);
                    }
                    // Drain final two slots (chunks are paired, so both 0 and 1 were used!)
                    WaitFlag<HardEvent::MTE3_MTE2>(0);
                    WaitFlag<HardEvent::V_MTE2>(0);
                    WaitFlag<HardEvent::MTE3_MTE2>(1);
                    WaitFlag<HardEvent::V_MTE2>(1);
                    CrossCoreSetFlag<2, PIPE_MTE3>(1);
                }
                if (j >= Lead) {
                    uint32_t a = j - Lead;
                    auto pin = res.ubBuf.GetBufferByByte<half>(98304);
                    auto pBase = partial[a % Slots * O2];
                    CrossCoreWaitFlag(2);
                    DataCopy(pin, pBase[sub * R * D], DataCopyParams{uint16_t(qCount), 512, 512, 0});
                    for (uint32_t i = 0; i < qCount; ++i)
                        Brcb(broad[i * R * 8], st[(6 + i * 3 + a % 3) * R], 8, {1, 8});
                    VBAR;
                    for (int c = 0; c < 128; c += 64)
                        Mul(acc[c], acc[c], broad, 64, qCount * R, BinaryRepeatParams{1, 1, 0, 16, 16, 1});
                    fence<HardEvent::MTE2_V>();
                    for (uint32_t i = 0; i < qCount; ++i) {
                        Cast(tmp_o, pin[i * R * D], RoundMode::CAST_NONE, R * D); VBAR;
                        Add(acc[i * R * D], acc[i * R * D], tmp_o, R * D); VBAR;
                    }
                    fence<HardEvent::V_MTE2>();
                }
            }
            for (uint32_t i = 0; i < qCount; ++i) {
                auto acc0 = acc[i * R * D];
                auto sum0 = st[(3 + i) * R];
                auto dst = res.ubBuf.GetBufferByByte<B>(98304);
                Brcb(broad, sum0, 8, {1, 8}); VBAR;
                for (int c = 0; c < 128; c += 64)
                    Div(acc0[c], acc0[c], broad, 64, R, BinaryRepeatParams{1, 1, 0, 16, 16, 1});
                VBAR;
                Cast(dst, acc0, RoundMode::CAST_RINT, R * D); fence<HardEvent::V_MTE3>();
                if (m > i * D + sub * R) {
                    uint32_t nr = min(R, m - i * D - sub * R);
                    DataCopyParams cfg{uint16_t(nr), uint16_t(D / 16), 0, uint16_t((heads - 1) * (D / 16))};
                    DataCopy(Y[(row + i * D + sub * R) * heads * D + head * D], dst, cfg);
                }
                fence<HardEvent::MTE3_V>();
            }
            fence<HardEvent::MTE3_MTE2>();
        }
    }
    ALLBAR;
}

__aicore__ inline void decode_task3q(uint32_t task, uint32_t first, uint32_t nq2, uint32_t s, uint32_t stride_s,
                                     uint32_t& head, uint32_t& row, uint32_t& start, uint32_t& m) {
    constexpr uint32_t M_BLK = 3 * D;
    bool split = task >= first;
    uint32_t idx = split ? first + (task - first) / 3 : task;
    head = idx / nq2;
    row = idx % nq2 * M_BLK + (split ? (task - first) % 3 * D : 0);
    start = head * stride_s * D;
    m = min(split ? D : M_BLK, s - row);
}

template<int W, class PartialT>
__global__ __aicore__ void m22_3q_cont(GM_ADDR q_addr, GM_ADDR k_addr, GM_ADDR v_addr,
                                       GM_ADDR out_addr, GM_ADDR ws, uint32_t s, uint32_t stride_s, uint32_t heads) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    Res res;
    uint32_t core = GetBlockIdx(), sub = 0;
    if constexpr (g_coreType == AscendC::AIV) {
        core /= GetSubBlockNum();
        sub = GetSubBlockIdx();
    }
    constexpr uint32_t M_BLK = 3 * D;
    constexpr uint32_t L1 = D * W, L2 = 3 * L1;
    constexpr uint32_t O1 = D * D, O2 = 3 * O1;
    auto base = ws + core * Slots * (4 * L2 + 4 * O2);
    GlobalTensor<half> scores, probs, V;
    GlobalTensor<PartialT> partial;
    GlobalTensor<B> Q, K, Y;
    scores.SetGlobalBuffer((__gm__ half*)base);
    probs.SetGlobalBuffer((__gm__ half*)(base + 2 * Slots * L2));
    partial.SetGlobalBuffer((__gm__ PartialT*)(base + 4 * Slots * L2));
    Q.SetGlobalBuffer((__gm__ B*)q_addr);
    K.SetGlobalBuffer((__gm__ B*)k_addr);
    V.SetGlobalBuffer((__gm__ half*)v_addr);
    Y.SetGlobalBuffer((__gm__ B*)out_addr);

    uint32_t nq2 = (s + M_BLK - 1) / M_BLK;
    uint32_t first = heads * nq2 / GetBlockNum() * GetBlockNum();
    uint32_t last = first + (heads * nq2 - first) * 3;
    uint32_t nk = (s + W - 1) / W;

    uint32_t tasks[256];
    uint32_t ntasks = 0;
    for (uint32_t task = core; task < last; task += GetBlockNum()) {
        bool split = task >= first;
        uint32_t idx = split ? first + (task - first) / 3 : task;
        uint32_t row = idx % nq2 * M_BLK + (split ? (task - first) % 3 * D : 0);
        if (row >= s) continue;
        tasks[ntasks++] = task;
    }
    if (ntasks == 0) return;
    uint32_t total_g = ntasks * nk;

    if constexpr (g_coreType == AscendC::AIC) {
        for (int i = 0; i < 8; ++i) {
            SetFlag<HardEvent::M_MTE1>(i);
            SetFlag<HardEvent::MTE1_MTE2>(i);
        }
        for (int i = 0; i < 2; ++i) SetFlag<HardEvent::FIX_M>(i);
        Gemm::Block::BlockPingPongState state;
        HmQK qk;
        HmPVT<PartialT> pv;
        qk.SetPingPongState(&state);
        pv.SetPingPongState(&state);
        qk.init(res, D, D, M_BLK, D, W, 0);
        pv.init(res, D, D, W, 98304, 2, W, D);
        GlobalTensor<int32_t> table;
        Arch::CrossCoreFlag ready{1};
        uint32_t page = W, group = 1;

        uint32_t q_head = 0, q_row = 0, q_start = 0, q_m = 0;
        uint32_t p_head = 0, p_row = 0, p_start = 0, p_m = 0;
        for (uint32_t g = 0; g < total_g + Lead; ++g) {
            if (g < total_g) {
                uint32_t qj = g % nk;
                if (qj == 0) {
                    decode_task3q(tasks[g / nk], first, nq2, s, stride_s, q_head, q_row, q_start, q_m);
                    qk.loadQGM(Q[q_start + q_row * D], Row(q_m, D), q_m, group, s * D, D);
                }
                uint32_t n = min(uint32_t(W), s - qj * W);
                qk(Q[q_start + q_row * D], K[q_start], scores[g % Slots * L2], table,
                   Row(q_m, D), Col(D, n), Row(q_m, n, W), GemmCoord{q_m, n, D}, qj, nk, page, D);
                if (qj + 1 == nk) SetFlag<HardEvent::MTE1_MTE2>(3);
                CrossCoreSetFlag<2, PIPE_FIX>(0);
            }
            if (g >= Lead) {
                uint32_t pa = g - Lead;
                uint32_t pj = pa % nk;
                if (pj == 0) {
                    decode_task3q(tasks[pa / nk], first, nq2, s, stride_s, p_head, p_row, p_start, p_m);
                }
                uint32_t n = min(uint32_t(W), s - pj * W);
                pv(probs[pa % Slots * L2], V[p_start], partial[pa % Slots * O2], table,
                   Row(p_m, n, W), Row(n, D), Row(p_m, D), GemmCoord{p_m, D, n}, pj, nk, page, s, D, 1, ready);
                CrossCoreSetFlag<2, PIPE_FIX>(2);
            }
        }
        for (int i = 0; i < 8; ++i) {
            WaitFlag<HardEvent::M_MTE1>(i);
            WaitFlag<HardEvent::MTE1_MTE2>(i);
        }
        for (int i = 0; i < 2; ++i) WaitFlag<HardEvent::FIX_M>(i);
    } else {
        auto acc = res.ubBuf.GetBufferByByte<float>(0);
        auto x0 = res.ubBuf.GetBufferByByte<half>(98304);
        auto x1 = res.ubBuf.GetBufferByByte<half>(131072);
        auto tmp_o = res.ubBuf.GetBufferByByte<float>(147456);
        auto tmp_h = res.ubBuf.GetBufferByByte<half>(163840);
        auto row_h = res.ubBuf.GetBufferByByte<half>(180224);
        auto bcast_h = row_h[RH];
        auto cur_f = res.ubBuf.GetBufferByByte<float>(184384);
        auto st = res.ubBuf.GetBufferByByte<float>(184576);
        auto broad = res.ubBuf.GetBufferByByte<float>(189184);
        auto sum_prev = res.ubBuf.GetBufferByByte<float>(195328);

        constexpr int T = W / 128;
        Duplicate(acc, 0.f, 3 * R * D);
        ALLBAR;

        uint32_t q_head = 0, q_row = 0, q_start = 0, q_m = 0, qCount = 0, chunks = 0;
        uint32_t p_head = 0, p_row = 0, p_start = 0, p_m = 0, pCount = 0;
        for (uint32_t g = 0; g < total_g + Lead; ++g) {
            if (g < total_g) {
                uint32_t qt_idx = g / nk;
                uint32_t qj = g % nk;
                if (qj == 0) {
                    decode_task3q(tasks[qt_idx], first, nq2, s, stride_s, q_head, q_row, q_start, q_m);
                    qCount = (q_m + D - 1) / D;
                    chunks = qCount * 2U;
                    if (qt_idx > 0) {
                        Adds(sum_prev, st[3 * R], 0.f, 3 * R);
                        VBAR;
                    }
                    Duplicate(st[((g & 1) ? 15 : 0) * R], NEG, 3 * R);
                    Duplicate(st[3 * R], 0.f, 3 * R);
                    VBAR;
                }
                CrossCoreWaitFlag(0);
                uint32_t valid = min(uint32_t(W), s - qj * W);
                auto scBase = scores[g % Slots * L2];
                auto prBase = probs[g % Slots * L2];

                loadStrided32<W>(x0, scBase, 0, sub, 0);
                SetFlag<HardEvent::MTE2_V>(0);

                for (uint32_t c = 0; c < chunks; ++c) {
                    uint32_t sl = c & 1U;
                    uint32_t nx = sl ^ 1U;
                    uint32_t qi = c >> 1U;
                    uint32_t hi = c & 1U;
                    auto xCur = sl ? x1 : x0;
                    auto xNxt = nx ? x1 : x0;

                    if (c + 1U < chunks) {
                        if (c >= 1U) {
                            WaitFlag<HardEvent::MTE3_MTE2>(nx);
                            WaitFlag<HardEvent::V_MTE2>(nx);
                        }
                        loadStrided32<W>(xNxt, scBase, (c + 1U) >> 1U, sub, (c + 1U) & 1U);
                        SetFlag<HardEvent::MTE2_V>(nx);
                    }

                    WaitFlag<HardEvent::MTE2_V>(sl);
                    if (valid < W) {
                        for (uint32_t t = valid / 128; t < T; ++t) {
                            uint32_t col = t * 128;
                            uint32_t d = valid > col ? valid - col : 0;
                            uint64_t mask[2] = {d < 64 ? ~uint64_t(0) << d : 0,
                                                d < 64 ? ~uint64_t(0) : ~uint64_t(0) << (d - 64)};
                            Duplicate(xCur[t * RH * D], half(NEG), mask, RH, 1, 8);
                        }
                        VBAR;
                    }
                    auto mxCur = st[((g & 1) ? 15 : 0) * R + qi * R + hi * RH];
                    auto mxNext = st[((g & 1) ? 0 : 15) * R + qi * R + hi * RH];
                    auto sumCur = st[(3 + qi) * R][hi * RH];
                    auto alCur = st[(6 + qi * 3) * R][(g % 3) * R + hi * RH];

                    reduceTree32<W, true>(row_h, xCur, tmp_h);
                    Cast(cur_f, row_h, RoundMode::CAST_NONE, RH); VBAR;
                    Max(mxNext, cur_f, mxCur, RH); VBAR;
                    Sub(alCur, mxCur, mxNext, RH);
                    Cast(row_h, mxNext, RoundMode::CAST_RINT, RH); VBAR;
                    Exp(alCur, alCur, RH);
                    Brcb(bcast_h, row_h, 4, {1, 8}); VBAR;
                    for (int t = 0; t < T; ++t)
                        Sub(xCur[t * RH * D], xCur[t * RH * D], bcast_h, 128, RH, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
                    VBAR;
                    Exp(xCur, xCur, RH * W); VBAR;

                    SetFlag<HardEvent::V_MTE3>(sl);
                    WaitFlag<HardEvent::V_MTE3>(sl);
                    storeStrided32<W>(prBase, xCur, qi, sub, hi);
                    SetFlag<HardEvent::MTE3_MTE2>(sl);

                    reduceTree32<W, false>(row_h, xCur, tmp_h);
                    Cast(cur_f, row_h, RoundMode::CAST_NONE, RH);
                    Mul(sumCur, sumCur, alCur, RH); VBAR;
                    Add(sumCur, sumCur, cur_f, RH); VBAR;
                    SetFlag<HardEvent::V_MTE2>(sl);
                }
                WaitFlag<HardEvent::MTE3_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::MTE3_MTE2>(1);
                WaitFlag<HardEvent::V_MTE2>(1);
                CrossCoreSetFlag<2, PIPE_MTE3>(1);
            }
            if (g >= Lead) {
                uint32_t pa = g - Lead;
                uint32_t pt_idx = pa / nk;
                uint32_t pj = pa % nk;
                if (pj == 0) {
                    decode_task3q(tasks[pt_idx], first, nq2, s, stride_s, p_head, p_row, p_start, p_m);
                    pCount = (p_m + D - 1) / D;
                }
                auto pin = res.ubBuf.GetBufferByByte<half>(98304);
                auto pBase = partial[pa % Slots * O2];
                CrossCoreWaitFlag(2);
                DataCopy(pin, pBase[sub * R * D], DataCopyParams{uint16_t(pCount), 512, 512, 0});
                for (uint32_t i = 0; i < pCount; ++i)
                    Brcb(broad[i * R * 8], st[(6 + i * 3 + pa % 3) * R], 8, {1, 8});
                VBAR;
                for (int c = 0; c < 128; c += 64)
                    Mul(acc[c], acc[c], broad, 64, pCount * R, BinaryRepeatParams{1, 1, 0, 16, 16, 1});
                fence<HardEvent::MTE2_V>();
                for (uint32_t i = 0; i < pCount; ++i) {
                    Cast(tmp_o, pin[i * R * D], RoundMode::CAST_NONE, R * D); VBAR;
                    Add(acc[i * R * D], acc[i * R * D], tmp_o, R * D); VBAR;
                }
                if (pj + 1 == nk) {
                    auto sumSrc = (pt_idx + 1 < ntasks) ? sum_prev : st[3 * R];
                    for (uint32_t i = 0; i < pCount; ++i) {
                        auto acc0 = acc[i * R * D];
                        auto sum0 = sumSrc[i * R];
                        auto dst = res.ubBuf.GetBufferByByte<B>(98304);
                        Brcb(broad, sum0, 8, {1, 8}); VBAR;
                        for (int c = 0; c < 128; c += 64)
                            Div(acc0[c], acc0[c], broad, 64, R, BinaryRepeatParams{1, 1, 0, 16, 16, 1});
                        VBAR;
                        Cast(dst, acc0, RoundMode::CAST_RINT, R * D); fence<HardEvent::V_MTE3>();
                        if (p_m > i * D + sub * R) {
                            uint32_t nr = min(R, p_m - i * D - sub * R);
                            DataCopyParams cfg{uint16_t(nr), uint16_t(D / 16), 0, uint16_t((heads - 1) * (D / 16))};
                            DataCopy(Y[(p_row + i * D + sub * R) * heads * D + p_head * D], dst, cfg);
                        }
                        fence<HardEvent::MTE3_V>();
                    }
                    if (pt_idx + 1 < ntasks) {
                        Duplicate(acc, 0.f, 3 * R * D);
                        VBAR;
                    }
                    fence<HardEvent::MTE3_MTE2>();
                } else {
                    fence<HardEvent::V_MTE2>();
                }
            }
        }
    }
    ALLBAR;
}


constexpr uint32_t RH16 = 16;

template<int W, bool maximum>
__aicore__ inline void reduceTree16(H dst, H x, H tmp) {
    constexpr int T = W / 128;
    constexpr int blk = RH16 * D; // 2048 half = 4096 B
    if constexpr (T == 8) {
        if constexpr (maximum) Max(tmp, x, x[4 * blk], 4 * blk);
        else Add(tmp, x, x[4 * blk], 4 * blk);
        VBAR;
        if constexpr (maximum) Max(tmp, tmp, tmp[2 * blk], 2 * blk);
        else Add(tmp, tmp, tmp[2 * blk], 2 * blk);
        VBAR;
        if constexpr (maximum) Max(tmp, tmp, tmp[blk], blk);
        else Add(tmp, tmp, tmp[blk], blk);
        VBAR;
    } else if constexpr (T == 6) {
        if constexpr (maximum) Max(tmp, x, x[3 * blk], 3 * blk);
        else Add(tmp, x, x[3 * blk], 3 * blk);
        VBAR;
        if constexpr (maximum) Max(tmp, tmp, tmp[blk], blk);
        else Add(tmp, tmp, tmp[blk], blk);
        VBAR;
        if constexpr (maximum) Max(tmp, tmp, tmp[2 * blk], blk);
        else Add(tmp, tmp, tmp[2 * blk], blk);
        VBAR;
    } else if constexpr (T == 5) {
        if constexpr (maximum) Max(tmp, x, x[2 * blk], 2 * blk);
        else Add(tmp, x, x[2 * blk], 2 * blk);
        VBAR;
        if constexpr (maximum) Max(tmp, tmp, tmp[blk], blk);
        else Add(tmp, tmp, tmp[blk], blk);
        VBAR;
        if constexpr (maximum) Max(tmp, tmp, x[4 * blk], blk);
        else Add(tmp, tmp, x[4 * blk], blk);
        VBAR;
    }
    if constexpr (maximum) WholeReduceMax(dst, tmp, 128, RH16, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    else WholeReduceSum(dst, tmp, 128, RH16, 1, 1, 8);
    VBAR;
}

template<int W>
__aicore__ inline void loadStrided16(H xSlot, GlobalTensor<half> scBase, uint32_t qi, uint32_t sub, uint32_t hi) {
    constexpr int T = W / 128;
    constexpr uint32_t L1 = D * W;
    uint32_t rowOff = (sub * R + hi * RH16) * D;
    auto src = scBase[qi * L1 + rowOff];
    DataCopy(xSlot, src, DataCopyParams{T, 128, 896, 0});
}

template<int W>
__aicore__ inline void storeStrided16(GlobalTensor<half> prBase, H xSlot, uint32_t qi, uint32_t sub, uint32_t hi) {
    constexpr int T = W / 128;
    constexpr uint32_t L1 = D * W;
    uint32_t rowOff = (sub * R + hi * RH16) * D;
    auto dst = prBase[qi * L1 + rowOff];
    DataCopy(dst, xSlot, DataCopyParams{T, 128, 0, 896});
}

template<int W, uint32_t VStages, uint32_t LeadVal, uint32_t NSlots, bool InPlace>
__global__ __aicore__ void m22_3q_inplace(GM_ADDR q_addr, GM_ADDR k_addr, GM_ADDR v_addr,
                                          GM_ADDR out_addr, GM_ADDR ws, uint32_t s, uint32_t stride_s, uint32_t heads) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    Res res;
    uint32_t core = GetBlockIdx(), sub = 0;
    if constexpr (g_coreType == AscendC::AIV) { core /= GetSubBlockNum(); sub = GetSubBlockIdx(); }
    constexpr uint32_t M_BLK = 3 * D;
    constexpr uint32_t L1 = D * W, L2 = 3 * L1;
    constexpr uint32_t O1 = D * D, O2 = 3 * O1;
    constexpr uint32_t spBytes = InPlace ? (2 * NSlots * L2) : (4 * NSlots * L2);
    constexpr uint32_t coreBytes = spBytes + 2 * NSlots * O2;
    auto base = ws + core * coreBytes;
    GlobalTensor<half> scores, probs, V, partial;
    GlobalTensor<B> Q, K, Y;
    scores.SetGlobalBuffer((__gm__ half*)base);
    probs.SetGlobalBuffer((__gm__ half*)(InPlace ? base : (base + 2 * NSlots * L2)));
    partial.SetGlobalBuffer((__gm__ half*)(base + spBytes));
    Q.SetGlobalBuffer((__gm__ B*)q_addr);
    K.SetGlobalBuffer((__gm__ B*)k_addr);
    V.SetGlobalBuffer((__gm__ half*)v_addr);
    Y.SetGlobalBuffer((__gm__ B*)out_addr);

    uint32_t nq2 = (s + M_BLK - 1) / M_BLK;
    uint32_t first = heads * nq2 / GetBlockNum() * GetBlockNum();
    uint32_t last = first + (heads * nq2 - first) * 3;
    uint32_t nk = (s + W - 1) / W;

    uint32_t tasks[256], ntasks = 0;
    for (uint32_t task = core; task < last; task += GetBlockNum()) {
        bool split = task >= first;
        uint32_t idx = split ? first + (task - first) / 3 : task;
        uint32_t row = idx % nq2 * M_BLK + (split ? (task - first) % 3 * D : 0);
        if (row >= s) continue;
        tasks[ntasks++] = task;
    }
    if (ntasks == 0) return;
    uint32_t total_g = ntasks * nk;

    if constexpr (g_coreType == AscendC::AIC) {
        for (int i = 0; i < 8; ++i) { SetFlag<HardEvent::M_MTE1>(i); SetFlag<HardEvent::MTE1_MTE2>(i); }
        for (int i = 0; i < 2; ++i) SetFlag<HardEvent::FIX_M>(i);
        Gemm::Block::BlockPingPongState state;
        HmQK qk; HmPVT<half> pv;
        qk.SetPingPongState(&state); pv.SetPingPongState(&state);
        qk.init(res, D, D, M_BLK, D, W, 0);
        pv.init(res, D, D, W, 98304, VStages, W, D);
        GlobalTensor<int32_t> table;
        Arch::CrossCoreFlag ready{1};
        uint32_t page = W, group = 1;
        uint32_t q_head = 0, q_row = 0, q_start = 0, q_m = 0;
        uint32_t p_head = 0, p_row = 0, p_start = 0, p_m = 0;
        for (uint32_t g = 0; g < total_g + LeadVal; ++g) {
            if (g < total_g) {
                uint32_t qj = g % nk;
                if (qj == 0) {
                    decode_task3q(tasks[g / nk], first, nq2, s, stride_s, q_head, q_row, q_start, q_m);
                    qk.loadQGM(Q[q_start + q_row * D], Row(q_m, D), q_m, group, s * D, D);
                }
                uint32_t n = min(uint32_t(W), s - qj * W);
                qk(Q[q_start + q_row * D], K[q_start], scores[g % NSlots * L2], table,
                   Row(q_m, D), Col(D, n), Row(q_m, n, W), GemmCoord{q_m, n, D}, qj, nk, page, D);
                if (qj + 1 == nk) SetFlag<HardEvent::MTE1_MTE2>(3);
                CrossCoreSetFlag<2, PIPE_FIX>(0);
            }
            if (g >= LeadVal) {
                uint32_t pa = g - LeadVal, pj = pa % nk;
                if (pj == 0) decode_task3q(tasks[pa / nk], first, nq2, s, stride_s, p_head, p_row, p_start, p_m);
                uint32_t n = min(uint32_t(W), s - pj * W);
                pv(probs[pa % NSlots * L2], V[p_start], partial[pa % NSlots * O2], table,
                   Row(p_m, n, W), Row(n, D), Row(p_m, D), GemmCoord{p_m, D, n}, pj, nk, page, s, D, 1, ready);
                CrossCoreSetFlag<2, PIPE_FIX>(2);
            }
        }
        for (int i = 0; i < 8; ++i) { WaitFlag<HardEvent::M_MTE1>(i); WaitFlag<HardEvent::MTE1_MTE2>(i); }
        for (int i = 0; i < 2; ++i) WaitFlag<HardEvent::FIX_M>(i);
    } else {
        auto acc = res.ubBuf.GetBufferByByte<float>(0);
        auto x0 = res.ubBuf.GetBufferByByte<half>(98304);
        auto x1 = res.ubBuf.GetBufferByByte<half>(131072);
        auto tmp_o = res.ubBuf.GetBufferByByte<float>(147456);
        auto tmp_h = res.ubBuf.GetBufferByByte<half>(163840);
        auto row_h = res.ubBuf.GetBufferByByte<half>(180224);
        auto bcast_h = row_h[W == 512 ? RH : RH16];
        auto cur_f = res.ubBuf.GetBufferByByte<float>(184384);
        auto st = res.ubBuf.GetBufferByByte<float>(184576);
        auto broad = res.ubBuf.GetBufferByByte<float>(189184);
        auto sum_prev = res.ubBuf.GetBufferByByte<float>(195328);

        constexpr int T = W / 128;
        constexpr uint32_t RStep = (W == 512) ? RH : RH16;
        constexpr uint32_t ChPerQ = (W == 512) ? 2U : 4U;
        constexpr uint32_t ChShift = (W == 512) ? 1U : 2U;
        constexpr uint32_t ChMask = ChPerQ - 1U;
        Duplicate(acc, 0.f, 3 * R * D);
        ALLBAR;

        uint32_t q_head = 0, q_row = 0, q_start = 0, q_m = 0, qCount = 0, chunks = 0;
        uint32_t p_head = 0, p_row = 0, p_start = 0, p_m = 0, pCount = 0;
        for (uint32_t g = 0; g < total_g + LeadVal; ++g) {
            if (g < total_g) {
                uint32_t qt_idx = g / nk, qj = g % nk;
                if (qj == 0) {
                    decode_task3q(tasks[qt_idx], first, nq2, s, stride_s, q_head, q_row, q_start, q_m);
                    qCount = (q_m + D - 1) / D;
                    chunks = qCount * ChPerQ;
                    if (qt_idx > 0) { Adds(sum_prev, st[3 * R], 0.f, 3 * R); VBAR; }
                    Duplicate(st[((g & 1) ? 15 : 0) * R], NEG, 3 * R);
                    Duplicate(st[3 * R], 0.f, 3 * R); VBAR;
                }
                CrossCoreWaitFlag(0);
                uint32_t valid = min(uint32_t(W), s - qj * W);
                auto scBase = scores[g % NSlots * L2], prBase = probs[g % NSlots * L2];

                if constexpr (W == 512) loadStrided32<W>(x0, scBase, 0, sub, 0);
                else loadStrided16<W>(x0, scBase, 0, sub, 0);
                SetFlag<HardEvent::MTE2_V>(0);

                for (uint32_t c = 0; c < chunks; ++c) {
                    uint32_t sl = c & 1U, nx = sl ^ 1U;
                    uint32_t qi = c >> ChShift, hi = c & ChMask;
                    auto xCur = sl ? x1 : x0, xNxt = nx ? x1 : x0;
                    if (c + 1U < chunks) {
                        if (c >= 1U) { WaitFlag<HardEvent::MTE3_MTE2>(nx); WaitFlag<HardEvent::V_MTE2>(nx); }
                        if constexpr (W == 512) loadStrided32<W>(xNxt, scBase, (c + 1U) >> ChShift, sub, (c + 1U) & ChMask);
                        else loadStrided16<W>(xNxt, scBase, (c + 1U) >> ChShift, sub, (c + 1U) & ChMask);
                        SetFlag<HardEvent::MTE2_V>(nx);
                    }
                    WaitFlag<HardEvent::MTE2_V>(sl);
                    if (valid < W) {
                        for (uint32_t t = valid / 128; t < T; ++t) {
                            uint32_t col = t * 128;
                            uint32_t d = valid > col ? valid - col : 0;
                            uint64_t mask[2] = {d < 64 ? ~uint64_t(0) << d : 0,
                                                d < 64 ? ~uint64_t(0) : ~uint64_t(0) << (d - 64)};
                            Duplicate(xCur[t * RStep * D], half(NEG), mask, RStep, 1, 8);
                        }
                        VBAR;
                    }
                    auto mxCur = st[((g & 1) ? 15 : 0) * R + qi * R + hi * RStep];
                    auto mxNext = st[((g & 1) ? 0 : 15) * R + qi * R + hi * RStep];
                    auto sumCur = st[(3 + qi) * R][hi * RStep];
                    auto alCur = st[(6 + qi * 3) * R][(g % 3) * R + hi * RStep];

                    if constexpr (W == 512) reduceTree32<W, true>(row_h, xCur, tmp_h);
                    else reduceTree16<W, true>(row_h, xCur, tmp_h);
                    Cast(cur_f, row_h, RoundMode::CAST_NONE, RStep); VBAR;
                    Max(mxNext, cur_f, mxCur, RStep); VBAR;
                    Sub(alCur, mxCur, mxNext, RStep);
                    Cast(row_h, mxNext, RoundMode::CAST_RINT, RStep); VBAR;
                    Exp(alCur, alCur, RStep);
                    Brcb(bcast_h, row_h, RStep / 8, {1, 8}); VBAR;
                    Mul(sumCur, sumCur, alCur, RStep);
                    for (int t = 0; t < T; ++t)
                        Sub(xCur[t * RStep * D], xCur[t * RStep * D], bcast_h, 128, RStep, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
                    VBAR;
                    Exp(xCur, xCur, RStep * W); VBAR;

                    SetFlag<HardEvent::V_MTE3>(sl); WaitFlag<HardEvent::V_MTE3>(sl);
                    if constexpr (W == 512) storeStrided32<W>(prBase, xCur, qi, sub, hi);
                    else storeStrided16<W>(prBase, xCur, qi, sub, hi);
                    SetFlag<HardEvent::MTE3_MTE2>(sl);

                    if constexpr (W == 512) reduceTree32<W, false>(row_h, xCur, tmp_h);
                    else reduceTree16<W, false>(row_h, xCur, tmp_h);
                    Cast(cur_f, row_h, RoundMode::CAST_NONE, RStep); VBAR;
                    Add(sumCur, sumCur, cur_f, RStep); VBAR;
                    SetFlag<HardEvent::V_MTE2>(sl);
                }
                WaitFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::MTE3_MTE2>(1); WaitFlag<HardEvent::V_MTE2>(1);
                CrossCoreSetFlag<2, PIPE_MTE3>(1);
            }
            if (g >= LeadVal) {
                uint32_t pa = g - LeadVal, pt_idx = pa / nk, pj = pa % nk;
                if (pj == 0) {
                    decode_task3q(tasks[pt_idx], first, nq2, s, stride_s, p_head, p_row, p_start, p_m);
                    pCount = (p_m + D - 1) / D;
                }
                auto pin = res.ubBuf.GetBufferByByte<half>(98304);
                auto pBase = partial[pa % NSlots * O2];
                CrossCoreWaitFlag(2);
                DataCopy(pin, pBase[sub * R * D], DataCopyParams{uint16_t(pCount), 512, 512, 0});
                if (pj > 0) {
                    for (uint32_t i = 0; i < pCount; ++i)
                        Brcb(broad[i * R * 8], st[(6 + i * 3 + pa % 3) * R], 8, {1, 8});
                    VBAR;
                    for (int c = 0; c < 128; c += 64)
                        Mul(acc[c], acc[c], broad, 64, pCount * R, BinaryRepeatParams{1, 1, 0, 16, 16, 1});
                    VBAR;
                }
                fence<HardEvent::MTE2_V>();
                for (uint32_t i = 0; i < pCount; ++i) {
                    Cast(tmp_o, pin[i * R * D], RoundMode::CAST_NONE, R * D); VBAR;
                    Add(acc[i * R * D], acc[i * R * D], tmp_o, R * D); VBAR;
                }
                if (pj + 1 == nk) {
                    auto sumSrc = (pt_idx + 1 < ntasks) ? sum_prev : st[3 * R];
                    for (uint32_t i = 0; i < pCount; ++i) {
                        auto acc0 = acc[i * R * D];
                        auto sum0 = sumSrc[i * R];
                        auto dst = res.ubBuf.GetBufferByByte<B>(98304);
                        Brcb(broad, sum0, 8, {1, 8}); VBAR;
                        for (int c = 0; c < 128; c += 64)
                            Div(acc0[c], acc0[c], broad, 64, R, BinaryRepeatParams{1, 1, 0, 16, 16, 1});
                        VBAR;
                        Cast(dst, acc0, RoundMode::CAST_RINT, R * D); fence<HardEvent::V_MTE3>();
                        if (p_m > i * D + sub * R) {
                            uint32_t nr = min(R, p_m - i * D - sub * R);
                            DataCopyParams cfg{uint16_t(nr), uint16_t(D / 16), 0, uint16_t((heads - 1) * (D / 16))};
                            DataCopy(Y[(p_row + i * D + sub * R) * heads * D + p_head * D], dst, cfg);
                        }
                        fence<HardEvent::MTE3_V>();
                    }
                    if (pt_idx + 1 < ntasks) { Duplicate(acc, 0.f, 3 * R * D); VBAR; }
                    fence<HardEvent::MTE3_MTE2>();
                } else {
                    fence<HardEvent::V_MTE2>();
                }
            }
        }
    }
    ALLBAR;
}
} // namespace m14

extern "C" int m10cores() {
    return platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
}
extern "C" int m10(void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* y, uint8_t* ws,
                   int s, int stride_s, int heads, int w) {
    int cores = m10cores();
    if (w == 35128 && s > 1024) m14::m22_3q_inplace<1024, 1, 2, 3, true><<<cores, 0, stream>>>(q, k, v, y, ws, s, stride_s, heads);
    else if (w == 35124 && s > 512) m14::m22_3q_cont<512, half><<<cores, 0, stream>>>(q, k, v, y, ws, s, stride_s, heads);
    else if (w == 35123 || w == 35124 || w == 35128) m14::m14_3q<512, half><<<cores, 0, stream>>>(q, k, v, y, ws, s, stride_s, heads);
    else if (w == 5512) m12d_2q_pp<512, B, true><<<cores, 0, stream>>>(q, k, v, y, ws, s, stride_s, heads);
    else if (w == 6512) m12d_2q_pp<512, half, true><<<cores, 0, stream>>>(q, k, v, y, ws, s, stride_s, heads);
    else m12d_2q_pp<512, float, true><<<cores, 0, stream>>>(q, k, v, y, ws, s, stride_s, heads);
    return 0;
}
