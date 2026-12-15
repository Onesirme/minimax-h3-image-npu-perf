#define K_MAX_SHAPE_DIM 0
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

namespace VaeFA {
using namespace Catlass;
using namespace AscendC;
using B = bfloat16_t;
using Row = layout::RowMajor;
using Col = layout::ColumnMajor;
using BF = Gemm::GemmType<B, Row>;
using BT = Gemm::GemmType<B, Col>;
using HF = Gemm::GemmType<half, Row>;
using A2 = Arch::AtlasA2;
using Res = Arch::Resource<A2>;
using QK = Gemm::Tile::TileCopy<A2, BF, BT, HF>;
using PV = Gemm::Tile::TileCopy<A2, HF, HF, BF>;
constexpr uint32_t D = 64, Lead = 2, Slots = Lead + 1, R = 64;

template<HardEvent E>
__aicore__ inline void sync(uint32_t slot) {
    SetFlag<E>(slot);
    WaitFlag<E>(slot);
}

template<uint32_t S>
__aicore__ inline void prefetch(Res& res, GlobalTensor<B> Q, GlobalTensor<B> K,
                                uint32_t h, uint32_t slot) {
    constexpr uint32_t P = (S + 15) / 16 * 16;
    QK::CopyGmToL1A loadQ;
    QK::CopyGmToL1B loadK;
    auto q1 = res.l1Buf.GetBufferByByte<B>(slot * 2 * P * D * sizeof(B));
    WaitFlag<HardEvent::MTE1_MTE2>(slot);
    loadQ(q1, Q[h * S * D], layout::zN::MakeLayout<B>(P, D), Row(S, D));
    loadK(q1[P * D], K[h * S * D], layout::nZ::MakeLayout<B>(D, P), Col(D, S));
    SetFlag<HardEvent::MTE2_MTE1>(slot);
}

// Three independent GM slots per core. The AIVs write contiguous P and V.
template<uint32_t S>
struct Workspace {
    static constexpr uint32_t P = (S + 15) / 16 * 16;
    GlobalTensor<half> scores, probs, values;
    __aicore__ inline void init(GM_ADDR ws, uint32_t core) {
        auto ptr = (__gm__ half*)ws + core * Slots * (2 * P * P + S * D);
        scores.SetGlobalBuffer(ptr);
        probs.SetGlobalBuffer(ptr + Slots * P * P);
        values.SetGlobalBuffer(ptr + 2 * Slots * P * P);
    }
};

template<uint32_t S, uint32_t T, uint32_t N>
__aicore__ inline void cube(GM_ADDR q, GM_ADDR k, GM_ADDR y, GM_ADDR ws, uint32_t heads) {
    constexpr uint32_t P = (S + 15) / 16 * 16, L = P * D;
    static_assert((6 * L + 2 * P * P) * sizeof(half) <= 512 * 1024);
    Res res;
    const uint32_t core = GetBlockIdx(), stride = GetBlockNum();
    GlobalTensor<B> Q, K, Y;
    Q.SetGlobalBuffer((__gm__ B*)q);
    K.SetGlobalBuffer((__gm__ B*)k);
    Y.SetGlobalBuffer((__gm__ B*)y);
    Workspace<S> mem;
    mem.init(ws, core);
    PV::CopyGmToL1A loadP;
    PV::CopyGmToL1B loadV;
    PV::CopyL1ToL0A moveP;
    QK::CopyL1ToL0A moveA;
    QK::CopyL1ToL0B moveK;
    PV::CopyL1ToL0B moveV;
    QK::CopyL0CToGm writeScore;
    PV::CopyL0CToGm writeY;
    Gemm::Tile::TileMmad<A2, BF, BT, void> qk;
    Gemm::Tile::TileMmad<A2, HF, HF, void> pv;
    auto lq = layout::zN::MakeLayout<B>(P, D);
    auto lk = layout::nZ::MakeLayout<B>(D, P);
    auto lp = layout::zN::MakeLayout<half>(P, P);
    auto lv = layout::zN::MakeLayout<half>(P, D);
    static_assert(T * N * sizeof(float) <= 65536 && T * N * sizeof(half) <= 32768);
    static_assert(N * D * sizeof(B) <= 32768);
    if (core >= heads) return;
    uint32_t ab = 0, acc = 0;
    for (int j = 0; j < 2; ++j) {
        SetFlag<HardEvent::M_MTE1>(j);
        SetFlag<HardEvent::FIX_M>(j);
        SetFlag<HardEvent::MTE1_MTE2>(j);
        SetFlag<HardEvent::MTE1_MTE2>(j + 2);
    }
    prefetch<S>(res, Q, K, core, 0);
    const uint32_t count = (heads - 1 - core) / stride + 1;
    for (uint32_t t = 0; t < count + Lead; ++t) {
        const uint32_t h = core + t * stride;
        const uint32_t pvIndex = t >= Lead ? t - Lead : 0;
        const uint32_t pvSlot = pvIndex % Slots, buf = pvIndex % 2;
        auto v1 = res.l1Buf.GetBufferByByte<half>((4 + buf) * L * sizeof(half));
        auto p1 = res.l1Buf.GetBufferByByte<half>((6 * L + buf * P * P) * sizeof(half));
        // MTE2 reads the completed head while Cube computes the next scores.
        if (t >= Lead) {
            CrossCoreWaitFlag(Slots + pvSlot);
            WaitFlag<HardEvent::MTE1_MTE2>(buf + 2);
            loadP(p1, mem.probs[pvSlot * P * P], lp, Row(S, P));
            loadV(v1, mem.values[pvSlot * S * D], lv, Row(S, D));
            SetFlag<HardEvent::MTE2_MTE1>(buf + 2);
        }
        if (t < count) {
            uint32_t slot = t % 2;
            auto q1 = res.l1Buf.GetBufferByByte<B>(slot * 2 * L * sizeof(B));
            auto k1 = q1[L];
            WaitFlag<HardEvent::MTE2_MTE1>(slot);
            for (uint32_t i = 0; i < P; i += T) {
                uint32_t m = P - i < T ? P - i : T;
                for (uint32_t j = 0; j < P; j += N) {
                    uint32_t n = P - j < N ? P - j : N;
                    auto a = res.l0ABuf.GetBufferByByte<B>(ab * 32768);
                    auto b = res.l0BBuf.GetBufferByByte<B>(ab * 32768);
                    auto c = res.l0CBuf.GetBufferByByte<float>(acc * 65536);
                    WaitFlag<HardEvent::M_MTE1>(ab);
                    moveA(a, q1[lq.GetOffset(MatrixCoord{i, 0})], layout::zZ::MakeLayout<B>(m, D), lq);
                    moveK(b, k1[lk.GetOffset(MatrixCoord{0, j})], layout::nZ::MakeLayout<B>(D, n), lk);
                    sync<HardEvent::MTE1_M>(ab);
                    WaitFlag<HardEvent::FIX_M>(acc);
                    qk(c, a, b, m, n, D, true);
                    SetFlag<HardEvent::M_MTE1>(ab);
                    sync<HardEvent::M_FIX>(acc);
                    writeScore(mem.scores[(t % Slots) * P * P + i * P + j], c, Row(m, n, P),
                               layout::zN::MakeLayoutInL0C(MakeCoord(m, n)));
                    SetFlag<HardEvent::FIX_M>(acc);
                    ab ^= 1;
                    acc ^= 1;
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(slot);
            CrossCoreSetFlag<2, PIPE_FIX>(t % Slots);
            if (t + 1 < count) prefetch<S>(res, Q, K, h + stride, slot ^ 1);
        }
        if (t < Lead) continue;
        WaitFlag<HardEvent::MTE2_MTE1>(buf + 2);
        for (uint32_t i = 0; i < P; i += T) {
            uint32_t m = P - i < T ? P - i : T;
            auto c = res.l0CBuf.GetBufferByByte<float>(acc * 65536);
            WaitFlag<HardEvent::FIX_M>(acc);
            for (uint32_t j = 0; j < P; j += N) {
                uint32_t k0 = P - j < N ? P - j : N;
                auto a = res.l0ABuf.GetBufferByByte<half>(ab * 32768);
                auto b = res.l0BBuf.GetBufferByByte<half>(ab * 32768);
                WaitFlag<HardEvent::M_MTE1>(ab);
                moveP(a, p1[lp.GetOffset(MatrixCoord{i, j})], layout::zZ::MakeLayout<half>(m, k0), lp);
                moveV(b, v1[lv.GetOffset(MatrixCoord{j, 0})], layout::nZ::MakeLayout<half>(k0, D), lv);
                sync<HardEvent::MTE1_M>(ab);
                pv(c, a, b, m, D, S - j < k0 ? S - j : k0, j == 0);
                SetFlag<HardEvent::M_MTE1>(ab);
                ab ^= 1;
            }
            sync<HardEvent::M_FIX>(acc);
            writeY(Y[((h - Lead * stride) * S + i) * D], c, Row(S - i < m ? S - i : m, D),
                   layout::zN::MakeLayoutInL0C(MakeCoord(m, D)));
            SetFlag<HardEvent::FIX_M>(acc);
            acc ^= 1;
        }
        SetFlag<HardEvent::MTE1_MTE2>(buf + 2);
    }
    for (int j = 0; j < 2; ++j) {
        WaitFlag<HardEvent::M_MTE1>(j);
        WaitFlag<HardEvent::FIX_M>(j);
        WaitFlag<HardEvent::MTE1_MTE2>(j);
        WaitFlag<HardEvent::MTE1_MTE2>(j + 2);
    }
}

template<uint32_t P, bool Maximum>
__aicore__ inline void reduce(LocalTensor<float> x, LocalTensor<float> tmp,
                             LocalTensor<float> row, uint32_t n) {
    constexpr uint8_t step = P / 8;
    BinaryRepeatParams first{1, 1, 1, 8, step, step}, fold{1, 1, 1, 8, 8, step};
    if constexpr (Maximum) Max(tmp, x, x[64], 64, n, first);
    else Add(tmp, x, x[64], 64, n, first);
    for (uint32_t j = 128; j < P; j += 64) {
        uint32_t len = P - j < 64 ? P - j : 64;
        if constexpr (Maximum) Max(tmp, tmp, x[j], len, n, fold);
        else Add(tmp, tmp, x[j], len, n, fold);
    }
    if constexpr (Maximum)
        WholeReduceMax(row, tmp, 64, n, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    else
        WholeReduceSum(row, tmp, 64, n, 1, 1, 8);
    if constexpr (!Maximum) {
        // Reuse the reduction scratch for one Newton step r * (2 - sum * r).
        auto inv = tmp[64];
        Reciprocal(inv, row, n);
        PipeBarrier<PIPE_V>();
        Mul(tmp, row, inv, n);
        PipeBarrier<PIPE_V>();
        Muls(tmp, tmp, -1.0f, n);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 2.0f, n);
        PipeBarrier<PIPE_V>();
        Mul(row, inv, tmp, n);
        PipeBarrier<PIPE_V>();
    }
    Brcb(tmp, row, (n + 7) / 8, {1, 8});
}

template<uint32_t S>
__aicore__ inline void softmax(GM_ADDR v, GM_ADDR ws, uint32_t heads) {
    constexpr uint32_t P = (S + 15) / 16 * 16, L = R * P;
    const uint32_t core = GetBlockIdx() / GetSubBlockNum(), stride = GetBlockNum();
    const uint32_t sub = GetSubBlockIdx(), begin = sub * S / 2, end = (sub + 1) * S / 2;
    Workspace<S> mem;
    mem.init(ws, core);
    GlobalTensor<B> V;
    V.SetGlobalBuffer((__gm__ B*)v);
    static_assert(10 * L + 4 * R * 65 <= 196608);
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(inputs, 2, L * sizeof(half));
    pipe.InitBuffer(outputs, 1, L * sizeof(half));
    pipe.InitBuffer(work, (L + R * 65) * sizeof(float));
    auto x = work.Get<float>(), tmp = x[L], row = tmp[R * 64];
    BinaryRepeatParams broadcast{1, 1, 0, P / 8, P / 8, 1};
    for (uint32_t h = core, t = 0; h < heads; h += stride, ++t) {
        const uint32_t slot = t % Slots, base = slot * P * P;
        // Both AIVs convert their rows before waiting for the score tile.
        const uint32_t count = (end - begin) * D;
        auto vb = inputs.AllocTensor<B>();
        DataCopy(vb, V[(h * S + begin) * D], count);
        inputs.EnQue(vb);
        auto src = inputs.DeQue<B>();
        Cast(x, src, RoundMode::CAST_NONE, count);
        inputs.FreeTensor(src);
        auto vh = outputs.AllocTensor<half>();
        Cast(vh, x, RoundMode::CAST_RINT, count);
        outputs.EnQue(vh);
        auto dst = outputs.DeQue<half>();
        CrossCoreWaitFlag(slot);
        DataCopy(mem.values[(slot * S + begin) * D], dst, count);
        outputs.FreeTensor(dst);
        for (uint32_t i = begin; i < end + R; i += R) {
            if (i < end) {
                auto raw = inputs.AllocTensor<half>();
                DataCopy(raw, mem.scores[base + i * P], (end - i < R ? end - i : R) * P);
                inputs.EnQue(raw);
            }
            if (i == begin) continue;
            uint32_t start = i - R, n = end - start < R ? end - start : R;
            auto value = inputs.DeQue<half>();
            Cast(x, value, RoundMode::CAST_NONE, n * P);
            inputs.FreeTensor(value);
            Muls(x, x, 0.125f, n * P);
            if constexpr (S == 261) {
                uint64_t mask[2] = {0xffe0ULL, 0};
                Duplicate(x[256], -__builtin_inff(), mask, n, 1, P / 8);
            }
            reduce<P, true>(x, tmp, row, n);
            for (uint32_t j = 0; j < P; j += 64)
                Sub(x[j], x[j], tmp, P - j < 64 ? P - j : 64, n, broadcast);
            Exp(x, x, n * P);
            reduce<P, false>(x, tmp, row, n);
            for (uint32_t j = 0; j < P; j += 64)
                Mul(x[j], x[j], tmp, P - j < 64 ? P - j : 64, n, broadcast);
            auto p = outputs.AllocTensor<half>();
            Cast(p, x, RoundMode::CAST_RINT, n * P);
            outputs.EnQue(p);
            auto result = outputs.DeQue<half>();
            DataCopy(mem.probs[base + start * P], result, n * P);
            outputs.FreeTensor(result);
        }
        CrossCoreSetFlag<2, PIPE_MTE3>(Slots + slot);
    }
}

template<uint32_t S, uint32_t T, uint32_t N>
__global__ __aicore__ void H3VaeFA261(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR y, GM_ADDR ws, uint32_t heads) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if constexpr (g_coreType == AscendC::AIC) {
        cube<S, T, N>(q, k, y, ws, heads);
    } else {
        softmax<S>(v, ws, heads);
    }
    PipeBarrier<PIPE_ALL>();
}
} // namespace VaeFA

using Ptr = uint8_t*;
extern "C" void vae_fa261(int n, void* stream, Ptr q, Ptr k, Ptr v, Ptr y, Ptr ws, int heads, int seq) {
    if (seq == 261) {
        VaeFA::H3VaeFA261<261, 144, 96><<<n, nullptr, stream>>>(q, k, v, y, ws, heads);
    } else {
        VaeFA::H3VaeFA261<256, 128, 128><<<n, nullptr, stream>>>(q, k, v, y, ws, heads);
    }
}
