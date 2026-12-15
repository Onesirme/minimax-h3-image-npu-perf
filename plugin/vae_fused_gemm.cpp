#define K_MAX_SHAPE_DIM 0
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/kernel/matmul_activation.hpp"
#include "tiling/platform/platform_ascendc.h"

namespace VaeFused {
using namespace Catlass;
using namespace AscendC;
using B = bfloat16_t;
using Row = layout::RowMajor;
using A = Gemm::GemmType<B, Row>;
using W = Gemm::GemmType<B, layout::nZ>;
using Bias = Gemm::GemmType<float, layout::VectorLayout>;
constexpr uint32_t M = 128, R = M / 2, D = 64, Width = 1024;
template<uint32_t N, uint32_t K0 = 64>
using Mmad = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2PingpongBias<true>,
    GemmShape<M, N, 256>, GemmShape<M, N, K0>, A, W, A, Bias>;

__aicore__ inline void inverse(LocalTensor<float> inv, LocalTensor<float> tmp,
                               uint32_t rows, float factor) {
    Muls(inv, inv, factor, rows);
    Adds(inv, inv, 1.e-5f, rows);
    Sqrt(inv, inv, rows);
    Duplicate(tmp, 1.f, rows);
    Div(inv, tmp, inv, rows);
    Brcb(tmp, inv, (rows + 7) / 8, {1, 8});
}

// A tile spans two heads of one projection. Split a BNSD write at a batch boundary.
template<uint32_t SW, uint32_t Direction, bool Preload, uint32_t M, class T>
__aicore__ inline void pack_heads(GlobalTensor<T> scratch, GlobalTensor<float> bias, GlobalTensor<B> q,
                                  GlobalTensor<B> k, GlobalTensor<B> v, GlobalTensor<B> cos,
                                  GlobalTensor<B> sin, uint32_t m, uint32_t seq, uint32_t sw, uint32_t dir) {
    constexpr uint32_t R = M / 2, N = 2 * D, L = R * N, Slots = Preload ? 4 : 2;
    constexpr bool FP = std::is_same_v<T, float>;
    constexpr uint32_t Table = FP ? 2 * L : L;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TQue<QuePosition::VECOUT, 1> out;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(in, 1, (Table + R * D) * sizeof(B) + (Preload ? N * sizeof(float) : 0));
    pipe.InitBuffer(out, 1, L * sizeof(B));
    pipe.InitBuffer(work, (3 * L + 2 * R) * sizeof(float));
    auto x = work.Get<float>(), tmp = x[L], c = tmp[L], s = c[L / 2], inv = s[L / 2];
    using Schedule = std::conditional_t<Preload, Gemm::Block::DynamicGemmIdentityBlockSwizzle,
                                        Gemm::Block::GemmIdentityBlockSwizzle<SW, Direction>>;
    Schedule sched(GemmCoord{m, 3 * Width, Width}, MakeCoord(M, N));
    if constexpr (Preload) sched.SetSwizzleParams(sw, dir);
    uint32_t core = GetBlockIdx() / GetSubBlockNum(), sub = GetSubBlockIdx();
    uint32_t count = sched.GetCoreLoops(), stride = GetBlockNum();
    for (uint32_t i = core, t = 0; i < count; i += stride, ++t) {
        auto coord = sched.GetBlockCoord(i);
        uint32_t row = coord.m() * M + sub * R;
        uint32_t col = coord.n() * N, proj = col / Width, head = col % Width / D;
        uint32_t n = row >= m ? 0 : (m - row < R ? m - row : R);
        uint32_t pos = row % seq, first = seq - pos < n ? seq - pos : n;
        auto a = in.AllocTensor<B>();
        if (proj < 2 && n) {
            DataCopy(a[Table], cos[pos * 32], first * 32);
            DataCopy(a[Table + R * 32], sin[pos * 32], first * 32);
            if (n > first) {
                DataCopy(a[Table + first * 32], cos, (n - first) * 32);
                DataCopy(a[Table + (R + first) * 32], sin, (n - first) * 32);
            }
        }
        if constexpr (Preload) {
            auto b = a[Table + R * D].ReinterpretCast<float>();
            DataCopy(b, bias[col], N);
        }
        CrossCoreWaitFlag(0);
        if (n) {
            auto src = scratch[(Slots * core + t % Slots) * M * N + sub * L];
            constexpr uint16_t blocks = D * sizeof(T) / 32;
            DataCopyParams cfg{uint16_t(n), blocks, blocks, 0};
            auto tile = a.ReinterpretCast<T>();
            DataCopy(tile, src, cfg);
            DataCopy(tile[n * D], src[D], cfg);
        }
        if (i + Slots * stride < count) CrossCoreSetFlag<2, PIPE_MTE2>(1);
        in.EnQue(a);
        auto input = in.DeQue<B>();
        if (!n) {
            in.FreeTensor(input);
            continue;
        }
        auto dst = out.AllocTensor<B>();
        uint32_t rows = 2 * n, len = rows * D, part = rows * 16;
        if constexpr (Preload) {
            auto b = input[Table + R * D].ReinterpretCast<float>();
            if constexpr (!FP) Cast(x, input, RoundMode::CAST_NONE, len);
            for (uint32_t h = 0; h < 2; ++h) {
                auto src = FP ? input.ReinterpretCast<float>() : x;
                Add(x[h * n * D], src[h * n * D], b[h * D], D, n,
                    BinaryRepeatParams{1, 1, 1, 8, 8, 0});
            }
            Cast(dst, x, RoundMode::CAST_RINT, len);
        }
        if (proj < 2) {
            for (uint32_t h = 0; h < 2; ++h) {
                Cast(c[h * n * 32], input[Table], RoundMode::CAST_NONE, n * 32);
                Cast(s[h * n * 32], input[Table + R * 32], RoundMode::CAST_NONE, n * 32);
            }
            Cast(x, Preload ? dst : input, RoundMode::CAST_NONE, len);
            Mul(tmp, x, x, len);
            WholeReduceSum(inv, tmp, D, rows, 1, 1, 8);
            inverse(inv, tmp, rows, 1.f / D);
            Mul(x, x, tmp, D, rows, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
            Cast(dst, x, RoundMode::CAST_RINT, len);
            Cast(x, dst, RoundMode::CAST_NONE, len);
            BinaryRepeatParams rot{1, 1, 1, 2, 8, 4}, combine{1, 1, 1, 8, 2, 2};
            Mul(tmp, x, c, 16, rows, rot);
            Mul(tmp[part], x[16], s, 16, rows, rot);
            Mul(tmp[2 * part], x[16], c, 16, rows, rot);
            Mul(tmp[3 * part], x, s, 16, rows, rot);
            Cast(dst, tmp, RoundMode::CAST_RINT, len);
            Cast(tmp, dst, RoundMode::CAST_NONE, len);
            Sub(x, tmp, tmp[part], 16, rows, combine);
            Add(x[16], tmp[2 * part], tmp[3 * part], 16, rows, combine);
            Cast(dst, x, RoundMode::CAST_RINT, len);
        } else if constexpr (!Preload) {
            auto bits = input.ReinterpretCast<uint16_t>();
            Or(dst.ReinterpretCast<uint16_t>(), bits, bits, len);
        }
        in.FreeTensor(input);
        out.EnQue(dst);
        auto z = out.DeQue<B>();
        auto y = proj == 0 ? q : (proj == 1 ? k : v);
        for (uint32_t h = 0; h < 2; ++h) {
            uint32_t off = ((row / seq * 16 + head + h) * seq + pos) * D;
            DataCopy(y[off], z[h * n * D], first * D);
            if (n > first)
                DataCopy(y[off + (16 * seq - pos) * D], z[(h * n + first) * D], (n - first) * D);
        }
        out.FreeTensor(z);
    }
}

#define GM(name, ptr) GlobalTensor<B> name; name.SetGlobalBuffer((__gm__ B*)ptr)

template<uint32_t SW, uint32_t Direction, uint32_t K0 = 64,
         bool Preload = false, uint32_t M = 128, class T = B>
__global__ __aicore__ void H3VaeQkvPackFused(GM_ADDR x, GM_ADDR w, GM_ADDR bias,
    GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR ws, uint32_t m, uint32_t seq, uint32_t sw, uint32_t dir) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    constexpr uint32_t Slots = Preload ? 4 : 2;
    GlobalTensor<T> scratch;
    scratch.SetGlobalBuffer((__gm__ T*)ws);
    GlobalTensor<float> b;
    b.SetGlobalBuffer((__gm__ float*)bias);
    if constexpr (g_coreType == AscendC::AIC) {
        constexpr uint32_t N = 2 * D;
        Arch::Resource<Arch::AtlasA2> res;
        using P = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Preload<true>,
            GemmShape<M, N, 256>, GemmShape<M, N, K0>, A, W, Gemm::GemmType<T, Row>>;
        std::conditional_t<Preload, P, Mmad<N, K0>> mm(res);
        GM(a, x); GM(weight, w);
        Row la(m, Width), lc(M, N);
        auto lw = layout::nZ::MakeLayout<B>(Width, 3 * Width);
        std::conditional_t<Preload, Gemm::Block::DynamicGemmIdentityBlockSwizzle,
                           Gemm::Block::GemmIdentityBlockSwizzle<SW, Direction>> sched(
            GemmCoord{m, 3 * Width, Width}, MakeCoord(M, N));
        if constexpr (Preload) sched.SetSwizzleParams(sw, dir);
        uint32_t core = GetBlockIdx(), stride = GetBlockNum();
        for (uint32_t i = core, t = 0; i < sched.GetCoreLoops(); i += stride, ++t) {
            auto coord = sched.GetBlockCoord(i);
            uint32_t col = coord.n() * N;
            if (t >= Slots) CrossCoreWaitFlag(1);
            auto dst = scratch[(Slots * core + t % Slots) * M * N];
            auto lhs = a[coord.m() * M * Width];
            auto rhs = weight[lw.GetOffset(MatrixCoord{0, col})];
            if constexpr (Preload) {
                bool more = i + stride < sched.GetCoreLoops();
                auto next = sched.GetBlockCoord(more ? i + stride : i);
                mm(lhs, la, rhs, lw, dst, lc, a[next.m() * M * Width],
                   weight[lw.GetOffset(MatrixCoord{0, next.n() * N})],
                   sched.GetActualBlockShape(coord), sched.GetActualBlockShape(next), t == 0, more);
            } else {
                mm(lhs, la, rhs, lw, dst, lc, b[col], sched.GetActualBlockShape(coord));
            }
            CrossCoreSetFlag<2, PIPE_FIX>(0);
        }
    } else {
        GM(Q, q); GM(K, k); GM(V, v); GM(C, cos); GM(S, sin);
        pack_heads<SW, Direction, Preload, M, T>(scratch, b, Q, K, V, C, S, m, seq, sw, dir);
    }
    PipeBarrier<PIPE_ALL>();
}

// Copy four consecutive heads into an L1 zN tile without a GM transpose.
// Each row interval crosses at most one batch boundary (M <= S).
template<uint32_t M>
struct HeadCopy {
    using LayoutDst = layout::zN;
    using LayoutSrc = Row;
    uint32_t seq, pos, column, nextPos;
    __aicore__ inline void operator()(const LocalTensor<B>& dst, const GlobalTensor<B>& src,
                                     const LayoutDst& ld, const Row& ls) {
        uint32_t rows = ls.shape(0), first = seq - pos < rows ? seq - pos : rows;
        // CATLASS already advanced src by column elements of the logical row.
        // Add the remaining displacement to the corresponding BNSD head.
        uint32_t offset = column * (seq - 1);
        column = (column + ls.shape(1)) % Width;
        Nd2NzParams cfg{};
        cfg.ndNum = 1;
        cfg.nValue = first;
        cfg.dValue = D;
        cfg.srcDValue = D;
        cfg.dstNzC0Stride = ld.stride(3) / 16;
        cfg.dstNzNStride = 1;
        for (uint32_t h = 0; h < 4; ++h) {
            auto base = dst[h * D * M];
            auto ptr = src[offset + h * seq * D];
            cfg.nValue = first;
            DataCopy(base, ptr, cfg);
            if (first < rows) {
                cfg.nValue = rows - first;
                DataCopy(base[first * 16], ptr[(16 * seq - pos) * D], cfg);
            }
        }
        // Preload can copy the next row's first K slice in this invocation.
        if (column == 0) pos = nextPos;
    }
};

using Standard = Gemm::Tile::TileCopy<Arch::AtlasA2, A, W, A, Bias>;
struct HeadTiles : Standard { using CopyGmToL1A = HeadCopy<M>; };
using HeadBase = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2PingpongBias<true>,
    GemmShape<M, 256, 256>, GemmShape<M, 256, 64>, A, W, A, Bias, HeadTiles>;
struct HeadMmad : HeadBase {
    __aicore__ inline HeadMmad(Arch::Resource<Arch::AtlasA2>& res) : HeadBase(res) {}
    __aicore__ inline void setRow(uint32_t seq, uint32_t pos) {
        copyGmToL1A.seq = seq;
        copyGmToL1A.pos = copyGmToL1A.nextPos = pos;
        copyGmToL1A.column = 0;
    }
};

template<uint32_t M, class T>
struct PreloadTiles : Gemm::Tile::TileCopy<Arch::AtlasA2, A, W, Gemm::GemmType<T, Row>> {
    using CopyGmToL1A = HeadCopy<M>;
};

template<uint32_t M, class T>
using PreloadBase = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Preload<true>,
    GemmShape<M, 256, 256>, GemmShape<M, 256, 64>, A, W, Gemm::GemmType<T, Row>,
    void, PreloadTiles<M, T>>;

template<uint32_t M, class T>
struct PreloadHeads : PreloadBase<M, T> {
    __aicore__ inline PreloadHeads(Arch::Resource<Arch::AtlasA2>& res) : PreloadBase<M, T>(res) {}
    __aicore__ inline void setRows(uint32_t seq, uint32_t pos, uint32_t next, bool first) {
        auto& copy = this->copyGmToL1A;
        copy.seq = seq;
        copy.pos = pos;
        copy.nextPos = next;
        copy.column = first ? 0 : 256;
    }
};

// Each Cube work item owns one independent (row, column) tile. Only its
// two vector lanes consume the alternating tile slots before reuse.
template<uint32_t K, uint32_t SW = 3, bool Heads = false,
         bool Preload = false, uint32_t M = 128, class T = B>
__global__ __aicore__ void H3VaeProjResScale(GM_ADDR x, GM_ADDR w, GM_ADDR bias,
    GM_ADDR skip, GM_ADDR scale, GM_ADDR y, GM_ADDR ws, uint32_t m, uint32_t seq, uint32_t sw, uint32_t dir) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    constexpr uint32_t N = 256, Tile = M * N;
    constexpr uint32_t Slots = Preload ? 4 : 2, R = M / 2;
    constexpr bool FP = std::is_same_v<T, float>;
    GlobalTensor<T> scratch;
    scratch.SetGlobalBuffer((__gm__ T*)ws);
    GlobalTensor<float> b;
    b.SetGlobalBuffer((__gm__ float*)bias);
    std::conditional_t<Preload, Gemm::Block::DynamicGemmIdentityBlockSwizzle,
                       Gemm::Block::GemmIdentityBlockSwizzle<SW, 0>> sched(
        GemmCoord{m, Width, K}, MakeCoord(M, N));
    if constexpr (Preload) sched.SetSwizzleParams(sw, dir);
    const uint32_t count = sched.GetCoreLoops(), stride = GetBlockNum();
    if constexpr (g_coreType == AscendC::AIC) {
        Arch::Resource<Arch::AtlasA2> res;
        using P = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Preload<true>,
            GemmShape<M, N, 256>, GemmShape<M, N, 64>, A, W, Gemm::GemmType<T, Row>>;
        using Legacy = std::conditional_t<Heads, HeadMmad, Mmad<N>>;
        std::conditional_t<Preload, std::conditional_t<Heads, PreloadHeads<M, T>, P>, Legacy> mm(res);
        GM(a, x); GM(weight, w);
        Row la(m, K), lc(M, N);
        auto lw = layout::nZ::MakeLayout<B>(K, Width);
        uint32_t core = GetBlockIdx();
        for (uint32_t i = core, t = 0; i < count; i += stride, ++t) {
            auto coord = sched.GetBlockCoord(i);
            uint32_t col = coord.n() * N;
            if (t >= Slots) CrossCoreWaitFlag(1);
            uint32_t row = coord.m() * M, base = row * K;
            if constexpr (Heads) {
                uint32_t pos = row % seq;
                base = (row - pos) * K + pos * D;
                if constexpr (!Preload) mm.setRow(seq, pos);
            }
            auto dst = scratch[(Slots * core + t % Slots) * Tile];
            auto rhs = weight[lw.GetOffset(MatrixCoord{0, col})];
            if constexpr (Preload) {
                bool more = i + stride < count;
                auto next = sched.GetBlockCoord(more ? i + stride : i);
                uint32_t nr = next.m() * M, nextBase = nr * K;
                if constexpr (Heads) {
                    uint32_t pos = nr % seq;
                    nextBase = (nr - pos) * K + pos * D;
                    mm.setRows(seq, row % seq, pos, t == 0);
                }
                mm(a[base], la, rhs, lw, dst, lc, a[nextBase],
                   weight[lw.GetOffset(MatrixCoord{0, next.n() * N})],
                   sched.GetActualBlockShape(coord), sched.GetActualBlockShape(next), t == 0, more);
            } else {
                mm(a[base], la, rhs, lw, dst, lc, b[col], sched.GetActualBlockShape(coord));
            }
            CrossCoreSetFlag<2, PIPE_FIX>(0);
        }
    } else {
        GM(X, skip); GM(S, scale); GM(Y, y);
        constexpr uint32_t L = R * N, Chunk = FP ? R / 4 : R / 2;
        constexpr uint32_t Shift = FP ? 3 * L : 2 * L;
        TPipe pipe;
        TQue<QuePosition::VECIN, 1> in;
        TQue<QuePosition::VECOUT, 1> out;
        TBuf<QuePosition::VECCALC> work;
        pipe.InitBuffer(in, 1, Shift * sizeof(B) + (Preload ? N * sizeof(float) : 0));
        pipe.InitBuffer(out, 1, L * sizeof(B));
        pipe.InitBuffer(work, (2 * Chunk * N + Width) * sizeof(float));
        auto f = work.Get<float>(), residual = f[Chunk * N], sf = f[2 * Chunk * N];
        auto raw = in.AllocTensor<B>();
        DataCopy(raw, S, Width);
        in.EnQue(raw);
        auto params = in.DeQue<B>();
        Cast(sf, params, RoundMode::CAST_NONE, Width);
        in.FreeTensor(params);
        uint32_t core = GetBlockIdx() / GetSubBlockNum(), sub = GetSubBlockIdx();
        for (uint32_t i = core, t = 0; i < count; i += stride, ++t) {
            auto coord = sched.GetBlockCoord(i);
            uint32_t row = coord.m() * M + sub * R, col = coord.n() * N;
            uint16_t rows = row >= m ? 0 : (m - row < R ? m - row : R);
            auto a = in.AllocTensor<B>();
            if (rows)
                DataCopy(a, X[row * Width + col], DataCopyParams{rows, N / 16, (Width - N) / 16, 0});
            if constexpr (Preload) {
                auto shift = a[Shift].ReinterpretCast<float>();
                DataCopy(shift, b[col], N);
            }
            CrossCoreWaitFlag(0);
            if (rows) {
                auto tile = a[L].ReinterpretCast<T>();
                DataCopy(tile, scratch[(Slots * core + t % Slots) * Tile + sub * L], rows * N);
            }
            if (i + Slots * stride < count) CrossCoreSetFlag<2, PIPE_MTE2>(1);
            in.EnQue(a);
            auto input = in.DeQue<B>();
            if (!rows) {
                in.FreeTensor(input);
                continue;
            }
            auto z = out.AllocTensor<B>();
            for (uint32_t j = 0; j < rows; j += Chunk) {
                uint32_t n = rows - j < Chunk ? rows - j : Chunk, len = n * N, off = j * N;
                if constexpr (!FP) Cast(f, input[L + off], RoundMode::CAST_NONE, len);
                if constexpr (Preload) {
                    auto shift = input[Shift].ReinterpretCast<float>();
                    auto src = FP ? input[L].ReinterpretCast<float>()[off] : f;
                    for (uint32_t c = 0; c < N; c += D)
                        Add(f[c], src[c], shift[c], D, n, BinaryRepeatParams{1, 1, 1, N / 8, N / 8, 0});
                    Cast(z[off], f, RoundMode::CAST_RINT, len);
                    Cast(f, z[off], RoundMode::CAST_NONE, len);
                }
                Cast(residual, input[off], RoundMode::CAST_NONE, len);
                for (uint32_t c = 0; c < N; c += D)
                    Mul(f[c], f[c], sf[col + c], D, n, BinaryRepeatParams{1, 1, 1, N / 8, N / 8, 0});
                // Match the BF16 product and sum boundaries of the decoder.
                Cast(z[off], f, RoundMode::CAST_RINT, len);
                Cast(f, z[off], RoundMode::CAST_NONE, len);
                Add(f, residual, f, len);
                Cast(z[off], f, RoundMode::CAST_RINT, len);
            }
            in.FreeTensor(input);
            out.EnQue(z);
            auto result = out.DeQue<B>();
            DataCopy(Y[row * Width + col], result, DataCopyParams{rows, N / 16, 0, (Width - N) / 16});
            out.FreeTensor(result);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

} // namespace VaeFused

using Ptr = uint8_t*;
extern "C" void vae_qkv(int n, void* stream, Ptr x, Ptr w, Ptr b, Ptr c, Ptr s, Ptr q, Ptr k,
                        Ptr v, Ptr ws, int rows, int seq, int variant) {
    if (variant >= 16) {
        const int schedule = (variant - 16) % 12;
        const int sw = schedule % 6 + 1, dir = schedule / 6;
        if (variant < 28)
            VaeFused::H3VaeQkvPackFused<1, 0, 128, true, 128, float><<<n, nullptr, stream>>>(x, w, b, c, s, q, k, v, ws, rows, seq, sw, dir);
        else if (variant < 40)
            VaeFused::H3VaeQkvPackFused<1, 0, 128, true, 64, float><<<n, nullptr, stream>>>(x, w, b, c, s, q, k, v, ws, rows, seq, sw, dir);
        else if (variant < 52)
            VaeFused::H3VaeQkvPackFused<1, 0, 128, true, 128, bfloat16_t><<<n, nullptr, stream>>>(x, w, b, c, s, q, k, v, ws, rows, seq, sw, dir);
        else
            VaeFused::H3VaeQkvPackFused<1, 0, 128, true, 64, bfloat16_t><<<n, nullptr, stream>>>(x, w, b, c, s, q, k, v, ws, rows, seq, sw, dir);
        return;
    }
    if (variant == 3)
        VaeFused::H3VaeQkvPackFused<3, 0, 128><<<n, nullptr, stream>>>(x, w, b, c, s, q, k, v, ws, rows, seq, 0, 0);
    else if (variant == 1)
        VaeFused::H3VaeQkvPackFused<5, 0><<<n, nullptr, stream>>>(x, w, b, c, s, q, k, v, ws, rows, seq, 0, 0);
    else if (variant == 2)
        VaeFused::H3VaeQkvPackFused<4, 1><<<n, nullptr, stream>>>(x, w, b, c, s, q, k, v, ws, rows, seq, 0, 0);
    else
        VaeFused::H3VaeQkvPackFused<3, 0><<<n, nullptr, stream>>>(x, w, b, c, s, q, k, v, ws, rows, seq, 0, 0);
}
extern "C" void vae_proj_scale(int n, void* stream, Ptr x, Ptr w, Ptr b, Ptr skip, Ptr scale,
                               Ptr y, Ptr ws, int rows, int k, int seq, int option) {
    if (option >= 16 && k == 1024) {
        const int schedule = (option - 16) % 12;
        const int sw = schedule % 6 + 1, dir = schedule / 6;
        if (option < 28)
            VaeFused::H3VaeProjResScale<1024, 1, true, true, 128, float><<<n, nullptr, stream>>>(x, w, b, skip, scale, y, ws, rows, seq, sw, dir);
        else if (option < 40)
            VaeFused::H3VaeProjResScale<1024, 1, true, true, 64, float><<<n, nullptr, stream>>>(x, w, b, skip, scale, y, ws, rows, seq, sw, dir);
        else if (option < 52)
            VaeFused::H3VaeProjResScale<1024, 1, true, true, 128, bfloat16_t><<<n, nullptr, stream>>>(x, w, b, skip, scale, y, ws, rows, seq, sw, dir);
        else
            VaeFused::H3VaeProjResScale<1024, 1, true, true, 64, bfloat16_t><<<n, nullptr, stream>>>(x, w, b, skip, scale, y, ws, rows, seq, sw, dir);
        return;
    }
    if (option >= 16) {
        const int schedule = (option - 16) % 12;
        const int sw = schedule % 6 + 1, dir = schedule / 6;
        if (option < 28)
            VaeFused::H3VaeProjResScale<4096, 1, false, true, 128, float><<<n, nullptr, stream>>>(x, w, b, skip, scale, y, ws, rows, seq, sw, dir);
        else if (option < 40)
            VaeFused::H3VaeProjResScale<4096, 1, false, true, 64, float><<<n, nullptr, stream>>>(x, w, b, skip, scale, y, ws, rows, seq, sw, dir);
        else if (option < 52)
            VaeFused::H3VaeProjResScale<4096, 1, false, true, 128, bfloat16_t><<<n, nullptr, stream>>>(x, w, b, skip, scale, y, ws, rows, seq, sw, dir);
        else
            VaeFused::H3VaeProjResScale<4096, 1, false, true, 64, bfloat16_t><<<n, nullptr, stream>>>(x, w, b, skip, scale, y, ws, rows, seq, sw, dir);
        return;
    }
    if (option == 2)
        VaeFused::H3VaeProjResScale<1024, 3, true><<<n, nullptr, stream>>>(x, w, b, skip, scale, y, ws, rows, seq, 0, 0);
    else if (k == 1024)
        VaeFused::H3VaeProjResScale<1024><<<n, nullptr, stream>>>(x, w, b, skip, scale, y, ws, rows, seq, 0, 0);
    else if (option == 1)
        VaeFused::H3VaeProjResScale<4096, 1><<<n, nullptr, stream>>>(x, w, b, skip, scale, y, ws, rows, seq, 0, 0);
    else
        VaeFused::H3VaeProjResScale<4096><<<n, nullptr, stream>>>(x, w, b, skip, scale, y, ws, rows, seq, 0, 0);
}
