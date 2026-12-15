#define K_MAX_SHAPE_DIM 0
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/kernel/matmul_activation.hpp"
#include "tiling/platform/platform_ascendc.h"

namespace VaeW1 {
using namespace Catlass;
using namespace AscendC;
using B = bfloat16_t;
using Row = layout::RowMajor;
using A = Gemm::GemmType<B, Row>;
using W = Gemm::GemmType<B, layout::nZ>;
using Bias = Gemm::GemmType<float, layout::VectorLayout>;
constexpr uint32_t K = 1024, F = 4096;
template<uint32_t SW, uint32_t M, uint32_t N, uint32_t Direction = 0,
         bool Preload = false, class T = B>
__global__ __aicore__ void H3VaeW1SwiGLU(GM_ADDR x, GM_ADDR weight, GM_ADDR bias,
                                         GM_ADDR out, GM_ADDR ws, uint32_t rows, uint32_t sw, uint32_t dir) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    constexpr uint32_t Tile = M * N;
    constexpr uint32_t Slots = Preload ? 4 : 2;
    constexpr bool FP = std::is_same_v<T, float>;
    using Schedule = std::conditional_t<Preload, Gemm::Block::DynamicGemmIdentityBlockSwizzle,
                                        Gemm::Block::GemmIdentityBlockSwizzle<SW, Direction>>;
    using Legacy = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2PingpongBias<true>,
        GemmShape<M, N, 256>, GemmShape<M, N, 64>, A, W, A, Bias>;
    using Preloaded = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Preload<true>,
        GemmShape<M, N, 256>, GemmShape<M, N, 64>, A, W, Gemm::GemmType<T, Row>>;
    using Mmad = std::conditional_t<Preload, Preloaded, Legacy>;
    Arch::Resource<Arch::AtlasA2> res;
    Schedule sched(GemmCoord{rows, 2 * F, K}, MakeCoord(M, N));
    if constexpr (Preload) sched.SetSwizzleParams(sw, dir);
    const uint32_t count = sched.GetCoreLoops(), stride = GetBlockNum();
    GlobalTensor<T> scratch;
    scratch.SetGlobalBuffer((__gm__ T*)ws);
    if constexpr (g_coreType == AscendC::AIC) {
        Mmad mm(res);
        GlobalTensor<B> a, w;
        GlobalTensor<float> b;
        a.SetGlobalBuffer((__gm__ B*)x);
        w.SetGlobalBuffer((__gm__ B*)weight);
        b.SetGlobalBuffer((__gm__ float*)bias);
        Row la(rows, K), lc(M, N);
        auto lw = layout::nZ::MakeLayout<B>(K, 2 * F);
        uint32_t core = GetBlockIdx();
        for (uint32_t i = core, t = 0; i < count; i += stride, ++t) {
            auto coord = sched.GetBlockCoord(i);
            auto shape = sched.GetActualBlockShape(coord);
            uint32_t col = coord.n() * N;
            if (t >= Slots) CrossCoreWaitFlag(1);
            auto dst = scratch[(Slots * core + t % Slots) * Tile];
            auto lhs = a[coord.m() * M * K];
            auto rhs = w[lw.GetOffset(MatrixCoord{0, col})];
            if constexpr (Preload) {
                const bool more = i + stride < count;
                auto next = sched.GetBlockCoord(more ? i + stride : i);
                mm(lhs, la, rhs, lw, dst, lc, a[next.m() * M * K],
                   w[lw.GetOffset(MatrixCoord{0, next.n() * N})], shape,
                   sched.GetActualBlockShape(next), t == 0, more);
            } else {
                mm(lhs, la, rhs, lw, dst, lc, b[col], shape);
            }
            CrossCoreSetFlag<2, PIPE_FIX>(0);
        }
    } else {
        GlobalTensor<B> y;
        y.SetGlobalBuffer((__gm__ B*)out);
        constexpr uint32_t R = M / 2, H = N / 2, L = R * H;
        auto input = res.ubBuf.GetBufferByByte<B>(0);
        auto gate = res.ubBuf.GetBufferByByte<float>(4 * L);
        auto up = res.ubBuf.GetBufferByByte<float>(8 * L);
        auto tmp = res.ubBuf.GetBufferByByte<float>(12 * L);
        auto result = res.ubBuf.GetBufferByByte<B>(16 * L);
        auto shift = res.ubBuf.GetBufferByByte<float>(18 * L);
        GlobalTensor<float> b;
        b.SetGlobalBuffer((__gm__ float*)bias);
        uint32_t core = GetBlockIdx() / GetSubBlockNum(), sub = GetSubBlockIdx();
        for (uint32_t i = core, t = 0; i < count; i += stride, ++t) {
            auto coord = sched.GetBlockCoord(i);
            uint32_t row = coord.m() * M + sub * R;
            uint16_t valid = row >= rows ? 0 : (rows - row < R ? rows - row : R);
            auto src = scratch[(Slots * core + t % Slots) * Tile + sub * R * N];
            CrossCoreWaitFlag(0);
            if (valid) {
                if constexpr (Preload) DataCopy(shift, b[coord.n() * N], N);
                if constexpr (FP) {
                    DataCopyParams load{valid, H / 8, H / 8, 0};
                    DataCopy(gate, src, load);
                    DataCopy(up, src[H], load);
                } else {
                    DataCopyParams load{valid, H / 16, H / 16, 0};
                    DataCopy(input, src, load);
                    DataCopy(input[L], src[H], load);
                }
            }
            // Even an empty half of the last tile participates in the release.
            if (i + Slots * stride < count) CrossCoreSetFlag<2, PIPE_MTE2>(1);
            if (!valid) continue;
            uint32_t n = valid * H;
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            if constexpr (!FP) {
                Cast(gate, input, RoundMode::CAST_NONE, n);
                Cast(up, input[L], RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
            }
            if constexpr (Preload) {
                for (uint32_t c = 0; c < H; c += 64) {
                    BinaryRepeatParams repeat{1, 1, 1, H / 8, H / 8, 0};
                    Add(gate[c], gate[c], shift[c], 64, valid, repeat);
                    Add(up[c], up[c], shift[H + c], 64, valid, repeat);
                }
                // Preserve the BF16 boundary before SwiGLU.
                PipeBarrier<PIPE_V>();
                Cast(input, gate, RoundMode::CAST_RINT, n);
                Cast(input[L], up, RoundMode::CAST_RINT, n);
                PipeBarrier<PIPE_V>();
                Cast(gate, input, RoundMode::CAST_NONE, n);
                Cast(up, input[L], RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
            }
            Muls(tmp, gate, -1.f, n);
            PipeBarrier<PIPE_V>();
            Exp(tmp, tmp, n);
            PipeBarrier<PIPE_V>();
            Adds(tmp, tmp, 1.f, n);
            PipeBarrier<PIPE_V>();
            Div(gate, gate, tmp, n);
            PipeBarrier<PIPE_V>();
            Mul(gate, gate, up, n);
            PipeBarrier<PIPE_V>();
            Cast(result, gate, RoundMode::CAST_RINT, n);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(y[row * F + coord.n() * H], result,
                     DataCopyParams{valid, H / 16, 0, (F - H) / 16});
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
    }
    PipeBarrier<PIPE_ALL>();
}
} // namespace VaeW1

extern "C" int vae_aic() {
    return platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
}
using Ptr = uint8_t*;
extern "C" void vae_w1(int n, void* stream, Ptr x, Ptr w, Ptr bias, Ptr y, Ptr ws, int rows, int variant) {
    if (variant >= 16) {
        const int schedule = (variant - 16) % 12;
        const int sw = schedule % 6 + 1, dir = schedule / 6;
        if (variant < 28)
            VaeW1::H3VaeW1SwiGLU<1, 128, 256, 0, true, float><<<n, nullptr, stream>>>(x, w, bias, y, ws, rows, sw, dir);
        else if (variant < 40)
            VaeW1::H3VaeW1SwiGLU<1, 64, 256, 0, true, float><<<n, nullptr, stream>>>(x, w, bias, y, ws, rows, sw, dir);
        else if (variant < 52)
            VaeW1::H3VaeW1SwiGLU<1, 128, 256, 0, true, bfloat16_t><<<n, nullptr, stream>>>(x, w, bias, y, ws, rows, sw, dir);
        else
            VaeW1::H3VaeW1SwiGLU<1, 64, 256, 0, true, bfloat16_t><<<n, nullptr, stream>>>(x, w, bias, y, ws, rows, sw, dir);
        return;
    }
    if (variant == 4)
        VaeW1::H3VaeW1SwiGLU<1, 128, 256><<<n, nullptr, stream>>>(x, w, bias, y, ws, rows, 0, 0);
    else if (variant == 1)
        VaeW1::H3VaeW1SwiGLU<5, 128, 256><<<n, nullptr, stream>>>(x, w, bias, y, ws, rows, 0, 0);
    else if (variant == 3)
        VaeW1::H3VaeW1SwiGLU<4, 128, 256, 1><<<n, nullptr, stream>>>(x, w, bias, y, ws, rows, 0, 0);
    else if (variant == 2)
        VaeW1::H3VaeW1SwiGLU<3, 64, 256><<<n, nullptr, stream>>>(x, w, bias, y, ws, rows, 0, 0);
    else
        VaeW1::H3VaeW1SwiGLU<3, 128, 256><<<n, nullptr, stream>>>(x, w, bias, y, ws, rows, 0, 0);
}
