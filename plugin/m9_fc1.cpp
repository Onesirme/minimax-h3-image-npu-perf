#define K_MAX_SHAPE_DIM 0
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/kernel/matmul_activation.hpp"
#include "tiling/platform/platform_ascendc.h"
#include "acl/acl_rt.h"

using namespace Catlass;
using B = bfloat16_t;
constexpr uint32_t M0=128, N0=256, TileElems=M0*N0;
using Schedule = Gemm::Block::GemmIdentityBlockSwizzle<3,0>;
using Resource = Arch::Resource<Arch::AtlasA2>;

template<class LayoutB, uint32_t K=5376, uint32_t N=14336>
__global__ __aicore__ void fc1(GM_ADDR x, GM_ADDR w, GM_ADDR out, GM_ADDR ws, uint32_t m) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace AscendC;
    using Row = layout::RowMajor;
    using AType = Gemm::GemmType<B,Row>;
    using BType = Gemm::GemmType<B,LayoutB>;
    using Mmad = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>,
        GemmShape<M0,N0,256>, GemmShape<M0,N0,64>, AType,BType,AType>;
    Resource res;
    Schedule sched(GemmCoord{m,N,K},MakeCoord(M0,N0));
    uint32_t count=sched.GetCoreLoops(), stride=GetBlockNum();
    GlobalTensor<B> scratch;
    scratch.SetGlobalBuffer((__gm__ B*)ws);
    if constexpr (g_coreType == AscendC::AIC) {
        Mmad mm(res);
        GlobalTensor<B> a,b;
        a.SetGlobalBuffer((__gm__ B*)x);
        b.SetGlobalBuffer((__gm__ B*)w);
        Row la(m,K), lc(M0,N0);
        auto lb=LayoutB::template MakeLayout<B>(K,N);
        uint32_t core=GetBlockIdx();
        for(uint32_t i=core,t=0; i<count; i+=stride,++t) {
            auto coord=sched.GetBlockCoord(i);
            auto shape=sched.GetActualBlockShape(coord);
            auto off=lb.GetOffset(MatrixCoord{0,coord.n()*N0});
            // Each core owns two slots. Both AIVs release a slot after DMA.
            if(t>=2) CrossCoreWaitFlag(1);
            mm(a[(uint64_t)coord.m()*M0*K],la,b[off],lb,scratch[(2*core+t%2)*TileElems],lc,shape);
            CrossCoreSetFlag<2,PIPE_FIX>(0);
        }
    } else {
        GlobalTensor<B> y;
        y.SetGlobalBuffer((__gm__ B*)out);
        constexpr uint32_t R=M0/2, H=N0/2, L=R*H;
        auto input=res.ubBuf.GetBufferByByte<B>(0);
        auto gate=res.ubBuf.GetBufferByByte<float>(4*L);
        auto up=res.ubBuf.GetBufferByByte<float>(8*L);
        auto tmp=res.ubBuf.GetBufferByByte<float>(12*L);
        auto dst=res.ubBuf.GetBufferByByte<B>(16*L);
        uint32_t core=GetBlockIdx()/GetSubBlockNum(), sub=GetSubBlockIdx();
        for(uint32_t i=core,t=0; i<count; i+=stride,++t) {
            auto coord=sched.GetBlockCoord(i);
            auto src=scratch[(2*core+t%2)*TileElems+sub*R*N0];
            CrossCoreWaitFlag(0);
            DataCopy(input,src,DataCopyParams{R,H/16,H/16,0});
            DataCopy(input[L],src[H],DataCopyParams{R,H/16,H/16,0});
            if(i+2*stride<count) CrossCoreSetFlag<2,PIPE_MTE2>(1);
            PipeBarrier<PIPE_ALL>();
            Cast(gate,input,RoundMode::CAST_NONE,L);
            Cast(up,input[L],RoundMode::CAST_NONE,L);
            PipeBarrier<PIPE_V>();
            Muls(tmp,gate,-1.0f,L);
            PipeBarrier<PIPE_V>();
            Exp(tmp,tmp,L);
            PipeBarrier<PIPE_V>();
            Adds(tmp,tmp,1.0f,L);
            PipeBarrier<PIPE_V>();
            Div(gate,gate,tmp,L);
            PipeBarrier<PIPE_V>();
            Mul(gate,gate,up,L);
            PipeBarrier<PIPE_V>();
            Cast(dst,gate,RoundMode::CAST_RINT,L);
            PipeBarrier<PIPE_ALL>();
            DataCopy(y[((uint64_t)coord.m()*M0+sub*R)*(N/2)+coord.n()*H],dst,
                     DataCopyParams{R,H/16,0,(N/2-H)/16});
            PipeBarrier<PIPE_ALL>();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

template<uint32_t K, uint32_t N = 5376, uint32_t SW = 3, bool Preload = false>
__global__ __aicore__ void gemm_aic_nz(GM_ADDR x, GM_ADDR w, GM_ADDR out, uint32_t m, bool flip) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    using namespace AscendC;
    using Row = layout::RowMajor;
    using AType = Gemm::GemmType<B, Row>;
    using BType = Gemm::GemmType<B, layout::nZ>;
    using Policy = std::conditional_t<Preload, Gemm::MmadAtlasA2Preload<true>, Gemm::MmadAtlasA2Pingpong<true>>;
    using Mmad = Gemm::Block::BlockMmad<Policy,
        GemmShape<M0, N0, 256>, GemmShape<M0, N0, 64>, AType, BType, AType>;
    using Sched = Gemm::Block::GemmIdentityBlockSwizzle<SW, 0>;
    Resource res;
    Sched sched(GemmCoord{m, N, K}, MakeCoord(M0, N0));
    uint32_t count = sched.GetCoreLoops(), stride = GetBlockNum();
    Mmad mm(res);
    GlobalTensor<B> a, b, c;
    a.SetGlobalBuffer((__gm__ B*)x);
    b.SetGlobalBuffer((__gm__ B*)w);
    c.SetGlobalBuffer((__gm__ B*)out);
    Row la(m, K), lc(m, N);
    auto lb = layout::nZ::MakeLayout<B>(K, N);
    uint32_t core = GetBlockIdx();
    for (uint32_t i = core; i < count; i += stride) {
        auto coord = sched.GetBlockCoord(i);
        if constexpr (Preload) {
            if (flip) coord = GemmCoord{coord.m(), N / N0 - 1 - coord.n(), 0};
        }
        auto shape = sched.GetActualBlockShape(coord);
        auto off_b = lb.GetOffset(MatrixCoord{0, coord.n() * N0});
        auto tile_a = a[(int64_t)coord.m() * M0 * K];
        auto tile_c = c[(int64_t)coord.m() * M0 * N + coord.n() * N0];
        if constexpr (Preload) {
            // Prefetch the next tile owned by this core in the same N traversal.
            const bool more = i + stride < count;
            auto next = sched.GetBlockCoord(more ? i + stride : i);
            if (flip) next = GemmCoord{next.m(), N / N0 - 1 - next.n(), 0};
            auto next_b = lb.GetOffset(MatrixCoord{0, next.n() * N0});
            mm(tile_a, la, b[off_b], lb, tile_c, lc, a[(int64_t)next.m() * M0 * K],
               b[next_b], shape, sched.GetActualBlockShape(next), i == core, more);
        } else {
            mm(tile_a, la, b[off_b], lb, tile_c, lc, shape);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// 1-pass AIV online Winograd weight presum on exact lossless nZ quadrants [b0, b1, b2, b3] -> [b10, b31, s3, s3b2]
__global__ __aicore__ void fc1_bpre_wino(GM_ADDR w_quads, GM_ADDR ws_b) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace AscendC;
    Resource res;
    constexpr uint64_t QELEMS = 2688ULL * 7168ULL;
    constexpr uint32_t CH = 4096;
    GlobalTensor<B> g0, g1, g2, g3, d0, d1, d2, d3;
    g0.SetGlobalBuffer((__gm__ B*)w_quads);
    g1.SetGlobalBuffer((__gm__ B*)w_quads + QELEMS);
    g2.SetGlobalBuffer((__gm__ B*)w_quads + 2 * QELEMS);
    g3.SetGlobalBuffer((__gm__ B*)w_quads + 3 * QELEMS);
    d0.SetGlobalBuffer((__gm__ B*)ws_b);
    d1.SetGlobalBuffer((__gm__ B*)ws_b + QELEMS);
    d2.SetGlobalBuffer((__gm__ B*)ws_b + 2 * QELEMS);
    d3.SetGlobalBuffer((__gm__ B*)ws_b + 3 * QELEMS);
    auto u0 = res.ubBuf.GetBufferByByte<B>(0);
    auto u1 = res.ubBuf.GetBufferByByte<B>(8192);
    auto u2 = res.ubBuf.GetBufferByByte<B>(16384);
    auto u3 = res.ubBuf.GetBufferByByte<B>(24576);
    auto f0 = res.ubBuf.GetBufferByByte<float>(32768);
    auto f1 = res.ubBuf.GetBufferByByte<float>(49152);
    auto f2 = res.ubBuf.GetBufferByByte<float>(65536);
    auto f3 = res.ubBuf.GetBufferByByte<float>(81920);
    auto ft = res.ubBuf.GetBufferByByte<float>(98304);
    auto o0 = res.ubBuf.GetBufferByByte<B>(114688);
    auto o1 = res.ubBuf.GetBufferByByte<B>(122880);
    auto o2 = res.ubBuf.GetBufferByByte<B>(131072);
    auto o3 = res.ubBuf.GetBufferByByte<B>(139264);
    uint64_t blk = GetBlockIdx(), nblk = GetBlockNum();
    uint64_t tiles = (QELEMS + CH - 1) / CH;
    for (uint64_t t = blk; t < tiles; t += nblk) {
        uint64_t off = t * CH;
        uint32_t cnt = (off + CH <= QELEMS) ? CH : uint32_t(QELEMS - off);
        DataCopy(u0, g0[off], cnt); DataCopy(u1, g1[off], cnt);
        DataCopy(u2, g2[off], cnt); DataCopy(u3, g3[off], cnt);
        SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
        Cast(f0, u0, RoundMode::CAST_NONE, cnt); Cast(f1, u1, RoundMode::CAST_NONE, cnt);
        Cast(f2, u2, RoundMode::CAST_NONE, cnt); Cast(f3, u3, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();
        Sub(ft, f1, f0, cnt);
        Sub(f3, f3, f1, cnt);
        PipeBarrier<PIPE_V>();
        Cast(o0, ft, RoundMode::CAST_RINT, cnt);
        Cast(o1, f3, RoundMode::CAST_RINT, cnt);
        Add(f0, f3, f0, cnt);
        PipeBarrier<PIPE_V>();
        Cast(o2, f0, RoundMode::CAST_RINT, cnt);
        Sub(f0, f0, f2, cnt);
        PipeBarrier<PIPE_V>();
        Cast(o3, f0, RoundMode::CAST_RINT, cnt);
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(d0[off], o0, cnt); DataCopy(d1[off], o1, cnt);
        DataCopy(d2[off], o2, cnt); DataCopy(d3[off], o3, cnt);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
    PipeBarrier<PIPE_ALL>();
}

// Per-image double-buffered ping-pong Winograd activation presum (zero beyond src_row + total)
// ws_a layout: 4 contiguous planes of [cap_hm, 2688] BF16 -> s1, s2, a02, a1s2
__global__ __aicore__ void fc1_apre_wino_span(
    GM_ADDR a_addr, GM_ADDR ws_a, uint32_t cap_hm, uint32_t src_row, uint32_t dst_row, uint32_t hm,
    uint32_t row_begin, uint32_t row_count, uint32_t total) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace AscendC;
    Resource res;
    constexpr uint32_t HK = 2688, FULL_K = 5376, STRIDE_B = 5376, STRIDE_F = 10752;
    uint64_t plane = (uint64_t)cap_hm * HK;
    GlobalTensor<B> ga, ds1, ds2, da02, da1s2;
    ga.SetGlobalBuffer((__gm__ B*)a_addr);
    ds1.SetGlobalBuffer((__gm__ B*)ws_a);
    ds2.SetGlobalBuffer((__gm__ B*)ws_a + plane);
    da02.SetGlobalBuffer((__gm__ B*)ws_a + 2 * plane);
    da1s2.SetGlobalBuffer((__gm__ B*)ws_a + 3 * plane);

    auto f0 = res.ubBuf.GetBufferByByte<float>(86016);
    auto f1 = res.ubBuf.GetBufferByByte<float>(86016 + STRIDE_F);
    auto f2 = res.ubBuf.GetBufferByByte<float>(86016 + 2 * STRIDE_F);
    auto f3 = res.ubBuf.GetBufferByByte<float>(86016 + 3 * STRIDE_F);
    auto ft = res.ubBuf.GetBufferByByte<float>(86016 + 4 * STRIDE_F);

    uint32_t blk = GetBlockIdx(), nblk = GetBlockNum();
    // Advance both origins together. Keep the original top-to-bottom stride.
    const uint32_t end = src_row + total;
    src_row += row_begin;
    dst_row += row_begin;
    uint32_t n_iters = row_count > blk ? (row_count - 1 - blk) / nblk + 1 : 0;
    if (n_iters == 0) return;

    SetFlag<HardEvent::MTE3_V>(0); SetFlag<HardEvent::MTE3_V>(1);
    SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);

    {
        uint64_t top = (uint64_t)src_row + blk, bot = top + hm;
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(res.ubBuf.GetBufferByByte<B>(0), ga[top * FULL_K], HK);
        DataCopy(res.ubBuf.GetBufferByByte<B>(STRIDE_B), ga[top * FULL_K + HK], HK);
        if (bot < end) {
            DataCopy(res.ubBuf.GetBufferByByte<B>(2 * STRIDE_B), ga[bot * FULL_K], HK);
            DataCopy(res.ubBuf.GetBufferByByte<B>(3 * STRIDE_B), ga[bot * FULL_K + HK], HK);
        }
        SetFlag<HardEvent::MTE2_V>(0);
    }

    for (uint32_t it = 0; it < n_iters; ++it) {
        uint32_t sl = it & 1U, nx = sl ^ 1U;
        uint32_t lr = blk + it * nblk;

        if (it + 1 < n_iters) {
            uint32_t lrn = blk + (it + 1) * nblk;
            uint64_t top = (uint64_t)src_row + lrn, bot = top + hm;
            uint32_t base = nx * (4 * STRIDE_B);
            WaitFlag<HardEvent::V_MTE2>(nx);
            DataCopy(res.ubBuf.GetBufferByByte<B>(base), ga[top * FULL_K], HK);
            DataCopy(res.ubBuf.GetBufferByByte<B>(base + STRIDE_B), ga[top * FULL_K + HK], HK);
            if (bot < end) {
                DataCopy(res.ubBuf.GetBufferByByte<B>(base + 2 * STRIDE_B), ga[bot * FULL_K], HK);
                DataCopy(res.ubBuf.GetBufferByByte<B>(base + 3 * STRIDE_B), ga[bot * FULL_K + HK], HK);
            }
            SetFlag<HardEvent::MTE2_V>(nx);
        }

        WaitFlag<HardEvent::MTE2_V>(sl);
        uint32_t ib = sl * (4 * STRIDE_B);
        Cast(f0, res.ubBuf.GetBufferByByte<B>(ib), RoundMode::CAST_NONE, HK);
        Cast(f1, res.ubBuf.GetBufferByByte<B>(ib + STRIDE_B), RoundMode::CAST_NONE, HK);
        if (src_row + lr + hm < end) {
            Cast(f2, res.ubBuf.GetBufferByByte<B>(ib + 2 * STRIDE_B), RoundMode::CAST_NONE, HK);
            Cast(f3, res.ubBuf.GetBufferByByte<B>(ib + 3 * STRIDE_B), RoundMode::CAST_NONE, HK);
        } else {
            Duplicate(f2, 0.0f, HK);
            Duplicate(f3, 0.0f, HK);
        }
        SetFlag<HardEvent::V_MTE2>(sl);
        PipeBarrier<PIPE_V>();

        Add(ft, f2, f3, HK);
        Sub(f2, f0, f2, HK);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(sl);
        uint32_t ob = 43008 + sl * (4 * STRIDE_B);
        auto o0 = res.ubBuf.GetBufferByByte<B>(ob);
        auto o1 = res.ubBuf.GetBufferByByte<B>(ob + STRIDE_B);
        auto o2 = res.ubBuf.GetBufferByByte<B>(ob + 2 * STRIDE_B);
        auto o3 = res.ubBuf.GetBufferByByte<B>(ob + 3 * STRIDE_B);
        Cast(o0, ft, RoundMode::CAST_RINT, HK);
        Cast(o2, f2, RoundMode::CAST_RINT, HK);
        Sub(ft, ft, f0, HK);
        PipeBarrier<PIPE_V>();
        Cast(o1, ft, RoundMode::CAST_RINT, HK);
        Sub(f1, f1, ft, HK);
        PipeBarrier<PIPE_V>();
        Cast(o3, f1, RoundMode::CAST_RINT, HK);
        SetFlag<HardEvent::V_MTE3>(sl);
        WaitFlag<HardEvent::V_MTE3>(sl);
        uint64_t doff = ((uint64_t)dst_row + lr) * HK;
        DataCopy(ds1[doff], o0, HK);
        DataCopy(ds2[doff], o1, HK);
        DataCopy(da02[doff], o2, HK);
        DataCopy(da1s2[doff], o3, HK);
        SetFlag<HardEvent::MTE3_V>(sl);
    }
    WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
    WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1);
    PipeBarrier<PIPE_ALL>();
}

// Variable-Span SwiGLU-Fused N-Band L2-Pinned 2-Accumulator MIX_AIC_1_2 Strassen-Winograd FC1!
template<uint32_t NBANDS, uint32_t SW, bool FuseApre = false>
__global__ __aicore__ void strassen_fc1_swiglu_spans(
    GM_ADDR a_raw, GM_ADDR ws_a, GM_ADDR w_quads, GM_ADDR ws_b,
    GM_ADDR y_out, GM_ADDR ws, GM_ADDR c_save_gm, GM_ADDR ws_a_fc2,
    uint32_t cap_hm, uint32_t s0, uint32_t hm0, uint32_t s1, uint32_t hm1, uint32_t s2, uint32_t hm2, uint32_t n0, uint32_t n1, uint32_t n2) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace AscendC;
    using Row = layout::RowMajor;
    using AType = Gemm::GemmType<B, Row>;
    using BType = Gemm::GemmType<B, layout::nZ>;
    using Policy = std::conditional_t<FuseApre, Gemm::MmadAtlasA2Preload<true>,
                                      Gemm::MmadAtlasA2Pingpong<true>>;
    using Mmad = Gemm::Block::BlockMmad<Policy,
        GemmShape<M0, N0, 256>, GemmShape<M0, N0, 64>, AType, BType, AType>;
    using Sched = Gemm::Block::GemmIdentityBlockSwizzle<SW, 0>;

    constexpr uint32_t HK = 2688, HN = 7168, FULL_K = 5376;
    constexpr uint64_t QELEMS = 2688ULL * 7168ULL;
    constexpr uint32_t N_TILES_TOT = HN / N0;
    constexpr uint32_t N_TILES_BAND = (N_TILES_TOT + NBANDS - 1) / NBANDS;
    uint32_t total_hm = hm0 + hm1 + hm2;
    if (total_hm == 0) return;
    // Round only the scheduler grid. Activation planes remain compact.
    const uint32_t grid0 = (hm0 + M0 - 1) / M0 * M0;
    const uint32_t grid1 = (hm1 + M0 - 1) / M0 * M0;
    const uint32_t grid_m = grid0 + grid1 + (hm2 + M0 - 1) / M0 * M0;

    Resource res;
    GlobalTensor<B> scratch;
    scratch.SetGlobalBuffer((__gm__ B*)ws);
    uint32_t stride = GetBlockNum();
    uint32_t core = (g_coreType == AscendC::AIC) ? GetBlockIdx() : (GetBlockIdx() / GetSubBlockNum());

    uint64_t total_steps = 0;
    for (uint32_t nb = 0; nb < NBANDS; ++nb) {
        uint32_t nt0 = nb * N_TILES_BAND;
        if (nt0 >= N_TILES_TOT) break;
        uint32_t col0 = nt0 * N0;
        uint32_t band_n = min(HN - col0, N_TILES_BAND * N0);
        Sched sched(GemmCoord{grid_m, band_n, HK}, MakeCoord(M0, N0));
        uint32_t cnt = sched.GetCoreLoops();
        for (uint32_t i = core; i < cnt; i += stride) total_steps += 7;
    }

    if constexpr (g_coreType == AscendC::AIC) {
        Mmad mm(res);
        uint64_t plane = (uint64_t)cap_hm * HK;
        GlobalTensor<B> ga, gs1, gs2, ga02, ga1s2;
        GlobalTensor<B> gb0, gb2, gb3, gb10, gb31, gs3, gs3b2;
        ga.SetGlobalBuffer((__gm__ B*)a_raw);
        gs1.SetGlobalBuffer((__gm__ B*)ws_a);
        gs2.SetGlobalBuffer((__gm__ B*)ws_a + plane);
        ga02.SetGlobalBuffer((__gm__ B*)ws_a + 2 * plane);
        ga1s2.SetGlobalBuffer((__gm__ B*)ws_a + 3 * plane);
        gb0.SetGlobalBuffer((__gm__ B*)w_quads);
        gb2.SetGlobalBuffer((__gm__ B*)w_quads + 2 * QELEMS);
        gb3.SetGlobalBuffer((__gm__ B*)w_quads + 3 * QELEMS);
        gb10.SetGlobalBuffer((__gm__ B*)ws_b);
        gb31.SetGlobalBuffer((__gm__ B*)ws_b + QELEMS);
        gs3.SetGlobalBuffer((__gm__ B*)ws_b + 2 * QELEMS);
        gs3b2.SetGlobalBuffer((__gm__ B*)ws_b + 3 * QELEMS);

        Row la_raw(M0, HK, FULL_K);
        Row la_pre(total_hm, HK);
        Row lc(M0, N0);
        auto lb = layout::nZ::MakeLayout<B>(HK, HN);
        uint64_t step = 0;
        bool first = true;

        for (uint32_t nb = 0; nb < NBANDS; ++nb) {
            uint32_t nt0 = nb * N_TILES_BAND;
            if (nt0 >= N_TILES_TOT) break;
            uint32_t col0 = nt0 * N0;
            uint32_t band_n = min(HN - col0, N_TILES_BAND * N0);
            Sched sched(GemmCoord{grid_m, band_n, HK}, MakeCoord(M0, N0));
            uint32_t cnt = sched.GetCoreLoops();
            for (uint32_t i = core; i < cnt; i += stride) {
                auto coord = sched.GetBlockCoord(i);
                auto shape = sched.GetActualBlockShape(coord);
                uint32_t tile_row = coord.m() * M0;
                uint32_t r_global = tile_row < grid0 ? tile_row :
                    (tile_row < grid0 + grid1 ? hm0 + (tile_row - grid0) :
                     hm0 + hm1 + (tile_row - grid0 - grid1));
                uint32_t img_start, img_hm, r_local;
                if (r_global < hm0) { img_start = s0; img_hm = hm0; r_local = r_global; }
                else if (r_global < hm0 + hm1) { img_start = s1; img_hm = hm1; r_local = r_global - hm0; }
                else { img_start = s2; img_hm = hm2; r_local = r_global - hm0 - hm1; }
                uint32_t img_n = r_global < hm0 ? n0 : (r_global < hm0 + hm1 ? n1 : n2);
                uint32_t top_m = min(M0, img_hm - r_local);
                uint32_t bot_m = img_n > img_hm + r_local ? min(M0, img_n - img_hm - r_local) : 0;
                shape = GemmCoord{top_m, shape.n(), HK};
                uint64_t raw_top = ((uint64_t)img_start + r_local) * FULL_K;
                uint64_t raw_bot = raw_top + (uint64_t)img_hm * FULL_K;
                uint64_t pre_off = (uint64_t)r_global * HK;
                auto off_b = lb.GetOffset(MatrixCoord{0, col0 + coord.n() * N0});

                if constexpr (FuseApre) {
                    // Preload uses the current A stride for both tiles. Restart
                    // at each transition between raw (5376) and compact (2688) rows.
                    #define EMIT_S(A, LA, B_TILE, NEXT_A, NEXT_B, NEXT_SHAPE, MORE) do { \
                        if (step >= 2) CrossCoreWaitFlag(1); \
                        mm(A, LA, B_TILE, lb, scratch[(2 * core + (step & 1)) * TileElems], lc, \
                           NEXT_A, NEXT_B, shape, NEXT_SHAPE, first, MORE); \
                        first = !(MORE); \
                        CrossCoreSetFlag<2, PIPE_FIX>(0); \
                        ++step; \
                    } while(0)
                    EMIT_S(ga[raw_top], la_raw, gb0[off_b], ga[raw_top + HK], gb2[off_b], shape, true);
                    EMIT_S(ga[raw_top + HK], la_raw, gb2[off_b], gs2[pre_off], gs3[off_b], shape, false);
                    EMIT_S(gs2[pre_off], la_pre, gs3[off_b], gs1[pre_off], gb10[off_b], shape, true);
                    EMIT_S(gs1[pre_off], la_pre, gb10[off_b], ga1s2[pre_off], gb3[off_b], shape, true);
                    EMIT_S(ga1s2[pre_off], la_pre, gb3[off_b], ga02[pre_off], gb31[off_b], shape, true);
                    EMIT_S(ga02[pre_off], la_pre, gb31[off_b], gs1[pre_off], gs3b2[off_b], shape, !bot_m);
                    if (bot_m) {
                        shape = GemmCoord{bot_m, shape.n(), HK};
                        // M7 and the next M1 both use the raw input stride.
                        const bool more = i + stride < cnt;
                        auto next = sched.GetBlockCoord(more ? i + stride : i);
                        uint32_t row = next.m() * M0;
                        uint32_t start = row < grid0 ? s0 : (row < grid0 + grid1 ? s1 : s2);
                        uint32_t hm = row < grid0 ? hm0 : (row < grid0 + grid1 ? hm1 : hm2);
                        uint32_t local = row < grid0 ? row :
                            (row < grid0 + grid1 ? row - grid0 : row - grid0 - grid1);
                        uint64_t next_a = (uint64_t)(start + local) * FULL_K;
                        auto next_b = lb.GetOffset(MatrixCoord{0, col0 + next.n() * N0});
                        GemmCoord next_shape{min(M0, hm - local), N0, HK};
                        EMIT_S(ga[raw_bot + HK], la_raw, gs3b2[off_b], ga[next_a], gb0[next_b], next_shape, more);
                    } else {
                        EMIT_S(gs1[pre_off], la_pre, gs3b2[off_b], gs1[pre_off], gs3b2[off_b], shape, false);
                    }
                    #undef EMIT_S
                } else {
                    #define EMIT_S(A_src, a_off, la, B_src) do { \
                        if (step >= 2) CrossCoreWaitFlag(1); \
                        mm((A_src)[(a_off)], (la), (B_src)[off_b], lb, scratch[(2 * core + (step & 1)) * TileElems], lc, shape); \
                        CrossCoreSetFlag<2, PIPE_FIX>(0); \
                        ++step; \
                    } while(0)
                    EMIT_S(ga, raw_top, la_raw, gb0);
                    EMIT_S(ga, raw_top + HK, la_raw, gb2);
                    EMIT_S(gs2, pre_off, la_pre, gs3);
                    EMIT_S(gs1, pre_off, la_pre, gb10);
                    EMIT_S(ga1s2, pre_off, la_pre, gb3);
                    EMIT_S(ga02, pre_off, la_pre, gb31);
                    if (bot_m) {
                        shape = GemmCoord{bot_m, shape.n(), HK};
                        EMIT_S(ga, raw_bot + HK, la_raw, gs3b2);
                    } else {
                        // For a fully virtual lower tile, its s1 plane is zero.
                        EMIT_S(gs1, pre_off, la_pre, gs3b2);
                    }
                    #undef EMIT_S
                }
            }
        }
    } else {
        constexpr uint32_t R = M0 / 2, RH = R / 2, L = R * N0, LH = RH * N0, LQ = L / 4;
        auto acc0 = res.ubBuf.GetBufferByByte<float>(0);
        auto acc1 = res.ubBuf.GetBufferByByte<float>(65536);
        auto recv = res.ubBuf.GetBufferByByte<B>(131072);
        auto tmpf = res.ubBuf.GetBufferByByte<float>(163840);
        auto c0_b = res.ubBuf.GetBufferByByte<B>(163840);
        auto q_tmp = res.ubBuf.GetBufferByByte<float>(163840);
        auto q_gate = res.ubBuf.GetBufferByByte<float>(180224);

        GlobalTensor<B> gy, gsave;
        gy.SetGlobalBuffer((__gm__ B*)y_out);
        gsave.SetGlobalBuffer((__gm__ B*)c_save_gm);
        uint32_t sub = GetSubBlockIdx();
        uint64_t save_off = (uint64_t)(core * 2 + sub) * L;
        uint64_t step = 0;
        DataCopyParams st_cfg{uint16_t(R), uint16_t(N0 / 16), 0, uint16_t((HN - N0) / 16)};

        for (uint32_t nb = 0; nb < NBANDS; ++nb) {
            uint32_t nt0 = nb * N_TILES_BAND;
            if (nt0 >= N_TILES_TOT) break;
            uint32_t col0 = nt0 * N0;
            uint32_t band_n = min(HN - col0, N_TILES_BAND * N0);
            Sched sched(GemmCoord{grid_m, band_n, HK}, MakeCoord(M0, N0));
            uint32_t cnt = sched.GetCoreLoops();
            for (uint32_t i = core; i < cnt; i += stride) {
                auto coord = sched.GetBlockCoord(i);
                uint32_t tile_row = coord.m() * M0;
                uint32_t r_global = tile_row < grid0 ? tile_row :
                    (tile_row < grid0 + grid1 ? hm0 + (tile_row - grid0) :
                     hm0 + hm1 + (tile_row - grid0 - grid1));
                uint32_t img_start, img_hm, r_local;
                if (r_global < hm0) { img_start = s0; img_hm = hm0; r_local = r_global; }
                else if (r_global < hm0 + hm1) { img_start = s1; img_hm = hm1; r_local = r_global - hm0; }
                else { img_start = s2; img_hm = hm2; r_local = r_global - hm0 - hm1; }
                uint32_t img_n = r_global < hm0 ? n0 : (r_global < hm0 + hm1 ? n1 : n2);
                uint32_t r = r_local + sub * R;
                uint32_t nt = r < img_hm ? min(R, img_hm - r) : 0;
                uint32_t nb_real = r + img_hm < img_n ? min(R, img_n - img_hm - r) : 0;
                uint64_t top_row = (uint64_t)img_start + r_local + sub * R;
                uint64_t bot_row = top_row + img_hm;
                uint32_t col = col0 + coord.n() * N0;

                #define LOAD_S() do { \
                    auto src = scratch[(2 * core + (step & 1)) * TileElems + sub * L]; \
                    CrossCoreWaitFlag(0); \
                    DataCopy(recv, src, L); \
                    SetFlag<HardEvent::MTE2_V>(0); \
                    if (step + 2 < total_steps) CrossCoreSetFlag<2, PIPE_MTE2>(1); \
                    WaitFlag<HardEvent::MTE2_V>(0); \
                    ++step; \
                } while(0)

                LOAD_S();
                Cast(acc0, recv, RoundMode::CAST_NONE, L);
                SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);

                LOAD_S();
                for (int h = 0; h < 2; ++h) {
                    Cast(tmpf, recv[h * LH], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                    Add(tmpf, acc0[h * LH], tmpf, LH); PipeBarrier<PIPE_V>();
                    Cast(recv[h * LH], tmpf, RoundMode::CAST_RINT, LH); PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(gsave[save_off], recv, L);
                SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);

                LOAD_S();
                for (int h = 0; h < 2; ++h) {
                    Cast(tmpf, recv[h * LH], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                    Add(acc0[h * LH], acc0[h * LH], tmpf, LH); PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);

                LOAD_S();
                for (int h = 0; h < 2; ++h) {
                    Cast(tmpf, recv[h * LH], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                    Add(acc1[h * LH], acc0[h * LH], tmpf, LH); PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);

                LOAD_S();
                for (int h = 0; h < 2; ++h) {
                    Cast(tmpf, recv[h * LH], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                    Add(tmpf, acc1[h * LH], tmpf, LH); PipeBarrier<PIPE_V>();
                    Cast(recv[h * LH], tmpf, RoundMode::CAST_RINT, LH); PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                for (int q = 0; q < 4; ++q) {
                    DataCopy(c0_b, gsave[save_off + q * LQ], LQ);
                    SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                    Cast(q_gate, c0_b, RoundMode::CAST_NONE, LQ); PipeBarrier<PIPE_V>();
                    Muls(q_tmp, q_gate, -1.0f, LQ); PipeBarrier<PIPE_V>();
                    Exp(q_tmp, q_tmp, LQ); PipeBarrier<PIPE_V>();
                    Adds(q_tmp, q_tmp, 1.0f, LQ); PipeBarrier<PIPE_V>();
                    Div(q_gate, q_gate, q_tmp, LQ); PipeBarrier<PIPE_V>();
                    Cast(q_tmp, recv[q * LQ], RoundMode::CAST_NONE, LQ); PipeBarrier<PIPE_V>();
                    Mul(q_gate, q_gate, q_tmp, LQ); PipeBarrier<PIPE_V>();
                    Cast(recv[q * LQ], q_gate, RoundMode::CAST_RINT, LQ);
                    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                }
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                st_cfg.blockCount = nt;
                if (nt) DataCopy(gy[top_row * HN + col], recv, st_cfg);
                SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);

                if constexpr (FuseApre) {
                    static_assert(NBANDS == 2 && N_TILES_BAND * N0 == HN / 2);
                    // Keep the rounded top in recv. Compact the bottom up projection
                    // into the consumed half of acc1 so both outputs fit in 192 KiB.
                    auto up = res.ubBuf.GetBufferByByte<B>(65536);
                    auto src = scratch[(2 * core + (step & 1)) * TileElems + sub * L];
                    CrossCoreWaitFlag(0);
                    for (uint32_t q = 0; q < L; q += LQ) {
                        DataCopy(c0_b, src[q], LQ);
                        SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                        Cast(q_gate, c0_b, RoundMode::CAST_NONE, LQ); PipeBarrier<PIPE_V>();
                        Add(acc0[q], acc0[q], q_gate, LQ);
                        Add(q_gate, acc1[q], q_gate, LQ); PipeBarrier<PIPE_V>();
                        Cast(up[q], q_gate, RoundMode::CAST_RINT, LQ); PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                    }
                    if (step + 2 < total_steps) CrossCoreSetFlag<2, PIPE_MTE2>(1);
                    ++step;
                    CrossCoreWaitFlag(0);
                    DataCopy(c0_b, scratch[(2 * core + (step & 1)) * TileElems + sub * L], L);
                    SetFlag<HardEvent::MTE2_V>(0);
                    if (step + 2 < total_steps) CrossCoreSetFlag<2, PIPE_MTE2>(1);
                    WaitFlag<HardEvent::MTE2_V>(0);
                    ++step;

                    auto tmp = acc1[LH];
                    auto u = acc1[LH + LQ];
                    for (uint32_t q = 0; q < L; q += LQ) {
                        auto gate = acc0[q];
                        Cast(tmp, c0_b[q], RoundMode::CAST_NONE, LQ); PipeBarrier<PIPE_V>();
                        Sub(gate, gate, tmp, LQ); PipeBarrier<PIPE_V>();
                        Cast(u, up[q], RoundMode::CAST_NONE, LQ);
                        Muls(tmp, gate, -1.0f, LQ); PipeBarrier<PIPE_V>();
                        Exp(tmp, tmp, LQ); PipeBarrier<PIPE_V>();
                        Adds(tmp, tmp, 1.0f, LQ); PipeBarrier<PIPE_V>();
                        Div(gate, gate, tmp, LQ); PipeBarrier<PIPE_V>();
                        Mul(gate, gate, u, LQ); PipeBarrier<PIPE_V>();
                        Cast(c0_b[q], gate, RoundMode::CAST_RINT, LQ); PipeBarrier<PIPE_V>();
                    }
                    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                    st_cfg.blockCount = nb_real;
                    if (nb_real) DataCopy(gy[bot_row * HN + col], c0_b, st_cfg);
                    SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);

                    if (!nt) continue;
                    if (nb_real < nt) {
                        PipeBarrier<PIPE_ALL>();
                        Duplicate(c0_b[nb_real * N0].ReinterpretCast<half>(), half(0), (nt - nb_real) * N0);
                        PipeBarrier<PIPE_V>();
                    }
                    constexpr uint32_t K2 = HN / 2;
                    uint64_t plane = (uint64_t)total_hm * K2;
                    uint64_t dst = (uint64_t)(r_global + sub * R) * K2 + coord.n() * N0;
                    GlobalTensor<B> out;
                    out.SetGlobalBuffer((__gm__ B*)ws_a_fc2);
                    DataCopyParams store{uint16_t(nt), N0 / 16, 0, (K2 - N0) / 16};
                    if (nb == 0) {
                        Cast(acc0, recv, RoundMode::CAST_NONE, L);
                        Cast(acc1, c0_b, RoundMode::CAST_NONE, L); PipeBarrier<PIPE_V>();
                        Sub(acc0, acc0, acc1, L); PipeBarrier<PIPE_V>();
                        Cast(recv, acc0, RoundMode::CAST_RINT, L);
                        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                        DataCopy(out[2 * plane + dst], recv, store);
                    } else {
                        // Equal-width bands have identical swizzle, core stride and sub.
                        // Each AIV completed its own band's stores before these reads.
                        auto left0 = res.ubBuf.GetBufferByByte<B>(0);
                        auto left2 = res.ubBuf.GetBufferByByte<B>(32768);
                        DataCopyParams load{uint16_t(nt), N0 / 16, (HN - N0) / 16, 0};
                        SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                        DataCopy(left0, gy[top_row * HN + col - K2], load);
                        load.blockCount = nb_real;
                        if (nb_real) DataCopy(left2, gy[bot_row * HN + col - K2], load);
                        SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                        if (nb_real < nt) {
                            Duplicate(left2[nb_real * N0].ReinterpretCast<half>(), half(0), (nt - nb_real) * N0);
                            PipeBarrier<PIPE_V>();
                        }
                        // Only the stores round s1 and s2. Their consumers use FP32.
                        for (uint32_t h = 0; h < L; h += LH) {
                            Cast(acc1, left2[h], RoundMode::CAST_NONE, LH);
                            Cast(tmp, c0_b[h], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                            Add(acc1, acc1, tmp, LH); PipeBarrier<PIPE_V>();
                            Cast(left2[h], acc1, RoundMode::CAST_RINT, LH);
                            Cast(tmp, left0[h], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                            Sub(acc1, acc1, tmp, LH); PipeBarrier<PIPE_V>();
                            Cast(left0[h], acc1, RoundMode::CAST_RINT, LH);
                            Cast(tmp, recv[h], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                            Sub(tmp, tmp, acc1, LH); PipeBarrier<PIPE_V>();
                            Cast(recv[h], tmp, RoundMode::CAST_RINT, LH); PipeBarrier<PIPE_V>();
                        }
                        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                        DataCopy(out[dst], left2, store);
                        DataCopy(out[plane + dst], left0, store);
                        DataCopy(out[3 * plane + dst], recv, store);
                    }
                    SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
                    SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
                    continue;
                }
                LOAD_S();
                for (int h = 0; h < 2; ++h) {
                    Cast(tmpf, recv[h * LH], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                    Add(acc0[h * LH], acc0[h * LH], tmpf, LH);
                    Add(tmpf, acc1[h * LH], tmpf, LH);
                    PipeBarrier<PIPE_V>();
                    Cast(recv[h * LH], tmpf, RoundMode::CAST_RINT, LH); PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(gsave[save_off], recv, L);
                SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);

                LOAD_S();
                for (int h = 0; h < 2; ++h) {
                    Cast(tmpf, recv[h * LH], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                    Sub(acc0[h * LH], acc0[h * LH], tmpf, LH); PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                DataCopy(recv, gsave[save_off], L);
                SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                for (int h = 0; h < 2; ++h) {
                    auto g_h = acc0[h * LH];
                    auto u_h = acc1[h * LH];
                    Cast(u_h, recv[h * LH], RoundMode::CAST_NONE, LH);
                    Muls(tmpf, g_h, -1.0f, LH); PipeBarrier<PIPE_V>();
                    Exp(tmpf, tmpf, LH); PipeBarrier<PIPE_V>();
                    Adds(tmpf, tmpf, 1.0f, LH); PipeBarrier<PIPE_V>();
                    Div(g_h, g_h, tmpf, LH); PipeBarrier<PIPE_V>();
                    Mul(g_h, g_h, u_h, LH); PipeBarrier<PIPE_V>();
                    Cast(recv[h * LH], g_h, RoundMode::CAST_RINT, LH); PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                st_cfg.blockCount = nb_real;
                if (nb_real) DataCopy(gy[bot_row * HN + col], recv, st_cfg);
                SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
                #undef LOAD_S
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Exact SwiGLU-fused FC1 directly on 4 lossless nZ quadrants [b0, b1, b2, b3] for arbitrary m_rows >= 1
// Handles tail rows (~144/img) and warmup (M=6176) with ZERO weight unpacking!
__global__ __aicore__ void fc1_tail_swiglu_nz(
    GM_ADDR x_addr, GM_ADDR w_quads, GM_ADDR y_out, GM_ADDR ws, uint32_t m_rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace AscendC;
    using Row = layout::RowMajor;
    using AType = Gemm::GemmType<B, Row>;
    using BType = Gemm::GemmType<B, layout::nZ>;
    using Mmad = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>,
        GemmShape<M0, N0, 256>, GemmShape<M0, N0, 64>, AType, BType, AType>;
    using Sched = Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    constexpr uint32_t HK = 2688, HN = 7168, FULL_K = 5376;
    constexpr uint64_t QELEMS = 2688ULL * 7168ULL;
    if (m_rows == 0) return;

    Resource res;
    Sched sched(GemmCoord{m_rows, HN, HK}, MakeCoord(M0, N0));
    uint32_t count = sched.GetCoreLoops(), stride = GetBlockNum();
    GlobalTensor<B> scratch;
    scratch.SetGlobalBuffer((__gm__ B*)ws);
    uint32_t core = (g_coreType == AscendC::AIC) ? GetBlockIdx() : (GetBlockIdx() / GetSubBlockNum());
    uint64_t total_steps = 0;
    for (uint32_t i = core; i < count; i += stride) total_steps += 4;

    if constexpr (g_coreType == AscendC::AIC) {
        Mmad mm(res);
        GlobalTensor<B> ga, gb0, gb1, gb2, gb3;
        ga.SetGlobalBuffer((__gm__ B*)x_addr);
        gb0.SetGlobalBuffer((__gm__ B*)w_quads);
        gb1.SetGlobalBuffer((__gm__ B*)w_quads + QELEMS);
        gb2.SetGlobalBuffer((__gm__ B*)w_quads + 2 * QELEMS);
        gb3.SetGlobalBuffer((__gm__ B*)w_quads + 3 * QELEMS);
        Row lc(M0, N0);
        auto lb = layout::nZ::MakeLayout<B>(HK, HN);
        uint64_t step = 0;
        for (uint32_t i = core; i < count; i += stride) {
            auto coord = sched.GetBlockCoord(i);
            auto shape = sched.GetActualBlockShape(coord);
            Row la_raw(shape.m(), HK, FULL_K);
            uint64_t row_off = (uint64_t)coord.m() * M0 * FULL_K;
            auto off_b = lb.GetOffset(MatrixCoord{0, coord.n() * N0});

            #define EMIT_T(a_off, B_src) do { \
                if (step >= 2) CrossCoreWaitFlag(1); \
                mm(ga[(a_off)], la_raw, (B_src)[off_b], lb, scratch[(2 * core + (step & 1)) * TileElems], lc, shape); \
                CrossCoreSetFlag<2, PIPE_FIX>(0); \
                ++step; \
            } while(0)
            EMIT_T(row_off, gb0);
            EMIT_T(row_off + HK, gb2);
            EMIT_T(row_off, gb1);
            EMIT_T(row_off + HK, gb3);
            #undef EMIT_T
        }
    } else {
        constexpr uint32_t R = M0 / 2, RH = R / 2, L = R * N0, LH = RH * N0;
        auto acc0 = res.ubBuf.GetBufferByByte<float>(0);
        auto acc1 = res.ubBuf.GetBufferByByte<float>(65536);
        auto recv = res.ubBuf.GetBufferByByte<B>(131072);
        auto tmpf = res.ubBuf.GetBufferByByte<float>(163840);
        GlobalTensor<B> gy;
        gy.SetGlobalBuffer((__gm__ B*)y_out);
        uint32_t sub = GetSubBlockIdx();
        uint64_t step = 0;

        for (uint32_t i = core; i < count; i += stride) {
            auto coord = sched.GetBlockCoord(i);
            auto shape = sched.GetActualBlockShape(coord);
            uint32_t m_act = shape.m();
            uint32_t col = coord.n() * N0;

            #define LOAD_T() do { \
                auto src = scratch[(2 * core + (step & 1)) * TileElems + sub * L]; \
                CrossCoreWaitFlag(0); \
                DataCopy(recv, src, L); \
                SetFlag<HardEvent::MTE2_V>(0); \
                if (step + 2 < total_steps) CrossCoreSetFlag<2, PIPE_MTE2>(1); \
                WaitFlag<HardEvent::MTE2_V>(0); \
                ++step; \
            } while(0)

            LOAD_T();
            Cast(acc0, recv, RoundMode::CAST_NONE, L);
            SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);

            LOAD_T();
            for (int h = 0; h < 2; ++h) {
                Cast(tmpf, recv[h * LH], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                Add(acc0[h * LH], acc0[h * LH], tmpf, LH); PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);

            LOAD_T();
            Cast(acc1, recv, RoundMode::CAST_NONE, L);
            SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);

            LOAD_T();
            for (int h = 0; h < 2; ++h) {
                Cast(tmpf, recv[h * LH], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                Add(acc1[h * LH], acc1[h * LH], tmpf, LH); PipeBarrier<PIPE_V>();
                auto g_h = acc0[h * LH];
                Muls(tmpf, g_h, -1.0f, LH); PipeBarrier<PIPE_V>();
                Exp(tmpf, tmpf, LH); PipeBarrier<PIPE_V>();
                Adds(tmpf, tmpf, 1.0f, LH); PipeBarrier<PIPE_V>();
                Div(g_h, g_h, tmpf, LH); PipeBarrier<PIPE_V>();
                Mul(g_h, g_h, acc1[h * LH], LH); PipeBarrier<PIPE_V>();
                Cast(recv[h * LH], g_h, RoundMode::CAST_RINT, LH); PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            if (m_act > sub * R) {
                uint32_t nr = min(R, m_act - sub * R);
                uint64_t row = (uint64_t)coord.m() * M0 + sub * R;
                DataCopyParams st_cfg{uint16_t(nr), uint16_t(N0 / 16), 0, uint16_t((HN - N0) / 16)};
                DataCopy(gy[row * HN + col], recv, st_cfg);
            }
            SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
            #undef LOAD_T
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

static int device_cores(int hardware, aclrtDevResLimitType type) {
    int32_t device;
    uint32_t limit;
    if (aclrtGetDevice(&device) == ACL_SUCCESS &&
        aclrtGetDeviceResLimit(device, type, &limit) == ACL_SUCCESS &&
        limit > 0 && limit < static_cast<uint32_t>(hardware))
        return static_cast<int>(limit);
    return hardware;
}

static int hw_aic() {
    static const int count = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    return count;
}
static int hw_aiv() {
    static const int count = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
    return count;
}

extern "C" int m9cores() {
    return device_cores(hw_aic(), ACL_RT_DEV_RES_CUBE_CORE);
}
extern "C" int m9aiv() {
    return device_cores(hw_aiv(), ACL_RT_DEV_RES_VECTOR_CORE);
}

static constexpr int launch_cores(int requested, int available) {
    return requested > 0 && requested < available ? requested : available;
}

extern "C" int m9(void* stream,uint8_t* x,uint8_t* w,uint8_t* y,uint8_t* ws,uint32_t m,int nz) {
    int cores=m9cores();
    if(nz==2) fc1<layout::nZ,512,512><<<cores,0,stream>>>(x,w,y,ws,m);
    else if(nz) fc1<layout::nZ><<<cores,0,stream>>>(x,w,y,ws,m);
    else fc1<layout::ColumnMajor><<<cores,0,stream>>>(x,w,y,ws,m);
    return 0;
}
extern "C" int m9mm_ex(void* stream, uint8_t* x, uint8_t* w, uint8_t* y, uint32_t m, uint32_t k,
                       int cores, int flip) {
    if (cores > 0) cores = launch_cores(cores, hw_aic());
    else cores = launch_cores(cores, m9cores());
    if (k == 3584)
        gemm_aic_nz<3584, 5376, 3><<<cores, 0, stream>>>(x, w, y, m, false);
    else if (k == 7168 && cores <= 20)
        gemm_aic_nz<7168, 5376, 3, true><<<cores, 0, stream>>>(x, w, y, m, flip != 0);
    else if (k == 7168)
        gemm_aic_nz<7168, 5376, 3, false><<<cores, 0, stream>>>(x, w, y, m, false);
    return 0;
}
extern "C" int m9mm(void* stream, uint8_t* x, uint8_t* w, uint8_t* y, uint32_t m, uint32_t k,
                    int cores = 0) {
    return m9mm_ex(stream, x, w, y, m, k, cores, 0);
}
extern "C" int m9_strassen_bpre(void* stream, uint8_t* w_quads, uint8_t* ws_b, int cores) {
    if (cores > 0) cores = launch_cores(cores, hw_aiv());
    else cores = launch_cores(cores, m9aiv());
    fc1_bpre_wino<<<cores, 0, stream>>>(w_quads, ws_b);
    return 0;
}
extern "C" int m9_strassen_apre(void* stream, uint8_t* x, uint8_t* ws_a,
                                uint32_t cap_hm, uint32_t src_row, uint32_t dst_row, uint32_t hm, int cores,
                                uint32_t row_begin, uint32_t row_count, uint32_t total) {
    if (cores > 0) cores = launch_cores(cores, hw_aiv());
    else cores = launch_cores(cores, m9aiv());
    fc1_apre_wino_span<<<cores, 0, stream>>>(x, ws_a, cap_hm, src_row, dst_row, hm, row_begin, row_count, total);
    return 0;
}
extern "C" int m9_strassen_fc1(void* stream, uint8_t* x, uint8_t* ws_a, uint8_t* w_quads, uint8_t* ws_b,
                               uint8_t* y, uint8_t* ws, uint8_t* c_save, uint32_t cap_hm,
                               uint32_t s0, uint32_t hm0, uint32_t s1, uint32_t hm1, uint32_t s2, uint32_t hm2, int cores, uint32_t n0, uint32_t n1, uint32_t n2) {
    if (cores > 0) cores = launch_cores(cores, hw_aic());
    else cores = launch_cores(cores, m9cores());
    if (cores <= 20)
        strassen_fc1_swiglu_spans<2, 6><<<cores, 0, stream>>>(x, ws_a, w_quads, ws_b, y, ws, c_save, nullptr, cap_hm, s0, hm0, s1, hm1, s2, hm2, n0, n1, n2);
    else
        strassen_fc1_swiglu_spans<2, 5><<<cores, 0, stream>>>(x, ws_a, w_quads, ws_b, y, ws, c_save, nullptr, cap_hm, s0, hm0, s1, hm1, s2, hm2, n0, n1, n2);
    return 0;
}
extern "C" int m9_strassen_fc1_apre(void* stream, uint8_t* x, uint8_t* ws_a, uint8_t* w_quads, uint8_t* ws_b,
                               uint8_t* y, uint8_t* ws, uint8_t* c_save, uint8_t* ws_a_fc2, uint32_t cap_hm,
                               uint32_t s0, uint32_t hm0, uint32_t s1, uint32_t hm1, uint32_t s2, uint32_t hm2, int cores, uint32_t n0, uint32_t n1, uint32_t n2) {
    if (cores > 0) cores = launch_cores(cores, hw_aic());
    else cores = launch_cores(cores, m9cores());
    if (cores <= 20)
        strassen_fc1_swiglu_spans<2, 6, true><<<cores, 0, stream>>>(x, ws_a, w_quads, ws_b, y, ws, c_save, ws_a_fc2, cap_hm, s0, hm0, s1, hm1, s2, hm2, n0, n1, n2);
    else
        strassen_fc1_swiglu_spans<2, 5, true><<<cores, 0, stream>>>(x, ws_a, w_quads, ws_b, y, ws, c_save, ws_a_fc2, cap_hm, s0, hm0, s1, hm1, s2, hm2, n0, n1, n2);
    return 0;
}
extern "C" int m9_fc1_tail(void* stream, uint8_t* x, uint8_t* w_quads, uint8_t* y, uint8_t* ws, uint32_t m_rows, int cores) {
    if (cores > 0) cores = launch_cores(cores, hw_aic());
    else cores = launch_cores(cores, m9cores());
    fc1_tail_swiglu_nz<<<cores, 0, stream>>>(x, w_quads, y, ws, m_rows);
    return 0;
}
