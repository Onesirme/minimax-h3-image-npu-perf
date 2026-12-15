#define K_MAX_SHAPE_DIM 0
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/kernel/matmul_activation.hpp"
#include "tiling/platform/platform_ascendc.h"

using namespace Catlass;
using B = bfloat16_t;
constexpr uint32_t M0=128, N0=256, TileElems=M0*N0;
using Schedule = Gemm::Block::GemmIdentityBlockSwizzle<3,0>;
using Resource = Arch::Resource<Arch::AtlasA2>;

template<class LayoutB, uint32_t K=5376, uint32_t N=10752>
__global__ __aicore__ void r24_qkv(
    GM_ADDR x, GM_ADDR w, GM_ADDR qw, GM_ADDR kw, GM_ADDR table,
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR ws, uint32_t m,
    uint32_t end0, uint32_t end1, uint32_t n0, uint32_t n1, uint32_t n2,
    uint32_t u0, uint32_t u1, uint32_t u2, float eps, int v_fp16) {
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
        Row lc(M0,N0);
        auto lb=LayoutB::template MakeLayout<B>(K,N);
        uint32_t core=GetBlockIdx();
        for(uint32_t i=core,t=0; i<count; i+=stride,++t) {
            auto coord=sched.GetBlockCoord(i);
            auto shape=sched.GetActualBlockShape(coord);
            auto off=lb.GetOffset(MatrixCoord{0,coord.n()*N0});
            // Each core owns two slots. Both AIVs release a slot after DMA.
            if(t>=2) CrossCoreWaitFlag(1);
            // Schedule padded output tiles, but read compact input sequences.
            uint32_t row=coord.m()*M0;
            uint32_t base=row<end0 ? 0 : (row<end1 ? end0 : end1);
            uint32_t inBase=row<end0 ? 0 : (row<end1 ? n0 : n0+n1);
            uint32_t n=row<end0 ? n0 : (row<end1 ? n1 : n2);
            uint32_t local=row-base;
            uint32_t live_in=local>=n ? 0 : (n-local<M0 ? n-local : M0);
            if(live_in) {
                Row la(live_in,K);
                mm(a[(inBase+local)*K],la,b[off],lb,scratch[(2*core+t%2)*TileElems],
                   lc,GemmCoord{live_in,shape.n(),K});
            }
            CrossCoreSetFlag<2,PIPE_FIX>(0);
        }
    } else {
        // Each AIV takes one complete head, with 128 contiguous output rows.
        constexpr int D=128, L=M0*D, Tile=32, Len=Tile*D, HalfTile=Tile*48;
        GlobalTensor<B> Q,Kout,V,T,QW,KW;
        Q.SetGlobalBuffer((__gm__ B*)q);
        Kout.SetGlobalBuffer((__gm__ B*)k);
        V.SetGlobalBuffer((__gm__ B*)v);
        T.SetGlobalBuffer((__gm__ B*)table);
        QW.SetGlobalBuffer((__gm__ B*)qw);
        KW.SetGlobalBuffer((__gm__ B*)kw);
        auto input=res.ubBuf.GetBufferByByte<B>(0);
        auto output=res.ubBuf.GetBufferByByte<B>(2*L);
        auto rope=res.ubBuf.GetBufferByByte<B>(4*L);
        auto weight=rope[M0*96];
        auto f=res.ubBuf.GetBufferByByte<float>(4*L+2*(M0*96+D));
        auto sq=f[Len], cs=sq[Len], wt=cs[Tile*96];
        auto inv=wt[D], ac=inv[Tile], bs=ac[HalfTile], bc=bs[HalfTile], as=bc[HalfTile];
        uint32_t core=GetBlockIdx()/GetSubBlockNum(), sub=GetSubBlockIdx();
        for(uint32_t i=core,t=0; i<count; i+=stride,++t) {
            auto coord=sched.GetBlockCoord(i);
            uint32_t row=coord.m()*M0, part=coord.n()/14;
            uint32_t head=(coord.n()%14)*2+sub;
            // Requests have independent padded extents and independent RoPE slices.
            uint32_t base=row<end0 ? 0 : (row<end1 ? end0 : end1);
            uint32_t inBase=row<end0 ? 0 : (row<end1 ? n0 : n0+n1);
            uint32_t end=row<end0 ? end0 : (row<end1 ? end1 : m);
            uint32_t n=row<end0 ? n0 : (row<end1 ? n1 : n2);
            uint32_t used=row<end0 ? u0 : (row<end1 ? u1 : u2);
            uint32_t limit=base+(part==0 ? n : used);
            int live=row>=limit ? 0 : (limit-row<M0 ? limit-row : M0);
            auto src=scratch[(2*core+t%2)*TileElems+sub*D];
            CrossCoreWaitFlag(0);
            if(live) DataCopy(input,src,DataCopyParams{static_cast<uint16_t>(live),D/16,D/16,0});
            if(i+2*stride<count) CrossCoreSetFlag<2,PIPE_MTE2>(1);
            if(part!=2 && live) {
                DataCopy(rope,T[(inBase+row-base)*96],live*96);
                if(part==0) DataCopy(weight,QW,D);
                else DataCopy(weight,KW,D);
            }
            PipeBarrier<PIPE_ALL>();
            if(live<M0) Duplicate(output[live*D].ReinterpretCast<half>(),half(0),(M0-live)*D);
            uint32_t offset=(base*28+head*(end-base)+row-base)*D;
            if(part==2) {
                if(v_fp16) {
                    for(int j=0;j<live;j+=Tile) {
                        int size=(live-j<Tile ? live-j : Tile)*D;
                        Cast(f,input[j*D],RoundMode::CAST_NONE,size);
                        if(v_fp16==1) Muls(f,f,0.00390625f,size);
                        Cast(output[j*D].ReinterpretCast<half>(),f,RoundMode::CAST_RINT,size);
                        PipeBarrier<PIPE_V>();
                    }
                } else if(live) {
                    DataCopy(output,input,live*D);
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(V[offset],output,L);
            } else {
                if(live) Cast(wt,weight,RoundMode::CAST_NONE,D);
                for(int j=0;j<live;j+=Tile) {
                    int rows=live-j<Tile ? live-j : Tile, size=rows*D;
                    auto dst=output[j*D];
                    Cast(cs,rope[j*96],RoundMode::CAST_NONE,rows*96);
                    Cast(f,input[j*D],RoundMode::CAST_NONE,size);
                    Mul(sq,f,f,size);
                    Add(sq,sq,sq[64],64,rows,BinaryRepeatParams{1,1,1,16,16,16});
                    WholeReduceSum(inv,sq,64,rows,1,1,16);
                    Muls(inv,inv,1.0f/D,rows); Adds(inv,inv,eps,rows);
                    Sqrt(inv,inv,rows); Duplicate(sq,1.0f,rows);
                    Div(inv,sq,inv,rows);
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    for(int r=0;r<rows;++r) {
                        Muls(f[r*D],f[r*D],inv.GetValue(r),D);
                    }
                    BinaryRepeatParams gamma{1,1,1,16,16,0};
                    Mul(f,f,wt,64,rows,gamma);
                    Mul(f[64],f[64],wt[64],64,rows,gamma);
                    Cast(dst,f,RoundMode::CAST_RINT,size); Cast(f,dst,RoundMode::CAST_NONE,size);
                    // Strides in 32-byte blocks: 128D head, 96D table, 48D half.
                    BinaryRepeatParams rot{1,1,1,6,16,12}, combine{1,1,1,16,6,6};
                    Mul(ac,f,cs,48,rows,rot); Mul(bs,f[48],cs[48],48,rows,rot);
                    Mul(bc,f[48],cs,48,rows,rot); Mul(as,f,cs[48],48,rows,rot);
                    Sub(f,ac,bs,48,rows,combine); Add(f[48],bc,as,48,rows,combine);
                    if(v_fp16==2) { if(part==0) Muls(f,f,0.08838834764831843f,size); }
                    else { Muls(f,f,0.00390625f,size); }
                    Cast(dst,f,RoundMode::CAST_RINT,size);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
                if(part==0) DataCopy(Q[offset],output,L);
                else DataCopy(Kout[offset],output,L);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" int r24cores() {
    return platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
}

extern "C" int r24(void* stream,uint8_t** p,const int* meta,float eps,int v_fp16,int cores) {
    int hw = r24cores();
    int grid = (cores > 0 && cores <= hw) ? cores : hw;
    r24_qkv<layout::nZ><<<grid,0,stream>>>(
        p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],
        meta[2],meta[0],meta[1],meta[3],meta[4],meta[5],meta[6],meta[7],meta[8],eps,v_fp16);
    return 0;
}

// 1-pass AIV online Winograd weight presum on exact lossless nZ quadrants [b0, b1, b2, b3] -> [b10, b31, s3, s3b2]
__global__ __aicore__ void qkv_bpre_wino(GM_ADDR w_quads, GM_ADDR ws_b) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace AscendC;
    Resource res;
    constexpr uint64_t QELEMS = 2688ULL * 5376ULL;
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
__global__ __aicore__ void qkv_apre_wino_span(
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


struct QkvSpan {
    uint32_t src, base, pad, total, used, hm;
};

// Two FP32 accumulators and the in-place BF16 head occupy 160 KiB.
// Use the last 32 KiB for 16 rows of the R24 epilogue, reusing sq after RMS.
__aicore__ inline void pack_head(Resource& res, AscendC::LocalTensor<B> input,
    GM_ADDR qw, GM_ADDR kw, GM_ADDR table, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    QkvSpan span, uint32_t row, uint32_t part, uint32_t head, float eps, int v_fp16) {
    using namespace AscendC;
    constexpr int D=128, L=M0*D, Tile=16, Len=Tile*D, HalfTile=Tile*48;
    uint32_t limit = part == 0 ? span.total : span.used;
    uint32_t end = row < span.hm ? span.hm : span.pad;
    uint32_t count = row < end ? min(M0, end-row) : 0;
    int live = row >= limit ? 0 : min(count, limit-row);
    uint32_t offset = (span.base*28 + head*span.pad + row)*D;
    auto output = input;
    auto rope=res.ubBuf.GetBufferByByte<B>(163840);
    auto weight=rope[Tile*96];
    auto f=res.ubBuf.GetBufferByByte<float>(163840+2*(Tile*96+D));
    auto sq=f[Len], cs=sq[Len], wt=cs[Tile*96];
    auto inv=wt[D], ac=sq, bs=ac[HalfTile], bc=inv[Tile], as=bc[HalfTile];
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<B> Q,Kout,V,T,QW,KW;
    Q.SetGlobalBuffer((__gm__ B*)q);
    Kout.SetGlobalBuffer((__gm__ B*)k);
    V.SetGlobalBuffer((__gm__ B*)v);
    T.SetGlobalBuffer((__gm__ B*)table);
    QW.SetGlobalBuffer((__gm__ B*)qw);
    KW.SetGlobalBuffer((__gm__ B*)kw);
    if(part!=2 && live) {
        if(part==0) DataCopy(weight,QW,D);
        else DataCopy(weight,KW,D);
    }
    PipeBarrier<PIPE_ALL>();
    if(live<M0) Duplicate(output[live*D].ReinterpretCast<half>(),half(0),(M0-live)*D);
    if(part==2) {
        if(v_fp16) {
            for(int j=0;j<live;j+=Tile) {
                int size=(live-j<Tile ? live-j : Tile)*D;
                Cast(f,input[j*D],RoundMode::CAST_NONE,size);
                if(v_fp16==1) Muls(f,f,0.00390625f,size);
                Cast(output[j*D].ReinterpretCast<half>(),f,RoundMode::CAST_RINT,size);
                PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_ALL>();
        { if (count) DataCopy(V[offset],output,count*D); }
    } else {
        if(live) Cast(wt,weight,RoundMode::CAST_NONE,D);
        for(int j=0;j<live;j+=Tile) {
            int rows=live-j<Tile ? live-j : Tile, size=rows*D;
            auto dst=output[j*D];
            PipeBarrier<PIPE_ALL>();
            DataCopy(rope,T[(span.src+row+j)*96],rows*96);
            PipeBarrier<PIPE_ALL>();
            Cast(cs,rope,RoundMode::CAST_NONE,rows*96);
            Cast(f,input[j*D],RoundMode::CAST_NONE,size);
            Mul(sq,f,f,size);
            Add(sq,sq,sq[64],64,rows,BinaryRepeatParams{1,1,1,16,16,16});
            WholeReduceSum(inv,sq,64,rows,1,1,16);
            Muls(inv,inv,1.0f/D,rows); Adds(inv,inv,eps,rows);
            Sqrt(inv,inv,rows); Duplicate(sq,1.0f,rows);
            Div(inv,sq,inv,rows);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for(int r=0;r<rows;++r) {
                Muls(f[r*D],f[r*D],inv.GetValue(r),D);
            }
            BinaryRepeatParams gamma{1,1,1,16,16,0};
            Mul(f,f,wt,64,rows,gamma);
            Mul(f[64],f[64],wt[64],64,rows,gamma);
            Cast(dst,f,RoundMode::CAST_RINT,size); Cast(f,dst,RoundMode::CAST_NONE,size);
            // Strides in 32-byte blocks: 128D head, 96D table, 48D half.
            BinaryRepeatParams rot{1,1,1,6,16,12}, combine{1,1,1,16,6,6};
            Mul(ac,f,cs,48,rows,rot); Mul(bs,f[48],cs[48],48,rows,rot);
            Mul(bc,f[48],cs,48,rows,rot); Mul(as,f,cs[48],48,rows,rot);
            Sub(f,ac,bs,48,rows,combine); Add(f[48],bc,as,48,rows,combine);
            if(v_fp16==2) { if(part==0) Muls(f,f,0.08838834764831843f,size); }
            else { Muls(f,f,0.00390625f,size); }
            Cast(dst,f,RoundMode::CAST_RINT,size);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        if(part==0) { if (count) DataCopy(Q[offset],output,count*D); }
        else { if (count) DataCopy(Kout[offset],output,count*D); }
    }
    // The final lower tile owns any remaining padding for this head.
    if (span.hm && row >= span.hm && row + M0 >= 2 * span.hm && row + M0 < span.pad) {
        PipeBarrier<PIPE_ALL>();
        Duplicate(output.ReinterpretCast<half>(),half(0),L);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t r = row + M0; r < span.pad; r += M0) {
            uint32_t at = offset + (r - row) * D, size = min(M0, span.pad - r) * D;
            if (part == 0) DataCopy(Q[at],output,size);
            else if (part == 1) DataCopy(Kout[at],output,size);
            else DataCopy(V[at],output,size);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template<uint32_t NBANDS, uint32_t SW>
__global__ __aicore__ void strassen_qkv_pack_spans(
    GM_ADDR a_raw, GM_ADDR ws_a, GM_ADDR w_quads, GM_ADDR ws_b,
    GM_ADDR qw, GM_ADDR kw, GM_ADDR table, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR ws,
    uint32_t cap_hm, QkvSpan a, QkvSpan b, QkvSpan c, float eps, int v_fp16) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace AscendC;
    using Row = layout::RowMajor;
    using AType = Gemm::GemmType<B, Row>;
    using BType = Gemm::GemmType<B, layout::nZ>;
    using Mmad = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Preload<true>,
        GemmShape<M0, N0, 256>, GemmShape<M0, N0, 64>, AType, BType, AType>;
    using Sched = Gemm::Block::GemmIdentityBlockSwizzle<SW, 0>;

    constexpr uint32_t Slots = 4;  // Even flags signal ready, odd flags release the slot.
    constexpr uint32_t HK = 2688, HN = 5376, FULL_K = 5376;
    constexpr uint64_t QELEMS = 2688ULL * 5376ULL;
    constexpr uint32_t N_TILES_TOT = HN / N0;
    constexpr uint32_t N_TILES_BAND = (N_TILES_TOT + NBANDS - 1) / NBANDS;
    uint32_t n0=a.total, n1=b.total, n2=c.total;
    uint32_t hm0=a.hm, hm1=b.hm, hm2=c.hm;
    uint32_t s0=a.src, s1=b.src, s2=c.src;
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

                // Preload only within runs with identical A stride and shape.
                #define EMIT_S(A, off, la, Bsrc, An, nextoff, Bn, first, more) do { \
                    if (step >= Slots) CrossCoreWaitFlag(1+2*(step%Slots)); \
                    auto dst = scratch[(Slots * core + step % Slots) * TileElems]; \
                    mm(A[off], la, Bsrc[off_b], lb, dst, lc, An[nextoff], Bn[off_b], \
                       shape, shape, first, more); \
                    CrossCoreSetFlag<2, PIPE_FIX>(2*(step%Slots)); \
                    ++step; \
                } while(0)
                EMIT_S(ga, raw_top, la_raw, gb0, ga, raw_top+HK, gb2, true, true);
                EMIT_S(ga, raw_top+HK, la_raw, gb2, ga, raw_top+HK, gb2, false, false);
                EMIT_S(gs2, pre_off, la_pre, gs3, gs1, pre_off, gb10, true, true);
                EMIT_S(gs1, pre_off, la_pre, gb10, ga1s2, pre_off, gb3, false, true);
                EMIT_S(ga1s2, pre_off, la_pre, gb3, ga02, pre_off, gb31, false, true);
                EMIT_S(ga02, pre_off, la_pre, gb31, ga02, pre_off, gb31, false, false);
                if (bot_m) {
                    shape = GemmCoord{bot_m, shape.n(), HK};
                    EMIT_S(ga, raw_bot+HK, la_raw, gs3b2, ga, raw_bot+HK, gs3b2, true, false);
                } else {
                    EMIT_S(gs1, pre_off, la_pre, gs3b2, gs1, pre_off, gs3b2, true, false);
                }
                #undef EMIT_S
            }
        }
    } else {
        constexpr uint32_t D=128, L=M0*D, LH=L/2;
        auto acc0 = res.ubBuf.GetBufferByByte<float>(0);
        auto acc1 = res.ubBuf.GetBufferByByte<float>(65536);
        auto recv = res.ubBuf.GetBufferByByte<B>(131072);
        auto tmpf = res.ubBuf.GetBufferByByte<float>(163840);
        uint32_t sub = GetSubBlockIdx();
        uint64_t step = 0;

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
                QkvSpan span = r_global < hm0 ? a : (r_global < hm0+hm1 ? b : c);
                uint32_t top = r_global < hm0 ? r_global :
                    (r_global < hm0+hm1 ? r_global-hm0 : r_global-hm0-hm1);
                uint32_t bot = top + span.hm;
                uint32_t tile = nt0 + coord.n(), part = tile / 7, head = (tile % 7)*2 + sub;

                #define LOAD_S() do { \
                    auto src = scratch[(Slots * core + step % Slots) * TileElems + sub * D]; \
                    CrossCoreWaitFlag(2*(step%Slots)); \
                    DataCopy(recv, src, DataCopyParams{128,8,8,0}); \
                    SetFlag<HardEvent::MTE2_V>(0); \
                    if (step + Slots < total_steps) CrossCoreSetFlag<2, PIPE_MTE2>(1+2*(step%Slots)); \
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
                pack_head(res, recv, qw, kw, table, q, k, v, span, top, part, head, eps, v_fp16);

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
                pack_head(res, recv, qw, kw, table, q, k, v, span, top, part, head+14, eps, v_fp16);

                LOAD_S();
                for (int h = 0; h < 2; ++h) {
                    Cast(tmpf, recv[h * LH], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                    Add(acc0[h * LH], acc0[h * LH], tmpf, LH);
                    Add(tmpf, acc1[h * LH], tmpf, LH);
                    PipeBarrier<PIPE_V>();
                    Cast(recv[h * LH], tmpf, RoundMode::CAST_RINT, LH); PipeBarrier<PIPE_V>();
                }
                pack_head(res, recv, qw, kw, table, q, k, v, span, bot, part, head+14, eps, v_fp16);

                LOAD_S();
                for (int h = 0; h < 2; ++h) {
                    Cast(tmpf, recv[h * LH], RoundMode::CAST_NONE, LH); PipeBarrier<PIPE_V>();
                    Sub(acc0[h * LH], acc0[h * LH], tmpf, LH); PipeBarrier<PIPE_V>();
                    Cast(recv[h * LH], acc0[h * LH], RoundMode::CAST_RINT, LH);
                    PipeBarrier<PIPE_V>();
                }
                pack_head(res, recv, qw, kw, table, q, k, v, span, bot, part, head, eps, v_fp16);
                #undef LOAD_S
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// 128-wide K tiles never straddle K=2688. Keep one full-K accumulator,
// skipping the intervening nZ quadrant when loading the second K half.
struct QkvNz : layout::nZ {
    CATLASS_DEVICE QkvNz() : layout::nZ(layout::nZ::MakeLayout<B>(5376,5376)) {}
    CATLASS_DEVICE LongIndex GetOffset(MatrixCoord const& coord) const {
        return layout::nZ::GetOffset(coord) + (coord.row() >= 2688 ? 2688LL*5376 : 0);
    }
};
namespace Catlass::Gemm::helper {
template<> struct L1AlignHelper<B, QkvNz> : L1AlignHelper<B, layout::nZ> {};
}

__global__ __aicore__ void qkv_tail_pack_nz(
    GM_ADDR x, GM_ADDR w, GM_ADDR qw, GM_ADDR kw, GM_ADDR table,
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR ws, QkvSpan span, float eps, int v_fp16) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace AscendC;
    using Row = layout::RowMajor;
    using A = Gemm::GemmType<B,Row>;
    using Nz = Gemm::GemmType<B,layout::nZ>;
    using Mmad = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>,
        GemmShape<M0,N0,128>, GemmShape<M0,N0,64>, A, Gemm::GemmType<B,QkvNz>, A, void,
        Gemm::Tile::TileCopy<Arch::AtlasA2,A,Nz,A>, Gemm::Tile::TileMmad<Arch::AtlasA2,A,Nz,void>>;
    Resource res;
    uint32_t start=2*span.hm;
    Schedule sched(GemmCoord{span.pad-start,10752,5376},MakeCoord(M0,N0));
    uint32_t count=sched.GetCoreLoops(), stride=GetBlockNum();
    GlobalTensor<B> scratch;
    scratch.SetGlobalBuffer((__gm__ B*)ws);
    if constexpr (g_coreType == AscendC::AIC) {
        Mmad mm(res);
        GlobalTensor<B> a,b;
        a.SetGlobalBuffer((__gm__ B*)x);
        b.SetGlobalBuffer((__gm__ B*)w);
        Row lc(M0,N0);
        QkvNz lb;
        uint32_t core=GetBlockIdx();
        for(uint32_t i=core,t=0; i<count; i+=stride,++t) {
            auto coord=sched.GetBlockCoord(i);
            uint32_t row=start+coord.m()*M0;
            uint32_t live=row>=span.total ? 0 : min(M0,span.total-row);
            if(t>=2) CrossCoreWaitFlag(1);
            if(live) {
                auto off=(coord.n()/21)*2688ULL*5376+lb.GetOffset(MatrixCoord{0,(coord.n()%21)*N0});
                Row la(live,5376);
                mm(a[(span.src+row)*5376],la,b[off],lb,scratch[(2*core+t%2)*TileElems],
                   lc,GemmCoord{live,N0,5376});
            }
            CrossCoreSetFlag<2,PIPE_FIX>(0);
        }
    } else {
        auto recv=res.ubBuf.GetBufferByByte<B>(131072);
        uint32_t core=GetBlockIdx()/GetSubBlockNum(), sub=GetSubBlockIdx();
        for(uint32_t i=core,t=0; i<count; i+=stride,++t) {
            auto coord=sched.GetBlockCoord(i);
            uint32_t row=start+coord.m()*M0, tile=coord.n()%21;
            uint32_t head=(coord.n()/21)*14+(tile%7)*2+sub;
            uint32_t live=row>=span.total ? 0 : min(M0,span.total-row);
            CrossCoreWaitFlag(0);
            if(live) DataCopy(recv,scratch[(2*core+t%2)*TileElems+sub*128],
                              DataCopyParams{static_cast<uint16_t>(live),8,8,0});
            if(i+2*stride<count) CrossCoreSetFlag<2,PIPE_MTE2>(1);
            pack_head(res,recv,qw,kw,table,q,k,v,span,row,tile/7,head,eps,v_fp16);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" int r24aiv() {
    return platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
}
extern "C" int r24_strassen_bpre(void* stream,uint8_t* w,uint8_t* ws,int cores) {
    if(cores<=0) cores=r24aiv();
    qkv_bpre_wino<<<cores,0,stream>>>(w,ws);
    return 0;
}
extern "C" int r24_strassen_apre(void* stream,uint8_t* x,uint8_t* ws,
    uint32_t cap,uint32_t src,uint32_t dst,uint32_t hm, int cores,
    uint32_t row_begin, uint32_t row_count, uint32_t total) {
    if(cores<=0) cores=r24aiv();
    qkv_apre_wino_span<<<cores,0,stream>>>(x,ws,cap,src,dst,hm,row_begin,row_count,total);
    return 0;
}

extern "C" int r24_pack(void* stream,uint8_t** p,const int* meta,float eps,int fp16,
                         int cap,int cores,int nb,int sw,int mode) {
    if(cores<=0) cores=r24cores();
    if(mode==0) {
        // Same R24 kernel with a selectable grid for the paired benchmark.
        r24_qkv<layout::nZ><<<cores,0,stream>>>(
            p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],
            meta[2],meta[0],meta[1],meta[3],meta[4],meta[5],meta[6],meta[7],meta[8],eps,fp16);
        return 0;
    }
    QkvSpan spans[3];
    uint32_t src=0,base=0;
    for(int i=0;i<3;++i) {
        uint32_t n=meta[3+i], end=meta[i], used=meta[6+i];
        uint32_t hm=mode==3 || n<256 ? 0 : (n+1)/2;
        spans[i]={src,base,end-base,n,used,hm};
        src+=n;
        base=end;
    }
    if(mode==1) {
        #define SF(NB,SW) strassen_qkv_pack_spans<NB,SW><<<cores,0,stream>>>( \
            p[0],p[9],p[1],p[10],p[2],p[3],p[4],p[5],p[6],p[7],p[8], \
            cap,spans[0],spans[1],spans[2],eps,fp16)
        if(nb==1 && sw==6) SF(1,6);
        else if(nb==2 && sw==3) SF(2,3);
        else if(nb==2 && sw==4) SF(2,4);
        else if(nb==3 && sw==3) SF(3,3);
        else SF(3,4);
        #undef SF
    } else {
        for(auto span : spans) {
            if(!span.hm && span.pad)
                qkv_tail_pack_nz<<<cores,0,stream>>>(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],
                                                   span,eps,fp16);
        }
    }
    return 0;
}
