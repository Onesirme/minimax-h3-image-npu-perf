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

extern "C" int r24(void* stream,uint8_t** p,const int* meta,float eps,int v_fp16) {
    int cores=r24cores();
    r24_qkv<layout::nZ><<<cores,0,stream>>>(
        p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],
        meta[2],meta[0],meta[1],meta[3],meta[4],meta[5],meta[6],meta[7],meta[8],eps,v_fp16);
    return 0;
}
