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
            mm(a[coord.m()*M0*K],la,b[off],lb,scratch[(2*core+t%2)*TileElems],lc,shape);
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
            DataCopy(y[(coord.m()*M0+sub*R)*(N/2)+coord.n()*H],dst,
                     DataCopyParams{R,H/16,0,(N/2-H)/16});
            PipeBarrier<PIPE_ALL>();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}


template<uint32_t K, uint32_t N = 5376, uint32_t SW = 3>
__global__ __aicore__ void gemm_aic_nz(GM_ADDR x, GM_ADDR w, GM_ADDR out, uint32_t m) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    using namespace AscendC;
    using Row = layout::RowMajor;
    using AType = Gemm::GemmType<B, Row>;
    using BType = Gemm::GemmType<B, layout::nZ>;
    using Mmad = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>,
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
        auto shape = sched.GetActualBlockShape(coord);
        auto off_b = lb.GetOffset(MatrixCoord{0, coord.n() * N0});
        mm(a[(int64_t)coord.m() * M0 * K], la, b[off_b], lb,
           c[(int64_t)coord.m() * M0 * N + coord.n() * N0], lc, shape);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" int m9cores() {
    return platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
}
extern "C" int m9(void* stream,uint8_t* x,uint8_t* w,uint8_t* y,uint8_t* ws,uint32_t m,int nz) {
    int cores=m9cores();
    if(nz==2) fc1<layout::nZ,512,512><<<cores,0,stream>>>(x,w,y,ws,m);
    else if(nz) fc1<layout::nZ><<<cores,0,stream>>>(x,w,y,ws,m);
    else fc1<layout::ColumnMajor><<<cores,0,stream>>>(x,w,y,ws,m);
    return 0;
}

extern "C" int m9mm(void* stream, uint8_t* x, uint8_t* w, uint8_t* y, uint32_t m, uint32_t k) {
    int cores = m9cores();
    if (k == 3584) gemm_aic_nz<3584, 5376, 3><<<cores, 0, stream>>>(x, w, y, m);
    else if (k == 7168) gemm_aic_nz<7168, 5376, 3><<<cores, 0, stream>>>(x, w, y, m);
    return 0;
}
