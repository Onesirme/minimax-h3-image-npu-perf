#include <type_traits>
#include "kernel_operator.h"
#include "acl/acl_rt.h"
using namespace AscendC;
using B = bfloat16_t;
constexpr int H = 5376, D = 128, W = 3584;
#define GM(name,ptr,type) GlobalTensor<type> name; name.SetGlobalBuffer((__gm__ type*)ptr)
#define F32(dst,src,n) Cast(dst,src,RoundMode::CAST_NONE,n)
#define BF(dst,src,n) Cast(dst,src,RoundMode::CAST_RINT,n)

extern "C" __global__ __aicore__ void H3GateNorm5376(
    GM_ADDR r, GM_ADDR g, GM_ADDR b, GM_ADDR w, GM_ADDR h, GM_ADDR s,
    GM_ADDR i, GM_ADDR o, GM_ADDR y, int rows, int step, float eps, int gs, int hs, int ss) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GM(R,r,B); GM(G,g,B); GM(A,b,B); GM(L,w,B); GM(T,h,B); GM(S,s,B);
    GM(I,i,int32_t); GM(O,o,B); GM(Y,y,B);
    TPipe p;
    TQue<QuePosition::VECIN,2> in;
    TQue<QuePosition::VECOUT,2> out;
    TBuf<QuePosition::VECCALC> buf;
    p.InitBuffer(in,2,2*H*2);
    p.InitBuffer(out,2,2*H*2);
    constexpr int Padded = 8192;
    p.InitBuffer(buf,(H+Padded+512)*4);
    auto x=buf.Get<float>(), f=x[H], tmp=x[H+Padded];
    // Only f[0:H] is overwritten in the loop. Match the Triton FP32 sum width.
    Duplicate(f[H],0.0f,Padded-H);
    TBuf<QuePosition::VECCALC> weights;
    p.InitBuffer(weights,H*4);
    auto wf=weights.Get<float>();
    TBuf<QuePosition::VECIN> cache;
    p.InitBuffer(cache,3*H*2);
    auto gts=cache.Get<B>();
    int last_idx=-1;
    auto vs=p.FetchEventID(HardEvent::V_S);
    auto raw=in.AllocTensor<B>();
    DataCopy(raw,L,H);
    in.EnQue(raw);
    auto weight=in.DeQue<B>();
    F32(wf,weight,H);
    in.FreeTensor(weight);
    int stride=GetBlockNum();
    for(int t=GetBlockIdx();t<rows+stride;t+=stride) {
        if(t<rows) {
            auto a=in.AllocTensor<B>();
            DataCopy(a,R[t*H],H); DataCopy(a[H],A[t*H],H);
            in.EnQue(a);
        }
        if(t<stride) continue;
        // Use the dequeued row's index, independent of the prefetched row.
        int off=(t-stride)*H;
        // A3 is little-endian. For int64 indices step=2 selects the low word.
        int cur_idx=I.GetValue((t-stride)*step);
        if(cur_idx!=last_idx) {
            PipeBarrier<PIPE_ALL>();
            DataCopy(gts,G[cur_idx*gs],H);
            DataCopy(gts[H],T[cur_idx*hs],H);
            DataCopy(gts[2*H],S[cur_idx*ss],H);
            PipeBarrier<PIPE_ALL>();
            last_idx=cur_idx;
        }
        auto a=in.DeQue<B>(), z=out.AllocTensor<B>();
        F32(x,gts,H); F32(f,a[H],H);
        Mul(x,x,f,H); F32(f,a,H); Add(x,x,f,H);
        BF(z,x,H); F32(x,z,H);
        Mul(f,x,x,H);
        ReduceSum(tmp,f,tmp[8],Padded);
        SetFlag<HardEvent::V_S>(vs);
        WaitFlag<HardEvent::V_S>(vs);
        float var=tmp.GetValue(0)*(1.0f/H);
        float inv=1.0f/sqrt(var+eps);
        Muls(x,x,inv,H); Mul(x,x,wf,H);
        F32(f,gts[2*H],H); Adds(f,f,1.f,H); Mul(x,x,f,H);
        F32(f,gts[H],H); Add(x,x,f,H); BF(z[H],x,H);
        in.FreeTensor(a); out.EnQue(z);
        auto res=out.DeQue<B>();
        DataCopy(O[off],res,H); DataCopy(Y[off],res[H],H);
        out.FreeTensor(res);
    }
}


// Double-buffered fused Add(local+peer) + ResidualGate + RMSNorm + AdaLN (H=5376, AIV-only).
// UB budget (194,560 B <= 196,608 B):
//   in  (2 * 3*H*2)     = 64,512 B (R, local B, peer P)
//   out (2 * 2*H*2)     = 43,008 B (O, Y)
//   buf (2*H + 256) * 4 = 44,032 B (x[H], f[H], tmp[256])
//   cache (4 * H * 2)   = 43,008 B (W, G, shift T, scale S in BF16)
template<bool Fuse>
__aicore__ inline void GatePeer(
    GM_ADDR r, GM_ADDR g, GM_ADDR b, GM_ADDR peer, GM_ADDR w, GM_ADDR h, GM_ADDR s,
    GM_ADDR i, GM_ADDR o, GM_ADDR y, int rows, int step, float eps, int gs, int hs, int ss,
    GM_ADDR y_base, GM_ADDR ws_a, int base, int cap,
    int s0,int h0,int d0,int s1,int h1,int d1,int s2,int h2,int d2) {
    GM(Y0,y_base,B); GM(WS,ws_a,B);
    GM(R,r,B); GM(G,g,B); GM(A,b,B); GM(P,peer,B); GM(L,w,B); GM(T,h,B); GM(S,s,B);
    GM(I,i,int32_t); GM(O,o,B); GM(Y,y,B);
    TPipe p;
    TQue<QuePosition::VECIN,2> in;
    TQue<QuePosition::VECOUT,2> out;
    TBuf<QuePosition::VECCALC> buf;
    TBuf<QuePosition::VECIN> cache;
    p.InitBuffer(in,2,3*H*2);
    p.InitBuffer(out,2,2*H*2);
    p.InitBuffer(buf,(2*H+256)*4);
    p.InitBuffer(cache,4*H*2);
    auto x=buf.Get<float>(), f=x[H], tmp=x[2*H];
    auto cw=cache.Get<B>();
    auto vs=p.FetchEventID(HardEvent::V_S);
    DataCopy(cw,L,H);
    PipeBarrier<PIPE_ALL>();
    int last_idx=-1;
    int stride=GetBlockNum();
    for(int t=GetBlockIdx();t<rows+stride;t+=stride) {
        if(t<rows) {
            int64_t poff=(int64_t)t*H;
            auto a=in.AllocTensor<B>();
            DataCopy(a,R[poff],H);
            DataCopy(a[H],A[poff],H);
            DataCopy(a[2*H],P[poff],H);
            in.EnQue(a);
        }
        if(t<stride) continue;
        int row=t-stride;
        int64_t off=(int64_t)row*H;
        // A3 is little-endian. For int64 indices step=2 selects the low word.
        int cur_idx=I.GetValue((int64_t)row*step);
        if(cur_idx!=last_idx) {
            PipeBarrier<PIPE_ALL>();
            DataCopy(cw[H],G[(int64_t)cur_idx*gs],H);
            DataCopy(cw[2*H],T[(int64_t)cur_idx*hs],H);
            DataCopy(cw[3*H],S[(int64_t)cur_idx*ss],H);
            PipeBarrier<PIPE_ALL>();
            last_idx=cur_idx;
        }
        auto a=in.DeQue<B>(), z=out.AllocTensor<B>();
        F32(x,a[H],H); F32(f,a[2*H],H); Add(x,x,f,H);
        BF(z,x,H); F32(x,z,H);
        F32(f,cw[H],H); Mul(x,x,f,H);
        F32(f,a,H); Add(x,x,f,H);
        BF(z,x,H); F32(x,z,H);
        Mul(f,x,x,H);
        ReduceSum(tmp,f,tmp[8],H);
        SetFlag<HardEvent::V_S>(vs);
        WaitFlag<HardEvent::V_S>(vs);
        float var=tmp.GetValue(0)*(1.0f/H);
        float inv=1.0f/sqrt(var+eps);
        Muls(x,x,inv,H);
        F32(f,cw,H); Mul(x,x,f,H);
        F32(f,cw[3*H],H); Adds(f,f,1.f,H); Mul(x,x,f,H);
        F32(f,cw[2*H],H); Add(x,x,f,H);
        BF(z[H],x,H);
        if constexpr (Fuse) {
            const int gr=base+row;
            int hm=0, dst=0;
            if (gr>=s0+h0 && gr<s0+2*h0) { hm=h0; dst=d0+gr-s0-h0; }
            else if (gr>=s1+h1 && gr<s1+2*h1) { hm=h1; dst=d1+gr-s1-h1; }
            else if (gr>=s2+h2 && gr<s2+2*h2) { hm=h2; dst=d2+gr-s2-h2; }
            if (hm) {
                // Reuse x,f as four K-float slots. Read the rounded BF16 bottom row.
                constexpr int K=H/2;
                auto a2=x, st=x[K], top=x[2*K];
                auto raw=buf.Get<B>();
                auto first=raw[6*K], pair=raw[2*K];
                PipeBarrier<PIPE_ALL>();
                DataCopy(first,Y0[(int64_t)(gr-hm)*H],H);
                F32(a2,z[H],K); F32(st,z[H+K],K);
                PipeBarrier<PIPE_ALL>();
                F32(top,first,K);
                Add(st,a2,st,K);
                PipeBarrier<PIPE_V>();
                BF(first,st,K);                 // S1
                Sub(a2,top,a2,K);
                Sub(st,st,top,K);
                PipeBarrier<PIPE_V>();
                F32(top,first[K],K);
                PipeBarrier<PIPE_V>();
                BF(first[K],st,K);              // S2
                Sub(top,top,st,K);              // use unrounded S2
                PipeBarrier<PIPE_V>();
                BF(pair,a2,K); BF(pair[K],top,K);
                PipeBarrier<PIPE_ALL>();
                int64_t off0=(int64_t)dst*K, plane=(int64_t)cap*K;
                DataCopy(WS[off0],first,K);
                DataCopy(WS[off0+plane],first[K],K);
                DataCopy(WS[off0+2*plane],pair,K);
                DataCopy(WS[off0+3*plane],pair[K],K);
                PipeBarrier<PIPE_ALL>();        // drain stores before reusing x,f
            }
        }
        in.FreeTensor(a); out.EnQue(z);
        auto res=out.DeQue<B>();
        DataCopy(O[off],res,H); DataCopy(Y[off],res[H],H);
        out.FreeTensor(res);
    }
}

extern "C" __global__ __aicore__ void H3GateP2P5376(
    GM_ADDR r, GM_ADDR g, GM_ADDR b, GM_ADDR peer, GM_ADDR w, GM_ADDR h, GM_ADDR s,
    GM_ADDR i, GM_ADDR o, GM_ADDR y, int rows, int step, float eps, int gs, int hs, int ss) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GatePeer<false>(r,g,b,peer,w,h,s,i,o,y,rows,step,eps,gs,hs,ss,y,y,0,0,0,0,0,0,0,0,0,0,0);
}

extern "C" __global__ __aicore__ void H3GateP2P5376Strassen(
    GM_ADDR r, GM_ADDR g, GM_ADDR b, GM_ADDR peer, GM_ADDR w, GM_ADDR h, GM_ADDR s,
    GM_ADDR i, GM_ADDR o, GM_ADDR y, int rows, int step, float eps, int gs, int hs, int ss,
    GM_ADDR y_base, GM_ADDR ws_a, int base, int cap,
    int s0,int h0,int d0,int s1,int h1,int d1,int s2,int h2,int d2) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GatePeer<true>(r,g,b,peer,w,h,s,i,o,y,rows,step,eps,gs,hs,ss,
                   y_base,ws_a,base,cap,s0,h0,d0,s1,h1,d1,s2,h2,d2);
}

extern "C" __global__ __aicore__ void H3LaserUnpack(GM_ADDR src, GM_ADDR dst,
                                                       int n,int pad) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GM(X,src,B); GM(Y,dst,B);
    TPipe p;
    TQue<QuePosition::VECIN,2> in;
    TQue<QuePosition::VECOUT,2> out;
    TBuf<QuePosition::VECCALC> buf;
    constexpr int tile=32*D;
    p.InitBuffer(in,2,tile*2); p.InitBuffer(out,2,tile*2); p.InitBuffer(buf,tile*4);
    auto f=buf.Get<float>();
    int stride=GetBlockNum(), end=28*((n+31)/32);
    for(int j=GetBlockIdx();j<end+stride;j+=stride) {
        if(j<end) {
            auto a=in.AllocTensor<B>();
            DataCopy(a,X[(j%28*pad+j/28*32)*D],tile);
            in.EnQue(a);
        }
        if(j<stride) continue;
        int k=j-stride,t=k/28*32;
        auto a=in.DeQue<B>(), b=out.AllocTensor<B>();
        F32(f,a,tile); Muls(f,f,256.f,tile); BF(b,f,tile);
        in.FreeTensor(a); out.EnQue(b);
        auto v=out.DeQue<B>();
        DataCopyParams cfg{uint16_t(n-t<32?n-t:32),8,0,216};
        DataCopy(Y[t*W+k%28*D],v,cfg);
        out.FreeTensor(v);
    }
}

extern "C" __global__ __aicore__ void H3QkvNormRopeLaserPack(
    GM_ADDR packed, GM_ADDR qw, GM_ADDR kw, GM_ADDR table, GM_ADDR q,
    GM_ADDR k, GM_ADDR v, int start,int count,int n,int used,int pad,float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GM(X,packed,B); GM(QW,qw,B); GM(KW,kw,B); GM(T,table,B);
    GM(Q,q,B); GM(K,k,B); GM(V,v,half);
    TPipe p;
    constexpr int Tile=32, Len=Tile*D, HalfTile=Tile*48;
    TQue<QuePosition::VECIN,2> in;
    TQue<QuePosition::VECOUT,2> out;
    TBuf<QuePosition::VECCALC> buf;
    p.InitBuffer(in,2,(3*Len+Tile*96)*2);
    p.InitBuffer(out,2,3*Len*2);
    p.InitBuffer(buf,(2*Len+Tile*96+2*D+Tile+4*HalfTile)*4);
    auto f=buf.Get<float>(), sq=f[Len], cs=sq[Len], wt=cs[Tile*96];
    auto inv=wt[2*D], ac=inv[Tile], bs=ac[HalfTile], bc=bs[HalfTile], as=bc[HalfTile];
    auto vs=p.FetchEventID(HardEvent::V_S);
    auto raw=in.AllocTensor<B>();
    DataCopy(raw,QW,D); DataCopy(raw[D],KW,D);
    in.EnQue(raw);
    auto weights=in.DeQue<B>();
    F32(wt,weights,2*D);
    in.FreeTensor(weights);

    int stride=GetBlockNum(), tasks=28*((count+Tile-1)/Tile);
    int end=start+count, kvEnd=used<n?used:n;
    for(int j=GetBlockIdx();j<tasks+stride;j+=stride) {
        if(j<tasks) {
            int t=start+j/28*Tile, h=j%28;
            int limit=t+Tile<end?t+Tile:end;
            int src=t*3*W+h*D;
            auto a=in.AllocTensor<B>();
            if(t<n) {
                int rows=(limit<n?limit:n)-t;
                DataCopyParams cfg{uint16_t(rows),8,664,0};
                DataCopy(a,X[src],cfg);
                DataCopy(a[3*Len],T[t*96],rows*96);
                if(t<kvEnd) {
                    cfg.blockCount=(limit<kvEnd?limit:kvEnd)-t;
                    DataCopy(a[Len],X[src+W],cfg);
                    DataCopy(a[2*Len],X[src+2*W],cfg);
                }
            }
            in.EnQue(a);
        }
        if(j<stride) continue;
        int task=j-stride, t=start+task/28*Tile, h=task%28;
        int m=end-t<Tile?end-t:Tile;
        int nq=t>=n?0:(n-t<m?n-t:m);
        int nk=t>=kvEnd?0:(kvEnd-t<m?kvEnd-t:m);
        auto b=in.DeQue<B>(), z=out.AllocTensor<B>();
        if(nq) F32(cs,b[3*Len],nq*96);
        for(int part=0;part<2;++part) {
            int rows=part?nk:nq, size=rows*D;
            auto dst=z[part*Len];
            if(rows<m) Duplicate(dst[size].ReinterpretCast<half>(),half(0),(m-rows)*D);
            if(!rows) continue;
            F32(f,b[part*Len],size);
            Mul(sq,f,f,size);
            Add(sq,sq,sq[64],64,rows,BinaryRepeatParams{1,1,1,16,16,16});
            WholeReduceSum(inv,sq,64,rows,1,1,16);
            Muls(inv,inv,1.0f/D,rows); Adds(inv,inv,eps,rows);
            Sqrt(inv,inv,rows); Duplicate(sq,1.0f,rows);
            Div(inv,sq,inv,rows);
            SetFlag<HardEvent::V_S>(vs);
            WaitFlag<HardEvent::V_S>(vs);
            for(int r=0;r<rows;++r) {
                Muls(f[r*D],f[r*D],inv.GetValue(r),D);
            }
            BinaryRepeatParams gamma{1,1,1,16,16,0};
            Mul(f,f,wt[part*D],64,rows,gamma);
            Mul(f[64],f[64],wt[part*D+64],64,rows,gamma);
            BF(dst,f,size); F32(f,dst,size);
            // Strides in 32-byte blocks: 128D head, 96D table, 48D half.
            BinaryRepeatParams rot{1,1,1,6,16,12}, combine{1,1,1,16,6,6};
            Mul(ac,f,cs,48,rows,rot); Mul(bs,f[48],cs[48],48,rows,rot);
            Mul(bc,f[48],cs,48,rows,rot); Mul(as,f,cs[48],48,rows,rot);
            Sub(f,ac,bs,48,rows,combine); Add(f[48],bc,as,48,rows,combine);
            Muls(f,f,0.00390625f,size); BF(dst,f,size);
        }
        auto values=z[2*Len].ReinterpretCast<half>();
        if(nk) {
            F32(f,b[2*Len],nk*D);
            Muls(f,f,0.00390625f,nk*D);
            Cast(values,f,RoundMode::CAST_RINT,nk*D);
        }
        if(nk<m) Duplicate(values[nk*D],half(0),(m-nk)*D);
        in.FreeTensor(b); out.EnQue(z);
        auto res=out.DeQue<B>();
        int off=(h*pad+t)*D;
        DataCopy(Q[off],res,m*D);
        DataCopy(K[off],res[Len],m*D);
        DataCopy(V[off],res[2*Len].ReinterpretCast<half>(),m*D);
        out.FreeTensor(res);
    }
}

// TP2 text projection partials are BF16. Add in FP32 and round once.
extern "C" __global__ __aicore__ void H3PeerAddBF16(
    GM_ADDR loc, GM_ADDR peer, GM_ADDR dst, int numel) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GM(A,loc,B); GM(P,peer,B); GM(Y,dst,B);
    constexpr int tile = 4096;
    TPipe pipe;
    TQue<QuePosition::VECIN,2> inputs;
    TQue<QuePosition::VECOUT,2> outputs;
    TBuf<QuePosition::VECCALC> scratch;
    pipe.InitBuffer(inputs,2,2*tile*sizeof(B));
    pipe.InitBuffer(outputs,2,tile*sizeof(B));
    pipe.InitBuffer(scratch,2*tile*sizeof(float));
    auto x=scratch.Get<float>(), y=x[tile];
    const int stride=GetBlockNum()*tile;
    for (int off=GetBlockIdx()*tile; off<numel; off+=stride) {
        const int count=numel-off<tile ? numel-off : tile;
        auto in=inputs.AllocTensor<B>();
        DataCopy(in,A[off],count);
        DataCopy(in[tile],P[off],count);
        inputs.EnQue(in);
        auto pair=inputs.DeQue<B>();
        F32(x,pair,count);
        F32(y,pair[tile],count);
        inputs.FreeTensor(pair);
        Add(x,x,y,count);
        auto sum=outputs.AllocTensor<B>();
        BF(sum,x,count);
        outputs.EnQue(sum);
        auto out=outputs.DeQue<B>();
        DataCopy(Y[off],out,count);
        outputs.FreeTensor(out);
    }
}

extern "C" int aiv() {
    int dev;
    int64_t cores=0;
    if(aclrtGetDevice(&dev) || aclrtGetDeviceInfo(dev,ACL_DEV_ATTR_VECTOR_CORE_NUM,&cores)) return 0;
    return cores;
}
#define LAUNCH(n) <<<n,nullptr,stream>>>
extern "C" void gate(int n,void* stream,uint8_t*r,uint8_t*g,uint8_t*b,uint8_t*w,
    uint8_t*h,uint8_t*s,uint8_t*i,uint8_t*o,uint8_t*y,int rows,int step,float eps,int gs,int hs,int ss) {
    H3GateNorm5376 LAUNCH(n) (r,g,b,w,h,s,i,o,y,rows,step,eps,gs,hs,ss);
}
extern "C" void gate_p2p(int n,void* stream,uint8_t*r,uint8_t*g,uint8_t*b,uint8_t*peer,uint8_t*w,
    uint8_t*h,uint8_t*s,uint8_t*i,uint8_t*o,uint8_t*y,int rows,int step,float eps,int gs,int hs,int ss) {
    H3GateP2P5376 LAUNCH(n) (r,g,b,peer,w,h,s,i,o,y,rows,step,eps,gs,hs,ss);
}
extern "C" void gate_p2p_strassen(int n,void* stream,uint8_t*r,uint8_t*g,uint8_t*b,uint8_t*peer,
    uint8_t*w,uint8_t*h,uint8_t*s,uint8_t*i,uint8_t*o,uint8_t*y,uint8_t*ws,
    int rows,int step,float eps,int gs,int hs,int ss,const int* a) {
    H3GateP2P5376Strassen LAUNCH(n) (r,g,b,peer,w,h,s,i,o,y+(int64_t)a[0]*H*2,
        rows,step,eps,gs,hs,ss,y,ws,a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],a[10]);
}
extern "C" void pack(int n,void* stream,uint8_t*x,uint8_t*qw,uint8_t*kw,uint8_t*t,
    uint8_t*q,uint8_t*k,uint8_t*v,int start,int count,int total,int used,int pad,float eps) {
    H3QkvNormRopeLaserPack LAUNCH(n) (x,qw,kw,t,q,k,v,start,count,total,used,pad,eps);
}
extern "C" void unpack(int n,void* stream,uint8_t*x,uint8_t*y,int total,int pad) {
    H3LaserUnpack LAUNCH(n) (x,y,total,pad);
}

extern "C" void peer_add_bf16(int cores,void* stream,uint8_t* loc,uint8_t* peer,uint8_t* out,int numel) {
    H3PeerAddBF16 LAUNCH(cores) (loc,peer,out,numel);
}

// First AdaLN uses a full-precision norm. At the output boundary both the
// gated residual and normalized value must round to BF16 before modulation.
template<bool Final>
__global__ __aicore__ void H3BoundaryNorm(
    GM_ADDR r, GM_ADDR g, GM_ADDR b, GM_ADDR w, GM_ADDR shift, GM_ADDR scale,
    GM_ADDR indices, GM_ADDR dst, int rows, int step, float eps, int gs, int ss, int ts) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GM(R,r,B); GM(G,g,B); GM(A,b,B); GM(Wt,w,B); GM(S,shift,B); GM(T,scale,B);
    GM(I,indices,int32_t);
    using Output = typename std::conditional<Final, float, B>::type;
    GM(Y,dst,Output);
    constexpr int Width = 8192;
    TPipe p;
    TQue<QuePosition::VECIN,2> in;
    TQue<QuePosition::VECOUT,2> out;
    TBuf<QuePosition::VECCALC> buf;
    TBuf<QuePosition::VECIN> cache;
    p.InitBuffer(in,2,(Final ? 2 : 1)*H*sizeof(B));
    p.InitBuffer(out,2,H*sizeof(Output));
    p.InitBuffer(buf,(H+Width+512)*sizeof(float));
    p.InitBuffer(cache,4*H*sizeof(B));
    auto x=buf.Get<float>(), f=x[H], tmp=f[Width];
    auto params=cache.Get<B>();
    auto vs=p.FetchEventID(HardEvent::V_S);
    Duplicate(f[H],0.0f,Width-H);
    DataCopy(params,Wt,H);
    if constexpr (Final) {
        // The final head has one timestep and one modality.
        DataCopy(params[H],S,H);
        DataCopy(params[2*H],T,H);
    }
    PipeBarrier<PIPE_ALL>();
    int last=-1;
    int stride=GetBlockNum();
    for (int t=GetBlockIdx(); t<rows+stride; t+=stride) {
        if (t<rows) {
            auto a=in.AllocTensor<B>();
            DataCopy(a,R[t*H],H);
            if constexpr (Final) DataCopy(a[H],A[t*H],H);
            in.EnQue(a);
        }
        int row=t-stride;
        if (row<0) continue;
        int cur=I.GetValue(row*step);
        if (cur!=last) {
            PipeBarrier<PIPE_ALL>();
            if constexpr (Final) {
                DataCopy(params[3*H],G[cur*gs],H);
            } else {
                DataCopy(params[H],S[cur*ss],H);
                DataCopy(params[2*H],T[cur*ts],H);
            }
            PipeBarrier<PIPE_ALL>();
            last=cur;
        }
        auto a=in.DeQue<B>();
        auto z=out.AllocTensor<Output>();
        if constexpr (Final) {
            auto rounded=z.template ReinterpretCast<B>();
            F32(x,params[3*H],H); F32(f,a[H],H);
            Mul(x,x,f,H); F32(f,a,H); Add(x,x,f,H);
            BF(rounded,x,H); F32(x,rounded,H);
        } else {
            F32(x,a,H);
        }
        in.FreeTensor(a);
        Mul(f,x,x,H);
        ReduceSum(tmp,f,tmp[8],Width);
        SetFlag<HardEvent::V_S>(vs);
        WaitFlag<HardEvent::V_S>(vs);
        float inv=1.0f/sqrt(tmp.GetValue(0)*(1.0f/H)+eps);
        Muls(x,x,inv,H);
        F32(f,params,H); Mul(x,x,f,H);
        if constexpr (Final) {
            auto rounded=z.template ReinterpretCast<B>();
            BF(rounded,x,H); F32(x,rounded,H);
        }
        F32(f,params[2*H],H); Adds(f,f,1.0f,H); Mul(x,x,f,H);
        F32(f,params[H],H); Add(x,x,f,H);
        if constexpr (Final) {
            auto rounded=f.ReinterpretCast<B>();
            BF(rounded,x,H); F32(z,rounded,H);
        } else {
            BF(z,x,H);
        }
        out.EnQue(z);
        auto res=out.DeQue<Output>();
        DataCopy(Y[row*H],res,H);
        out.FreeTensor(res);
    }
}

extern "C" void boundary_norm(int cores,void* stream,uint8_t* r,uint8_t* g,uint8_t* b,uint8_t* w,
    uint8_t* s,uint8_t* t,uint8_t* i,uint8_t* y,int rows,int step,float eps,int gs,int ss,int ts,bool final) {
    if (final) H3BoundaryNorm<true> LAUNCH(cores) (r,g,b,w,s,t,i,y,rows,step,eps,gs,ss,ts);
    else H3BoundaryNorm<false> LAUNCH(cores) (r,g,b,w,s,t,i,y,rows,step,eps,gs,ss,ts);
}
