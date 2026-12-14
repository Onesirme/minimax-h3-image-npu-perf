#include "kernel_operator.h"
#include "acl/acl_rt.h"

using namespace AscendC;
using B = bfloat16_t;
#define GM(name, ptr) GlobalTensor<B> name; name.SetGlobalBuffer((__gm__ B*)ptr)
#define F32(dst, src, n) Cast(dst, src, RoundMode::CAST_NONE, n)
#define BF(dst, src, n) Cast(dst, src, RoundMode::CAST_RINT, n)

// One sum per row. Expand each inverse RMS to one 32-byte block.
__aicore__ inline void inverse_rms(LocalTensor<float> inv, LocalTensor<float> tmp,
                                  int rows, float factor) {
    Muls(inv, inv, factor, rows);
    Adds(inv, inv, 1.e-5f, rows);
    Sqrt(inv, inv, rows);
    Duplicate(tmp, 1.f, rows);
    Div(inv, tmp, inv, rows);
    Brcb(tmp, inv, (rows + 7) / 8, {1, 8});
}

extern "C" __global__ __aicore__ void H3VaeQkvNormRopePackM42(
    GM_ADDR qkv, GM_ADDR cosPtr, GM_ADDR sinPtr, GM_ADDR oq, GM_ADDR ok, GM_ADDR ov,
    int batch, int seq) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GM(X, qkv); GM(C, cosPtr); GM(S, sinPtr);
    GM(Q, oq); GM(K, ok); GM(V, ov);
    constexpr int T = 8, H = 8, R = T * H, D = 64, L = R * D;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> in;
    TQue<QuePosition::VECOUT, 2> out;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(in, 2, (3 * L + T * D) * sizeof(B));
    pipe.InitBuffer(out, 2, 3 * L * sizeof(B));
    pipe.InitBuffer(buf, (3 * L + R) * sizeof(float));
    auto x = buf.Get<float>(), tmp = x[L], c = tmp[L], s = c[L / 2], inv = s[L / 2];

    // Read eight adjacent heads in a single burst per token. The UB view
    // groups tokens by head so that each BNSD output uses one strided DMA.
    constexpr int Groups = 16 / H;
    const int stride = GetBlockNum(), tiles = (seq + T - 1) / T;
    const int tasks = batch * tiles * Groups;
    for (int j = GetBlockIdx(); j < tasks + stride; j += stride) {
        if (j < tasks) {
            int pos = j / Groups % tiles * T, head = j % Groups * H;
            int tokens = seq - pos < T ? seq - pos : T;
            int src = ((j / (Groups * tiles) * seq + pos) * 16 + head) * 192;
            auto a = in.AllocTensor<B>();
            DataCopy(a, X[src], DataCopyParams{uint16_t(tokens), H * 12, (16 - H) * 12, 0});
            DataCopy(a[3 * L], C[pos * 32], tokens * 32);
            DataCopy(a[3 * L + T * 32], S[pos * 32], tokens * 32);
            in.EnQue(a);
        }
        if (j < stride) continue;
        int task = j - stride, pos = task / Groups % tiles * T;
        int tokens = seq - pos < T ? seq - pos : T;
        int rows = tokens * H, n = rows * D, part = rows * 16;
        auto a = in.DeQue<B>(), z = out.AllocTensor<B>();
        for (int h = 0; h < H; ++h) {
            F32(c[h * tokens * 32], a[3 * L], tokens * 32);
            F32(s[h * tokens * 32], a[3 * L + T * 32], tokens * 32);
        }
        for (int k = 0; k < 2; ++k) {
            auto dst = z[k * L];
            for (int h = 0; h < H; ++h)
                Cast(x[h * tokens * D], a[h * 192 + k * D], RoundMode::CAST_NONE,
                     D, tokens, UnaryRepeatParams{1, 1, 8, H * 12});
            Mul(tmp, x, x, n);
            WholeReduceSum(inv, tmp, 64, rows, 1, 1, 8);
            inverse_rms(inv, tmp, rows, 1.f / D);
            Mul(x, x, tmp, 64, rows, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
            BF(dst, x, n);
            F32(x, dst, n);
            // Compact the four products, round all four to BF16, then combine.
            BinaryRepeatParams rot{1, 1, 1, 2, 8, 4}, combine{1, 1, 1, 8, 2, 2};
            Mul(tmp, x, c, 16, rows, rot);
            Mul(tmp[part], x[16], s, 16, rows, rot);
            Mul(tmp[2 * part], x[16], c, 16, rows, rot);
            Mul(tmp[3 * part], x, s, 16, rows, rot);
            BF(dst, tmp, n);
            F32(tmp, dst, n);
            Sub(x, tmp, tmp[part], 16, rows, combine);
            Add(x[16], tmp[2 * part], tmp[3 * part], 16, rows, combine);
            BF(dst, x, n);
        }
        for (int h = 0; h < H; ++h) {
            auto v = a[h * 192 + 2 * D].ReinterpretCast<uint16_t>();
            Or(z[2 * L + h * tokens * D].ReinterpretCast<uint16_t>(), v, v, D, tokens,
               BinaryRepeatParams{1, 1, 1, 4, H * 12, H * 12});
        }
        in.FreeTensor(a);
        out.EnQue(z);
        auto packed = out.DeQue<B>();
        int off = ((task / (Groups * tiles) * 16 + task % Groups * H) * seq + pos) * D;
        DataCopyParams cfg{H, uint16_t(tokens * 4), 0, uint16_t((seq - tokens) * 4)};
        DataCopy(Q[off], packed, cfg);
        DataCopy(K[off], packed[L], cfg);
        DataCopy(V[off], packed[2 * L], cfg);
        out.FreeTensor(packed);
    }
}

extern "C" __global__ __aicore__ void H3VaeResScaleRmsM42(
    GM_ADDR x, GM_ADDR delta, GM_ADDR scale, GM_ADDR w, GM_ADDR res, GM_ADDR norm, int rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GM(X, x); GM(A, delta); GM(S, scale); GM(W, w); GM(Y, res); GM(Z, norm);
    constexpr int R = 8, D = 1024, L = R * D, Half = L / 2;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> in;
    TQue<QuePosition::VECOUT, 2> out;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(in, 2, 2 * L * sizeof(B));
    pipe.InitBuffer(out, 2, 2 * L * sizeof(B));
    pipe.InitBuffer(buf, (2 * Half + 2 * D + 8) * sizeof(float));
    auto f = buf.Get<float>(), tmp = f[Half], sf = tmp[Half], wf = sf[D], inv = wf[D];
    auto raw = in.AllocTensor<B>();
    DataCopy(raw, S, D);
    DataCopy(raw[D], W, D);
    in.EnQue(raw);
    auto params = in.DeQue<B>();
    F32(sf, params, 2 * D);
    in.FreeTensor(params);

    const int stride = GetBlockNum() * R;
    for (int j = GetBlockIdx() * R; j < rows + stride; j += stride) {
        if (j < rows) {
            int n = (rows - j < R ? rows - j : R) * D;
            auto a = in.AllocTensor<B>();
            DataCopy(a, X[j * D], n);
            DataCopy(a[L], A[j * D], n);
            in.EnQue(a);
        }
        if (j < stride) continue;
        int row = j - stride, m = rows - row < R ? rows - row : R;
        auto a = in.DeQue<B>(), z = out.AllocTensor<B>();
        // Eight rows per transfer, four rows per FP32 working set.
        for (int first = 0; first < m; first += R / 2) {
            int count = m - first < R / 2 ? m - first : R / 2;
            int off = first * D, len = count * D;
            F32(f, a[L + off], len);
            F32(tmp, a[off], len);
            for (int r = 0; r < count; ++r) Mul(f[r * D], f[r * D], sf, D);
            BF(z[off], f, len);
            F32(f, z[off], len);
            Add(f, tmp, f, len);
            BF(z[off], f, len);
            F32(f, z[off], len);
            Mul(tmp, f, f, len);
            for (int width = D / 2; width >= 64; width /= 2)
                for (int r = 0; r < count; ++r)
                    Add(tmp[r * D], tmp[r * D], tmp[r * D + width], width);
            WholeReduceSum(inv, tmp, 64, count, 1, 1, 128);
            inverse_rms(inv, tmp, count, 1.f / D);
            for (int r = 0; r < count; ++r) {
                auto val = f[r * D];
                Mul(val, val, tmp[r * 8], 64, 16, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
                Mul(val, val, wf, D);
            }
            BF(z[L + off], f, len);
        }
        in.FreeTensor(a);
        int n = m * D;
        out.EnQue(z);
        auto result = out.DeQue<B>();
        DataCopy(Y[row * D], result, n);
        DataCopy(Z[row * D], result[L], n);
        out.FreeTensor(result);
    }
}

using Ptr = uint8_t*;
extern "C" int vae_aiv() {
    int dev;
    int64_t cores = 0;
    if (aclrtGetDevice(&dev) || aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores)) return 0;
    return cores;
}
extern "C" void m42_vae_pack(int n, void* stream, Ptr x, Ptr c, Ptr s, Ptr q, Ptr k, Ptr v, int b, int seq) {
    H3VaeQkvNormRopePackM42<<<n, nullptr, stream>>>(x, c, s, q, k, v, b, seq);
}
extern "C" void m42_vae_rms(int n, void* stream, Ptr x, Ptr d, Ptr s, Ptr w, Ptr y, Ptr z, int rows) {
    H3VaeResScaleRmsM42<<<n, nullptr, stream>>>(x, d, s, w, y, z, rows);
}

extern "C" __global__ __aicore__ void H3VaeRmsOnly(GM_ADDR x, GM_ADDR w, GM_ADDR norm, int rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GM(X, x); GM(W, w); GM(Z, norm);
    constexpr int R = 8, D = 1024, L = R * D;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> in;
    TQue<QuePosition::VECOUT, 2> out;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(in, 2, L * sizeof(B));
    pipe.InitBuffer(out, 2, L * sizeof(B));
    pipe.InitBuffer(work, (2 * L + D + R) * sizeof(float));
    auto f = work.Get<float>(), tmp = f[L], wf = tmp[L], inv = wf[D];
    auto raw = in.AllocTensor<B>();
    DataCopy(raw, W, D);
    in.EnQue(raw);
    auto weight = in.DeQue<B>();
    F32(wf, weight, D);
    in.FreeTensor(weight);
    const int stride = GetBlockNum() * R;
    for (int j = GetBlockIdx() * R; j < rows + stride; j += stride) {
        if (j < rows) {
            auto a = in.AllocTensor<B>();
            DataCopy(a, X[j * D], (rows - j < R ? rows - j : R) * D);
            in.EnQue(a);
        }
        if (j < stride) continue;
        int row = j - stride, n = rows - row < R ? rows - row : R;
        auto a = in.DeQue<B>();
        F32(f, a, n * D);
        in.FreeTensor(a);
        Mul(tmp, f, f, n * D);
        // Keep the original reduction tree, operating on eight rows in parallel.
        for (int width = D / 2; width >= 64; width /= 2)
            for (int c = 0; c < width; c += 64)
                Add(tmp[c], tmp[c], tmp[c + width], 64, n, BinaryRepeatParams{1, 1, 1, 128, 128, 128});
        WholeReduceSum(inv, tmp, 64, n, 1, 1, 128);
        inverse_rms(inv, tmp, n, 1.f / D);
        for (int r = 0; r < n; ++r) {
            auto val = f[r * D];
            Mul(val, val, tmp[r * 8], 64, 16, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
            Mul(val, val, wf, D);
        }
        auto z = out.AllocTensor<B>();
        BF(z, f, n * D);
        out.EnQue(z);
        auto result = out.DeQue<B>();
        DataCopy(Z[row * D], result, n * D);
        out.FreeTensor(result);
    }
}

extern "C" void vae_rms_only(int n, void* stream, Ptr x, Ptr w, Ptr z, int rows) {
    H3VaeRmsOnly<<<n, nullptr, stream>>>(x, w, z, rows);
}
