#include <Python.h>
#include <torch/extension.h>
#include <torch/csrc/autograd/python_variable.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include <array>
#include <climits>

using Ptr = uint8_t*;
using at_npu::native::OpCommand;
extern "C" int vae_aiv();
extern "C" void m42_vae_pack(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, int, int);
extern "C" void m42_vae_rms(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, int);

static PyObject* core_count(PyObject*, PyObject*) {
    return PyLong_FromLong(vae_aiv());
}

extern "C" void vae_proj_scale(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, int, int, int, int);
extern "C" void vae_rms_only(int, void*, Ptr, Ptr, Ptr, int);
extern "C" void vae_stitch(int, void*, Ptr, Ptr, Ptr);
extern "C" void vae_stitch_rgb(int, void*, Ptr, Ptr, Ptr, Ptr);
extern "C" int vae_aic();
extern "C" void vae_fa261(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, int, int);
extern "C" void vae_w1(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, int, int);
extern "C" void vae_qkv(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, int, int, int);
static PyObject* cube_count(PyObject*, PyObject*) {
    return PyLong_FromLong(vae_aic());
}

template<bool Pack, bool W1 = false, bool Qkv = false, bool Proj = false, bool RmsOnly = false,
         bool FA = false, bool Stitch = false, bool Rgb = false>
static PyObject* queued(PyObject*, PyObject* args) {
    int cores, option = 0;
    PyObject* tensors;
    if (!PyArg_ParseTuple(args, "iO|i", &cores, &tensors, &option)) return nullptr;
    try {
        constexpr bool cube = W1 || Qkv || Proj || FA;
        constexpr int count = Rgb ? 4 : Proj ? 7 : (RmsOnly || Stitch) ? 3 : Qkv ? 9 : (W1 || FA) ? 5 : 6;
        TORCH_CHECK(cores > 0 && cores <= (cube ? vae_aic() : vae_aiv()) && PyTuple_Check(tensors)
                    && PyTuple_GET_SIZE(tensors) == count, "invalid VAE launch");
        constexpr bool gemm = W1 || Qkv || Proj;
        // Options 8..12 exercise legacy schedules with extended test shapes.
        const bool reference = gemm && option >= 8 && option <= 12;
        const bool preload = gemm && option >= 16;
        TORCH_CHECK(!preload || option < 64, "invalid VAE preload schedule");
        const bool fp32 = preload && option < 40;
        const int slots = preload ? 4 : 2;
        if (reference) option -= 8;
        std::array<at::Tensor, count> t;
        std::array<Ptr, count> p;
        auto current = c10_npu::getCurrentNPUStream();
        for (int i = 0; i < count; ++i) {
            auto obj = PyTuple_GET_ITEM(tensors, i);
            TORCH_CHECK(THPVariable_Check(obj), "expected VAE tensor");
            t[i] = THPVariable_Unpack(obj);
            TORCH_CHECK(t[i].device().type() == c10::DeviceType::PrivateUse1
                        && t[i].device().index() == current.device_index()
                        && t[i].is_contiguous() && t[i].scalar_type() == (Rgb ? (i == 3 ? at::kByte : i == 2 ? at::kInt : at::kFloat) :
                            FA && i == 4 ? at::kHalf :
                            Stitch || (gemm && i == 2) || (fp32 && i == count - 1) ? at::kFloat : at::kBFloat16),
                        "invalid VAE type or layout on current NPU");
            p[i] = static_cast<Ptr>(t[i].data_ptr());
        }
        auto stream = current.stream(false);
        TORCH_CHECK(t[0].numel() > 0 && t[0].numel() <= INT_MAX, "invalid VAE input size");
        if constexpr (Rgb) {
            TORCH_CHECK(t[0].sizes().equals({441, 1, 3, 1, 256, 256}) && t[1].sizes().equals({128})
                        && t[2].sizes().equals({3072}) && t[3].sizes().equals({1, 4096, 4096, 3}),
                        "invalid VAE RGB stitch tensors");
            OpCommand::RunOpApi("H3VaeStitchRgb", [=]() -> int {
                vae_stitch_rgb(cores, stream, p[0], p[1], p[2], p[3]);
                return 0;
            });
        } else if constexpr (Stitch) {
            TORCH_CHECK(t[0].sizes().equals({441, 1, 3, 1, 256, 256}) && t[1].sizes().equals({128})
                        && t[2].sizes().equals({1, 3, 1, 4096, 4096}), "invalid VAE stitch tensors");
            OpCommand::RunOpApi("H3VaeStitch441", [=]() -> int {
                vae_stitch(cores, stream, p[0], p[1], p[2]);
                return 0;
            });
        } else if constexpr (FA) {
            TORCH_CHECK(t[0].dim() == 4 && t[0].size(1) == 16 && t[0].size(3) == 64,
                        "expected VAE BNSD attention inputs");
            int batch = t[0].size(0), seq = t[0].size(2);
            int pad = (seq + 15) / 16 * 16;
            TORCH_CHECK(((batch >= 1 && batch <= 3) || batch == 8 || batch == 28 || batch == 29 || batch == 32) &&
                        (seq == 256 || seq == 261) &&
                        t[4].numel() >= 3 * cores * (2 * pad * pad + seq * 64),
                        "invalid VAE attention shape or scratch");
            for (int j = 1; j <= 3; ++j)
                TORCH_CHECK(t[j].sizes() == t[0].sizes(), "VAE attention tensor mismatch");
            OpCommand::RunOpApi("H3VaeFA261", [=]() -> int {
                vae_fa261(cores, stream, p[0], p[1], p[2], p[3], p[4], batch * 16, seq);
                return 0;
            });
        } else if constexpr (Proj) {
            const bool heads = preload ? t[0].dim() == 4 : option == 2;
            TORCH_CHECK(heads ? (t[0].dim() == 4 && t[0].size(1) == 16 && t[0].size(3) == 64)
                              : t[0].dim() == 3, "invalid VAE projection input rank");
            int batch = t[0].size(0), seq = t[0].size(heads ? 2 : 1), k = heads ? 1024 : t[0].size(2);
            TORCH_CHECK(((batch <= 32 && (seq == 261 || seq == 256)) ||
                         ((reference || preload) && seq >= 128 && batch * seq <= 65536)) && (k == 1024 || k == 4096)
                        && (!preload || heads || k == 4096)
                        && t[1].sizes().equals({k / 16, 64, 16, 16})
                        && t[2].sizes().equals({1024}) && t[4].sizes().equals({1024})
                        && t[3].sizes().equals({batch, seq, 1024}) && t[5].sizes() == t[3].sizes()
                        && t[6].numel() >= cores * slots * 128 * 256, "invalid VAE projection tensors");
            OpCommand::RunOpApi("H3VaeProjResScale", [=]() -> int {
                vae_proj_scale(cores, stream, p[0], p[1], p[2], p[3], p[4], p[5], p[6], batch * seq, k, seq, option);
                return 0;
            });
        } else if constexpr (RmsOnly) {
            TORCH_CHECK(t[0].dim() == 3 && t[0].size(2) == 1024 && t[1].sizes().equals({1024})
                        && t[2].sizes() == t[0].sizes(), "invalid VAE RMS-only tensors");
            int rows = t[0].numel() / 1024;
            OpCommand::RunOpApi("H3VaeRmsOnly", [=]() -> int {
                vae_rms_only(cores, stream, p[0], p[1], p[2], rows);
                return 0;
            });
        } else if constexpr (Qkv) {
            TORCH_CHECK(t[0].dim() == 3, "invalid VAE input rank");
            int batch = t[0].size(0), seq = t[0].size(1), k = t[0].size(2), rows = batch * seq;
            constexpr int n = 3072;
            TORCH_CHECK(((batch <= 32 && (seq == 261 || seq == 256)) ||
                         ((reference || preload) && seq >= 128 && batch * seq <= 65536)) &&
                        k == 1024 &&
                        t[1].sizes().equals({k / 16, n / 16, 16, 16}) &&
                        t[2].sizes().equals({n}) && t[8].numel() >= cores * slots * 128 * 128,
                        "invalid VAE fused GEMM");
            for (int j : {3, 4})
                TORCH_CHECK(t[j].sizes().equals({1, seq, 1, 32}), "invalid rotary table");
            for (int j : {5, 6, 7})
                TORCH_CHECK(t[j].sizes().equals({batch, 16, seq, 64}), "invalid QKV output");
            OpCommand::RunOpApi("H3VaeQkvPackFused", [=]() -> int {
                vae_qkv(cores, stream, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], rows, seq, option);
                return 0;
            });
        } else if constexpr (W1) {
            TORCH_CHECK(t[0].dim() == 3 && t[0].size(2) == 1024 &&
                        t[1].sizes().equals({64, 512, 16, 16}) && t[2].sizes().equals({8192}) &&
                        t[3].sizes().equals({t[0].size(0), t[0].size(1), 4096}) &&
                        t[4].numel() >= cores * slots * 128 * 256, "invalid VAE W1 tensors");
            int rows = t[0].numel() / 1024;
            OpCommand::RunOpApi("H3VaeW1SwiGLU", [=]() -> int {
                vae_w1(cores, stream, p[0], p[1], p[2], p[3], p[4], rows, option);
                return 0;
            });
        } else if constexpr (Pack) {
            TORCH_CHECK(t[0].dim() == 4 && t[0].size(2) == 16 && t[0].size(3) == 192,
                        "expected [B,S,16,192]");
            int batch = t[0].size(0), seq = t[0].size(1);
            for (int i : {1, 2})
                TORCH_CHECK(t[i].sizes().equals({1, seq, 1, 32}), "invalid VAE rotary table");
            for (int i : {3, 4, 5})
                TORCH_CHECK(t[i].sizes().equals({batch, 16, seq, 64}), "invalid BNSD output");
            OpCommand::RunOpApi("H3VaeQkvNormRopePack", [=]() -> int {
                m42_vae_pack(cores, stream, p[0], p[1], p[2], p[3], p[4], p[5], batch, seq);
                return 0;
            });
        } else {
            TORCH_CHECK(t[0].dim() >= 2 && t[0].size(-1) == 1024
                        && t[2].sizes().equals({1024}) && t[3].sizes().equals({1024}),
                        "invalid VAE RMS width");
            for (int i : {1, 4, 5})
                TORCH_CHECK(t[i].sizes() == t[0].sizes(), "invalid VAE RMS shape");
            int rows = t[0].numel() / 1024;
            OpCommand::RunOpApi("H3VaeResScaleRms", [=]() -> int {
                m42_vae_rms(cores, stream, p[0], p[1], p[2], p[3], p[4], p[5], rows);
                return 0;
            });
        }
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

static PyMethodDef methods[] = {
    {"queued_stitch_rgb_u8", queued<false, false, false, false, false, false, false, true>, METH_VARARGS, nullptr},
    {"queued_stitch", queued<false, false, false, false, false, false, true>, METH_VARARGS, nullptr},
    {"queued_fa261", queued<false, false, false, false, false, true>, METH_VARARGS, nullptr},
    {"queued_proj_scale", queued<false, false, false, true>, METH_VARARGS, nullptr},
    {"queued_rms_only", queued<false, false, false, false, true>, METH_VARARGS, nullptr},
    {"queued_qkv", queued<false, false, true>, METH_VARARGS, nullptr},
    {"aic", cube_count, METH_NOARGS, nullptr},
    {"queued_w1", queued<false, true>, METH_VARARGS, nullptr},
    {"aiv", core_count, METH_NOARGS, nullptr},
    {"queued_pack", queued<true>, METH_VARARGS, nullptr},
    {"queued_rms", queued<false>, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_h3_vae_ext", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__h3_vae_ext() { return PyModule_Create(&mod); }
