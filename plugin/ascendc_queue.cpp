// Queue on the caller's NPU stream. No Python objects cross into the worker.
#include <Python.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include <torch/csrc/autograd/python_variable.h>
#include <array>
#include <stdexcept>

using Ptr = uint8_t*;
using at_npu::native::OpCommand;
extern "C" {
int aiv();
void pack(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, int, int, int, int, int, float);
void gate(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, int, int, float, int, int, int);
void gate_p2p(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, int, int, float, int, int, int);
void unpack(int, void*, Ptr, Ptr, int, int);
}

template<size_t N>
struct Args {
    std::array<at::Tensor, N> owners;
    std::array<Ptr, N> ptr;
    explicit Args(PyObject* tuple) {
        if (!PyTuple_Check(tuple) || PyTuple_GET_SIZE(tuple) != N)
            throw std::invalid_argument("wrong AscendC tensor count");
        for (size_t j = 0; j < N; ++j) {
            PyObject* obj = PyTuple_GET_ITEM(tuple, j);
            if (!THPVariable_Check(obj)) throw std::invalid_argument("expected tensor");
            owners[j] = THPVariable_Unpack(obj);
            ptr[j] = static_cast<Ptr>(owners[j].data_ptr());
        }
    }
    Ptr operator[](size_t j) const { return ptr[j]; }
};

static PyObject* queued_pack(PyObject*, PyObject* args) {
    int cores, start, count, total, used, pad;
    float eps;
    PyObject* ts;
    if (!PyArg_ParseTuple(args, "iOiiiiif", &cores, &ts, &start, &count, &total, &used, &pad, &eps))
        return nullptr;
    const Args<7> a(ts);
    const auto p = a.ptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    OpCommand::RunOpApi("H3QkvPack", [cores, stream, p, start, count, total, used, pad, eps]() -> int {
        pack(cores, stream, p[0], p[1], p[2], p[3], p[4], p[5], p[6],
             start, count, total, used, pad, eps);
        return 0;
    });
    Py_RETURN_NONE;
}

static PyObject* queued_gate(PyObject*, PyObject* args) {
    int cores, rows, step, gs, hs, ss;
    float eps;
    PyObject* ts;
    if (!PyArg_ParseTuple(args, "iOiifiii", &cores, &ts, &rows, &step, &eps, &gs, &hs, &ss))
        return nullptr;
    const Args<9> a(ts);
    const auto p = a.ptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    OpCommand::RunOpApi("H3GateNorm", [cores, stream, p, rows, step, eps, gs, hs, ss]() -> int {
        gate(cores, stream, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
             rows, step, eps, gs, hs, ss);
        return 0;
    });
    Py_RETURN_NONE;
}


static PyObject* queued_gate_p2p(PyObject*, PyObject* args) {
    int cores, rows, step, gs, hs, ss;
    float eps;
    PyObject* ts;
    if (!PyArg_ParseTuple(args, "iOiifiii", &cores, &ts, &rows, &step, &eps, &gs, &hs, &ss))
        return nullptr;
    const Args<10> a(ts);
    const auto p = a.ptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    OpCommand::RunOpApi("H3GateP2P", [cores, stream, p, rows, step, eps, gs, hs, ss]() -> int {
        gate_p2p(cores, stream, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9],
                 rows, step, eps, gs, hs, ss);
        return 0;
    });
    Py_RETURN_NONE;
}

static PyObject* queued_unpack(PyObject*, PyObject* args) {
    int cores, total, pad;
    PyObject* ts;
    if (!PyArg_ParseTuple(args, "iOii", &cores, &ts, &total, &pad)) return nullptr;
    const Args<2> a(ts);
    const auto p = a.ptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    OpCommand::RunOpApi("H3LaserUnpack", [cores, stream, p, total, pad]() -> int {
        unpack(cores, stream, p[0], p[1], total, pad);
        return 0;
    });
    Py_RETURN_NONE;
}

// Raw C entry for prefetch callers that own the buffer for the stream lifetime.
extern "C" int queued_cmo_prefetch(void* ptr, size_t bytes) noexcept {
    try {
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        OpCommand::RunOpApi("H3CmoPrefetch", [=]() -> int {
            return aclrtCmoAsync(ptr, bytes, ACL_RT_CMO_TYPE_PREFETCH, stream);
        });
        return 0;
    } catch (...) {
        return -1;
    }
}

template<PyCFunction fn>
static PyObject* checked(PyObject* self, PyObject* args) {
    try {
        return fn(self, args);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "AscendC dispatch failed");
    }
    return nullptr;
}

static PyObject* core_count(PyObject*, PyObject*) { return PyLong_FromLong(aiv()); }
static PyMethodDef methods[] = {
    {"aiv", core_count, METH_NOARGS, nullptr},
    {"queued_pack", checked<queued_pack>, METH_VARARGS, nullptr},
    {"queued_gate", checked<queued_gate>, METH_VARARGS, nullptr},
    {"queued_gate_p2p", checked<queued_gate_p2p>, METH_VARARGS, nullptr},
    {"queued_unpack", checked<queued_unpack>, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_h3_ascendc_ext", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__h3_ascendc_ext() { return PyModule_Create(&mod); }
