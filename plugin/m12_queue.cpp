#include <Python.h>
#include <array>
#include <torch/csrc/autograd/python_variable.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" int m10(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, int, int, int, int, int);

static PyObject* launch(PyObject*, PyObject* args) {
    PyObject* tensors;
    int rows, stride_s, heads, mode, cores = 0;
    if (!PyArg_ParseTuple(args, "Oiiii|i", &tensors, &rows, &stride_s, &heads, &mode, &cores)) return nullptr;
    if (!PyTuple_Check(tensors) || PyTuple_GET_SIZE(tensors) != 5)
        return PyErr_Format(PyExc_ValueError, "expected q, k, v, out, workspace");
    std::array<uint8_t*, 5> p;
    for (int i = 0; i < 5; ++i) {
        auto obj = PyTuple_GET_ITEM(tensors, i);
        if (!THPVariable_Check(obj)) return PyErr_Format(PyExc_TypeError, "expected tensor");
        p[i] = static_cast<uint8_t*>(THPVariable_Unpack(obj).data_ptr());
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("M12FA", [p, stream, rows, stride_s, heads, mode, cores]() -> int {
        return m10(stream, p[0], p[1], p[2], p[3], p[4], rows, stride_s, heads, mode, cores);
    });
    Py_RETURN_NONE;
}
extern "C" int m10_batch(void*, const uint64_t*, const uint32_t*, uint8_t*, uint32_t, uint32_t, int);

static PyObject* launch_batch(PyObject*, PyObject* args) {
    PyObject *docs, *workspace;
    int heads, cores = 0;
    if (!PyArg_ParseTuple(args, "OOi|i", &docs, &workspace, &heads, &cores)) return nullptr;
    if (!PyTuple_Check(docs) || PyTuple_GET_SIZE(docs) < 1 || PyTuple_GET_SIZE(docs) > 4 ||
        !THPVariable_Check(workspace))
        return PyErr_Format(PyExc_ValueError, "expected one to four documents and workspace");
    const int count = PyTuple_GET_SIZE(docs);
    std::array<uint64_t, 16> ptrs{};
    std::array<uint32_t, 12> sizes{};
    for (int b = 0; b < count; ++b) {
        auto doc = PyTuple_GET_ITEM(docs, b);
        if (!PyTuple_Check(doc) || PyTuple_GET_SIZE(doc) != 7)
            return PyErr_Format(PyExc_ValueError, "expected q, k, v, out, used, stride, total");
        for (int i = 0; i < 4; ++i) {
            auto obj = PyTuple_GET_ITEM(doc, i);
            if (!THPVariable_Check(obj)) return PyErr_Format(PyExc_TypeError, "expected tensor");
            ptrs[4*b+i] = reinterpret_cast<uint64_t>(THPVariable_Unpack(obj).data_ptr());
        }
        for (int i = 0; i < 3; ++i) {
            unsigned long value = PyLong_AsUnsignedLong(PyTuple_GET_ITEM(doc, 4+i));
            if (PyErr_Occurred()) return nullptr;
            if (value > UINT32_MAX) return PyErr_Format(PyExc_ValueError, "invalid dimension");
            sizes[3*b+i] = value;
        }
    }
    auto ws = static_cast<uint8_t*>(THPVariable_Unpack(workspace).data_ptr());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("M12FABatch", [ptrs, sizes, ws, stream, count, heads, cores]() -> int {
        return m10_batch(stream, ptrs.data(), sizes.data(), ws, count, heads, cores);
    });
    Py_RETURN_NONE;
}

extern "C" int m10cores();
static PyObject* cores(PyObject*, PyObject*) { return PyLong_FromLong(m10cores()); }
static PyMethodDef methods[] = {{"launch", launch, METH_VARARGS, nullptr},
    {"launch_batch", launch_batch, METH_VARARGS, nullptr}, {"cores", cores, METH_NOARGS, nullptr}, {}};
static PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_m12", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__m12() { return PyModule_Create(&mod); }
