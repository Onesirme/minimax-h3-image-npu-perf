#include <Python.h>
#include <array>
#include <torch/csrc/autograd/python_variable.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" int m9(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, int);
extern "C" int m9mm(void*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t);

static PyObject* launch(PyObject*, PyObject* args) {
    PyObject* tensors;
    int rows, nz;
    if (!PyArg_ParseTuple(args, "Oii", &tensors, &rows, &nz)) return nullptr;
    if (!PyTuple_Check(tensors) || PyTuple_GET_SIZE(tensors) != 4)
        return PyErr_Format(PyExc_ValueError, "expected x, w, out, workspace");
    std::array<uint8_t*,4> p;
    for (int i=0; i<4; ++i) {
        auto obj = PyTuple_GET_ITEM(tensors,i);
        if (!THPVariable_Check(obj)) return PyErr_Format(PyExc_TypeError, "expected tensor");
        p[i] = static_cast<uint8_t*>(THPVariable_Unpack(obj).data_ptr());
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("M9Fc1", [p,stream,rows,nz]() -> int {
        return m9(stream,p[0],p[1],p[2],p[3],rows,nz);
    });
    Py_RETURN_NONE;
}

static PyObject* launch_mm(PyObject*, PyObject* args) {
    PyObject* tensors;
    int rows, k;
    if (!PyArg_ParseTuple(args, "Oii", &tensors, &rows, &k)) return nullptr;
    if (!PyTuple_Check(tensors) || PyTuple_GET_SIZE(tensors) != 3)
        return PyErr_Format(PyExc_ValueError, "expected x, w, out");
    std::array<uint8_t*, 3> p;
    for (int i = 0; i < 3; ++i) {
        auto obj = PyTuple_GET_ITEM(tensors, i);
        if (!THPVariable_Check(obj)) return PyErr_Format(PyExc_TypeError, "expected tensor");
        p[i] = static_cast<uint8_t*>(THPVariable_Unpack(obj).data_ptr());
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("M25Gemm", [p, stream, rows, k]() -> int {
        return m9mm(stream, p[0], p[1], p[2], rows, k);
    });
    Py_RETURN_NONE;
}

extern "C" int m9cores();
static PyObject* cores(PyObject*,PyObject*) { return PyLong_FromLong(m9cores()); }
static PyMethodDef methods[] = {{"launch",launch,METH_VARARGS,nullptr},{"launch_mm",launch_mm,METH_VARARGS,nullptr},{"cores",cores,METH_NOARGS,nullptr},{}};
static PyModuleDef mod = {PyModuleDef_HEAD_INIT,"_m9",nullptr,-1,methods};
PyMODINIT_FUNC PyInit__m9() { return PyModule_Create(&mod); }
