#include <Python.h>
#include <array>
#include <torch/csrc/autograd/python_variable.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" int r24(void*, uint8_t**, const int*, float, int);

static PyObject* launch(PyObject*, PyObject* args) {
    PyObject *tensors, *dims;
    float eps;
    int fp16;
    if (!PyArg_ParseTuple(args, "OOfi", &tensors, &dims, &eps, &fp16)) return nullptr;
    if (!PyTuple_Check(tensors) || PyTuple_GET_SIZE(tensors)!=9 ||
        !PyTuple_Check(dims) || PyTuple_GET_SIZE(dims)!=9)
        return PyErr_Format(PyExc_ValueError, "expected nine tensors and nine dimensions");
    std::array<uint8_t*,9> p;
    std::array<int,9> meta;
    for (int i=0; i<9; ++i) {
        auto dim = PyLong_AsLong(PyTuple_GET_ITEM(dims,i));
        if (PyErr_Occurred()) return nullptr;
        if (dim < 0 || dim > 98304) return PyErr_Format(PyExc_ValueError,"invalid dimension");
        meta[i] = static_cast<int>(dim);
        auto obj = PyTuple_GET_ITEM(tensors,i);
        if (!THPVariable_Check(obj)) return PyErr_Format(PyExc_TypeError, "expected tensor");
        p[i] = static_cast<uint8_t*>(THPVariable_Unpack(obj).data_ptr());
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("R24QkvPack", [p,stream,meta,eps,fp16]() mutable -> int {
        return r24(stream,p.data(),meta.data(),eps,fp16);
    });
    Py_RETURN_NONE;
}
extern "C" int r24cores();
static PyObject* cores(PyObject*,PyObject*) { return PyLong_FromLong(r24cores()); }
static PyMethodDef methods[] = {{"launch",launch,METH_VARARGS,nullptr},{"cores",cores,METH_NOARGS,nullptr},{}};
static PyModuleDef mod = {PyModuleDef_HEAD_INIT,"_r24",nullptr,-1,methods};
PyMODINIT_FUNC PyInit__r24() { return PyModule_Create(&mod); }
