#include <Python.h>
#include <array>
#include <torch/csrc/autograd/python_variable.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" int m10(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, int, int, int, int);

static PyObject* launch(PyObject*, PyObject* args) {
    PyObject* tensors;
    int rows, stride_s, heads, mode;
    if (!PyArg_ParseTuple(args, "Oiiii", &tensors, &rows, &stride_s, &heads, &mode)) return nullptr;
    if (!PyTuple_Check(tensors) || PyTuple_GET_SIZE(tensors) != 5)
        return PyErr_Format(PyExc_ValueError, "expected q, k, v, out, workspace");
    std::array<uint8_t*, 5> p;
    for (int i = 0; i < 5; ++i) {
        auto obj = PyTuple_GET_ITEM(tensors, i);
        if (!THPVariable_Check(obj)) return PyErr_Format(PyExc_TypeError, "expected tensor");
        p[i] = static_cast<uint8_t*>(THPVariable_Unpack(obj).data_ptr());
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("M12FA", [p, stream, rows, stride_s, heads, mode]() -> int {
        return m10(stream, p[0], p[1], p[2], p[3], p[4], rows, stride_s, heads, mode);
    });
    Py_RETURN_NONE;
}
extern "C" int m10cores();
static PyObject* cores(PyObject*, PyObject*) { return PyLong_FromLong(m10cores()); }
static PyMethodDef methods[] = {{"launch", launch, METH_VARARGS, nullptr}, {"cores", cores, METH_NOARGS, nullptr}, {}};
static PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_m12", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__m12() { return PyModule_Create(&mod); }
