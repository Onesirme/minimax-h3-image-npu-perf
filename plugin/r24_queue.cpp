#include <Python.h>
#include <array>
#include <torch/csrc/autograd/python_variable.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" int r24cores();
extern "C" int r24(void*, uint8_t**, const int*, float, int, int);

static PyObject* launch(PyObject*, PyObject* args) {
    PyObject *tensors, *dims;
    float eps;
    int fp16;
    int cores = 0;
    if (!PyArg_ParseTuple(args, "OOfi|i", &tensors, &dims, &eps, &fp16, &cores)) return nullptr;
    if (cores < 0 || cores > r24cores()) return PyErr_Format(PyExc_ValueError, "invalid cores");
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
    at_npu::native::OpCommand::RunOpApi("R24QkvPack", [p,stream,meta,eps,fp16,cores]() mutable -> int {
        return r24(stream,p.data(),meta.data(),eps,fp16,cores);
    });
    Py_RETURN_NONE;
}
static PyObject* cores(PyObject*,PyObject*) { return PyLong_FromLong(r24cores()); }

extern "C" {
int r24aiv();
int r24_strassen_bpre(void*, uint8_t*, uint8_t*, int);
int r24_strassen_apre(void*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t, int, uint32_t, uint32_t, uint32_t);
int r24_pack(void*, uint8_t**, const int*, float, int, int, int, int, int, int);
}

template<size_t N>
static bool unpack_ptrs(PyObject* tensors, std::array<uint8_t*, N>& out) {
    if (!PyTuple_Check(tensors) || PyTuple_GET_SIZE(tensors) != static_cast<Py_ssize_t>(N)) {
        PyErr_Format(PyExc_ValueError, "expected %zu tensors", N);
        return false;
    }
    for (size_t i = 0; i < N; ++i) {
        auto obj = PyTuple_GET_ITEM(tensors, i);
        if (!THPVariable_Check(obj)) {
            PyErr_Format(PyExc_TypeError, "expected tensor");
            return false;
        }
        out[i] = static_cast<uint8_t*>(THPVariable_Unpack(obj).data_ptr());
    }
    return true;
}

static PyObject* strassen_bpre(PyObject*, PyObject* args) {
    PyObject* tensors;
    int cores = 0;
    if (!PyArg_ParseTuple(args, "O|i", &tensors, &cores)) return nullptr;
    std::array<uint8_t*, 2> p;
    if (!unpack_ptrs(tensors, p)) return nullptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("R24StrassenBPre", [p, stream, cores]() -> int {
        return r24_strassen_bpre(stream, p[0], p[1], cores);
    });
    Py_RETURN_NONE;
}

static PyObject* strassen_apre(PyObject*, PyObject* args) {
    PyObject* tensors;
    unsigned int cap_hm, src_row, dst_row, hm;
    int cores = 0;
    unsigned int row_begin = 0, row_count = 0, total = 0;
    if (!PyArg_ParseTuple(args, "OIIII|iIII", &tensors, &cap_hm, &src_row, &dst_row, &hm,
                          &cores, &row_begin, &row_count, &total)) return nullptr;
    if (!total) total = 2 * hm;
    if (PyTuple_GET_SIZE(args) < 8) row_count = hm;
    if (total < hm || total > 2 * hm || row_begin > hm || row_count > hm - row_begin || dst_row > cap_hm || hm > cap_hm - dst_row) {
        PyErr_SetString(PyExc_ValueError, "invalid Strassen row range");
        return nullptr;
    }
    std::array<uint8_t*, 2> p;
    if (!unpack_ptrs(tensors, p)) return nullptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("R24StrassenAPre", [p, stream, cap_hm, src_row, dst_row, hm, cores, row_begin, row_count, total]() -> int {
        return r24_strassen_apre(stream, p[0], p[1], cap_hm, src_row, dst_row, hm, cores, row_begin, row_count, total);
    });
    Py_RETURN_NONE;
}

// Modes: 0 production grid, 1 Strassen, 2 remaining tails, 3 full exact nZ.
static PyObject* pack(PyObject*, PyObject* args) {
    PyObject *tensors, *dims;
    float eps;
    int fp16, cap, cores, nb, sw, mode;
    if (!PyArg_ParseTuple(args, "OOfiiiiii", &tensors, &dims, &eps, &fp16, &cap, &cores,
                          &nb, &sw, &mode)) return nullptr;
    if (!PyTuple_Check(dims) || PyTuple_GET_SIZE(dims)!=9 || mode<0 || mode>3 ||
        cores<0 || cores>r24cores() ||
        (!(nb==1 && sw==6 && cores>0 && cores<=20) &&
         ((nb!=2 && nb!=3) || (sw!=3 && sw!=4))))
        return PyErr_Format(PyExc_ValueError, "invalid QKV launch dimensions");
    std::array<uint8_t*,11> p;
    if (!unpack_ptrs(tensors, p)) return nullptr;
    std::array<int,9> meta;
    for (int i=0; i<9; ++i) {
        auto dim = PyLong_AsLong(PyTuple_GET_ITEM(dims,i));
        if (PyErr_Occurred()) return nullptr;
        if (dim<0 || dim>98304) return PyErr_Format(PyExc_ValueError, "invalid dimension");
        meta[i] = static_cast<int>(dim);
    }
    int base=0, hm=0;
    for (int i=0; i<3; ++i) {
        if (meta[i]%128 || meta[i]-base<meta[i+3] || meta[i+6]>meta[i+3])
            return PyErr_Format(PyExc_ValueError, "invalid span");
        base=meta[i];
        if (meta[i+3]>=256) hm+=(meta[i+3]+1)/2;
    }
    if (mode==1 && hm>cap) return PyErr_Format(PyExc_ValueError, "short activation workspace");
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("R24QkvSpanPack", [=]() mutable -> int {
        return r24_pack(stream,p.data(),meta.data(),eps,fp16,cap,cores,nb,sw,mode);
    });
    Py_RETURN_NONE;
}

static PyObject* aiv(PyObject*, PyObject*) { return PyLong_FromLong(r24aiv()); }
static PyMethodDef methods[] = {
    {"launch",launch,METH_VARARGS,nullptr},
    {"cores",cores,METH_NOARGS,nullptr},
    {"aiv",aiv,METH_NOARGS,nullptr},
    {"strassen_bpre",strassen_bpre,METH_VARARGS,nullptr},
    {"strassen_apre",strassen_apre,METH_VARARGS,nullptr},
    {"pack",pack,METH_VARARGS,nullptr},
    {}
};
static PyModuleDef mod = {PyModuleDef_HEAD_INIT,"_r24",nullptr,-1,methods};
PyMODINIT_FUNC PyInit__r24() {
    auto module = PyModule_Create(&mod);
    if (!module) return nullptr;
    if (PyModule_AddIntConstant(module, "STRASSEN_HALF_ALIGN", 1) < 0) {
        Py_DECREF(module);
        return nullptr;
    }
    return module;
}
