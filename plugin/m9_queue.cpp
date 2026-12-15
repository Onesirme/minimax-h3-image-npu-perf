#include <Python.h>
#include <array>
#include <torch/csrc/autograd/python_variable.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" {
int m9_strassen_fc1_apre(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, int, uint32_t, uint32_t, uint32_t);
int m9(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, int);
int m9mm_ex(void*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, int, int);
int m9cores();
int m9aiv();
int m9_strassen_bpre(void*, uint8_t*, uint8_t*, int);
int m9_strassen_apre(void*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t, int, uint32_t, uint32_t, uint32_t);
int m9_strassen_fc1(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, int, uint32_t, uint32_t, uint32_t);
int m9_fc1_tail(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, int);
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

static PyObject* launch(PyObject*, PyObject* args) {
    PyObject* tensors;
    int rows, nz;
    if (!PyArg_ParseTuple(args, "Oii", &tensors, &rows, &nz)) return nullptr;
    std::array<uint8_t*, 4> p;
    if (!unpack_ptrs(tensors, p)) return nullptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("M9Fc1", [p, stream, rows, nz]() -> int {
        return m9(stream, p[0], p[1], p[2], p[3], rows, nz);
    });
    Py_RETURN_NONE;
}

static PyObject* launch_mm(PyObject*, PyObject* args) {
    PyObject* tensors;
    int rows, k, cores = 0, flip = 0;
    if (!PyArg_ParseTuple(args, "Oii|ii", &tensors, &rows, &k, &cores, &flip)) return nullptr;
    std::array<uint8_t*, 3> p;
    if (!unpack_ptrs(tensors, p)) return nullptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("M25Gemm", [p, stream, rows, k, cores, flip]() -> int {
        return m9mm_ex(stream, p[0], p[1], p[2], rows, k, cores, flip);
    });
    Py_RETURN_NONE;
}

static PyObject* strassen_bpre(PyObject*, PyObject* args) {
    PyObject* tensors;
    int cores = 0;
    if (!PyArg_ParseTuple(args, "O|i", &tensors, &cores)) return nullptr;
    std::array<uint8_t*, 2> p;
    if (!unpack_ptrs(tensors, p)) return nullptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("M9StrassenBPre", [p, stream, cores]() -> int {
        return m9_strassen_bpre(stream, p[0], p[1], cores);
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
    at_npu::native::OpCommand::RunOpApi("M9StrassenAPre", [p, stream, cap_hm, src_row, dst_row, hm, cores, row_begin, row_count, total]() -> int {
        return m9_strassen_apre(stream, p[0], p[1], cap_hm, src_row, dst_row, hm, cores, row_begin, row_count, total);
    });
    Py_RETURN_NONE;
}

static PyObject* strassen_fc1(PyObject*, PyObject* args) {
    PyObject* tensors;
    unsigned int cap_hm, s0, hm0, s1, hm1, s2, hm2, n0 = 0, n1 = 0, n2 = 0;
    int cores = m9cores();
    if (!PyArg_ParseTuple(args, "OIIIIIII|iIII", &tensors, &cap_hm, &s0, &hm0, &s1, &hm1, &s2, &hm2,
                          &cores, &n0, &n1, &n2))
        return nullptr;
    std::array<uint8_t*, 7> p;
    if (!unpack_ptrs(tensors, p)) return nullptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("M9StrassenFc1", [p, stream, cap_hm, s0, hm0, s1, hm1, s2, hm2, cores, n0, n1, n2]() -> int {
        return m9_strassen_fc1(stream, p[0], p[1], p[2], p[3], p[4], p[5], p[6], cap_hm, s0, hm0, s1, hm1, s2, hm2, cores,
            n0 ? n0 : 2 * hm0, n1 ? n1 : 2 * hm1, n2 ? n2 : 2 * hm2);
    });
    Py_RETURN_NONE;
}

static PyObject* strassen_fc1_apre(PyObject*, PyObject* args) {
    PyObject* tensors;
    unsigned int cap_hm, s0, hm0, s1, hm1, s2, hm2, n0 = 0, n1 = 0, n2 = 0;
    int cores = m9cores();
    if (!PyArg_ParseTuple(args, "OIIIIIII|iIII", &tensors, &cap_hm, &s0, &hm0, &s1, &hm1, &s2, &hm2,
                          &cores, &n0, &n1, &n2))
        return nullptr;
    std::array<uint8_t*, 8> p;
    if (!unpack_ptrs(tensors, p)) return nullptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("M9StrassenFc1APre", [p, stream, cap_hm, s0, hm0, s1, hm1, s2, hm2, cores, n0, n1, n2]() -> int {
        return m9_strassen_fc1_apre(stream, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], cap_hm, s0, hm0, s1, hm1, s2, hm2, cores,
            n0 ? n0 : 2 * hm0, n1 ? n1 : 2 * hm1, n2 ? n2 : 2 * hm2);
    });
    Py_RETURN_NONE;
}

static PyObject* fc1_tail(PyObject*, PyObject* args) {
    PyObject* tensors;
    unsigned int m_rows;
    int cores = 0;
    if (!PyArg_ParseTuple(args, "OI|i", &tensors, &m_rows, &cores)) return nullptr;
    std::array<uint8_t*, 4> p;
    if (!unpack_ptrs(tensors, p)) return nullptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("M9Fc1Tail", [p, stream, m_rows, cores]() -> int {
        return m9_fc1_tail(stream, p[0], p[1], p[2], p[3], m_rows, cores);
    });
    Py_RETURN_NONE;
}

static PyObject* cores(PyObject*, PyObject*) { return PyLong_FromLong(m9cores()); }
static PyObject* aiv(PyObject*, PyObject*) { return PyLong_FromLong(m9aiv()); }

static PyMethodDef methods[] = {
    {"launch", launch, METH_VARARGS, nullptr},
    {"launch_mm", launch_mm, METH_VARARGS, nullptr},
    {"strassen_bpre", strassen_bpre, METH_VARARGS, nullptr},
    {"strassen_apre", strassen_apre, METH_VARARGS, nullptr},
    {"strassen_fc1", strassen_fc1, METH_VARARGS, nullptr},
    {"strassen_fc1_apre", strassen_fc1_apre, METH_VARARGS, nullptr},
    {"fc1_tail", fc1_tail, METH_VARARGS, nullptr},
    {"cores", cores, METH_NOARGS, nullptr},
    {"aiv", aiv, METH_NOARGS, nullptr},
    {}
};
static PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_m9", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__m9() {
    auto module = PyModule_Create(&mod);
    if (!module) return nullptr;
    if (PyModule_AddIntConstant(module, "STRASSEN_HALF_ALIGN", 16) < 0) {
        Py_DECREF(module);
        return nullptr;
    }
    return module;
}
