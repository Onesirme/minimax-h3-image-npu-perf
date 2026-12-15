// Queue on the caller's NPU stream. No Python objects cross into the worker.
#include <Python.h>
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include <torch/csrc/autograd/python_variable.h>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

using Ptr = uint8_t*;
using at_npu::native::OpCommand;
extern "C" {
int aiv();
void peer_add_bf16(int, void*, Ptr, Ptr, Ptr, int);
void pack(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, int, int, int, int, int, float);
void gate(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, int, int, float, int, int, int);
void gate_p2p(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, int, int, float, int, int, int);
void gate_p2p_strassen(int, void*, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr,
                       int, int, float, int, int, int, const int*);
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

static PyObject* queued_peer_add_bf16(PyObject*, PyObject* args) {
    int cores, numel;
    PyObject* ts;
    unsigned long long addr;
    if (!PyArg_ParseTuple(args, "iOKi", &cores, &ts, &addr, &numel)) return nullptr;
    const Args<2> a(ts);
    if (cores <= 0 || !addr || numel <= 0 || numel % 16 ||
        a.owners[0].device() != a.owners[1].device())
        throw std::invalid_argument("invalid peer add launch");
    for (const auto& tensor : a.owners) {
        if (tensor.device().type() != c10::DeviceType::PrivateUse1 ||
            tensor.scalar_type() != at::kBFloat16 || !tensor.is_contiguous() ||
            tensor.numel() < numel)
            throw std::invalid_argument("invalid BF16 peer add tensor");
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const auto p = a.ptr;
    OpCommand::RunOpApi("H3PeerAddBF16", [=]() -> int {
        peer_add_bf16(cores, stream, p[0], reinterpret_cast<Ptr>(addr), p[1], numel);
        return 0;
    });
    Py_RETURN_NONE;
}

static PyObject* queued_gate_p2p_peer(PyObject*, PyObject* args) {
    int cores, rows, step, gs, hs, ss;
    float eps;
    PyObject* ts;
    unsigned long long peer_ptr_u64 = 0;
    if (!PyArg_ParseTuple(args, "iOKiifiii", &cores, &ts, &peer_ptr_u64, &rows, &step, &eps, &gs, &hs, &ss))
        return nullptr;
    const Args<9> a(ts);
    const auto p = a.ptr;
    Ptr peer_ptr = reinterpret_cast<Ptr>(peer_ptr_u64);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    OpCommand::RunOpApi("H3GateP2PPeer", [cores, stream, p, peer_ptr, rows, step, eps, gs, hs, ss]() -> int {
        gate_p2p(cores, stream, p[0], p[1], p[2], peer_ptr, p[3], p[4], p[5], p[6], p[7], p[8],
                 rows, step, eps, gs, hs, ss);
        return 0;
    });
    Py_RETURN_NONE;
}

static PyObject* queued_gate_p2p_strassen(PyObject*, PyObject* args) {
    int cores, rows, step, gs, hs, ss;
    float eps;
    PyObject* ts;
    unsigned long long addr;
    std::array<int, 11> a;
    if (!PyArg_ParseTuple(args, "iOKiifiii" "ii" "(iiiiiiiii)", &cores, &ts, &addr,
                          &rows, &step, &eps, &gs, &hs, &ss, &a[0], &a[1],
                          &a[2], &a[3], &a[4], &a[5], &a[6], &a[7], &a[8], &a[9], &a[10]))
        return nullptr;
    const Args<10> tensors(ts);
    const auto& y = tensors.owners[8];
    const auto& ws = tensors.owners[9];
    if (!addr || cores <= 0 || rows <= 0 || a[0] < 0 || a[1] <= 0 ||
        y.dim() != 2 || y.size(1) != 5376 || y.size(0) - a[0] < rows ||
        !y.is_contiguous() || !ws.is_contiguous() || ws.device() != y.device() ||
        y.scalar_type() != at::kBFloat16 || ws.scalar_type() != at::kBFloat16 ||
        ws.numel() < 4LL * a[1] * 2688)
        throw std::invalid_argument("invalid Strassen gate workspace");
    for (int k=2; k<11; k+=3) {
        int s=a[k], hm=a[k+1], dst=a[k+2];
        if (s < 0 || hm < 0 || dst < 0 || s+2LL*hm > y.size(0) || dst > a[1]-hm ||
            (hm && rows > hm))
            throw std::invalid_argument("invalid Strassen gate span");
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const auto p = tensors.ptr;
    OpCommand::RunOpApi("H3GateP2P5376Strassen", [=]() -> int {
        gate_p2p_strassen(cores, stream, p[0], p[1], p[2], reinterpret_cast<Ptr>(addr),
                          p[3], p[4], p[5], p[6], p[7], p[8], p[9],
                          rows, step, eps, gs, hs, ss, a.data());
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

static PyObject* can_access_peer(PyObject*, PyObject* args) {
    int dev_id = 0, peer_dev = 0;
    if (!PyArg_ParseTuple(args, "ii", &dev_id, &peer_dev)) return nullptr;
    int32_t can = 0;
    aclError rc = aclrtDeviceCanAccessPeer(&can, dev_id, peer_dev);
    return PyLong_FromLong((rc == ACL_SUCCESS && can != 0) ? 1 : 0);
}

static PyObject* enable_peer_access(PyObject*, PyObject* args) {
    int peer_dev = 0;
    if (!PyArg_ParseTuple(args, "i", &peer_dev)) return nullptr;
    aclError rc = aclrtDeviceEnablePeerAccess(peer_dev, 0);
    return PyLong_FromLong(static_cast<long>(rc));
}

static PyObject* alloc_ipc_bf16(PyObject*, PyObject* args) {
    long long rows = 0, cols = 0;
    int dev_id = 0, use_sio = 1;
    if (!PyArg_ParseTuple(args, "LLii", &rows, &cols, &dev_id, &use_sio)) return nullptr;
    if (rows <= 0 || cols <= 0) {
        PyErr_SetString(PyExc_ValueError, "rows and cols must be positive");
        return nullptr;
    }
    size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * 2ULL;
    void* ptr = nullptr;
    aclError rc = aclrtMalloc(&ptr, nbytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (rc != ACL_SUCCESS || !ptr) {
        PyErr_Format(PyExc_RuntimeError, "aclrtMalloc(%zu) failed rc=%d", nbytes, static_cast<int>(rc));
        return nullptr;
    }
    char key[128] = {0};
    rc = aclrtIpcMemGetExportKey(ptr, nbytes, key, sizeof(key),
                                 ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION);
    if (rc != ACL_SUCCESS) {
        aclrtFree(ptr);
        PyErr_Format(PyExc_RuntimeError, "aclrtIpcMemGetExportKey failed rc=%d", static_cast<int>(rc));
        return nullptr;
    }
    int attr_rc = 0;
    if (use_sio) {
        attr_rc = static_cast<int>(aclrtIpcMemSetAttr(
            key, ACL_RT_IPC_MEM_ATTR_ACCESS_LINK, ACL_RT_IPC_MEM_ATTR_ACCESS_LINK_SIO));
    }
    auto opts = torch::TensorOptions()
                    .dtype(at::kBFloat16)
                    .device(c10::Device(c10::DeviceType::PrivateUse1, dev_id));
    std::string key_copy(key);
    at::Tensor t = torch::from_blob(
        ptr, {rows, cols},
        [key_copy](void* p) {
            if (p != nullptr) {
                aclrtIpcMemClose(key_copy.c_str());
                aclrtFree(p);
            }
        },
        opts);
    PyObject* py_t = THPVariable_Wrap(t);
    PyObject* py_k = PyUnicode_FromString(key);
    PyObject* py_arc = PyLong_FromLong(attr_rc);
    PyObject* tup = PyTuple_Pack(3, py_t, py_k, py_arc);
    Py_DECREF(py_t);
    Py_DECREF(py_k);
    Py_DECREF(py_arc);
    return tup;
}

static PyObject* import_ipc_mem(PyObject*, PyObject* args) {
    const char* key = nullptr;
    if (!PyArg_ParseTuple(args, "s", &key)) return nullptr;
    void* peer_ptr = nullptr;
    aclError rc = aclrtIpcMemImportByKey(&peer_ptr, key, ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS);
    if (rc != ACL_SUCCESS || !peer_ptr) {
        PyErr_Format(PyExc_RuntimeError, "aclrtIpcMemImportByKey failed rc=%d", static_cast<int>(rc));
        return nullptr;
    }
    return PyLong_FromUnsignedLongLong(reinterpret_cast<unsigned long long>(peer_ptr));
}

static PyObject* close_ipc_mem(PyObject*, PyObject* args) {
    const char* key = nullptr;
    if (!PyArg_ParseTuple(args, "s", &key)) return nullptr;
    aclrtIpcMemClose(key);
    Py_RETURN_NONE;
}

static PyObject* create_export_notify(PyObject*, PyObject*) {
    aclrtNotify n = nullptr;
    aclError rc = aclrtCreateNotify(&n, 0);
    if (rc != ACL_SUCCESS || !n) {
        PyErr_Format(PyExc_RuntimeError, "aclrtCreateNotify failed rc=%d", static_cast<int>(rc));
        return nullptr;
    }
    char key[128] = {0};
    rc = aclrtNotifyGetExportKey(n, key, sizeof(key), ACL_RT_NOTIFY_EXPORT_FLAG_DISABLE_PID_VALIDATION);
    if (rc != ACL_SUCCESS) {
        aclrtDestroyNotify(n);
        PyErr_Format(PyExc_RuntimeError, "aclrtNotifyGetExportKey failed rc=%d", static_cast<int>(rc));
        return nullptr;
    }
    PyObject* py_h = PyLong_FromUnsignedLongLong(reinterpret_cast<unsigned long long>(n));
    PyObject* py_k = PyUnicode_FromString(key);
    PyObject* tup = PyTuple_Pack(2, py_h, py_k);
    Py_DECREF(py_h);
    Py_DECREF(py_k);
    return tup;
}

static PyObject* import_notify(PyObject*, PyObject* args) {
    const char* key = nullptr;
    if (!PyArg_ParseTuple(args, "s", &key)) return nullptr;
    aclrtNotify n = nullptr;
    aclError rc = aclrtNotifyImportByKey(&n, key, ACL_RT_NOTIFY_IMPORT_FLAG_ENABLE_PEER_ACCESS);
    if (rc != ACL_SUCCESS || !n) {
        PyErr_Format(PyExc_RuntimeError, "aclrtNotifyImportByKey failed rc=%d", static_cast<int>(rc));
        return nullptr;
    }
    return PyLong_FromUnsignedLongLong(reinterpret_cast<unsigned long long>(n));
}

static PyObject* destroy_notify(PyObject*, PyObject* args) {
    unsigned long long h = 0;
    if (!PyArg_ParseTuple(args, "K", &h)) return nullptr;
    if (h != 0) {
        aclrtDestroyNotify(reinterpret_cast<aclrtNotify>(h));
    }
    Py_RETURN_NONE;
}

static PyObject* queued_record_notify(PyObject*, PyObject* args) {
    unsigned long long h = 0;
    if (!PyArg_ParseTuple(args, "K", &h)) return nullptr;
    auto n = reinterpret_cast<aclrtNotify>(h);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    OpCommand::RunOpApi("H3RecNotify", [n, stream]() -> int {
        return static_cast<int>(aclrtRecordNotify(n, stream));
    });
    Py_RETURN_NONE;
}

static PyObject* queued_wait_notify(PyObject*, PyObject* args) {
    unsigned long long h = 0;
    if (!PyArg_ParseTuple(args, "K", &h)) return nullptr;
    auto n = reinterpret_cast<aclrtNotify>(h);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    OpCommand::RunOpApi("H3WaitNotify", [n, stream]() -> int {
        return static_cast<int>(aclrtWaitAndResetNotify(n, stream, 0));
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

extern "C" void boundary_norm(int,void*,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,int,int,float,int,int,int,bool);

static PyObject* queued_boundary_norm(PyObject*, PyObject* args) {
    int cores, final;
    float eps;
    PyObject* ts;
    if (!PyArg_ParseTuple(args, "iOfp", &cores, &ts, &eps, &final)) return nullptr;
    const Args<8> a(ts);
    const auto& v=a.owners;
    const int width=5376;
    const int rows=v[0].size(0);
    if (cores<=0 || rows<=0 || rows>98304 || v[0].dim()!=2 || v[0].size(1)!=width ||
        v[2].sizes()!=v[0].sizes() || v[7].sizes()!=v[0].sizes() ||
        v[3].numel()!=width || v[6].numel()!=rows ||
        (v[6].scalar_type()!=at::kInt && v[6].scalar_type()!=at::kLong))
        throw std::invalid_argument("invalid boundary norm shape");
    for (int j=0;j<8;++j) {
        const auto& t=v[j];
        bool table=j==1 || j==4 || j==5;
        if (t.device().type()!=c10::DeviceType::PrivateUse1 || t.device()!=v[0].device() ||
            (j!=6 && t.scalar_type()!=(j==7 && final ? at::kFloat : at::kBFloat16)) ||
            (table ? t.dim()!=2 || t.size(1)!=width || t.stride(1)!=1 || t.size(0)==0
                   : !t.is_contiguous()))
            throw std::invalid_argument("invalid boundary norm tensor");
    }
    if (v[4].size(0)!=v[5].size(0) || (final && v[4].size(0)!=1))
        throw std::invalid_argument("invalid boundary norm modulation");
    int step=v[6].element_size()/4, gs=v[1].stride(0), ss=v[4].stride(0), ts0=v[5].stride(0);
    auto stream=c10_npu::getCurrentNPUStream().stream(false);
    const auto p=a.ptr;
    OpCommand::RunOpApi("H3BoundaryNorm", [=]() -> int {
        boundary_norm(cores,stream,p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],
                      rows,step,eps,gs,ss,ts0,final);
        return 0;
    });
    Py_RETURN_NONE;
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
    {"queued_boundary_norm", checked<queued_boundary_norm>, METH_VARARGS, nullptr},
    {"aiv", core_count, METH_NOARGS, nullptr},
    {"queued_pack", checked<queued_pack>, METH_VARARGS, nullptr},
    {"queued_gate", checked<queued_gate>, METH_VARARGS, nullptr},
    {"queued_gate_p2p", checked<queued_gate_p2p>, METH_VARARGS, nullptr},
    {"queued_peer_add_bf16", checked<queued_peer_add_bf16>, METH_VARARGS, nullptr},
    {"queued_gate_p2p_peer", checked<queued_gate_p2p_peer>, METH_VARARGS, nullptr},
    {"queued_gate_p2p_strassen", checked<queued_gate_p2p_strassen>, METH_VARARGS, nullptr},
    {"queued_unpack", checked<queued_unpack>, METH_VARARGS, nullptr},
    {"can_access_peer", checked<can_access_peer>, METH_VARARGS, nullptr},
    {"enable_peer_access", checked<enable_peer_access>, METH_VARARGS, nullptr},
    {"alloc_ipc_bf16", checked<alloc_ipc_bf16>, METH_VARARGS, nullptr},
    {"import_ipc_mem", checked<import_ipc_mem>, METH_VARARGS, nullptr},
    {"close_ipc_mem", checked<close_ipc_mem>, METH_VARARGS, nullptr},
    {"create_export_notify", checked<create_export_notify>, METH_NOARGS, nullptr},
    {"import_notify", checked<import_notify>, METH_VARARGS, nullptr},
    {"destroy_notify", checked<destroy_notify>, METH_VARARGS, nullptr},
    {"queued_record_notify", checked<queued_record_notify>, METH_VARARGS, nullptr},
    {"queued_wait_notify", checked<queued_wait_notify>, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_h3_ascendc_ext", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__h3_ascendc_ext() {
    PyObject* module = PyModule_Create(&mod);
    if (!module) return nullptr;
    // PeerHBMContext allocates one ready notify per chunk per ping-pong buffer.
    if (PyModule_AddIntConstant(module, "PEER_MAX_CHUNKS", 20) < 0) {
        Py_DECREF(module);
        return nullptr;
    }
    return module;
}
