set -eu
ROOT=$(cd "$(dirname "$0")" && pwd)
OUT=${TMPDIR:-/tmp}
A=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.1}
C=${H3_CATLASS_ROOT:-/workspace/.op_coord/tmp/catlass}
F=${H3_FA3_ROOT:-/workspace/.op_coord/tmp/flash_attn_npu_3/flash_attn_npu_3}
PINC=${H3_PYTHON_INC:-/usr/local/python3.12.16/include/python3.12}
TORCH_DIR=${H3_TORCH_DIR:-/usr/local/python3.12.16/lib/python3.12/site-packages/torch}
TORCH_NPU_DIR=${H3_TORCH_NPU_DIR:-/usr/local/python3.12.16/lib/python3.12/site-packages/torch_npu}

$A/aarch64-linux/bin/bisheng -x asc --npu-arch=dav-2201 -DCATLASS_ARCH=2201 -O3 -std=c++17 -fPIC -shared   -I"$ROOT" -I"$F" -I"$C/include" -I"$A/include" "$ROOT/m12_fa.cpp"   -L"$A/lib64" -lascendcl -lruntime -lascendc_runtime -ltiling_api -lplatform -o "$OUT/m12_ops.so"

g++ -O3 -std=c++17 -shared -fPIC -I"$PINC" -I"$A/include"   -I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include"   -I"$TORCH_NPU_DIR/include" -I"$TORCH_NPU_DIR/include/third_party/acl/inc"   "$ROOT/m12_queue.cpp" -L"$OUT" -L"$TORCH_NPU_DIR/lib" -L"$TORCH_DIR/lib" -L"$A/lib64"   -l:m12_ops.so -ltorch_npu -ltorch_python -ltorch_cpu -lc10 -lascendcl   -Wl,-rpath,'$ORIGIN':"$TORCH_NPU_DIR/lib":"$TORCH_DIR/lib":"$A/lib64" -o "$OUT/_m12.so"
