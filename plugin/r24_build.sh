set -eu
src="$(cd "$(dirname "$0")" && pwd)"
C="${H3_CATLASS_ROOT:-$src/third_party/catlass}"
A="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.1}"
P="${H3_PYTHON_ROOT:-/usr/local/python3.12.16}"
L="$P/lib/python3.12/site-packages"
PYINC="${H3_PYTHON_INC:-$P/include/python3.12}"
TDIR="${H3_TORCH_DIR:-$L/torch}"
TNPU="${H3_TORCH_NPU_DIR:-$L/torch_npu}"
cd "$TMPDIR"
kernel="$src/r24_qkv.cpp"
"$A/aarch64-linux/bin/bisheng" -x asc --npu-arch=dav-2201 -DCATLASS_ARCH=2201 -O3 -std=c++17 -fPIC -shared -I"$C/include" -I"$A/include" "$kernel" -L"$A/lib64" -lascendcl -lruntime -lascendc_runtime -ltiling_api -lplatform -o r24_ops.so
g++ -O3 -std=c++17 -shared -fPIC -I"$PYINC" -I"$A/include" -I"$TDIR/include" -I"$TDIR/include/torch/csrc/api/include" -I"$TNPU/include" -I"$TNPU/include/third_party/acl/inc" "$src/r24_queue.cpp" -L. -L"$TNPU/lib" -L"$TDIR/lib" -L"$A/lib64" -l:r24_ops.so -ltorch_npu -ltorch_python -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN':"$TNPU/lib":"$TDIR/lib":"$A/lib64" -o _r24.so
