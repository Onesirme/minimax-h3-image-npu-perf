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
if [ "$1" = sanity ]; then
    ex="$C/examples/28_matmul_silu/matmul_silu.cpp"
    {
        sed '/#include "golden.hpp"/,$d' "$ex"
        echo '#include "tiling/platform/platform_ascendc.h"'
        echo 'using namespace Catlass;
extern "C" int m9cores() { return platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic(); }
extern "C" int m9(void *stream, uint8_t *deviceA, uint8_t *deviceB, uint8_t *deviceD, uint8_t *ws, uint32_t m, int nz) {
    uint32_t k=5376,n=14336;
    using LayoutA=layout::RowMajor;
    using LayoutB=layout::RowMajor;
    using LayoutC=layout::RowMajor;'
        sed -n '/auto aicCoreNum =/,/MatmulAdapter matmulOp;/p' "$ex" | sed 's/options.problemShape/GemmCoord{m,n,k}/; /if (m > n)/d'
        echo '    matmulOp.Initialize(arguments,ws,stream);
    return int(matmulOp.Run(stream,aicCoreNum,0));
}'
    } > sanity.cpp
    kernel="sanity.cpp"
else
    kernel="$src/m9_fc1.cpp"
fi
"$A/aarch64-linux/bin/bisheng" -x asc --npu-arch=dav-2201 -DCATLASS_ARCH=2201 -O3 -std=c++17 -fPIC -shared -I"$C/include" -I"$A/include" "$kernel" -L"$A/lib64" -lascendcl -lruntime -lascendc_runtime -ltiling_api -lplatform -o m9_ops.so
g++ -O3 -std=c++17 -shared -fPIC -I"$PYINC" -I"$A/include" -I"$TDIR/include" -I"$TDIR/include/torch/csrc/api/include" -I"$TNPU/include" -I"$TNPU/include/third_party/acl/inc" "$src/m9_queue.cpp" -L. -L"$TNPU/lib" -L"$TDIR/lib" -L"$A/lib64" -l:m9_ops.so -ltorch_npu -ltorch_python -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN':"$TNPU/lib":"$TDIR/lib":"$A/lib64" -o _m9.so
