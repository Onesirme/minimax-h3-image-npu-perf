#!/usr/bin/env bash
set -eo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
mapfile -t dirs < <("${PYTHON:-python3}" "$src/vae_ascendc.py")
[[ ${#dirs[@]} -eq 5 ]]
bundle=${dirs[0]}
root=${dirs[1]}
bisheng="$root/aarch64-linux/bin/bisheng"
[[ -x "$bisheng" ]] || bisheng="bisheng"
torch=${dirs[2]}
npu=${dirs[3]}
mkdir -p "$(dirname "$bundle")"
if [[ ! -f "$bundle/_h3_vae_ext.so" ]]; then
    stage="$(mktemp -d "$bundle.XXXXXXXX")"
    "$bisheng" -x asc --npu-arch=dav-2201 -O3 -std=c++17 -fPIC -shared "$src/vae_ops.cpp" \
        -I"$root/include" -L"$root/lib64" -lascendcl -lruntime -lascendc_runtime -o "$stage/vae_ops_m42.so"
    catlass=${H3_CATLASS_ROOT:-$src/third_party/catlass}
    "$bisheng" -x asc --npu-arch=dav-2201 -DCATLASS_ARCH=2201 -O3 -std=c++17 -fPIC -shared \
        -I"$catlass/include" -I"$root/include" "$src/vae_w1_swiglu.cpp" -L"$root/lib64" \
        -lascendcl -lruntime -lascendc_runtime -ltiling_api -lplatform -o "$stage/vae_w1_swiglu.so"
    "$bisheng" -x asc --npu-arch=dav-2201 -DCATLASS_ARCH=2201 -O3 -std=c++17 -fPIC -shared \
        -I"$catlass/include" -I"$root/include" "$src/vae_fused_gemm.cpp" -L"$root/lib64" \
        -lascendcl -lruntime -lascendc_runtime -ltiling_api -lplatform -o "$stage/vae_fused_gemm.so"
    "$bisheng" -x asc --npu-arch=dav-2201 -DCATLASS_ARCH=2201 -O3 -std=c++17 -fPIC -shared \
        -I"$catlass/include" -I"$root/include" "$src/vae_fa261.cpp" -L"$root/lib64" \
        -lascendcl -lruntime -lascendc_runtime -ltiling_api -lplatform -o "$stage/vae_fa261.so"
    g++ -std=c++17 -O3 -shared -fPIC -I"${dirs[4]}" -I"$root/include" \
        -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
        -I"$npu/include" -I"$npu/include/third_party/acl/inc" "$src/vae_queue.cpp" \
        -L"$stage" -L"$npu/lib" -L"$torch/lib" -L"$root/lib64" -l:vae_ops_m42.so -l:vae_w1_swiglu.so -l:vae_fused_gemm.so -l:vae_fa261.so \
        -ltorch_npu -ltorch_python -ltorch_cpu -lc10 -lascendcl \
        "-Wl,-rpath,\$ORIGIN:$npu/lib:$torch/lib:$root/lib64" -o "$stage/_h3_vae_ext.so"
    mv "$stage" "$bundle"
fi
echo "$bundle/_h3_vae_ext.so"
