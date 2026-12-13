"""CPU-only 4K RGB post-processing timings using the installed Omni encoder."""
import io
import json
import os
from pathlib import Path
from statistics import median
import struct
from time import perf_counter_ns
import zlib
from concurrent.futures import ThreadPoolExecutor

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])

import numpy as np
import PIL.Image
import pybase64


def load_encoder():
    # Load only the PNG section so this CPU probe never imports the NPU runtime.
    path = Path("/vllm-workspace/vllm-omni/vllm_omni/entrypoints/openai/image_api_utils.py")
    source = path.read_text()
    section = source[source.index("_UNCOMPRESSED_PNG_MODES ="):source.index("def validate_layered_layers(")]
    scope = dict(np=np, PIL=PIL, struct=struct, zlib=zlib, ThreadPoolExecutor=ThreadPoolExecutor)
    exec(compile(section, str(path), "exec"), scope)
    assert scope["_PNG_THREADS"] <= 8
    return scope["encode_png_uncompressed"]


def measure(name, fn):
    result = fn()  # warmup
    samples = []
    for _ in range(11):
        del result
        start = perf_counter_ns()
        result = fn()
        samples.append((perf_counter_ns() - start) / 1e6)
    print(name, "median_ms", median(samples), "samples_ms", samples, flush=True)
    return result


def main():
    encode = load_encoder()
    rgb = np.random.default_rng(42).integers(256, size=(4096, 4096, 3), dtype=np.uint8)
    image = measure("numpy_to_pil", lambda: PIL.Image.fromarray(rgb))
    png = measure("encode_png_uncompressed", lambda: encode(image))
    with PIL.Image.open(io.BytesIO(png)) as decoded:
        assert np.array_equal(rgb, np.asarray(decoded))
    raw = np.zeros((4096, 4096 * 3 + 1), dtype=np.uint8)
    raw[:, 1:] = rgb.reshape(4096, -1)
    measure("adler32", lambda: zlib.adler32(raw))
    b64 = measure("pybase64.b64encode", lambda: pybase64.b64encode(png))
    payload = {"data": [{"b64_json": b64.decode("utf-8")}]}
    body = measure("json.dumps", lambda: json.dumps(payload))
    print("png_bytes", len(png), "base64_bytes", len(b64), "json_chars", len(body))


if __name__ == "__main__":
    main()
