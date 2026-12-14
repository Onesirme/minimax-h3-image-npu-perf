"""Pin to CPU 0 via coord compile. Exclude input creation and validation from timings."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import statistics
import sys
from time import perf_counter

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"plugin"))
import direct_png as png


def bench():
    assert os.sched_getaffinity(0) == {0}
    assert png._library() and os.getenv("H3_STORED_PNG", "1") == "1"
    rng = np.random.default_rng(26)
    old, new = [], []
    rgb = np.empty((4096, 4096, 3), np.uint8)
    png._png_buffer(4096, 4096)
    for i in range(15):
        rgb[:] = rng.integers(256, size=rgb.shape, dtype=np.uint8)
        t = perf_counter()
        ref = png.direct_png(rgb)
        mid = perf_counter()
        expected = png.pybase64.b64encode(ref).decode("ascii")
        end = perf_counter()
        text, packed = png.encode_png(rgb)
        done = perf_counter()
        old.append((end-t)*1000)
        new.append((done-end)*1000)
        raw = base64.b64decode(text, validate=True)
        assert text == expected and raw == ref
        digest = hashlib.sha256(rgb).hexdigest()
        with Image.open(io.BytesIO(raw)) as image:
            assert image.mode == 'RGB' and hashlib.sha256(image.tobytes()).hexdigest() == digest
        print(json.dumps(dict(index=i, old_ms=old[-1], new_ms=new[-1], old_png_ms=(mid-t)*1000,
                              new_png_ms=(packed-end)*1000, rgb_sha256=digest, png_bytes=len(raw),
                              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
        del raw, text, expected, ref
    print('EXACT 15/15', 'OLD_MS', statistics.mean(old), 'NEW_MS', statistics.mean(new))


if __name__ == '__main__':
    bench()
