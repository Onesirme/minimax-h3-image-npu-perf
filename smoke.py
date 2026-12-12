"""Manual self-test for an already running server. No scoring or warm-up at launch."""
import argparse
import base64
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image


def request(url, body=None):
    msg = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(msg, timeout=1800) as res:
            return json.load(res)
    except urllib.error.HTTPError as error:
        detail = error.read(1024).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from {url}: {detail}") from error


def validate(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.format != "PNG" or im.size != (4096, 4096) or getattr(im, "n_frames", 1) != 1:
            raise ValueError(f"expected one 4096x4096 PNG, got {im.format} {im.size}")
        im.verify()
    with Image.open(io.BytesIO(raw)) as im:
        im.load()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", help="explicit model ID or alias (default: first /v1/models ID)")
    parser.add_argument("--output", type=Path, default=Path("runs/sample.png"))
    args = parser.parse_args()
    endpoint = args.url.rstrip("/")
    name = args.model or request(endpoint + "/v1/models")["data"][0]["id"]
    payload = dict(model=name, prompt=args.prompt, size="4096x4096", n=1, seed=args.seed,
                   generator_device="cpu", num_inference_steps=6, guidance_scale=1,
                   response_format="b64_json", output_format="png")
    start = time.perf_counter()
    data = request(endpoint + "/v1/images/generations", payload)["data"]
    elapsed = time.perf_counter() - start
    if len(data) != 1:
        raise ValueError(f"expected one result, got {len(data)}")
    raw = base64.b64decode(data[0]["b64_json"], validate=True)
    validate(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(raw)
    print(f"PNG 4096x4096, {elapsed:.3f}s client time (unofficial), {args.output}")
