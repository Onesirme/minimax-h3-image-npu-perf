"""TP2 1+15 HTTP simulation. Run under coord.py bench with taskset -c 0."""
import asyncio
import base64
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import traceback

import aiohttp
import numpy as np
import psutil
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("R21_OUT", Path(os.getenv("TMPDIR", ".")) / "v12_r22d"))
MODEL = Path("/workspace/model_weights/MiniMax-H3-Image")
REF = OUT.parent / "v12_wave_eval/ref_zh4k-002.png"
SOLO_REF = OUT.parent / "v11_final_eval/v11_zh4k-001.png"
SOLO = OUT / "solo_zh4k-001.png"
PNG = OUT / "wave3_15img_002.png"
LOG = OUT / "server.log"
RESULT = OUT / "result.json"
clock = time.monotonic


def payloads():
    from tokenizers import Tokenizer
    data = [json.loads(s) for s in Path("/workspace/h3-eval/prompts.jsonl").read_text().splitlines() if s.strip()]
    print("INPUT", [(x["session_id"], x["extra"]["seed"]) for x in data[:2]])
    tok = Tokenizer.from_file(str(MODEL / "tokenizer/tokenizer.json"))

    def count(text):
        return len(tok.encode(text, add_special_tokens=False).ids)

    bodies, pads = [], []
    for i in range(1, 16):
        j = (i - 1) % 2
        case = data[j]
        prompt = case["text"]
        long = i >= 5 and i % 2 == 1
        if long:
            prompt += "。" + "远处天空色彩柔和，近景细节清晰，光影自然，画面层次丰富。" * 10
        # Solo presentation lengths of the two public cases are 120 and 104.
        used = 16384 + (120, 104)[j] + count(prompt) - count(case["text"])
        pads.append((used + 255) // 256 * 256)
        assert pads[-1] == (16896 if long else 16640), (i, used, pads)
        bodies.append(dict(model="MiniMax-H3-Image", prompt=prompt, **case["extra"]))
    print("TOKENIZER_PADDED", pads, "REF", REF.is_file())
    return bodies, pads


class Monitor(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.root = psutil.Process(pid)
        self.phase = "startup"
        self.stop_event = threading.Event()
        self.peaks = {}
        self.children_seen = set()
        self.error = None

    def run(self):
        try:
            with (OUT / "npu-smi.log").open("w") as raw, (OUT / "samples.jsonl").open("w") as lines:
                while not self.stop_event.is_set():
                    t, phase = clock(), self.phase
                    tree = [self.root] + self.root.children(recursive=True)
                    self.children_seen.update(tree[1:])
                    rss = 0
                    for p in tree:
                        try:
                            rss += p.memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
                    smi = subprocess.check_output(["npu-smi", "info"], timeout=10, text=True)
                    print(t, phase, smi, file=raw, flush=True)
                    dies = re.findall(r"\|\s*\d+\s+Ascend910\S*\s*\|[^|]*\|\s*([\d.-]+)\s+(\d+)", smi)
                    hbm = list(map(int, re.findall(r"(\d+)\s*/\s*65536\s*\|", smi)))[:2]
                    assert len(hbm) == 2 and dies, smi
                    vals = dict(rss_gib=rss / 2**30, die0_mib=hbm[0], die1_mib=hbm[1],
                                temp_c=max(int(v) for _, v in dies),
                                power_w=max(float(v) for v, _ in dies if v != "-"))
                    print(json.dumps(dict(t=t, phase=phase, **vals)), file=lines, flush=True)
                    for key in (phase, "overall"):
                        peak = self.peaks.setdefault(key, {})
                        for name, value in vals.items():
                            peak[name] = max(peak.get(name, 0), value)
                    self.stop_event.wait(max(0, t + 2 - clock()))
        except Exception:
            self.error = traceback.format_exc()
            print(self.error)


def compare(image, reference):
    def read(path):
        with Image.open(path) as im:
            assert im.size == (4096, 4096) and im.format == "PNG"
            return np.asarray(im.convert("RGB"), dtype=np.float32)

    def scores(x, y):
        def dot(a, b):
            return np.sum(a * b, dtype=np.float64)
        d = x - y
        mse = dot(d, d) / x.size
        return (10 * math.log10(255**2 / mse) if mse else "inf",
                dot(x, y) / math.sqrt(dot(x, x) * dot(y, y)))

    a, b = read(image), read(reference)
    psnr, cos = scores(a, b)
    macro = [x.reshape(64, 64, 64, 64, 3).mean(axis=(1, 3), dtype=np.float64) for x in (a, b)]
    mpsnr, mcos = scores(*macro)
    grid = [x.reshape(128, 32, 128, 32, 3).mean(axis=(1, 3), dtype=np.float64) for x in (a, b)]
    return dict(psnr_db=psnr, cos=cos, macro64_psnr_db=mpsnr, macro64_cos=mcos,
                macro128_cos=scores(*grid)[1],
                macro128_corr=float(np.corrcoef(grid[0].ravel(), grid[1].ravel())[0, 1]))


def groups(offset, done):
    text = LOG.read_bytes()[offset:].decode(errors="replace")
    (OUT / "formal.log").write_text(text)
    counts = [int(n) for n in re.findall(r"paired DiT: requests=(\d+)", text)]
    admissions = [min(3, int(n)) for n in re.findall(r"admission wait done waiting=(\d+)", text)]
    print("ADMISSION", admissions, "TP2_PAIRED", counts)
    if sum(admissions) == 15 and [n for n in admissions if n > 1 for _ in range(2)] == counts:
        sizes = admissions
    else:
        sizes = []
        for row in done:
            if not sizes or row["delta_s"] > 5:
                sizes.append(0)
            sizes[-1] += 1
        assert [n for n in sizes if n > 1 for _ in range(2)] == counts, (counts, sizes)
    start, cursor, costs = 0, 0, []
    for n in sizes:
        cursor += n
        end = done[cursor - 1]["t_done"]
        costs.append((end - start) * 1000 / n)
        start = end
    return sizes, costs


async def exercise(proc, monitor, port, bodies):
    start = clock()
    url = f"http://127.0.0.1:{port}"
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as client:
        while clock() - start < 495:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode}")
            try:
                async with client.get(url + "/v1/models", timeout=3) as r:
                    if r.status == 200 and (await r.json())["data"]:
                        break
            except (aiohttp.ClientError, TimeoutError):
                pass
            await asyncio.sleep(1)
        else:
            raise TimeoutError("server startup timeout")
        ready = clock() - start
        cpu = sorted(os.sched_getaffinity(proc.pid))
        assert cpu == [0] == sorted(os.sched_getaffinity(0))
        print("READY", ready, "SERVER_CLIENT_CPU", cpu, [0])
        async def send(i, body):
            t = clock()
            async with client.post(url + "/v1/images/generations", json=body) as r:
                if r.status != 200:
                    raise RuntimeError((r.status, (await r.text())[:1500]))
                response = await r.json(content_type=None)
            data = response["data"]
            assert len(data) == 1
            encoded = data[0]["b64_json"]
            with Image.open(io.BytesIO(base64.b64decode(encoded[:128]))) as im:
                assert im.size == (4096, 4096) and im.format == "PNG"
            if i in (0, 2):
                saved.append(encoded)
            now = clock()
            return dict(request=i, latency_s=now - t, t_done=now - t0)

        monitor.phase = "warmup"
        saved, t0 = [], clock()
        print("WARMUP", await send(0, bodies[0]))
        SOLO.write_bytes(base64.b64decode(saved.pop(), validate=True))
        solo = compare(SOLO, SOLO_REF)
        print("SOLO", str(SOLO_REF), json.dumps(solo), flush=True)
        (OUT / "solo.json").write_text(json.dumps(solo))
        check_solo(solo)
        if "--solo-only" in sys.argv:
            return dict(startup_s=ready, solo=solo)
        if "--check-wave-only" in sys.argv:
            assert os.environ["H3_CHECK_TEXT"] == "1"
            monitor.phase = "check"
            t0 = clock()
            await asyncio.gather(*(send(i, body) for i, body in enumerate(bodies[:3], 1)))
            elapsed = clock() - t0
            text = LOG.read_text(errors="replace")
            diffs = [float(d) for d in re.findall(r"text max_abs_diff ([^\s]+)", text)]
            print("CHECK_WAVE", elapsed, "TEXT_DIFFS", diffs)
            assert text.count("paired DiT: requests=3") == 2 and len(diffs) == 6 and all(d == 0 for d in diffs), diffs
            return dict(startup_s=ready, solo=solo, check_wave_s=elapsed, text_max_abs_diff=max(diffs))
        offset = LOG.stat().st_size
        todo, done = iter(enumerate(bodies, 1)), []
        async def worker():
            for i, body in todo:
                row = await send(i, body)
                row["delta_s"] = row["t_done"] - (done[-1]["t_done"] if done else 0)
                done.append(row)
                print("DONE", json.dumps(row))

        monitor.phase = "formal"
        t0 = clock()
        await asyncio.gather(*(worker() for _ in range(5)))
        wall = clock() - t0
        monitor.phase = "post"
        PNG.write_bytes(base64.b64decode(saved.pop(), validate=True))
        sizes, costs = groups(offset, done)
        lat = [row["latency_s"] for row in done]
        print("GROUPS", sizes, "MS_PER_IMG", costs, "FORMAL_S", wall)
        return dict(solo=solo, startup_s=ready, formal_seconds=wall, avg_ms_per_img=wall * 1000 / 15,
                    p50_s=statistics.median(lat), p90_s=float(np.percentile(lat, 90)), max_s=max(lat),
                    grouping=sizes, group_ms_per_img=costs, completion=done,
                    server_cpu=cpu, client_cpu=sorted(os.sched_getaffinity(0)))


def stop(proc, monitor):
    monitor.stop_event.set()
    monitor.join(12)
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=35)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
    _, live = psutil.wait_procs(list(monitor.children_seen), timeout=5)
    for p in live:
        if p.is_running():
            p.terminate()
    _, live = psutil.wait_procs(live, timeout=6)
    left = [p.pid for p in live if p.is_running() and p.status() != psutil.STATUS_ZOMBIE]
    print("STOP", proc.returncode, "LEFTOVER", left, "PEAKS", json.dumps(monitor.peaks))
    return left


def check_solo(solo):
    psnr, macro = float(solo["psnr_db"]), float(solo["macro64_psnr_db"])
    cos, macro_cos = solo["cos"], solo["macro64_cos"]
    assert psnr >= 25.0 and macro >= 32.0 and cos >= 0.985 and macro_cos >= 0.997, (
        "solo 4K quality gate", solo)


def hits():
    text = LOG.read_text(errors="replace")
    return {name: text.count(pattern) for name, pattern in (
        ("gate_norm", "ascendc gate_norm active"),
        ("qkv_pack", "ascendc qkv_pack active"),
        ("unpack", "ascendc unpack active"),
        ("gate_off", "ascendc gate=0"),
        ("pad256", "pad256 active"),
        ("pad_qkv", "pad256 active qkv"),
        ("pad_out", "pad256 active out_proj"),
        ("pad_fc1", "pad256 active fc1"),
        ("fc1_zero_copy", "zero_copy=True"),
        ("config", "ascendc gate=0 pack=1 unpack=0 pad256=1"),
        ("pad_fc2", "pad256 active fc2"),
        ("chunks4", "async TP2 all_reduce chunks=4"),
        ("chunks12", "async TP2 all_reduce chunks=12"),
        ("gate_overlap12", "gate_overlap out_proj chunks=12"),
        ("shared_encoder", "shared encoder batch="),
        ("text_exact", "text max_abs_diff 0.0"),
        ("fused_png", "fused_png_base64_ms="),
        ("direct_png", "[H3] direct_png size="),
        ("rgb_shm", "[H3] rgb_shm restored /dev/shm"),
        ("chunks8", "async TP2 all_reduce chunks=8"),
        ("gate_overlap4", "gate_overlap out_proj chunks=4"),
        ("gate_overlap8", "gate_overlap out_proj chunks=8"),
        ("wave_qkv_pack", "DiT wave_qkv_pack"))}


def main():
    assert os.sched_getaffinity(0) == {0} and os.getenv("TASK_QUEUE_ENABLE", "1") == "1"
    bodies, pads = payloads()
    assert REF.is_file() and SOLO_REF.is_file()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    os.environ.pop("HCCL_OP_EXPANSION_MODE", None)
    with LOG.open("w") as log:
        proc = subprocess.Popen(["taskset", "-c", "0", "bash", str(ROOT / "start.sh"),
                                 "--host", "127.0.0.1", "--port", str(port), "--model-dir", str(MODEL)],
                                cwd=OUT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        monitor = Monitor(proc.pid)
        monitor.start()
        print("START", proc.pid, port)
        try:
            result = asyncio.run(exercise(proc, monitor, port, bodies))
        except BaseException:
            print(LOG.read_text(errors="replace")[-4500:])
            raise
        finally:
            left = stop(proc, monitor)
    if monitor.error:
        raise RuntimeError(monitor.error)
    if "--solo-only" in sys.argv or "--check-wave-only" in sys.argv:
        assert not left
        result.update(peaks=monitor.peaks, leftover=left, hits=hits(), solo_psnr=float(result["solo"]["psnr_db"]))
        print("RESULT_JSON:" + json.dumps(result))
        return
    result.update(peaks=monitor.peaks, leftover=left, server_rc=proc.returncode, hits=hits(), wave_002=compare(PNG, REF),
                  tokenizer_padded=pads, official_sim_15img_avg_ms=result["avg_ms_per_img"])
    result["fused_png_base64_ms"] = [float(ms) for ms in re.findall(
        r"fused_png_base64_ms=([0-9.]+)", LOG.read_text(errors="replace"))]
    result["direct_png_ms"] = [dict(png_ms=float(p), base64_ms=float(b), total_ms=float(p)+float(b))
                               for p, b in re.findall(r"png_ms=([0-9.]+) base64_ms=([0-9.]+)",
                                                      LOG.read_text(errors="replace"))]
    RESULT.write_text(json.dumps(result, indent=2))
    print("RESULT_JSON:" + json.dumps(result))


def verify():
    r = json.loads(RESULT.read_text())
    assert r["server_cpu"] == r["client_cpu"] == [0] and not r["leftover"]
    assert sorted(x["request"] for x in r["completion"]) == list(range(1, 16))
    assert r["grouping"] == [3] * 5, r["grouping"]
    assert r["official_sim_15img_avg_ms"] == r["formal_seconds"] * 1000 / 15 > 0
    assert PNG.is_file() and r["solo"]["cos"] > 0
    assert all(r["peaks"][p]["die1_mib"] > 0 for p in ("startup", "warmup", "formal"))
    text = LOG.read_text(errors="replace")
    assert "--max-num-seqs 3 --request-batch-max-wait-ms 250" in text
    assert "gate_pad warmup rows=49584" in text and "shared encoder batch=" in text
    check_solo(r["solo"])
    h = hits()
    chunks = os.getenv("H3_REDUCE_CHUNKS", "12")
    assert r["hits"] == h and not h["gate_norm"] and not h["unpack"], h
    assert bool(h["qkv_pack"]) == (os.getenv("H3_ASCENDC_PACK", "1") == "1"), h
    assert not any(h[k] for k in ("pad_fc2", "pad_qkv", "pad_out")), h
    assert h["fc1_zero_copy"] == h["pad_fc1"] and "zero_copy=False" not in text, h
    if os.getenv("H3_CHECK_TEXT") == "1":
        assert h["text_exact"], h
    if os.getenv("H3_FUSED_PNG", "0") == "1":
        assert h["fused_png"], h
    else:
        assert h["direct_png"] and not h["fused_png"], h
    assert all(h[k] for k in ("chunks4", "gate_overlap4", "shared_encoder", "rgb_shm",
                              "config", "gate_off", "pad_fc1",
                              "chunks" + chunks, "gate_overlap" + chunks, "wave_qkv_pack")), h
    peak = r["peaks"]["overall"]
    assert max(peak["die0_mib"], peak["die1_mib"]) < 61.5 * 1024 and peak["rss_gib"] < 56, peak
    print("VERIFY PASS", r["grouping"])


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify()
    elif "--inputs" in sys.argv:
        assert REF.is_file() and SOLO_REF.is_file()
        payloads()
    else:
        main()
