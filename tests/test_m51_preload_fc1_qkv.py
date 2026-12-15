"""Check FC1, fused FC2 preparation and QKV on independently limited NPU processes.

Set M51_R53 to the directory containing the prebuilt R53 _m9.so and _r24.so
for bitwise comparison. Without it, pytest checks repeatability and isolation.
Use this file as a script with 20 or 24 and --paired to print paired timings.
"""
import importlib.util
import os
from pathlib import Path
import statistics
import subprocess
import sys

import pytest
import torch

import catlass_fc1 as fc
import catlass_qkv as qkv


def load_pair(directory):
    modules = []
    for name in ("_m9", "_r24"):
        spec = importlib.util.spec_from_file_location(name, Path(directory) / (name + ".so"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return tuple(modules)


def set_limit(cores):
    torch.npu.set_device(0)
    torch.npu.set_device_limit(0, cores, cores * 2)
    limit = torch.npu.get_device_limit(0)
    assert (limit["cube_core_num"], limit["vector_core_num"]) == (cores, cores * 2)
    torch.manual_seed(51)


class Projection:
    def __init__(self, op, batch, cores, libs, rows=16528):
        self.op, self.batch, self.cores, self.rows = op, batch, cores, rows
        self.qkv = op == "QKV"
        self.prep = libs[int(self.qkv)]
        self.tail = rows < 256
        self.x = torch.randn(batch * rows, 5376, dtype=torch.bfloat16, device="npu")
        self.hm = (rows + 1) // 2 if self.qkv else (rows + 31) // 32 * 16
        self.cap = batch * self.hm
        self.tile = self.x.new_empty((cores, 2, 128, 256))
        self.a = self.x.new_empty((4, self.cap, 2688))
        width = 10752 if self.qkv else 14336
        raw = self.x.new_empty((width, 5376)).normal_(0, 0.01)
        self.w = (qkv if self.qkv else fc).pack_strassen(raw)
        self.b = torch.empty_like(self.w)
        if self.qkv:
            pad = (rows + 127) // 128 * 128
            self.pad = pad
            self.norm = self.x.new_ones((128,))
            self.table = self.x.new_empty((len(self.x), 96)).uniform_(-1, 1)
            ends = [min(i + 1, batch) * pad for i in range(3)]
            totals = [rows] * batch + [0] * (3 - batch)
            used = [rows - 24] * batch + [0] * (3 - batch)
            self.meta = tuple(ends + totals + used)
            self.schedule = qkv._schedule(cores, batch)
            self.outputs = tuple(
                self.x.new_empty((batch, 28, pad, 128), dtype=dtype)
                for dtype in (torch.bfloat16, torch.bfloat16, torch.float16)
            )
        else:
            self.save = self.x.new_empty((cores, 2, 64, 256))
            self.spans = [v for i in range(batch) for v in (i * rows, self.hm)]
            self.spans += [0, 0] * (3 - batch)
            self.lengths = [rows] * batch + [0] * (3 - batch)
            self.outputs = (self.x.new_empty((batch, rows, 7168)),)
            if op == "APRE":
                self.outputs += (self.x.new_empty((4, batch, self.hm, 3584)),)
        if not self.tail:
            self.prep.strassen_bpre((self.w, self.b), 2 * cores)
            self.prepare()

    def prepare(self):
        for i in range(self.batch):
            self.prep.strassen_apre((self.x, self.a), self.cap, i * self.rows, i * self.hm,
                                    self.hm, self.cores * 2, 0, self.hm, self.rows)

    def run(self, libs):
        lib = libs[int(self.qkv)]
        if self.qkv:
            args = (self.x, self.w, self.norm, self.norm, self.table, *self.outputs,
                    self.tile, self.a, self.b)
            lib.pack(args, self.meta, 1e-6, 1, self.cap, self.cores, *self.schedule,
                     3 if self.tail else 1)
        elif self.tail:
            lib.fc1_tail((self.x, self.w, self.outputs[0], self.tile), self.rows, self.cores)
        else:
            tensors = (self.x, self.a, self.w, self.b, self.outputs[0], self.tile, self.save)
            launch = lib.strassen_fc1
            if self.op == "APRE":
                tensors += (self.outputs[1],)
                launch = lib.strassen_fc1_apre
            launch(tensors, self.cap, *self.spans, self.cores, *self.lengths)

    def verify(self, ref, candidate, isolation=True):
        self.run(ref)
        gold = tuple(t.clone() for t in self.outputs)
        for t in self.outputs:
            t.fill_(float("nan"))
        self.run(candidate)
        for x, y in zip(gold, self.outputs):
            assert torch.isfinite(y).all().item(), self.op
            assert torch.equal(x.view(torch.int16), y.view(torch.int16)), self.op
        if isolation and self.batch > 1:
            for changed in range(self.batch):
                part = self.x[changed * self.rows:(changed + 1) * self.rows]
                part.neg_()
                self.prepare()
                self.run(candidate)
                for j in range(self.batch):
                    for k, (x, y) in enumerate(zip(gold, self.outputs)):
                        a, b = (x[:, j], y[:, j]) if self.op == "APRE" and k else (x[j], y[j])
                        same = torch.equal(a.view(torch.int16), b.view(torch.int16))
                        if j != changed:
                            assert same, (self.op, changed, j)
                        elif k == 0:
                            assert not same
                part.neg_()
            self.prepare()

    def paired(self, ref, candidate, warmups=6, repeats=15):
        times = [[], []]
        torch.npu.synchronize()
        for rep in range(-warmups, repeats):
            for i in ((1, 0) if rep % 2 else (0, 1)):
                begin = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                begin.record()
                self.run((ref, candidate)[i])
                end.record()
                if rep >= 0:
                    times[i].append((begin, end))
        torch.npu.synchronize()
        return [statistics.median(a.elapsed_time(b) for a, b in series) for series in times]


def verify_core(cores, paired=False):
    import torch_npu

    set_limit(cores)
    libs = (fc.load(), qkv.load())
    assert all(libs)
    if paired and not os.getenv("M51_R53"):
        raise ValueError("paired timings require M51_R53")
    ref = load_pair(os.environ["M51_R53"]) if "M51_R53" in os.environ else libs
    for op in ("FC1", "APRE", "QKV"):
        for batch in (1, 2, 3):
            case = Projection(op, batch, cores, libs)
            case.verify(ref, libs)
            if paired and batch > 1:
                baseline, current = case.paired(ref, libs)
                print(cores, op, batch, baseline, current, (current - baseline) * 300 / batch)
            del case
        if op != "APRE":
            Projection(op, 1, cores, libs, 173).verify(ref, libs)


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires prebuilt NPU kernels")
@pytest.mark.parametrize("cores", (20, 24))
def test_preload(cores):
    # torch_npu permits only one device limit setting per process.
    plugin = Path(__file__).resolve().parents[1] / "plugin"
    env = dict(os.environ, PYTHONPATH=str(plugin) + os.pathsep + os.getenv("PYTHONPATH", ""))
    env.update({fc.FLAG: "1", qkv.FLAG: "1"})
    subprocess.run([sys.executable, __file__, str(cores)], env=env, check=True)


if __name__ == "__main__":
    verify_core(int(sys.argv[1]), "--paired" in sys.argv)
