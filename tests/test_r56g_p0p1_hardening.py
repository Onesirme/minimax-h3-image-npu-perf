"""R56g shared-memory, request cleanup, cold-build and M12 grid regressions."""
from contextlib import nullcontext
import gc
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import ascendc_runtime as runtime
import catlass_fa as fa
import dual_die
import image_wave as wave
import shm_ring as ring
import step_fast


@pytest.fixture
def ipc(monkeypatch):
    callbacks = NS(_array_to_shm=lambda a: {"ordinary": a.copy()},
                   _array_from_shm=lambda h: h["ordinary"], _unlink_shm_handle=Mock())
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion", NS(ipc=callbacks))
    monkeypatch.setenv("H3_SHM_RING", "1")
    monkeypatch.setattr(ring, "_INSTALLED", False)
    monkeypatch.setattr(ring, "_SLOT_BYTES", 1024 ** 2)
    monkeypatch.setattr(ring, "_SEND_IDX", 0)
    monkeypatch.setattr(ring, "_SEND_RING", None)
    monkeypatch.setattr(ring, "_RECV_CACHE", {})
    ring.install_shm_ring()
    yield callbacks
    ring._cleanup_recv()
    ring._cleanup_send()


def test_ring_busy_and_release(ipc):
    src = np.zeros(ring._SLOT_BYTES, np.uint8)
    first = ipc._array_to_shm(src)
    held = np.asarray(ipc._array_from_shm(first))[::2]
    other = ipc._array_from_shm(first)
    pending = []
    for i in range(1, 15):
        src.fill(i)
        handle = ipc._array_to_shm(src)
        if i < 12:
            assert handle["__h3_ring__"]
            pending.append(handle)
        else:
            assert "ordinary" in handle and ipc._array_from_shm(handle)[0] == i
        assert held[0] == other[0] == 0
    ipc._unlink_shm_handle(first)
    del other
    gc.collect()
    assert "ordinary" in ipc._array_to_shm(src) and not held.any()
    del held
    gc.collect()
    replacement = ipc._array_to_shm(src)
    assert replacement["name"] == first["name"]
    ipc._unlink_shm_handle(first)
    assert "ordinary" in ipc._array_to_shm(src)
    ipc._unlink_shm_handle(pending[0])
    assert ipc._array_to_shm(src)["name"] == pending[0]["name"]


def test_ring_release_after_receiver_cleanup(ipc):
    handle = ipc._array_to_shm(np.zeros(ring._SLOT_BYTES, np.uint8))
    receiver = ring._receiver(handle["name"])
    ring._cleanup_recv()
    assert receiver.buf is None
    ring._release(receiver, handle["generation"])


def test_ring_capacity(ipc, monkeypatch):
    usage = Mock(return_value=NS(free=ring._SLOTS * ring._SLOT_BYTES))
    monkeypatch.setattr(ring.shutil, "disk_usage", usage)
    allocate = Mock()
    monkeypatch.setattr(ring.shared_memory, "SharedMemory", allocate)
    assert "ordinary" in ipc._array_to_shm(np.zeros(ring._SLOT_BYTES, np.uint8))
    usage.assert_called_once_with("/dev/shm")
    allocate.assert_not_called()


def test_partial_ring_cleanup(ipc, monkeypatch):
    created = []
    allocate = ring.shared_memory.SharedMemory

    def create(**kwargs):
        shm = allocate(**kwargs)
        created.append(shm)
        return shm

    monkeypatch.setattr(ring.shared_memory, "SharedMemory", create)
    monkeypatch.setattr(os, "posix_fallocate", Mock(side_effect=[None, OSError("full")]))
    assert "ordinary" in ipc._array_to_shm(np.zeros(ring._SLOT_BYTES, np.uint8))
    assert len(created) == 2 and ring._SEND_RING is None
    for shm in created:
        assert shm.buf is None
        with pytest.raises(FileNotFoundError):
            allocate(name=shm.name)


def assert_cleared(state):
    assert state == dict(key=None, rope=None, text_embed=None, spans=None, active=False)


@pytest.mark.parametrize("use_table", [False, True])
def test_step_zero_abort(monkeypatch, use_table):
    monkeypatch.setenv("H3_STEP_FAST", "1")

    def fail(**kwargs):
        assert state["active"] and state["rope"] is kwargs["rope_table"]
        assert state["spans"] is not None
        assert state["text_embed"] is None
        state["text_embed"] = object()  # Simulate dirty state before an abort.
        raise RuntimeError("step zero")

    model = NS(forward=fail, _embed=lambda: None, prepare_rope_table=lambda *a, **kw: object())
    state = step_fast.install_step_fast(model, NS(finish=Mock()) if use_table else None)
    with pytest.raises(RuntimeError, match="step zero"):
        model.forward(pdd_step=0, x=torch.zeros(1, 2, 1), prompt_embeds=torch.ones(1, 1),
                      img_pos_info=torch.tensor([1]), text_pos_info=torch.tensor([0]),
                      img_position_ids=torch.tensor([1]))
    assert_cleared(state)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("use_table", [False, True])
def test_outer_abort(monkeypatch, paired, use_table):
    import tp_overlap

    class Pipeline:
        def _denoise(self):
            raise RuntimeError("wave abort")

    pipe = Pipeline()
    state = dict(active=True, rope=1, text_embed=2, spans=3, key=4)
    pipe.transformer = NS(_h3_step_state=state)
    if use_table:
        pipe._h3_table = NS(finish=Mock())
    if paired:
        mod = "vllm_omni.diffusion.models.minimax_h3.batched_packing"
        monkeypatch.setitem(sys.modules, mod, NS(minimax_h3_batched_forward_kwargs=None))
        monkeypatch.setenv("H3_NZ", "0")
        monkeypatch.setenv("H3_STAGE_TIME", "0")
        monkeypatch.setattr(tp_overlap, "mem_probe", Mock())
        for name, result in (("_start_noise", None), ("text_pair", [None]), ("_wave_noise", None),
                             ("_noise_parts", [None]), ("encode", (None, None)), ("documents", {})):
            monkeypatch.setattr(wave, name, Mock(return_value=result))
        monkeypatch.setattr(wave, "_wave_kwargs", Mock(side_effect=RuntimeError("wave abort")))
        pipe.device, pipe._dit_rank, pipe.pdd_sigmas = "cpu", 0, [1., 0.]
        pipe._resident_dit_layers_on_device = nullcontext
        pipe.progress_bar = lambda total: nullcontext()
        image = NS(minimax_h3_image_run_sigmas=lambda s: s, MINIMAX_H3_AUDIO_ROW_WIDTH=1)
        with pytest.raises(RuntimeError, match="wave abort"):
            wave.denoise_pair(pipe, [{"steps": 1}], image)
    else:
        monkeypatch.setattr(ring, "install_shm_ring", Mock())
        monkeypatch.setattr(dual_die, "ensure_layout", Mock())
        dual_die.prepare_dit_layout(Pipeline)
        with pytest.raises(RuntimeError, match="wave abort"):
            pipe._denoise()
    assert_cleared(state)
    if use_table:
        pipe._h3_table.finish.assert_called_once_with()


def test_compiler_priority_and_deadlines(monkeypatch, tmp_path):
    root = tmp_path / "tool kit"
    compiler = root / "aarch64-linux/bin/bisheng"
    compiler.parent.mkdir(parents=True)
    compiler.touch(mode=0o700)
    (compiler.parents[1] / "ascend_toolkit_install.info").touch()
    monkeypatch.setenv("ASCEND_HOME_PATH", str(root))
    monkeypatch.setenv("H3_ASCENDC_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("H3_ASCENDC", "1")
    monkeypatch.setattr(runtime, "_lib", None)
    monkeypatch.setattr(runtime, "_error", None)
    monkeypatch.setattr(runtime.shutil, "which", Mock(return_value="/wrong/bisheng"))
    lock = Mock(side_effect=[BlockingIOError(), None])
    monkeypatch.setattr(runtime.fcntl, "flock", lock)
    monkeypatch.setattr(runtime, "time", NS(monotonic=Mock(side_effect=[0, 359, 359, 359, 360, 360]),
                                           sleep=Mock()))
    run = Mock(side_effect=[None, subprocess.TimeoutExpired("g++", 359)])
    monkeypatch.setattr(runtime.subprocess, "run", run)
    assert runtime.load(build=True) is None
    assert isinstance(runtime._error, subprocess.TimeoutExpired)
    assert lock.call_count == 2
    first, second = run.call_args_list
    assert first.args[0][0] == compiler and first.kwargs["timeout"] >= 360
    assert second.kwargs["timeout"] >= 359


@pytest.mark.parametrize("prefix", ["m9", "r24", "m12"])
def test_build_script(prefix):
    script = Path(runtime.__file__).with_name(prefix + "_build.sh")
    subprocess.run(["bash", "-n", script], check=True)
    source = script.read_text()
    for token in ('dirname "$0"', '"$A/aarch64-linux/bin/bisheng"', '-I"$C/include"',
                  '-I"$A/include"', '-L"$A/lib64"'):
        assert token in source


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires locked NPU and prebuilt M12")
@pytest.mark.parametrize("cores", [20, 24])
def test_m12_grid(cores, tmp_path):
    # Separate processes keep device limits and the two m12_ops.so files isolated.
    for phase in ("reference", "candidate"):
        env = dict(os.environ, H3_M12_FA="1", H3_M12_MODE="35124")
        if phase == "reference" and env.get("M12_R53_DIR"):
            env["PYTHONPATH"] = env["M12_R53_DIR"] + os.pathsep + env["PYTHONPATH"]
        subprocess.run([sys.executable, __file__, phase, str(cores), str(tmp_path)],
                       env=env, check=True)


def check_m12(phase, cores, directory):
    import torch_npu
    import _m12

    torch.npu.set_device(0)
    torch.npu.set_device_limit(0, cores, 2 * cores)
    assert torch.npu.get_device_limit(0) == dict(cube_core_num=cores, vector_core_num=cores * 2)
    torch.manual_seed(56)
    heads, stride = 28, 16640
    requests = [(16528, 16504, stride), (16448, 16420, stride)]
    groups, docs = [], []
    out = torch.empty((sum(t for t, _, _ in requests), heads, 128), device="npu", dtype=torch.bfloat16)
    offset = 0
    for total, used, _ in requests:
        shape = (1, heads, stride, 128)
        q, k, v = [torch.randn(shape, device="npu").to(dtype)
                   for dtype in (torch.bfloat16, torch.bfloat16, torch.float16)]
        q.mul_(128 ** -0.5)
        groups.append((q, k, v))
        docs.append((q, k, v, out[offset:offset+total], used, stride, total))
        offset += total

    # Per-core scratch writes independently verify the native launch grid.
    ws = torch.empty((24, 4 * 3 * 128 * (4 * 512 + 4 * 128)), dtype=torch.uint8, device="npu")
    fa._ws[out.device] = ws.flatten()
    fa._lib = NS(cores=lambda: 24, launch=Mock(wraps=_m12.launch),
                 launch_batch=Mock(wraps=_m12.launch_batch))
    for batch in (False, True):
        used = requests[0][1]
        target = out if batch else out[:used]
        target.fill_(float("nan"))
        ws.zero_()

        def run():
            if phase == "reference":
                if batch:
                    _m12.launch_batch(tuple(docs), ws, heads)
                else:
                    _m12.launch((*groups[0], target, ws), used, stride, heads, 35124)
            elif batch:
                assert fa.run_bsnd_batch(groups, out, requests)
            else:
                assert fa.run_bsnd(*groups[0], target, used)

        run()
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(5):
            run()
        torch.npu.synchronize()
        ms = (time.perf_counter() - start) * 200
        print(phase, "cores", cores, "batch", batch, "M12_ms", ms, flush=True)
        path = directory / ("batch.pt" if batch else "single.pt")
        result = target.cpu()
        if phase == "reference":
            torch.save(result, path)
            continue
        call = fa._lib.launch_batch if batch else fa._lib.launch
        assert call.call_args.args[-1] == cores
        active = ws.cpu().numpy().any(axis=1)
        assert active.tolist() == [i < cores for i in range(24)]
        ref = torch.load(path, weights_only=True)
        diff = (result.view(torch.int16) != ref.view(torch.int16)).sum().item()
        nan, inf = result.isnan().sum().item(), result.isinf().sum().item()
        print("cores", cores, "batch", batch, "R53_diff_bits", diff, "nan", nan, "inf", inf, flush=True)
        assert diff == nan == inf == 0


if __name__ == "__main__":
    check_m12(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
