"""R56b core quotas, BF16 launch parity and static text graph inputs."""
from contextlib import contextmanager
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import ascendc_runtime as runtime
import catlass_fc1 as fc
import text_fusion


def test_limit_cache(monkeypatch):
    query = Mock(return_value=dict(cube_core_num=20, vector_core_num=40))
    setter = Mock(return_value=42)
    npu = SimpleNamespace(get_device_limit=query, set_device_limit=setter)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(runtime, "_limit_cache", {})
    monkeypatch.setattr(runtime, "_limit_getter", None)
    for _ in range(100):
        assert runtime.clamp_cores(24, 0, "cube_core_num") == 20
    assert runtime.clamp_cores(48, 0, "vector_core_num") == 40
    query.assert_called_once_with(0)
    hook = npu.set_device_limit
    assert npu.set_device_limit(0, cube_num=24, vector_num=48) == 42
    setter.assert_called_once_with(0, cube_num=24, vector_num=48)
    assert runtime._limit_cache == {}
    query.return_value = dict(cube_core_num=24, vector_core_num=48)
    assert runtime.clamp_cores(24, 0, "cube_core_num") == 24
    assert runtime.clamp_cores(48, 0, "vector_core_num") == 48
    assert npu.set_device_limit is hook and query.call_count == 2


def test_install_fc1_clamps_launches(monkeypatch):
    import torch_npu

    dev = SimpleNamespace(type="npu", index=0)
    w = SimpleNamespace(device=dev, dtype=torch.bfloat16, shape=(14336, 5376), data=None)
    mlp = SimpleNamespace(fc1=SimpleNamespace(weight=w, bias=None))
    lib = Mock(STRASSEN_HALF_ALIGN=16)
    lib.cores.return_value, lib.aiv.return_value = 24, 48
    workspace = Mock(return_value=dict(ws_a=None, ws_b=None, ws_tile=None, c_save=None, cap_hm=25344))
    monkeypatch.setenv(fc.STRASSEN_FLAG, "1")
    monkeypatch.setattr(fc, "load", lambda: lib)
    monkeypatch.setattr(fc, "pack_strassen", lambda x: x)
    monkeypatch.setattr(fc, "_get_strassen_ws", workspace)
    monkeypatch.setattr(fc, "_check_fc2_apre", Mock())
    monkeypatch.setattr(fc, "_seen", set())
    monkeypatch.setattr(torch_npu, "get_npu_format", lambda w: 2)
    monkeypatch.setattr(torch.npu, "get_device_limit", lambda dev: dict(cube_core_num=20, vector_core_num=40))
    assert fc.install(mlp)

    class Input:
        ndim, dtype, device = 2, w.dtype, dev
        shape = (16384, 5376)

        def is_contiguous(self):
            return True

        def new_empty(self, shape):
            return None

        def data_ptr(self):
            return 123

        def __len__(self):
            return self.shape[0]

    x = Input()
    mlp._h3_fc1(x)
    mlp._h3_fc1(x, object())
    state = mlp._h3_strassen_prep("init", x, 48)
    mlp._h3_strassen_prep("chunk", state, x, len(x), 48)
    assert lib.strassen_fc1.call_args.args[8] == lib.strassen_fc1_apre.call_args.args[8] == 20
    assert lib.strassen_bpre.call_count == lib.strassen_apre.call_count == 3
    assert all(c.args[1] == 40 for c in lib.strassen_bpre.call_args_list)
    assert all(c.args[5] == 40 for c in lib.strassen_apre.call_args_list)
    x.shape = (128, 5376)
    mlp._h3_fc1(x)
    assert lib.fc1_tail.call_args.args[-1] == 20
    assert all(c.args[2] == 24 for c in workspace.call_args_list)


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires prebuilt M9 and NPU lock")
@pytest.mark.parametrize("cores", [20, 24])
def test_m9_bf16_bits(cores):
    # A process can set its NPU quota only once.
    code = """
import sys
import torch
import torch_npu
import catlass_fc1 as fc
from ascendc_runtime import clamp_cores

cores = int(sys.argv[1])
torch.npu.set_device(0)
torch.npu.set_device_limit(0, cores, 2 * cores)
torch.manual_seed(56)
lib = fc.load()
assert (lib.cores(), lib.aiv()) == (cores, 2 * cores)
x = torch.randn((128, 5376), device="npu", dtype=torch.bfloat16)
w = fc.pack_strassen(torch.randn((14336, 5376), device="npu", dtype=x.dtype) * 0.01)
tile = x.new_empty((24, 2, 128, 256))
explicit = clamp_cores(24, x.device, "cube_core_num")
assert explicit == cores and clamp_cores(48, x.device, "vector_core_num") == 2 * cores
outputs = []
for grid in (0, explicit):
    y = x.new_empty((len(x), 7168))
    lib.fc1_tail((x, w, y, tile), len(x), grid)
    outputs.append(y.cpu().view(torch.int16))
diff = torch.bitwise_xor(*outputs).count_nonzero().item()
print("M9", cores, 2 * cores, "nonzero_xor_words", diff)
assert diff == 0 and outputs[0].count_nonzero()
"""
    subprocess.run([sys.executable, "-c", code, str(cores)], check=True,
                   env=dict(os.environ, H3_CATLASS_FC1_SWIGLU="1"))


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires NPU graph capture")
@torch.no_grad()
def test_zero_capture_and_first_replay(monkeypatch):
    import torch_npu

    torch.npu.set_device(0)
    for key in ("H3_TEXT_GRAPH", "H3_TEXT_PEER_HBM", "H3_TEXT_FUSION"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.models.minimax_h3",
                        SimpleNamespace(encoder=Mock()))
    captures, pools, inputs = [], [], []
    allocated = []
    graph = torch.npu.graph

    @contextmanager
    def check_capture(g, *, pool):
        pools.append(pool)
        with graph(g, pool=pool):
            yield
        h, c, s = inputs.pop()
        assert all(t.cpu().count_nonzero().item() == 0 for t in (h, c, s))
        captures.append(tuple(h.shape[:2]))
        allocated.append(torch.npu.memory_allocated())

    def decoder(h, position_embeddings):
        c, s = position_embeddings
        inputs.append((h, c, s))
        return h + c + s

    class Rotary:
        def _get_inv_freq(self, device):
            return None

        def __call__(self, h, p, inv_freq):
            return h.new_full((*h.shape[:2], 1), 2), h.new_full((*h.shape[:2], 1), 3)

    class Pipeline:
        text_encoder_tp_size = 2

        def _uses_manual_component_offload(self, encoder):
            return False

    monkeypatch.setattr(torch.npu, "graph", check_capture)
    model = torch.nn.Module()
    model.rotary_emb = Rotary()
    model.layers = [decoder, lambda h, position_embeddings: h]
    pipe = Pipeline()
    pipe.text_encoder = SimpleNamespace(text_model=model)
    buf = torch.empty(3 * 512 * 5120, device="npu", dtype=torch.bfloat16)
    # The capture fixture must satisfy the same placement contract as Qwen.
    proj = SimpleNamespace(weight=buf, bias=None)
    for layer in model.layers:
        layer.self_attn = SimpleNamespace(qkv_proj=proj, o_proj=proj)
        layer.mlp = SimpleNamespace(gate_up_proj=proj, down_proj=proj)
    pipe._h3_peer_ctx = SimpleNamespace(loc_bufs=[buf, buf], used=[True, True], ping=0)
    assert text_fusion.install_text_fusion(pipe)
    with torch.npu.stream(torch.npu.Stream()):
        text_fusion.precapture_text_graphs(pipe)
        assert captures == [(3, 128), (3, 256), (3, 384), (3, 512), (1, 128), (1, 256)]
        print("B1_increment_bytes_two_layer_fixture", allocated[5] - allocated[3])
        for batch, length in ((1, 128), (3, 256), (1, 384)):
            pos = torch.arange(length, device=buf.device).expand(3, batch, -1)
            for value in (1, 7):
                h = buf.new_full((batch, length, 5120), value)
                assert torch.equal(model(h, pos), h + 5)
        assert len(captures) == 7 and all(pool == pools[0] for pool in pools)
