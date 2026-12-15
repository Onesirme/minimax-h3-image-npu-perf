"""CPU regressions for R57-final request isolation and guarded dispatch."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import pytest
import torch

from test_step_fast import FakeCache, FakeModel, install_step_fast
import catlass_fa
import catlass_qkv
import dit_io
import dual_die
import image_wave
import text_fusion
import tp_overlap as tp
from dit_placement import StepTable, _fp32_hint_key


def test_pack_per_branch():
    factory = Mock(side_effect=lambda **kw: dict(token_tags=torch.zeros(2, dtype=torch.long),
                                                text_pos=torch.arange(2)))
    image = NS(minimax_h3_packed_sequence_ref2va_blocks=factory,
               _image_packed_seq_len=lambda n: n, MiniMaxH3DenoiseBranch=NS)
    args = (NS(device="cpu"), {"canvas": (4096, 4096)}, image,
            (torch.ones(2, 4), torch.tensor([3, 4])), torch.zeros(1))
    a, _ = image_wave.encode(*args)
    b, _ = image_wave.encode(*args)
    assert a.packed is not b.packed and factory.call_count == 2
    assert not hasattr(image_wave, "_PACKED_CACHE")


@torch.no_grad()
def test_solo_refines_every_step(monkeypatch):
    monkeypatch.setenv("H3_STEP_FAST", "1")
    model = FakeModel()
    model.condition_proj = Mock(wraps=model.condition_proj)
    state = install_step_fast(model)
    prompt = torch.ones(3, 8, dtype=torch.bfloat16)
    for i in range(6):
        prompt.neg_()
        model.forward(pdd_step=i, x=torch.zeros(1, 4, 4), audio_x=torch.empty(0, 4),
                      unique_timesteps=torch.tensor([i / 6]), prompt_embeds=prompt,
                      img_pos_info=torch.tensor([3]), text_pos_info=torch.arange(3),
                      audio_pos_info=torch.empty(0, dtype=torch.long),
                      img_position_ids=torch.zeros(1, 4, 3))
        assert state["text_embed"] is None
    assert model.refiner_calls == model.condition_proj.call_count == 6
    assert model.rope_calls == 1


def test_diagnostic_retry(monkeypatch):
    monkeypatch.setenv("H3_PAIR_TEXT", "1")
    monkeypatch.setenv("H3_CHECK_TEXT", "1")
    monkeypatch.setattr(text_fusion, "install_text_fusion", Mock())
    model = Mock(side_effect=[-torch.ones(2, 1, 2), torch.ones(2, 1, 2)])
    enc = NS(image_token_id=7, video_token_id=8, text_model=model, load_to_device=Mock())
    pipe = NS(text_encoder=enc, text_encoder_tp_size=2, tokenizer=None, device="cpu",
              _uses_manual_component_offload=lambda _: False,
              _encode_text=Mock(return_value=(torch.ones(1, 2), "serial")))
    image = NS(minimax_h3_image_presentation=lambda *a, **k: (torch.tensor([1]), "pair", 1),
               _broadcast_tensor=lambda t, **kw: t)
    for expected in ("serial", "pair"):
        result = image_wave.text_pair(pipe, [{"prompt": "a"}, {"prompt": "b"}], image)
        assert [tag for _, tag in result] == [expected, expected]
    assert pipe._encode_text.call_count == 4 and model.call_count == 2
    assert not hasattr(pipe, "_h3_pair_text_disabled")


def fake_tensor(*shape):
    t = MagicMock(shape=shape, ndim=len(shape), dtype=torch.bfloat16, device=NS(type="npu"))
    t.__len__.return_value = shape[0]
    t.is_contiguous.return_value = True
    t.new_empty.side_effect = lambda size: torch.empty(size, dtype=torch.bfloat16)
    return t


def test_ordinary_qkv_quota(monkeypatch):
    import ascendc_runtime
    monkeypatch.setenv(catlass_qkv.STRASSEN_FLAG, "0")
    lib = Mock()
    lib.cores.return_value = 24
    clamp = Mock(return_value=20)
    monkeypatch.setattr(ascendc_runtime, "clamp_cores", clamp)
    monkeypatch.setattr(catlass_qkv, "load", lambda: lib)
    monkeypatch.setattr(catlass_qkv, "pack", lambda raw: raw)
    monkeypatch.setattr(catlass_qkv, "_seen", set())
    monkeypatch.setitem(sys.modules, "torch_npu", NS(get_npu_format=lambda w: 2))
    w = fake_tensor(10752, 5376)
    norm = NS(weight=fake_tensor(128), variance_epsilon=1e-6)
    attn = NS(qkv_proj=NS(weight=w, bias=None), q_norm=norm, k_norm=norm)
    assert catlass_qkv.install(attn)
    attn._h3_qkv_pack(fake_tensor(4, 5376), fake_tensor(4, 96), [(4, 4, 128)])
    clamp.assert_called_once_with(24, w.device, "cube_core_num")
    tensors, _, _, _, cores = lib.launch.call_args.args
    assert cores == 20 and tensors[-1].shape == (20, 2, 128, 256)


@pytest.mark.parametrize("mismatch", ["aiv", "max_rows", None])
def test_peer_agreement_and_close(monkeypatch, mismatch):
    for key in ("H3_PEER_HBM", "H3_ASCENDC", "H3_ASCENDC_GATE_P2P"):
        monkeypatch.setenv(key, "1")
    lib = Mock(PEER_MAX_CHUNKS=20)
    lib.can_access_peer.return_value = 1
    lib.alloc_ipc_bf16.return_value = (object(), "buf", 0)
    lib.create_export_notify.return_value = (1, "notify")
    lib.enable_peer_access.return_value = 0
    lib.import_ipc_mem.return_value = 2
    lib.import_notify.return_value = 3
    monkeypatch.setitem(sys.modules, "ascendc_runtime", NS(load=lambda: lib, aiv_count=lambda _: 40))
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 0, Event=Mock), raising=False)
    monkeypatch.setattr(tp.dist, "get_rank", lambda group: 0)
    register = Mock()
    monkeypatch.setattr(tp, "atexit", NS(register=register))

    def gather(dst, local, group):
        if isinstance(local, dict):
            peer = dict(local, dev=1)
            if mismatch in local:
                peer[mismatch] += 1
            dst[:] = [local, peer]
        else:
            dst[:] = [local, local]

    monkeypatch.setattr(tp.dist, "all_gather_object", gather)
    ctx = tp.PeerHBMContext.try_create(None)
    if mismatch:
        assert ctx is None
        register.assert_not_called()
        lib.enable_peer_access.assert_not_called()
        assert lib.destroy_notify.call_count == (42 if mismatch == "max_rows" else 0)
    else:
        register.assert_called_once_with(ctx.close)
        lib.destroy_notify.side_effect = RuntimeError("shutdown")
        ctx.close()
        ctx.close()
        assert lib.destroy_notify.call_count == 84 and lib.close_ipc_mem.call_count == 2


def test_peer_failure_before_event(monkeypatch):
    main, side = Mock(), Mock()
    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda: main), raising=False)
    ctx = NS(full_aiv=40, ping=0, loc_bufs=[torch.zeros(2, 1)], peer_ptrs=[1], lib=Mock(),
             evs=[], ev_done=Mock(), my_ready=[[]], peer_ready=[[]], used=[False])
    with pytest.raises(RuntimeError, match="projection"):
        tp.project_gated_peer(torch.zeros(2, 1), None, None, side, ctx,
                              mm_fn=Mock(side_effect=RuntimeError("projection")))
    side.synchronize.assert_called_once()
    main.wait_event.assert_not_called()
    ctx.ev_done.record.assert_not_called()


@pytest.mark.parametrize("value", ["0", "-3"])
def test_positive_chunks(monkeypatch, value):
    for i, rows in enumerate((16384, 33056, 49584), 1):
        for op in ("OUT", "FC2"):
            key = f"H3_P2P_CHUNKS_B{i}" + (f"_{op}" if i > 1 else "")
            monkeypatch.setenv(key, value)
            monkeypatch.setenv(f"H3_PEER_CHUNKS_B{i}_{op}", value)
            assert tp.p2p_chunks(rows, op == "FC2") == 1
            assert len(tp.peer_hbm_plan(rows, op == "FC2")[0]) == 1


@pytest.mark.parametrize("chunks,sp,fc1,mm", [(1, 0, 1, 0), (2, 1, 0, 0), (2, 0, 1, 2)])
def test_layout_overrides(monkeypatch, chunks, sp, fc1, mm):
    for flag in ("CHAIN", "LASER_IO", "DIT_ROPE", "ADALN_HOST", "PAD_256", "VAE_FUSION",
                 "REPLICATE", "STEP_FAST"):
        monkeypatch.setenv("H3_" + flag, "0")
    monkeypatch.setenv("H3_CATLASS_FC1_SWIGLU", "1")
    monkeypatch.setenv("H3_CATLASS_OUT_FC2", "1")
    monkeypatch.setenv("H3_REDUCE_CHUNKS", str(chunks))
    monkeypatch.setenv("H3_SP_HALF", str(sp))
    install = Mock(return_value=True)
    install_mm = Mock(return_value=True)
    monkeypatch.setitem(sys.modules, "catlass_fc1", NS(install=install, install_mm=install_mm))
    monkeypatch.setitem(sys.modules, "torch_npu", NS())
    monkeypatch.setattr(tp, "enable_overlap", Mock())
    proj = NS(weight=torch.zeros(1))
    block = NS(attn=NS(qkv_proj=proj, out_proj=proj), mlp=NS(fc1=proj, fc2=proj))
    dual_die.ensure_layout(NS(transformer=NS(blocks=[block])))
    assert (install.call_count, install_mm.call_count) == (fc1, mm)


def test_m12_partial_rejection(monkeypatch):
    monkeypatch.setenv("H3_CATLASS_QKV_PACK", "1")
    monkeypatch.setenv("H3_M12_FA", "1")
    monkeypatch.setattr(catlass_fa, "load", Mock(return_value=object()))
    monkeypatch.setattr(catlass_fa, "run_bsnd_batch", Mock(return_value=False))
    run = Mock(side_effect=[True, False])
    monkeypatch.setattr(catlass_fa, "run_bsnd", run)
    attn = NS(_h3_qkv_pack=Mock(return_value=[(1, 2, 3)] * 2))
    spans = [(0, 4, 3, None), (4, 8, 4, None)]
    assert dit_io.fuse_qkv_pack(attn, fake_tensor(8, 5376), fake_tensor(8, 96), spans, None) is None
    assert run.call_count == 2


MINIMAX = "vllm_omni.diffusion.models.minimax_h3"


@pytest.mark.parametrize("scale,steps,paired", [(2., 6, False), (1., 5, False), (1., 6, True)])
def test_pair_guards(monkeypatch, scale, steps, paired):
    class Pipeline:
        pdd_sigmas = range(7)
        _h3_trimmed_start = True
        _encode_text = Mock()

        def forward(self, request):
            return request.requests[0]

        _parse_request = forward

    class Request:
        def __init__(self, requests):
            self.requests = requests
            self.num_reqs = len(requests)

    monkeypatch.setenv("H3_WAVE", "3")
    monkeypatch.setenv("H3_STAGE_TIME", "0")
    image = NS(MiniMaxH3ImagePipeline=Pipeline, minimax_h3_image_run_sigmas=lambda s: s)
    monkeypatch.setitem(sys.modules, MINIMAX, NS(pipeline_minimax_h3_image=image, image_vae=NS()))
    monkeypatch.setitem(sys.modules, MINIMAX + ".minimax_h3_blocks",
                        NS(MiniMaxH3Attention=NS(_run_packed_attention=lambda: None)))
    denoise = Mock()
    monkeypatch.setattr(image_wave, "denoise_pair", denoise)
    monkeypatch.setattr(image_wave, "_decode_wave", Mock(return_value="paired"))
    image_wave.register_pair()
    first = dict(width=4096, height=4096, steps=steps, canvas=(4096, 4096),
                 references=[], output_type="pil")
    rows = [first, dict(first, guidance_scale=scale)]
    assert Pipeline().forward(Request(rows)) == ("paired" if paired else rows)
    assert denoise.call_count == int(paired)


@torch.no_grad()
def test_fp32_grid_only_and_weight_versions():
    class Layer(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x), None

    layer = Layer(1, 1, bias=False, dtype=torch.bfloat16)
    cache = FakeCache()
    cache._signature = lambda m: m.weight._version
    vote = Mock(side_effect=lambda hit, device: hit)
    table = StepTable({"a": layer}, cache, lambda t: t.numpy().tobytes(), vote)
    embed = lambda t: t.reshape(1, 1)
    t = 0.25
    adjacent = t + 2**-25
    assert round(t, 7) == round(adjacent, 7)
    assert _fp32_hint_key((t, adjacent)) == (0x3e800000, 0x3e800001)
    table.prefill(embed, [0.75, 0.0], "cpu")
    table.set_step_hint((t,))
    table.prepare(torch.tensor([[t]]))
    assert vote.call_count == 1 and table.hits == 1
    for _ in range(2):
        table.set_step_hint((adjacent,))
        table.prepare(torch.tensor([[adjacent]]))
    assert vote.call_count == 3
    assert list(table.fast_steps) == [(_fp32_hint_key((t,)), "cpu")]
    layer.weight.add_(1)
    table.set_step_hint((t,))
    table.prepare(torch.tensor([[t]]))
    assert vote.call_count == 4 and vote.call_args.args[0] is False
    assert not table.fast_steps and table._prefilled_signature is None
    assert len(table.entries) == 1 and table.used == table.current["a"].nbytes


@pytest.mark.parametrize("case", ["host", "bias", "cpu", "missing", "eligible"])
def test_graph_eligibility(monkeypatch, case):
    monkeypatch.setenv("H3_TEXT_FUSION", "1")
    monkeypatch.setenv("H3_TEXT_GRAPH", "1")
    monkeypatch.setenv("H3_HOST_LAYERS", "1" if case == "host" else "0")
    encoder = NS(_is_quantized_linear=lambda _: False, _apply_rotary_pos_emb=Mock(),
                 _scaled_dot_product_attention=Mock())
    monkeypatch.setitem(sys.modules, MINIMAX, NS(encoder=encoder))
    monkeypatch.setitem(sys.modules, "torch_npu", NS())
    monkeypatch.setattr(text_fusion, "_install_attn_nz", Mock())
    monkeypatch.setattr(text_fusion, "_install_mlp_nz", Mock())

    def proj():
        return NS(weight=NS(device=NS(type="npu")), bias=None)

    layers = [NS(self_attn=NS(qkv_proj=proj(), o_proj=proj(), forward=lambda: None),
                 mlp=NS(gate_up_proj=proj(), down_proj=proj(), forward=lambda: None))
              for _ in range(2)]
    if case == "bias":
        layers[1].self_attn.o_proj.bias = torch.ones(1)
    if case == "cpu":
        layers[1].mlp.down_proj.weight = torch.ones(1)
    if case == "missing":
        del layers[1].mlp
    model = NS(layers=layers, rotary_emb=Mock(), forward=lambda: None)
    assert text_fusion.install_text_fusion(NS(text_encoder=NS(text_model=model)))
    assert getattr(model, "_h3_text_graph", False) == (case == "eligible")


def test_constant_log_tags():
    plugin = Path(image_wave.__file__).parent
    for name, tags in (("catlass_fa", ("m12_active",)), ("catlass_fc1", ("fc1_active", "mm_active")),
                       ("tp_overlap", ("tp_active", "p2p_active", "gate_active"))):
        source = (plugin / (name + ".py")).read_text()
        assert all(f'"{tag}"' in source for tag in tags)
        assert "seen.add((" not in source
