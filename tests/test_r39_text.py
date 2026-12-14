"""TP2 text/DiT slot reuse without a device."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import text_fusion


def test_native_before_peer_init_and_after_teardown():
    proj = Mock()
    x = object()
    pipeline = SimpleNamespace()
    assert text_fusion._row_projection(proj, x, lambda: pipeline) is proj.return_value
    pipeline._h3_peer_ctx = SimpleNamespace(loc_bufs=[])
    assert text_fusion._row_projection(proj, x, lambda: pipeline) is proj.return_value
    assert proj.call_args_list == [call(x), call(x)]


def test_text_reuses_dit_notifications_and_falls_back_on_capacity():
    dev = SimpleNamespace(type="npu")
    x = Mock(device=dev, shape=(2, 3, 4096), dtype=torch.bfloat16)
    x.numel.return_value = 6 * 4096
    weight = Mock(dtype=x.dtype, shape=(5120, 4096))
    proj = Mock(bias=None, _tp_size=2, input_is_parallel=True, output_dtype=x.dtype, weight=weight)
    for cores in (40, 48):
        buffers = [Mock(device=dev), Mock(device=dev)]
        for buf in buffers:
            buf.numel.return_value = 6 * 5120
            buf.view.return_value = torch.empty(6 * 5120, dtype=x.dtype)
        ctx = SimpleNamespace(loc_bufs=buffers, peer_ptrs=[10, 11], ping=1,
                              used=[False, True], full_aiv=cores, lib=Mock(),
                              my_ready=[[20], [21]], peer_ready=[[30], [31]],
                              my_done=[40, 41], peer_done=[50, 51])
        pipeline = SimpleNamespace(_h3_peer_ctx=ctx)
        with patch.dict("os.environ", H3_TEXT_PEER_HBM="0"):
            assert text_fusion._row_projection(proj, x, lambda: pipeline) is proj.return_value
        with patch.object(proj, "bias", object()):
            assert text_fusion._row_projection(proj, x, lambda: pipeline) is proj.return_value
        assert ctx.ping == 1 and not ctx.lib.mock_calls
        with patch.object(torch, "mm") as mm:
            for slot in (1, 0, 1):
                reused = ctx.used[slot]
                ctx.lib.reset_mock()
                y = text_fusion._row_projection(proj, x, lambda: pipeline)
                local = mm.call_args.kwargs["out"]
                assert local.data_ptr() == buffers[slot].view.return_value.data_ptr()
                waits = [call.queued_wait_notify(40 + slot)] if reused else []
                assert ctx.lib.mock_calls == waits + [
                    call.queued_record_notify(30 + slot),
                    call.queued_wait_notify(20 + slot),
                    call.queued_peer_add_bf16(cores, (local, y), 10 + slot, 6 * 5120),
                    call.queued_record_notify(50 + slot),
                ]
        assert ctx.ping == 4 and all(ctx.used)
        buffers[0].numel.return_value -= 1
        assert text_fusion._row_projection(proj, x, lambda: pipeline) is proj.return_value
        assert ctx.ping == 4
