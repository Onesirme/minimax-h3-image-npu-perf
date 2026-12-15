import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

import tp_overlap


class PeerHBMPlanTests(unittest.TestCase):
    def test_plan_b1_b2_b3_on_48_and_40_aiv(self):
        for full_aiv in (48, 40):
            # Uniform OUT requests 14 chunks on 48 AIV, yielding 13 aligned slices.
            b2_out = (16, 16) if full_aiv == 40 else (13, 20)
            b2_fc2 = 18 if full_aiv == 40 else 10
            for n, is_fc2, exp_chunks, exp_mid in (
                (49584, False, 15, 16),
                (49584, True, 20 if full_aiv == 40 else 10, 8 if full_aiv == 40 else 10),
                (33056, False, *b2_out),
                (33056, True, b2_fc2, 8),
                (16528, False, 8, 16),
                (16528, True, 6, 8),
            ):
                sls, av_mid, av_tail = tp_overlap.peer_hbm_plan(n, is_fc2=is_fc2, full_aiv=full_aiv)
                self.assertEqual(len(sls), exp_chunks, (n, is_fc2, full_aiv))
                self.assertEqual(av_mid, exp_mid)
                self.assertEqual(av_tail, full_aiv)
                self.assertEqual(sls[0].start, 0)
                self.assertEqual(sls[-1].stop, n)
                for i, sl in enumerate(sls):
                    self.assertGreater(sl.stop, sl.start)
                    if i > 0:
                        self.assertEqual(sl.start, sls[i - 1].stop)
                        self.assertEqual(sl.start % 256, 0)

    def test_ping_pong_notify_protocol_variable_chunks(self):
        class FakeEvent:
            def __init__(self):
                self.records = 0

            def record(self, stream):
                self.records += 1

        class FakeStream:
            def __init__(self):
                self.waits = []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def wait_event(self, ev):
                self.waits.append(ev)

            def synchronize(self):
                pass

        lib = Mock()
        main, side = FakeStream(), FakeStream()
        loc_bufs = [torch.zeros(49920, 5376, dtype=torch.bfloat16) for _ in range(2)]
        peer_ptrs = [0x10000000, 0x20000000]
        slots = tp_overlap._PEER_MAX_CHUNKS
        self.assertEqual(slots, 20)
        my_ready = [[100 + b * slots + c for c in range(slots)] for b in range(2)]
        peer_ready = [[200 + b * slots + c for c in range(slots)] for b in range(2)]
        my_done = [300, 301]
        peer_done = [400, 401]

        npu_ns = NS(current_stream=lambda: main, stream=lambda s: s, Event=FakeEvent)
        with patch.object(torch, "npu", npu_ns, create=True):
            ctx = tp_overlap.PeerHBMContext(
                lib, loc_bufs, peer_ptrs, ["k0", "k1"], my_ready, peer_ready,
                my_done, peer_done, full_aiv=40, max_rows=49920,
            )
            seq = [
                (49584, 3584, 15, 0, False),  # call 0 -> b=0, first use (no my_done wait)
                (49584, 7168, 20, 1, False),  # call 1 -> b=1, first use (no my_done wait)
                (33056, 3584, 16, 0, True),   # call 2 -> b=0, reuse (MUST wait my_done[0])
                (16528, 7168, 6, 1, True),    # call 3 -> b=1, reuse (MUST wait my_done[1])
                (49584, 3584, 15, 0, True),   # call 4 -> b=0, reuse (MUST wait my_done[0])
                (33056, 7168, 18, 1, True),   # tapered B2 FC2 uses slots 16 and 17
            ]
            for n, k, exp_ch, exp_b, exp_wait_done in seq:
                lib.reset_mock()
                x = torch.zeros(n, k, dtype=torch.bfloat16)
                r = torch.zeros(n, 5376, dtype=torch.bfloat16)
                g = torch.zeros(3, 5376, dtype=torch.bfloat16)
                w = torch.zeros(5376, dtype=torch.bfloat16)
                idx = torch.zeros(n, dtype=torch.int64)
                args = (r, g, w, g, g, idx, 1e-6)
                mm = Mock()
                o, y = tp_overlap.project_gated_peer(x, w, args, side, ctx, mm_fn=mm)
                self.assertEqual(o.shape, (n, 5376))
                self.assertEqual(y.shape, (n, 5376))
                self.assertEqual(mm.call_count, exp_ch)
                self.assertEqual(lib.queued_gate_p2p_peer.call_count, exp_ch)
                rec_handles = [c.args[0] for c in lib.queued_record_notify.call_args_list]
                wait_handles = [c.args[0] for c in lib.queued_wait_notify.call_args_list]
                self.assertEqual(rec_handles, peer_ready[exp_b][:exp_ch] + [peer_done[exp_b]])
                exp_waits = ([my_done[exp_b]] if exp_wait_done else []) + my_ready[exp_b][:exp_ch]
                self.assertEqual(wait_handles, exp_waits)
                # Verify tail core count is full_aiv=40 and byte offsets match sl.start * 5376 * 2
                first_call = lib.queued_gate_p2p_peer.call_args_list[0].args
                last_call = lib.queued_gate_p2p_peer.call_args_list[-1].args
                self.assertEqual(first_call[0], 8 if k == 7168 else 16)
                self.assertEqual(last_call[0], 40)
                self.assertEqual(first_call[2], peer_ptrs[exp_b])
                self.assertGreater(last_call[2], peer_ptrs[exp_b])
                self.assertEqual((last_call[2] - peer_ptrs[exp_b]) % (256 * 5376 * 2), 0)

    def test_disabled_env_returns_none(self):
        with patch.dict(os.environ, {"H3_PEER_HBM": "0"}):
            self.assertFalse(tp_overlap.peer_hbm_enabled())
            self.assertIsNone(tp_overlap.PeerHBMContext.try_create(Mock()))


if __name__ == "__main__":
    unittest.main()
