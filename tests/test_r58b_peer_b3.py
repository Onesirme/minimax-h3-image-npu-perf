import pytest

import tp_overlap as tp
from test_m56c_peer_18taper import _run_tp2_peer_bits, clear_peer_env  # noqa: F401


@pytest.mark.parametrize("quota", [40, 48])
@pytest.mark.parametrize("op", ["OUT", "FC2"])
def test_b3_peer_overrides(monkeypatch, quota, op):
    rows = 49584
    monkeypatch.setenv(f"H3_PEER_CHUNKS_B2_{op}", "8")
    monkeypatch.setenv(f"H3_PEER_CHUNKS_B3_{op}", "12")
    monkeypatch.setenv(f"H3_PEER_{op}_AIV", "6")
    for taper in (0, 1):
        monkeypatch.setenv(f"H3_PEER_{op}_TAPER", str(taper))
        monkeypatch.setenv(f"H3_PEER_TAPER_{op}", str(1 - taper))
        expected = tp.peer_hbm_slices(rows, 12, bool(taper))
        assert tp.peer_hbm_plan(rows, op == "FC2", quota) == (expected, 6, quota)
    monkeypatch.setenv(f"H3_PEER_{op}_AIV", "64")
    assert tp.peer_hbm_plan(rows, op == "FC2", quota)[1:] == (quota, quota)


def test_tp2_b3_peer_bits():
    _run_tp2_peer_bits(batch=3)
