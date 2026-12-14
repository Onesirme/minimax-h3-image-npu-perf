import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import catlass_qkv as qkv


def test_lossless_head_split():
    w = torch.randn((10752, 5376), dtype=torch.bfloat16)
    w[0, 0] = -0.0
    packed = qkv.pack_strassen(w)
    assert packed.shape == (4, 168, 336, 16, 16)
    assert packed.is_contiguous()
    for i, quadrant in enumerate(packed):
        k = (i // 2) * 2688
        side = i % 2
        for group in range(3):
            start = (group * 2 + side) * 1792
            block = quadrant[:, group * 112:(group + 1) * 112]
            expected = w[start:start + 1792, k:k + 2688]
            assert torch.equal(qkv.unpack(block.contiguous()), expected)
    assert torch.equal(qkv.unpack_strassen(packed).view(torch.int16), w.view(torch.int16))


def test_invalid_shapes():
    with pytest.raises(ValueError):
        qkv.pack_strassen(torch.empty((5376, 10752), device='meta'))
    with pytest.raises(ValueError):
        qkv.unpack_strassen(torch.empty((4, 168, 448, 16, 16), device='meta'))


def test_per_image_activation_ranges():
    totals = [16528, 16784, 16528]
    spans = qkv._spans(totals)
    assert spans == [(0, 16528, 8192, 0), (16528, 33312, 8320, 8192),
                     (33312, 49840, 8192, 16512)]
    assert qkv._spans([17, 256, 430]) == [(0, 17, 0, 0), (17, 273, 128, 0),
                                         (273, 703, 128, 128)]
    layout = {sum(totals): [(s, e, e-s-24, None) for s, e, _, _ in spans]}
    wave = SimpleNamespace(_layout=SimpleNamespace(get=lambda: layout))
    with patch.dict(sys.modules, image_wave=wave):
        assert qkv._prep_spans(sum(totals)) == spans
        layout[sum(totals)][1] = (16527, 33312, 16760, None)
        assert qkv._prep_spans(sum(totals)) is None


@pytest.mark.parametrize('cores', [20, 24])
def test_shared_workspace(cores):
    assert qkv._schedule(cores) == ((3, 4) if cores == 20 else (2, 3))
    device = torch.device('meta')
    ws = dict(ws_a=object(), ws_b=object(), ws_tile=object(), cap_hm=25344)
    fc1 = SimpleNamespace(_strassen_ws={device: ws})
    with patch.dict(sys.modules, catlass_fc1=fc1):
        assert qkv._get_strassen_ws(device, torch.bfloat16, cores, 24704) is ws
    with patch.dict(sys.modules, catlass_fc1=None, **{'plugin.catlass_fc1': None}), \
            patch.object(qkv, '_strassen_ws', {}):
        standalone = qkv._get_strassen_ws(device, torch.bfloat16, cores, 24704)
        assert standalone['ws_tile'].shape == (cores, 2, 128, 256)
        assert standalone['ws_b'].shape == (4, 168, 336, 16, 16)
        grown = qkv._get_strassen_ws(device, torch.bfloat16, cores, 26000)
        assert grown['ws_a'].shape == (4, 26112, 2688)
        assert grown['ws_tile'] is standalone['ws_tile']
