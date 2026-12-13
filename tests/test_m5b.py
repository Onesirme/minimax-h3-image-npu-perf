import base64
import errno
import io
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'plugin'))
import direct_png as png
from tp_overlap import adaptive_chunks


def test_fused(monkeypatch):
    monkeypatch.setenv('H3_FUSED_PNG','1')
    for shape in ((1,1,3),(1,21845,3),(11,2048,3),(4096,4096,3)):
        a = np.random.default_rng(42).integers(256,size=shape,dtype=np.uint8)
        raw = base64.b64decode(png.fused(a),validate=True)
        assert raw == png.direct_png(a)
        with Image.open(io.BytesIO(raw)) as im:
            assert np.array_equal(a,np.asarray(im))


def test_shm(monkeypatch):
    monkeypatch.setenv('H3_RGB_SHM','1')
    a = np.arange(30000,dtype=np.uint8).reshape(100,100,3)
    with patch.object(png.uuid,'uuid4',return_value=png.uuid.uuid4()) as uid:
        path = Path('/dev/shm/h3_rgb_'+uid.return_value.hex)
        payload = pickle.dumps(png._RGB(a))
        assert path.exists() and len(payload)<200
        assert np.array_equal(pickle.loads(payload).pixels,a)
        assert not path.exists()


def test_wait(monkeypatch):
    monkeypatch.setenv('H3_FULL_WAIT','1')
    class Scheduler:
        def should_end_admission_wait(self,*args,**kwargs):
            return True
        def num_waiting_requests(self):
            return self.n
    png.patch_wait(Scheduler)
    s = Scheduler()
    d = SimpleNamespace(deadline=.25,max_batch=3)
    for s.n,t,expected in ((2,.051,False),(3,0,True),(1,.25,True)):
        assert s.should_end_admission_wait(d,now=t,stable_since=0) == expected


def test_shm_enospc(monkeypatch):
    monkeypatch.setenv("H3_RGB_SHM", "1")
    a = np.arange(30000, dtype=np.uint8).reshape(100, 100, 3)
    key = png.uuid.uuid4()
    path = Path("/dev/shm/h3_rgb_" + key.hex)
    with patch.object(png.uuid, "uuid4", return_value=key), patch.object(
            png.os, "posix_fallocate", side_effect=OSError(errno.ENOSPC, "No space left on device")) as reserve:
        payload = pickle.dumps(png._RGB(a))
    reserve.assert_called_once()
    assert not path.exists()
    assert np.array_equal(np.asarray(pickle.loads(payload)), a)


def test_missing_gcc(monkeypatch, tmp_path):
    monkeypatch.setenv("H3_PNG_CACHE", str(tmp_path))
    png._library.cache_clear()
    try:
        with patch.object(png.subprocess, "run", side_effect=FileNotFoundError("gcc")):
            assert png._library() is None
    finally:
        png._library.cache_clear()


def test_adaptive_chunks():
    for n in (16384, 16528, 20000):
        assert adaptive_chunks(n, 12) == adaptive_chunks(n, 8) == 4
        assert adaptive_chunks(n, 2) == 2
    for n in (20001, 33056, 49584):
        assert adaptive_chunks(n, 12) == 12
        assert adaptive_chunks(n, 8) == 8
