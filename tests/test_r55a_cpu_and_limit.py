"""R55a CPU quota and Ascend device-limit regressions."""
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import ascendc_runtime as rt
import catlass_fa as fa
import catlass_qkv as qkv
import fast_json
import tp_overlap


@pytest.mark.parametrize("cpus, workers", [(1, 1), (2, 1), (3, 2), (4, 2), (6, 3), (8, 3), (16, 3)])
def test_cpu_scaling(monkeypatch, cpus, workers):
    monkeypatch.setenv("H3_WAVE", "3")
    monkeypatch.delenv("H3_POSTPROC_WORKERS", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: range(cpus))
    monkeypatch.setattr(Path, "read_text", Mock(side_effect=FileNotFoundError))
    assert fast_json._effective_cpus() == cpus
    assert fast_json._workers() == workers


@pytest.mark.parametrize("root", [None, "max 100000"])
def test_nested_quota(monkeypatch, root):
    files = {"/proc/self/cgroup": "1:name=systemd:/foo\n0::/pod/container\n",
             "/sys/fs/cgroup/pod/container/cpu.max": "400000 100000"}
    if root:
        files["/sys/fs/cgroup/cpu.max"] = root

    def read(path):
        if str(path) not in files:
            raise FileNotFoundError
        return files[str(path)]

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: range(16))
    monkeypatch.delenv("H3_POSTPROC_WORKERS", raising=False)
    monkeypatch.setenv("H3_WAVE", "3")
    assert fast_json._effective_cpus() == 4
    assert fast_json._workers() == 2
    monkeypatch.setenv("H3_POSTPROC_WORKERS", "5")
    assert fast_json._workers() == 5


@pytest.mark.parametrize("cores, grid", [(20, (1, 6)), (24, (2, 3))])
def test_device_limit(monkeypatch, cores, grid):
    limits = dict(cube_core_num=cores, vector_core_num=2 * cores)
    query = Mock(return_value=limits)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_limit=query, current_device=lambda: 1),
                        raising=False)
    lib = SimpleNamespace(cores=lambda: 24, aiv=lambda: 48)
    monkeypatch.setattr(rt, "load", lambda: lib)
    hardware, active = fa._core_counts(lib, SimpleNamespace(index=1))
    assert (hardware, active) == (24, cores)
    assert qkv._schedule(active, 2) == grid
    assert rt.aiv_count() == 2 * cores
    assert tp_overlap.peer_hbm_plan(33056, True, rt.aiv_count(1))[2] == 2 * cores
    query.assert_called_with(1)
    assert rt.clamp_cores(20, 1, "cube_core_num") == 20
    query.side_effect = RuntimeError("unavailable")
    assert fa._core_counts(lib, SimpleNamespace(index=1)) == (24, 24)
    assert rt.aiv_count() == 48
