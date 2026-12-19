# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""vLLM DeepGEMM bridge: opt-in gate, alias install, and find_spec plumbing.

CPU plumbing only — a clean interpreter with a fake DTK ``deepgemm`` provider
checks route selection. vllm probes availability with
``importlib.util.find_spec`` (vllm.utils.deep_gemm.has_deep_gemm), unlike
sglang's bare ``import deep_gemm``; the shim must therefore expose a real
``__spec__`` or find_spec raises ValueError. That vllm-specific contract is what
this file pins down. Kernel numerics live in tests/kernels.
"""
import os
from pathlib import Path
import subprocess
import sys


def _run(script, extra_env=None):
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, HCU_ADAPTER_HOST="none", HIP_VISIBLE_DEVICES="",
               CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(root))
    env.pop("HCU_DEEPGEMM_BRIDGE", None)
    if extra_env:
        env.update(extra_env)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env, cwd=root, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_default_is_optin_disabled():
    # The registry default for HCU_DEEPGEMM_BRIDGE is "0": DeepGEMM stays off
    # until explicitly enabled, on both the gate and the installer.
    _run(r"""
import sys
from hcu_adapter.infra import hcu_env
from hcu_adapter.bridges import vllm_deep_gemm
assert hcu_env.enabled("HCU_DEEPGEMM_BRIDGE") is False
assert vllm_deep_gemm.support_deep_gemm() is False
assert vllm_deep_gemm.install() is False
assert "deep_gemm" not in sys.modules
""")


def test_custom_ops_master_switch_disables():
    _run(r"""
from hcu_adapter.bridges import vllm_deep_gemm
assert vllm_deep_gemm.support_deep_gemm() is False
assert vllm_deep_gemm.install() is False
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "1", "VLLM_HCU_USE_CUSTOM_OPS": "0"})


def test_explicit_optout_disabled():
    _run(r"""
import sys
from hcu_adapter.bridges import vllm_deep_gemm
assert vllm_deep_gemm.support_deep_gemm() is False
assert vllm_deep_gemm.install() is False
assert "deep_gemm" not in sys.modules
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "0"})


def test_optin_without_wheel_is_noop():
    # Enabled but no usable DTK deepgemm wheel: probe() is None, so vllm keeps
    # its vendored/fallback path instead of a partial alias.
    _run(r"""
import importlib.util
import sys
orig = importlib.util.find_spec
importlib.util.find_spec = lambda k, *a, **kw: (
    None if k == "deepgemm" else orig(k, *a, **kw)
)
from hcu_adapter.bridges import vllm_deep_gemm
assert vllm_deep_gemm.support_deep_gemm() is False
assert vllm_deep_gemm.install() is False
assert "deep_gemm" not in sys.modules
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "1"})


def test_optin_install_registers_findable_deep_gemm():
    # Core vllm contract: after install the shim is importable AND find_spec
    # resolves it (a None __spec__ would make vllm's has_deep_gemm raise).
    _run(r"""
import sys
import types
import importlib.util

raw = types.ModuleType("deepgemm")
raw.__file__ = "<fake-deepgemm>"
for key in ("m_grouped_bf16_gemm_nt_masked", "fp8_m_grouped_gemm_nt_masked",
            "m_grouped_fp8_gemm_nt_contiguous", "fp8_paged_mqa_logits",
            "get_paged_mqa_logits_metadata", "get_num_sms", "fp8_mqa_logits"):
    setattr(raw, key, lambda *a, **k: None)
sys.modules["deepgemm"] = raw
for k in list(sys.modules):
    if k == "deep_gemm" or k.startswith("deep_gemm."):
        del sys.modules[k]
vllm_pkg = types.ModuleType("vllm")
vllm_utils = types.ModuleType("vllm.utils")
vllm_dg = types.ModuleType("vllm.utils.deep_gemm")
vllm_dg.is_deep_gemm_e8m0_used = lambda: True
vllm_utils.deep_gemm = vllm_dg
sys.modules["vllm"] = vllm_pkg
sys.modules["vllm.utils"] = vllm_utils
sys.modules["vllm.utils.deep_gemm"] = vllm_dg

from hcu_adapter.bridges import vllm_deep_gemm
assert vllm_deep_gemm.support_deep_gemm() is True
assert vllm_deep_gemm.install() is True
assert vllm_dg.is_deep_gemm_e8m0_used() is False
shim = sys.modules["deep_gemm"]
for name in ("deep_gemm", "deep_gemm.utils", "deep_gemm.utils.layout"):
    assert sys.modules[name].__spec__ is not None, name
    assert importlib.util.find_spec(name) is not None, name
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "1"})


def test_preloaded_third_party_deep_gemm_is_not_modified():
    _run(r"""
import sys
import types

third_party = types.ModuleType("deep_gemm")
third_party.__spec__ = None
sentinel = lambda *a, **k: "third-party"
third_party.m_grouped_fp8_gemm_nt_contiguous = sentinel
raw = types.ModuleType("deepgemm")
sys.modules["deep_gemm"] = third_party
sys.modules["deepgemm"] = raw
from hcu_adapter.bridges import vllm_deep_gemm
assert vllm_deep_gemm.install() is False
assert sys.modules["deep_gemm"] is third_party
assert third_party.__spec__ is None
assert third_party.m_grouped_fp8_gemm_nt_contiguous is sentinel
assert "deep_gemm.utils" not in sys.modules
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "1"})


def test_fp8_native_weights_are_packed_once_for_dtk():
    # gfx938's contiguous/masked FP8 kernels require 7-D packed weights,
    # while vllm owns native [E, N, K] tensors. The vllm-only wrapper packs
    # each storage once and repeated install() calls do not stack wrappers.
    _run(r"""
import sys
import types

class Weight:
    def __init__(self, shape):
        self.shape = shape
        self.dtype = "fp8"
        self.device = "cpu"
        self._version = 0
    def dim(self):
        return len(self.shape)
    def numel(self):
        result = 1
        for size in self.shape:
            result *= size
        return result
    def data_ptr(self):
        return 12345
    def contiguous(self):
        return self

packs = []
raw = types.ModuleType("deepgemm")
raw.__file__ = "<fake-deepgemm>"
raw._get_current_gfx_arch = lambda: "gfx938"
def pack(weight):
    assert weight.dim() == 3
    packs.append(weight)
    return Weight((2, 2, 8, 2, 4, 16, 16))
def gemm(a, b, d, *args, **kwargs):
    assert "disable_ue8m0_cast" not in kwargs
    return b[0]
raw.pack_fp8_contiguous_weight = pack
raw.pack_fp8_masked_weight = pack
raw.m_grouped_fp8_gemm_nt_contiguous = gemm
raw.m_grouped_fp8_gemm_nt_masked = gemm
sys.modules["deepgemm"] = raw

from hcu_adapter.bridges import vllm_deep_gemm
assert vllm_deep_gemm.install() is True
assert vllm_deep_gemm.install() is True
weight = Weight((2, 256, 128))
activation = Weight((512, 128))
args = (
    (activation, Weight((512,))),
    (weight, Weight((2, 256))),
    None,
)
shim = sys.modules["deep_gemm"]
first = shim.m_grouped_fp8_gemm_nt_contiguous(
    *args, disable_ue8m0_cast=True
)
second = shim.m_grouped_fp8_gemm_nt_contiguous(*args)
assert first is second and first.dim() == 7
assert len(packs) == 1
weight._version += 1
updated = shim.m_grouped_fp8_gemm_nt_contiguous(*args)
assert updated is not first and updated.dim() == 7
assert len(packs) == 2
masked = shim.m_grouped_fp8_gemm_nt_masked(*args)
assert masked.dim() == 7
assert len(packs) == 3

fallback_calls = []
def fallback(*args):
    fallback_calls.append(args)
    return "block-scale-fallback"
wrapped = vllm_deep_gemm._wrap_fp8_weight_packing(gemm, pack, fallback)
block_args = (
    (activation, Weight((512, 2))),
    (weight, Weight((2, 2, 2))),
    None,
)
assert wrapped(*block_args, disable_ue8m0_cast=True) == "block-scale-fallback"
assert len(fallback_calls) == 1 and len(packs) == 3
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "1"})
