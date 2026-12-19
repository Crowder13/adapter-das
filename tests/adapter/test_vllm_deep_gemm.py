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

from hcu_adapter.bridges import vllm_deep_gemm
assert vllm_deep_gemm.support_deep_gemm() is True
assert vllm_deep_gemm.install() is True
shim = sys.modules["deep_gemm"]
for name in ("deep_gemm", "deep_gemm.utils", "deep_gemm.utils.layout"):
    assert sys.modules[name].__spec__ is not None, name
    assert importlib.util.find_spec(name) is not None, name
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "1"})
