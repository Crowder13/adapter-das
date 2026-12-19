# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""vLLM-side DeepEP enablement on HCU.

vllm calls the upstream deep_ep API: ``low_latency_dispatch`` passes the routing
weights only at combine, and its dispatch frame (``deepep_ll.prepare_async``)
carries ``topk_weights`` as a local. The DTK deep_ep fork instead wants
``topk_weight`` as the 3rd positional plus ``quant_type``-based quantization.

This is the same upstream->DTK signature translation the sglang bridge performs,
and the ``deep_ep.Buffer.low_latency_dispatch`` patch it installs is
host-agnostic (it patches the DTK buffer, not any sglang module). Reuse it so
vllm's DeepEP MoE path (``fused_moe/prepare_finalize/deepep_ll.py``) runs
zero-modification. ``low_latency_combine`` already matches upstream
(x, topk_idx, topk_weights, handle), so only dispatch needs translation.

Enabled via ``HCU_DEEPEP_BRIDGE`` (registry default 1). Multi-card EP correctness
still needs a multi-HCU MoE environment to validate; the unit test only pins the
signature-translation contract on a mocked buffer.
"""
import importlib.util
import logging
import sys

from hcu_adapter.infra import hcu_env as _env

log = logging.getLogger("hcu.adapter")


def install() -> bool:
    """Install the DTK dispatch translation while preserving its public API."""
    if not _env.vllm_custom_ops_allowed() or not _env.enabled("HCU_DEEPEP_BRIDGE"):
        return False
    if "deep_ep" not in sys.modules:
        try:
            if importlib.util.find_spec("deep_ep") is None:
                return False
        except (ImportError, ValueError):
            return False
    # Reuse the host-agnostic translation, but do not let its *args/**kwargs
    # compatibility facade hide the native DTK signature from Channel-FP8 and
    # deepep_auto introspection.
    import inspect

    import deep_ep

    original = deep_ep.Buffer.low_latency_dispatch
    native = getattr(original, "_hcu_quant_type_dispatch", original)
    native_signature = inspect.signature(native)
    from . import sglang_deep_ep

    sglang_deep_ep.install(_env)
    patched = deep_ep.Buffer.low_latency_dispatch
    if getattr(patched, "_hcu_accepts_quant_type", False):
        patched.__signature__ = native_signature
    log.info("HCU adapter: vllm DeepEP bridge installed (DTK deep_ep dispatch)")
    return True
