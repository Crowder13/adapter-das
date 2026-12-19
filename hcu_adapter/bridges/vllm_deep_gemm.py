"""vLLM-side DeepGEMM enablement on HCU.

Mirrors the sglang bridge (``sglang_deep_gemm.py``). DTK ships the ``deepgemm``
wheel, so this bridge (a) registers the upstream-named ``deep_gemm`` module via
the host-agnostic shim (``features/deep_gemm/deep_gemm_dtk.install``) and (b)
lets the HCU platform report DeepGEMM support, so vllm's own DeepGEMM paths
(``vllm/utils/deep_gemm.py``, ``kernels/linear/scaled_mm/deep_gemm.py``,
``fused_moe/experts/deep_gemm_moe.py``) activate on HCU.

vllm gates DeepGEMM behind three checks (``vllm/utils/deep_gemm.py``)::

    is_deep_gemm_supported() =
        current_platform.support_deep_gemm()   # HCU override in vllm.py
        and envs.VLLM_USE_DEEP_GEMM            # default True
        and has_deep_gemm()                    # satisfied by this alias

Unlike sglang's bare ``import deep_gemm``, vllm probes availability with
``importlib.util.find_spec``; the shim therefore needs a real ``__spec__``,
which ``deep_gemm_dtk.install()`` sets.

Opt-in via ``HCU_DEEPGEMM_BRIDGE`` (default on unless ``=0``). With no DTK
``deepgemm`` wheel the probe returns None and vllm keeps its vendored/fallback
GEMM path instead of a partial import.
"""
import importlib.util
import logging
import sys

from hcu_adapter.infra import hcu_env as _env

log = logging.getLogger("hcu.adapter")


def _dtk_deepgemm_available() -> bool:
    """Whether the DTK ``deepgemm`` wheel is importable (the alias source)."""
    if "deepgemm" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("deepgemm") is not None
    except (ImportError, ValueError):
        return False


def support_deep_gemm() -> bool:
    """Whether HCU should report DeepGEMM support to vllm's platform gate.

    Consumed by ``_HcuPlatform.support_deep_gemm`` in ``vllm.py``. Requires the
    opt-in and a usable DTK ``deepgemm`` wheel (the shared alias source).
    """
    if not _env.enabled("HCU_DEEPGEMM_BRIDGE"):
        return False
    return _dtk_deepgemm_available()


def install() -> bool:
    """Register the DTK ``deep_gemm`` alias for vllm (opt-in)."""
    if not _env.enabled("HCU_DEEPGEMM_BRIDGE"):
        log.info(
            "HCU adapter: vllm DeepGEMM bridge disabled (HCU_DEEPGEMM_BRIDGE=0)"
        )
        return False
    if not _dtk_deepgemm_available():
        return False
    from ..features.deep_gemm import deep_gemm_dtk as _dgd

    try:
        _dgd.install()
    except ImportError:
        return False
    if "deep_gemm" not in sys.modules:
        return False
    # vllm probes deep_gemm availability via importlib.util.find_spec
    # (has_deep_gemm), which raises ValueError for a shim whose __spec__ is
    # None. sglang only needs ``import deep_gemm``, so this __spec__ fixup is
    # vllm-specific and stays here instead of the shared sglang-facing
    # installer.
    import importlib.machinery

    import deepgemm as _dtk

    origin = getattr(_dtk, "__file__", None)
    for name in ("deep_gemm", "deep_gemm.utils", "deep_gemm.utils.layout"):
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "__spec__", None) is None:
            mod.__spec__ = importlib.machinery.ModuleSpec(
                name, loader=None, origin=origin
            )
    log.info("HCU adapter: vllm DeepGEMM bridge installed (DTK deep_gemm alias)")
    return True
