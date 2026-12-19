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

Opt-in via ``HCU_DEEPGEMM_BRIDGE`` (default off unless ``=1``). With no DTK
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
    if not _env.vllm_custom_ops_allowed() or not _env.enabled("HCU_DEEPGEMM_BRIDGE"):
        return False
    return _dtk_deepgemm_available()


def _wrap_fp8_weight_packing(function, pack_weight, fallback):
    """Dispatch between DTK per-channel and Triton 128x128-block recipes."""
    packed = {}

    import functools

    @functools.wraps(function)
    def _wrapped(a, b, d, *args, **kwargs):
        # vllm.utils.deep_gemm appends this argument to every grouped call.
        # The DTK/Triton paths consume logical FP32 scales, not UE8M0 casts.
        if not kwargs.pop("disable_ue8m0_cast", True):
            raise NotImplementedError(
                "DTK DeepGEMM does not support UE8M0 scale casting"
            )
        weight, scale = b
        if weight.dim() != 3:
            return function(a, b, d, *args, **kwargs)
        try:
            a_tensor, a_scale = a
            a_rows = a_tensor.numel() // a_tensor.shape[-1]
            b_rows = weight.numel() // weight.shape[-1]
            dtk_scales = (
                a_scale.numel() == a_rows and scale.numel() == b_rows
            )
        except (AttributeError, IndexError, TypeError, ZeroDivisionError):
            dtk_scales = False
        if not dtk_scales:
            if fallback is None or fallback is function:
                raise NotImplementedError(
                    "DTK gfx938 FP8 grouped GEMM requires per-token "
                    "activation scales and per-output-channel weight scales; "
                    "vllm 128x128 block scales need the Triton fallback"
                )
            return fallback(a, b, d, *args, **kwargs)
        key = (
            weight.data_ptr(), tuple(weight.shape), weight.dtype,
            weight.device,
        )
        version = getattr(weight, "_version", 0)
        cached = packed.get(key)
        if cached is None or cached[0] != version:
            packed_weight = pack_weight(weight.contiguous())
            packed[key] = (version, packed_weight)
        else:
            packed_weight = cached[1]
        return function(a, (packed_weight, scale), d, *args, **kwargs)

    _wrapped._hcu_vllm_weight_packing = True
    return _wrapped


def _install_fp8_weight_packing(shim, dtk) -> None:
    # gfx938 rejects vllm's native 3-D FP8 weights ("packed_weight must be
    # 7D"). Pack once per weight storage; repeated installs must not stack
    # wrappers or allocate another packed copy. Use the DTK entry only for
    # its supported scale recipe, preserving vllm's 128x128-block fallback.
    get_arch = getattr(dtk, "_get_current_gfx_arch", None)
    if get_arch is None:
        try:
            contiguous = importlib.import_module(
                "deepgemm.m_group_gemm_nt_contiguous"
            )
            get_arch = getattr(contiguous, "_get_current_gfx_arch", None)
        except ImportError:
            return
    if get_arch is None or get_arch() != "gfx938":
        return
    for entry, pack_name in (
        ("m_grouped_fp8_gemm_nt_contiguous", "pack_fp8_contiguous_weight"),
        ("m_grouped_fp8_gemm_nt_masked", "pack_fp8_masked_weight"),
    ):
        current = getattr(shim, entry, None)
        function = getattr(dtk, entry, None)
        pack_weight = getattr(dtk, pack_name, None)
        if (
            function is None or pack_weight is None
            or getattr(current, "_hcu_vllm_weight_packing", False)
        ):
            continue
        fallback = current
        if entry == "m_grouped_fp8_gemm_nt_masked":
            fallback = getattr(shim, "fp8_m_grouped_gemm_nt_masked", current)
        setattr(
            shim, entry,
            _wrap_fp8_weight_packing(function, pack_weight, fallback),
        )


def _disable_vllm_e8m0_for_dtk() -> None:
    """DTK and its fallback consume FP32 scales, not vllm's UE8M0 recipe."""
    try:
        from vllm.utils import deep_gemm as vllm_dg
    except ImportError:
        return
    if getattr(
        vllm_dg.is_deep_gemm_e8m0_used, "_hcu_vllm_fp32_scales", False
    ):
        return

    def _use_fp32_scales() -> bool:
        return False

    _use_fp32_scales._hcu_vllm_fp32_scales = True
    vllm_dg.is_deep_gemm_e8m0_used = _use_fp32_scales


def install() -> bool:
    """Register the DTK ``deep_gemm`` alias for vllm (opt-in)."""
    if not _env.vllm_custom_ops_allowed() or not _env.enabled("HCU_DEEPGEMM_BRIDGE"):
        log.info(
            "HCU adapter: vllm DeepGEMM bridge disabled (HCU_DEEPGEMM_BRIDGE=0)"
        )
        return False
    if not _dtk_deepgemm_available():
        return False
    import deepgemm as _dtk

    existing = sys.modules.get("deep_gemm")
    if (
        existing is not None
        and getattr(existing, "dtk_deepgemm", None) is not _dtk
    ):
        log.warning(
            "HCU adapter: deep_gemm already loaded by another provider; "
            "leaving it unchanged"
        )
        return False
    from ..features.deep_gemm import deep_gemm_dtk as _dgd

    try:
        _dgd.install()
    except ImportError:
        return False
    shim = sys.modules.get("deep_gemm")
    if shim is None or getattr(shim, "dtk_deepgemm", None) is not _dtk:
        return False
    # vllm probes deep_gemm availability via importlib.util.find_spec
    # (has_deep_gemm), which raises ValueError for a shim whose __spec__ is
    # None. sglang only needs ``import deep_gemm``, so this __spec__ fixup is
    # vllm-specific and stays here instead of the shared sglang-facing
    # installer.
    import importlib.machinery

    origin = getattr(_dtk, "__file__", None)
    for name in ("deep_gemm", "deep_gemm.utils", "deep_gemm.utils.layout"):
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "__spec__", None) is None:
            mod.__spec__ = importlib.machinery.ModuleSpec(
                name, loader=None, origin=origin
            )
    _install_fp8_weight_packing(shim, _dtk)
    _disable_vllm_e8m0_for_dtk()
    log.info("HCU adapter: vllm DeepGEMM bridge installed (DTK deep_gemm alias)")
    return True
