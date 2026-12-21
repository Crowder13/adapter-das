# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""One fresh, single-process vLLM Engine per master-switch setting."""

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

from ci.vllm_numerics_report import MODES, STEPS
from tools.checkpoint_accuracy import validate_cases
from tools.checkpoint_files import fingerprint
from tools.vllm_upstream_gate import write_json

SWITCH = "VLLM_HCU_USE_CUSTOM_OPS"


def extract(request, case):
    if (
        not request.finished
        or list(request.prompt_token_ids) != case["input_ids"]
        or len(request.outputs) != 1
    ):
        raise ValueError("incomplete or mismatched request")
    output = request.outputs[0]
    ids = list(output.token_ids)
    if (
        output.finish_reason != "length"
        or len(ids) != STEPS
        or not output.logprobs
        or len(output.logprobs) != STEPS
    ):
        raise ValueError("missing generated positions")
    rows = []
    for token, scores in zip(ids, output.logprobs):
        if len(scores) != 20 or token not in scores:
            raise ValueError("missing top20 or sampled token")
        row = sorted(((entry.logprob, idx) for idx, entry in scores.items()), reverse=True)
        if any(not math.isfinite(lp) or lp > 0 for lp, _ in row) or scores[token].logprob != row[0][0]:
            raise ValueError("invalid greedy probability evidence")
        rows.append(row)
    return {"label": case["label"], "token_ids": ids, "top20": rows}


def quant_probe():
    """Exercise the real bridge separately from BF16 model traffic."""
    import torch
    from vllm.model_executor.layers.quantization.input_quant_fp8 import (
        GroupShape,
        QuantFP8,
    )

    from hcu_adapter.bridges import vllm_input_quant_lightop as bridge

    quant = QuantFP8(static=False, group_shape=GroupShape.PER_TOKEN, compile_native=False)
    before = Counter(bridge._COUNTS)
    # Distinct signed rows make stale scales and row permutations visible.
    x = torch.linspace(-1, 1, 1024, device="cuda")[None, :]
    x = (x * torch.tensor([0.5, 1.0, -2.0], device=x.device)[:, None]).bfloat16()
    q, scale = quant.forward_cuda(x)
    if q.shape != x.shape or scale.shape != (3, 1) or not str(q.dtype).startswith("torch.float8_"):
        raise ValueError("invalid per-token FP8 shape")
    torch.testing.assert_close(q.float() * scale.float(), x.float(), atol=0.002, rtol=0.07)
    delta = Counter(bridge._COUNTS) - before
    return {
        "lightop_hits": delta.pop("hit", 0),
        "fallbacks": dict(delta),
        "dtype": str(q.dtype),
        "bound": getattr(quant.forward_cuda, "_hcu_token_fp8_backend", None) == "lightop",
        "method_module": quant.forward_cuda.__code__.co_filename.split("/")[-1],
    }


def run(model, out, mode):
    import torch
    import vllm
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform

    from hcu_adapter.infra import hcu_env

    if (
        not torch.version.hip
        or torch.cuda.device_count() != 1
        or os.environ.get(SWITCH, "default") != mode
        or type(current_platform).__name__ != "HcuPlatform"
    ):
        raise RuntimeError("expected a single reserved HCU and the requested vLLM Adapter runtime")
    data = json.loads((out / "inputs.json").read_text())
    validate_cases(data["batches"])
    if fingerprint(model) != data["weights"]:
        raise ValueError("checkpoint changed before generation")
    engine = vllm.LLM(
        model=str(model),
        dtype="bfloat16",
        load_format="safetensors",
        enforce_eager=True,
        enable_prefix_caching=True,
        max_model_len=4096,
        max_num_seqs=2,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.35,
        generation_config="vllm",
        seed=395,
    )
    params = vllm.SamplingParams(
        temperature=0, max_tokens=STEPS, ignore_eos=True, detokenize=False, logprobs=20
    )
    rows = []
    # Profile only real generation. Operator names are dispatch evidence, not kernel timings.
    with torch.autograd.profiler.profile(use_kineto=False) as trace:
        for batch in data["batches"]:
            requests = engine.generate(
                [{"prompt_token_ids": c["input_ids"]} for c in batch], params, use_tqdm=False
            )
            if len(requests) != len(batch):
                raise ValueError("missing batch results")
            rows.extend(extract(r, c) for r, c in zip(requests, batch))
    ops = {
        event.key: event.count
        for event in trace.key_averages()
        if "::" in event.key
        and any(
            term in event.key.lower()
            for term in (
                "rms_norm",
                "rmsnorm",
                "rotary",
                "silu",
                "attention",
                "quant_fp8",
                "linear",
                "::mm",
                "addmm",
            )
        )
    }
    result = {
        "mode": mode,
        "enabled": hcu_env.vllm_custom_ops_allowed(),
        "rows": rows,
        "vllm": vllm.__version__,
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "dispatch": ops,
    }
    try:
        with set_current_vllm_config(engine.llm_engine.vllm_config):
            result["quant_probe"] = quant_probe()
    except (ImportError, RuntimeError, AssertionError, AttributeError, ValueError, TypeError) as exc:
        # Keep model evidence when the independent operator test fails.
        result["probe_error"] = str(exc)
    if fingerprint(model) != data["weights"]:
        raise ValueError("checkpoint changed during generation")
    write_json(out / f"engine-{mode}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=MODES)
    args = parser.parse_args()
    run(args.model, args.out, args.mode)
