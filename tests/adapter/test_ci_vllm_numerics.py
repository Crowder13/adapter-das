# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only negative controls for the three fresh vLLM Engine trials."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ci import feishu_notify as notify
from ci.vllm_numerics_report import MODES, STEPS, complete
from tools import checkpoint_accuracy as accuracy
from tools import vllm_numerics as suite
from tools.vllm_numerics_worker import (
    SWITCH,
    _check_quantization,
    _probe_input,
    extract,
)
from tools.vllm_readiness import check_replay


class Tokenizer:
    chat_template = None

    def encode(self, text, **kwargs):
        return [ord(x) % 32 for x in text]


def evidence():
    import torch

    # The same model has a fixed, non-uniform distribution at every step.
    lp = torch.arange(32, dtype=torch.float32).log_softmax(0)
    scores = {i: SimpleNamespace(logprob=lp[i].item()) for i in range(12, 32)}
    cases = accuracy.cases(Tokenizer())
    rows = []
    for batch in cases:
        for case in batch:
            output = SimpleNamespace(
                token_ids=[31] * STEPS, logprobs=[scores] * STEPS, finish_reason="length"
            )
            request = SimpleNamespace(finished=True, prompt_token_ids=case["input_ids"], outputs=[output])
            rows.append(extract(request, case))
    runs = {}
    for mode in MODES:
        on = mode != "0"
        runs[mode] = {
            "mode": mode,
            "enabled": on,
            "vllm": "0.33",
            "arch": "gfx938",
            "rows": deepcopy(rows),
            "dispatch": {"aten::mm": 4},
            "quant_probe": {
                "lightop_hits": int(on),
                "bound": on,
                "fallbacks": {},
                "method_module": "input_quant_fp8.py",
            },
        }
    return cases, runs, lp.expand(STEPS, -1)


def test_teacher_forcing_matches_independent_prefix_steps(tmp_path):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    # A local random checkpoint tests the causal offset and all four positions.
    config = Qwen2Config(
        vocab_size=64, hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
        num_hidden_layers=1, intermediate_size=48, max_position_embeddings=128,
    )
    model = Qwen2ForCausalLM(config).float().eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    reference = suite.cpu_reference(tmp_path)
    prompt, tokens = [1, 2, 3], [7, 13, 9, 4]
    with torch.inference_mode():
        expected = torch.stack([
            model(input_ids=torch.tensor([prompt + tokens[:i]]), use_cache=False)
            .logits[0, -1].log_softmax(-1)
            for i in range(STEPS)
        ])
    torch.testing.assert_close(reference(prompt, tokens), expected)


def test_extract_rejects_incomplete_and_unrelated_responses():
    case = {"label": "fixed", "input_ids": [1]}
    output = SimpleNamespace(token_ids=[31] * STEPS, logprobs=[], finish_reason="length")
    request = SimpleNamespace(finished=True, prompt_token_ids=[2], outputs=[output])
    with pytest.raises(ValueError, match="mismatched"):
        extract(request, case)
    request.prompt_token_ids = [1]
    with pytest.raises(ValueError, match="missing generated"):
        extract(request, case)
    output.logprobs = [{i: SimpleNamespace(logprob=-4.) for i in range(20)}] * STEPS
    with pytest.raises(ValueError, match="missing top20"):
        extract(request, case)


def test_three_modes_are_isolated(monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    monkeypatch.setenv("HCU_LIGHTOP_PER_TOKEN_FP8", "0")
    for mode in MODES:
        env = suite.worker_env(mode, "5")
        assert env["HIP_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == "5"
        assert env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
        assert env["VLLM_PLUGINS"] == "hcu_adapter"
        if mode == "default":
            assert SWITCH not in env and "HCU_LIGHTOP_PER_TOKEN_FP8" not in env
        else:
            assert env[SWITCH] == mode and env["HCU_LIGHTOP_PER_TOKEN_FP8"] == "1"


def test_accuracy_and_provider_can_fail_independently():
    cases, runs, ref = evidence()
    items, metrics, _ = suite.evaluate(cases, runs, lambda p, t: ref)
    assert set(items.values()) == {"PASS"}
    assert metrics["0"]["matches"] == 24
    # Shift the sampled token's logprob but keep the same greedy answer.
    runs["1"]["rows"][2]["top20"][1][0] = (-0.8, 31)
    runs["default"]["quant_probe"]["lightop_hits"] = 0
    items, _, detail = suite.evaluate(cases, runs, lambda p, t: ref)
    assert {k for k, v in items.items() if v == "FAIL"} == {"fp32-1", "provider-default"}
    assert detail["1"]["decision"]["maxima"]["max_logprob_error"] > 0.15
    assert detail["1"]["first_difference_vs_off"]["context-512"] is None


def test_actual_prefix_and_first_divergence():
    cases, runs, ref = evidence()
    changed = runs["1"]["rows"][0]
    changed["token_ids"][1] = 30
    row = changed["top20"][1]
    row[0], row[1] = (row[0][0], 30), (row[1][0], 31)
    seen = []

    def reference(prompt, tokens):
        seen.append((prompt, tokens))
        return ref

    items, _, details = suite.evaluate(cases, runs, reference)
    assert seen[6] == (cases[0][0]["input_ids"], [31, 30, 31, 31])
    assert details["1"]["first_difference_vs_off"]["short-en"] == 1
    assert details["1"]["rows"][0]["first_top1_difference"] == 1
    assert items["fp32-1"] == "FAIL"


def test_no_credit_for_missing_stale_or_malformed_evidence():
    cases, runs, ref = evidence()
    for change in ("missing-mode", "wrong-mode", "short", "stale", "top19", "nan"):
        bad = deepcopy(runs)
        row = bad["1"]["rows"][0]
        if change == "missing-mode":
            del bad["default"]
        elif change == "wrong-mode":
            bad["1"]["mode"] = "0"
        elif change == "short":
            bad["1"]["rows"].pop()
        elif change == "stale":
            row["label"] = "changed-2048"
        elif change == "top19":
            row["top20"][0].pop()
        else:
            row["top20"][0][0] = (float("nan"), 31)
        with pytest.raises(ValueError):
            suite.evaluate(cases, bad, lambda p, t: ref)


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e4m3fnuz"])
def test_quant_probe_requires_platform_dtype_and_per_row_scales(dtype):
    import torch

    dtype = getattr(torch, dtype)
    limit = torch.finfo(dtype).max
    floor = 1 / (limit * 512)
    fp8 = SimpleNamespace(_FP8_DTYPE=dtype, _FP8_MAX=limit, _FP8_MIN_SCALING_FACTOR=floor)
    x = _probe_input("cpu")
    scales = torch.tensor([[0.5], [1.0], [2.0]]) / limit
    q = (x.float() / scales).to(dtype)
    _check_quantization(x, q, scales, fp8)

    broadcast = scales.max().expand_as(scales).clone()
    global_q = (x.float() / broadcast).to(dtype)
    # The original reconstruction-only test accepts this per-tensor result.
    torch.testing.assert_close(global_q.float() * broadcast, x.float(), atol=0.002, rtol=0.07)
    with pytest.raises(AssertionError):
        _check_quantization(x, global_q, broadcast, fp8)
    with pytest.raises(AssertionError):
        _check_quantization(x, (-q.float()).to(dtype), -scales, fp8)
    with pytest.raises(AssertionError):
        _check_quantization(x, q.float()[[1, 0, 2]].to(dtype), scales, fp8)
    with pytest.raises(ValueError, match="expected"):
        _check_quantization(x, q.float().to(torch.float8_e5m2), scales, fp8)

    zeros = torch.zeros_like(x)
    _check_quantization(zeros, zeros.to(dtype), torch.full_like(scales, floor), fp8)


def test_switch_off_leak_and_silent_fallback_are_rejected():
    _, runs, _ = evidence()
    runs["0"]["quant_probe"]["lightop_hits"] = 1
    runs["1"]["quant_probe"]["fallbacks"] = {"exception": 1}
    runs["default"]["dispatch"] = {}
    for record in runs.values():
        assert not suite.check_provider(record)


def test_card_does_not_accept_partial_evidence():
    cases, runs, ref = evidence()
    items, metrics, _ = suite.evaluate(cases, runs, lambda p, t: ref)
    good = {"items": items, "metrics": metrics, "verdict": "PASS"}
    for change in ("none", "missing", "bad-count", "no-op", "leak", "nan", "over-limit"):
        report = deepcopy(good)
        if change == "missing":
            del report["items"]["provider-0"]
        if change == "bad-count":
            report["metrics"]["default"]["positions"] = 23
        if change == "no-op":
            report["metrics"]["1"]["operators"] = 0
        if change == "leak":
            report["metrics"]["0"]["hits"] = 1
        if change == "over-limit":
            report["metrics"]["default"]["jsd"] = 0.1
        if change == "nan":
            report["metrics"]["1"]["jsd"] = float("nan")
        needs = {"vllm-numerics": {"result": "success", "outputs": {"summary": json.dumps(report)}}}
        states = notify.job_results(needs)
        status = notify.overall(states, needs)
        assert complete(report) == (change == "none")
        assert status[1] == ("green" if change == "none" else "red")
        card = json.dumps(notify.build_card(needs, states, *status), ensure_ascii=False)
        if change == "none":
            assert card.count("FP32 Top1 24/24") == 3
            assert "最大 JSD" in card


def test_capture_alone_or_identical_stale_modes_cannot_pass():
    outputs = [[t] * 4 for t in (1, 2, 3, 4, 3, 2, 1)]
    assert check_replay(outputs, [3] * 5, True, 32)
    assert check_replay(outputs, [0] * 5, False, 32)
    assert not check_replay(outputs, [3, 0, 3, 3, 3], True, 32)
    for index in (3, 4, 5, 6):
        bad = deepcopy(outputs)
        bad[index] = outputs[0] if index == 3 else outputs[3]
        for graph in (False, True):
            assert not check_replay(bad, [int(graph)] * 5, graph, 32)
