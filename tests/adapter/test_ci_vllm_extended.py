# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for optional HCU jobs. No GPU or framework import."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from tools import vllm_observation as obs
from tools.vllm_extended_report import summarize
from tools.vllm_readiness import FAMILIES, config


def test_readiness_requires_both_modes_and_identical_outputs(tmp_path):
    for family in FAMILIES:
        for mode in ("eager", "graph"):
            result = dict(family=family, mode=mode, verdict="PASS", config=config(family),
                          vllm="0.33.0", captures=int(mode == "graph"), token_ids=[[1] * 4] * 3)
            (tmp_path / f"{family}-{mode}.json").write_text(json.dumps(result))
    assert summarize("vllm-readiness", tmp_path)["verdict"] == "PASS"
    path = tmp_path / "hybrid-graph.json"
    for change in (dict(captures=0), dict(token_ids=[[2]]), dict(mode="eager"),
                   dict(verdict="FAIL"), dict(config={}), dict(vllm="0.34")):
        path.write_text(json.dumps({**result, **change}))
        assert summarize("vllm-readiness", tmp_path)["items"]["hybrid"] == "FAIL"
    path.unlink()
    assert summarize("vllm-readiness", tmp_path)["verdict"] == "FAIL"


def test_no_missing_rank_or_precision_can_pass(tmp_path):
    for master in ("0", "1"):
        directory = tmp_path / f"comm-{master}"
        directory.mkdir()
        for rank in (0, 1):
            path = directory / f"rank-{rank}.json"
            result = dict(master=master, rank=rank, verdict="PASS", collectives="PASS",
                          max_abs_error=dict.fromkeys(("bf16-8", "bf16-3", "fp8-8", "fp8-3"), 0.))
            path.write_text(json.dumps(result))
    assert summarize("vllm-comm", tmp_path)["verdict"] == "PASS"
    for bad in ("", "[]", json.dumps({**result, "max_abs_error": {}}),
                json.dumps({**result, "rank": 0}), json.dumps({**result, "master": "0"})):
        path.write_text(bad)
        assert summarize("vllm-comm", tmp_path)["verdict"] == "FAIL"


def test_observation_uses_lengths_and_fixed_question_set():
    def ask(prompt):
        if prompt.startswith("Compute"):
            answer = next(value for expr, value in obs.QUESTIONS if expr in prompt)
        else:
            answer = prompt.split()[-1].rstrip(".")
        return answer, {"prompt_tokens": len(prompt), "completion_tokens": 3}

    observation = obs.observe(ask)
    assert observation["correct"] == observation["total"] == 8
    for rows in observation["samples"].values():
        assert len(rows) == 6 and all(row["correct"] for row in rows)
    observation["median_ms"] = dict(short=20, long=30)
    base = dict(id="q25", model_config_sha256="abc", model_path="/model",
                devices=[0], observation=observation, verdict="PASS")
    new = deepcopy(base)
    new["observation"]["median_ms"]["short"] = 10
    new["observation"]["samples"]["long"][0]["completion_tokens"] += 1
    new["observation"]["answers"][1] = "wrong"
    new["observation"]["correct"] -= 1
    result = obs.compare(base, new)
    assert result["correct_delta"] == -1 and result["changed_answers"] == [1]
    assert result["latency_ratio"] == {"short": 0.5, "long": "incomparable-token-counts"}
    with pytest.raises(ValueError):
        obs.compare(dict(base, model_config_sha256="other"), new)
    with pytest.raises(ValueError):
        obs.compare(dict(base, verdict="FAIL"), new)
    with pytest.raises(ValueError):
        obs.observe(lambda _: ("0", dict(prompt_tokens=1, completion_tokens=1)))


def test_manual_jobs_keep_reserved_device_policy():
    root = Path(__file__).resolve().parents[2]
    workflow = (root / ".github/workflows/pr-hcu-test.yml").read_text(encoding="utf-8")
    reusable = (root / ".github/workflows/vllm-validation.yml").read_text(encoding="utf-8")
    assert "ref: ${{ needs.build.outputs.source_commit }}" in workflow.split("  vllm-lane:")[1].split("  vllm-l15:")[0]
    assert "BUILT_TREE" in workflow and "BUILT_COMMIT" in workflow
    assert 'bash ci/vllm_validation_install.sh "$WHEEL_DIR" "$BUILT_TREE"' in workflow
    assert "SUITE" in reusable and '[[ -n "$WHEEL_DIR" && -n "$SOURCE_TREE"' in reusable
    assert "!startsWith(inputs.lane, 'vllm')" in workflow
    assert "inputs.suite == 'vllm-comm' && '0,1'" in reusable
    assert reusable.index("vllm_validation_install.sh") < reusable.index("bash ci/vllm_extended.sh")
    script = (root / "ci/vllm_extended.sh").read_text(encoding="utf-8")
    for name in ("vllm-comm", "vllm-readiness", "vllm-observe"):
        assert name in workflow and name + ")" in script
    assert 'tools.hcu_ci_preflight --devices "$HCU_GPU_IDS"' in script
    assert "for family in " + " ".join(FAMILIES) in script


def test_gsm8k_100_preserves_misses_and_truncations(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text("".join(json.dumps({"question": str(i), "answer": "#### 1,000"}) + "\n"
                            for i in range(101)))

    def complete(prompt):
        index = int(prompt.splitlines()[0])
        assert 0 <= index < 100
        return {"text": {0: "#### 1", 1: "unknown", 2: "#### 1,000"}.get(
            index, "#### 9</think> 1,000 is 1000"),
            "finish_reason": "length" if index == 3 else "stop"}

    result = obs.gsm8k(path, complete)
    assert result["total"] == 100 and result["correct"] == 97
    assert result["truncated"] == result["unparsed"] == 1
    assert result["misses"] == [0, 1, 3]
    path.write_text("{}\n")
    with pytest.raises(ValueError):
        obs.gsm8k(path, complete)


def test_observation_failure_is_visible_even_when_l2_passes(tmp_path, monkeypatch):
    from tools import vllm_model_suite as models

    monkeypatch.setattr(models.importlib.metadata, "version", lambda name: "stub")
    monkeypatch.setattr(models, "run_case", lambda *args, **kwargs: dict(
        verdict="PASS", gates=dict.fromkeys(models.GATES, "PASS"),
        observation={}, observation_error="baseline mismatch"))
    assert models.main(["--observe", "--out", str(tmp_path), "q25-05b"]) == 1
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["verdict"] == "FAIL"
    assert summary["observations"] == {"q25-05b": "FAIL"}
    assert summary["items"] == {"q25-05b": "PASS"}
