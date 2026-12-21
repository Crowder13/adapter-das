# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Validate compact evidence before rendering a nightly accuracy card."""

import math

from tools.checkpoint_accuracy import POLICY

MODES = ("0", "1", "default")
STEPS = 4
POSITIONS = 6 * STEPS


def complete(report):
    if not isinstance(report, dict):
        return False
    items, metrics = report.get("items"), report.get("metrics")
    expected = {f"{key}-{mode}" for mode in MODES for key in ("fp32", "provider")}
    if (
        not isinstance(items, dict)
        or set(items) != expected
        or any(v not in ("PASS", "FAIL") for v in items.values())
        or not isinstance(metrics, dict)
        or set(metrics) != set(MODES)
    ):
        return False
    for mode in MODES:
        row = metrics[mode]
        if not isinstance(row, dict):
            return False
        if (
            row.get("positions") != POSITIONS
            or type(row.get("matches")) is not int
            or not 0 <= row["matches"] <= POSITIONS
            or type(row.get("operators")) is not int
            or row["operators"] < 0
            or type(row.get("jsd")) not in (int, float)
            or not math.isfinite(row["jsd"])
            or not 0 <= row["jsd"] <= 1
        ):
            return False
        if items[f"fp32-{mode}"] == "PASS" and row["jsd"] > POLICY["max_top20_tail_jsd"]:
            return False
        hits = row.get("hits")
        if hits is not None and (type(hits) is not int or hits < 0):
            return False
        if items[f"provider-{mode}"] == "PASS" and (hits != int(mode != "0") or not row["operators"]):
            return False
    return True


def lines(report):
    if not complete(report):
        return ["**vLLM 精度与算子** 缺少完整的三组证据"]
    rows = []
    for mode, label in zip(MODES, ("关闭", "开启", "默认")):
        m = report["metrics"][mode]
        hits = m["hits"] if m.get("hits") is not None else "无结果"
        rows.append(
            f"总控{label} · FP32 Top1 {m['matches']}/{POSITIONS} · 最大 JSD {m['jsd']:.3g} · "
            f"模型算子 {m['operators']} 类 · 独立 FP8 探针命中 {hits}"
        )
    return rows
