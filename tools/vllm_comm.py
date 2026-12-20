# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Two-rank vLLM communication checks. Launch via torchrun --standalone."""

import argparse
from datetime import timedelta
import inspect
import os
from pathlib import Path

from tools.vllm_upstream_gate import write_json


def collectives(group, rank):
    import torch
    import torch.distributed as dist

    data = torch.empty(1024, device="cuda", dtype=torch.bfloat16)
    gathered = torch.empty(2048, device="cuda", dtype=data.dtype)

    def run():
        dist.all_gather_into_tensor(gathered, data, group=group)
        dist.all_reduce(data, group=group)

    def check(offset):
        torch.testing.assert_close(data, torch.full_like(data, 2 * offset + 1))
        for src, row in enumerate(gathered.chunk(2)):
            torch.testing.assert_close(row, torch.full_like(row, offset + src))

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for i in range(3):
            data.fill_(rank + i)
            run()
            check(i)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    for i in (4, 7, 0):
        data.fill_(rank + i)
        graph.replay()
        check(i)


def deep_ep_roundtrip(rank):
    import deep_ep
    import torch
    import torch.distributed as dist
    from hcu_adapter.bridges import vllm_deep_ep

    if not vllm_deep_ep.install() or "topk_weight" not in inspect.signature(
            deep_ep.Buffer.low_latency_dispatch).parameters:
        raise RuntimeError("DTK DeepEP signature bridge unavailable")
    experts, hidden, capacity = 16, 4096, 64
    size = deep_ep.Buffer.get_low_latency_rdma_size_hint(
        capacity, hidden, 2, experts, quant_group_size=128)
    buffer = deep_ep.Buffer(dist.group.WORLD, num_rdma_bytes=size, low_latency_mode=True,
                            num_qps_per_rank=experts // 2, explicitly_destroy=True)
    errors = {}
    try:
        for fp8 in (False, True):
            buffer.clean_low_latency_buffer(capacity, hidden, experts,
                                            quant_group_size=128 if fp8 else 0, num_topk=2)
            for rows in (8, 3):
                x = torch.full((rows, hidden), rank + 1., device="cuda", dtype=torch.bfloat16)
                ids = torch.arange(rows, device="cuda")[:, None] + torch.tensor([[0, 8]], device="cuda")
                # The bridge consumes this caller-local name just as it does in Core.
                topk_weights = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.float32)
                dist.barrier()
                rx, counts, handle, _, hook = buffer.low_latency_dispatch(
                    x, ids, capacity, experts, use_fp8=fp8, round_scale=False,
                    use_ue8m0=False, async_finish=False, return_recv_hook=True)
                hook()
                if fp8:
                    q, scale = rx
                    rx = (q.float() * scale.repeat_interleave(128, -1)).bfloat16()
                out = torch.empty_like(x)
                _, _, hook = buffer.low_latency_combine(
                    rx, ids, topk_weights, handle, async_finish=False, zero_copy=False,
                    return_recv_hook=True, out=out)
                hook()
                torch.cuda.synchronize()
                expected = [2] * rows + [0] * (8 - rows)
                if counts.tolist() != expected:
                    raise RuntimeError(f"invalid expert counts {counts.tolist()} != {expected}")
                torch.testing.assert_close(out, x, rtol=0.05 if fp8 else 0, atol=0)
                errors[f"{'fp8' if fp8 else 'bf16'}-{rows}"] = (x - out).abs().max().item()
                dist.barrier()
    finally:
        buffer.destroy()
    return errors


def main():
    import torch
    import torch.distributed as dist

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    if (int(os.environ["WORLD_SIZE"]) != 2 or rank != int(os.environ["RANK"])
            or not torch.version.hip or torch.cuda.device_count() != 2):
        raise RuntimeError("requires a single node with exactly two reserved HCUs")
    torch.cuda.set_device(rank)
    result = dict(rank=rank, verdict="FAIL", master=os.environ.get("VLLM_HCU_USE_CUSTOM_OPS"))
    timeout = timedelta(seconds=120)
    dist.init_process_group("gloo", timeout=timeout)
    try:
        group = dist.new_group(backend="nccl", timeout=timeout)
        collectives(group, rank)
        result["collectives"] = "PASS"
        result["max_abs_error"] = deep_ep_roundtrip(rank)
        result["verdict"] = "PASS"
    finally:
        write_json(args.out / f"rank-{rank}.json", result)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
