# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Supplementary numerical / registration / fallback tests. Single SM90 GPU."""

import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from vllm.models.qwen4_exp.nvidia import low_latency_gemm as mod

op = torch.ops.vllm.qwen4_exp_sm90_interactive_gemm.default
ref = torch.ops.vllm.qwen4_exp_low_latency_gemm.default


def rand(m, n, dtype=torch.bfloat16):
    return torch.randn(m, n, dtype=dtype, device="cuda")


def run():
    torch.manual_seed(156)
    stats = {"opcheck": {}, "graph": [], "fallback": []}
    for n in [64, 256]:
        result = torch.library.opcheck(
            op, (rand(6, 2048), rand(n, 2048)), raise_exception=False
        )
        stats["opcheck"][str(n)] = {k: str(v) for k, v in result.items()}
        print(stats["opcheck"][str(n)], flush=True)
        for m in [5, 6, 7]:
            for pitch, offset in [(2048, 0), (2112, 0), (2051, 1)]:
                x = rand(m, pitch)[:, offset : offset + 2048]
                w = rand(n, 2048)
                for _ in range(3):
                    op(x, w)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = op(x, w)
                diffs = [0, 0, 0]
                for i in range(48):
                    x.normal_()
                    w.normal_()
                    if i % 6 == 1:
                        x.mul_(0.005)
                        w.mul_(0.003)
                    if i % 6 == 2:
                        x[:, ::2] *= 128
                        x[:, 1::2] /= 128
                    if i % 6 == 3:
                        x[:, ::2].copy_(x[:, 1::2])
                        w[:, ::2].copy_(-w[:, 1::2])
                    if i % 6 == 4:
                        x[:, ::3] = 0
                        w[:, 1::3] = 0
                    if i % 6 == 5:
                        x[:, 0] = 512
                        w[:, 0] = 0.003
                    graph.replay()
                    actual = op(x, w)
                    expected = F.linear(x, w)
                    diffs[0] += int((actual != expected).sum())
                    diffs[1] += int((captured != expected).sum())
                    diffs[2] += int((captured != actual).sum())
                stats["graph"].append(
                    dict(
                        m=m,
                        n=n,
                        pitch=pitch,
                        offset=offset,
                        total=m * n * 48,
                        diffs=diffs,
                    )
                )
                print(stats["graph"][-1], flush=True)
    with patch.object(mod, "_sm90_mma_kernel", None):
        for m in (1, 4, 8, 9, 12, 16, 24):
            for n in (64, 256):
                x, w = rand(m, 2048), rand(n, 2048)
                torch.testing.assert_close(op(x, w), ref(x, w), rtol=0, atol=0)
                stats["fallback"].append([m, n])
        for x, w in [
            (rand(6, 2048, torch.float16), rand(64, 2048, torch.float16)),
            (rand(6, 2048), rand(2048, 64).T),
            (rand(6, 4096)[:, ::2], rand(256, 2048)),
            (rand(6, 1024), rand(64, 1024)),
            (rand(6, 2048), rand(128, 2048)),
            (rand(6, 2048).expand(3, -1, -1), rand(256, 2048)),
        ]:
            torch.testing.assert_close(op(x, w), ref(x, w), rtol=0, atol=0)
            stats["fallback"].append(
                str((x.shape, w.shape, x.dtype, x.stride(), w.stride()))
            )
        with patch.object(mod.envs, "VLLM_BATCH_INVARIANT", True):
            x, w = rand(6, 2048), rand(64, 2048)
            torch.testing.assert_close(op(x, w), ref(x, w), rtol=0, atol=0)
            stats["fallback"].append("batch invariant")
    Path("stress.json").write_text(json.dumps(stats, indent=2))
    assert all(v == "SUCCESS" for d in stats["opcheck"].values() for v in d.values())
    assert all(not any(r["diffs"]) for r in stats["graph"])
    print("PASS", len(stats["fallback"]), sum(r["total"] for r in stats["graph"]))


with torch.cuda.stream(torch.cuda.Stream()):
    run()
