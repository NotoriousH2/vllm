# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Summarize paired serving metrics or compare locally generated outputs."""

import argparse
import json
import statistics as st
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def summarize(runs):
    for tag in ("c4", "c5", "c6", "c7", "queue"):
        for key in ("tps", "tpot", "p99ttft", "p99e2e"):
            values = [runs[f"{i}{arm}"][tag][key] for i, arm in enumerate("ACCACAAC")]
            ratios = [
                values[i + 1] / values[i] if i in (0, 6) else values[i] / values[i + 1]
                for i in range(0, 8, 2)
            ]
            print(
                tag,
                key,
                f"{100 * (st.geometric_mean(ratios) - 1):+.2f}%",
                [round((r - 1) * 100, 3) for r in ratios],
            )


def collect(root):
    runs = {}
    for i, arm in enumerate("ACCACAAC"):
        d = root / f"{i}{arm}"
        runs[d.name] = {}
        for c in (4, 5, 6, 7):
            v = read(d / f"c{c}.json")
            n = c * (16 if c == 4 else 30)
            assert (
                v["failed"] == 0
                and v["completed"] == n
                and v["output_lens"] == [192] * n
            )
            a = sorted(v["latencies"])
            left, frac = divmod((n - 1) * 99, 100)
            tail = (a[left] + (a[left + 1] - a[left]) * frac / 100) * 1000
            runs[d.name][f"c{c}"] = dict(
                tps=v["output_throughput"],
                tpot=v["median_tpot_ms"],
                p99ttft=v["p99_ttft_ms"],
                p99e2e=tail,
            )
        q = read(d / "mixed" / "queue.json")
        assert q["requests"] == 212
        runs[d.name]["queue"] = dict(
            tps=q["tps"],
            tpot=q["tpot"]["p50"],
            p99ttft=q["ttft"]["p99"],
            p99e2e=q["e2e"]["p99"],
        )
    return runs


def compare_http(a, b):
    def trial(d, t):
        return read(d / f"{t}-502.json") + read(d / f"{t}-503.json")

    for i, j in [(1, 1), (2, 2), (1, 2), (2, 1)]:
        different = failures = 0
        for x, y in zip(trial(a, i), trial(b, j), strict=True):
            assert x["prompt_sha"] == y["prompt_sha"]
            for pos, (u, v) in enumerate(zip(x["ids"], y["ids"], strict=True)):
                if u != v:
                    different += 1

                    def top(row, index=pos):
                        return {
                            int(k.removeprefix("token_id:")) for k in row["top5"][index]
                        }

                    failures += u not in top(y) or v not in top(x)
                    break
        print(
            i,
            j,
            "different sequences",
            different,
            "first disagreement failures",
            failures,
        )


def compare_closed(a, b):
    for w in (5, 6, 7):
        left, right = [read(d / f"c{w}.json") for d in (a, b)]
        assert [x["i"] for x in left] == [x["i"] for x in right]
        for key in ["ids", "logp"]:
            print(
                w,
                key,
                sum(
                    u != v
                    for x, y in zip(left, right)
                    for u, v in zip(x[key], y[key], strict=True)
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", type=Path)
    parser.add_argument("--http", nargs=2, type=Path)
    parser.add_argument("--closed", nargs=2, type=Path)
    a = parser.parse_args()
    if a.http:
        compare_http(*a.http)
    elif a.closed:
        compare_closed(*a.closed)
    elif a.fixed:
        summarize(collect(a.fixed))
    else:
        summarize(read(Path(__file__).with_name("results.json"))["fixed_and_queue"])
