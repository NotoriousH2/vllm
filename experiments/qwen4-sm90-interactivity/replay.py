# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Recreate the HTTP and offline generation protocols from public inputs."""

import argparse
import asyncio
import collections
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

URL = "http://127.0.0.1:18136"


def save(path, rows):
    with path.open("x") as f:
        json.dump(rows, f, allow_nan=False)


def shuffled(frames, seed):
    items = [[0, ids, n] for _, ids, n in frames["waves"] + frames["jitter"]]
    random.Random(seed).shuffle(items)
    return items


clock = time.perf_counter


def pct(seq, q):
    xs = sorted(seq)
    assert xs
    f = (len(xs) - 1) * q / 100
    i = math.floor(f)
    return xs[i] + (f - i) * (xs[math.ceil(f)] - xs[i])


def stats(xs):
    return {f"p{x}": round(pct(xs, x), 5) for x in (50, 95, 99)}


async def prom(client):
    async with client.get(URL + "/metrics") as response:
        assert response.status == 200
        text = await response.text()
    stats = collections.defaultdict(float)
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        key = line.split("{", 1)[0].split()[0]
        if key.endswith("_total") and (
            "spec_decode" in key
            or "generation_tokens" in key
            or "prefix_cache_hits" in key
        ):
            stats[key] += float(line.split()[-1])
    return dict(stats)


def diff(a, b):
    return {k: b.get(k, 0) - a.get(k, 0) for k in set(a) | set(b)}


async def replay(client, requests, cap):
    # Scheduling timestamps for open-loop, closed-loop replacements for MTP.
    limit = asyncio.Semaphore(cap or len(requests))
    events = []
    payloads = [
        json.dumps(
            dict(
                model="q4",
                prompt=ids,
                temperature=0.0,
                seed=13,
                ignore_eos=True,
                stream=True,
                return_token_ids=True,
                stream_options=dict(include_usage=True),
                max_tokens=steps,
            ),
            separators=(",", ":"),
        ).encode()
        for t, ids, steps in requests
    ]
    t0 = clock() + 0.12

    async def send(i):
        t, ids, n = requests[i]
        await asyncio.sleep(max(0, t0 + t - clock()))
        async with limit:
            start = clock() - t0
            times = []
            tokens = []
            usage = None
            done = False
            finish = None
            async with client.post(
                URL + "/v1/completions",
                data=payloads[i],
                headers={"Content-Type": "application/json"},
            ) as res:
                if res.status != 200:
                    raise ValueError((res.status, (await res.text())[:350]))
                async for line in res.content:
                    if not line.startswith(b"data:"):
                        continue
                    body = line[5:].strip()
                    if body == b"[DONE]":
                        done = True
                        break
                    item = json.loads(body)
                    if "error" in item:
                        raise ValueError(str(item["error"])[:480])
                    if item.get("usage"):
                        usage = item["usage"]
                    for choice in item.get("choices", []):
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
                        part = choice.get("token_ids")
                        if part:
                            times.append([round(clock() - t0, 7), len(part)])
                            tokens += part
            end = clock() - t0
            if (
                not done
                or not usage
                or len(tokens) != n
                or usage["completion_tokens"] != n
                or usage["prompt_tokens"] != len(ids)
            ):
                raise ValueError((done, usage, len(tokens), n, len(ids), finish))
            events.append(
                dict(
                    i=i,
                    sched=t,
                    start=start,
                    end=end,
                    steps=n,
                    inputs=len(ids),
                    finish=finish,
                    signature=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                    events=times,
                )
            )

    await asyncio.gather(*(send(i) for i in range(len(requests))))
    return sorted(events, key=lambda r: r["i"])


def aggregate(rows):
    elapsed = max(x["end"] for x in rows)
    n = sum(x["steps"] for x in rows)
    ttft = []
    tpot = []
    delay = []
    e2e = []
    itl = []
    timeline = []
    for r in rows:
        ev = r["events"]
        assert sum(x[1] for x in ev) == r["steps"]
        ttft.append((ev[0][0] - r["start"]) * 1000)
        tpot.append((ev[-1][0] - ev[0][0]) * 1000 / (r["steps"] - 1))
        e2e.append((r["end"] - r["start"]) * 1000)
        delay.append((r["start"] - r["sched"]) * 1000)
        itl.extend((b[0] - a[0]) * 1000 for a, b in zip(ev, ev[1:]))
        timeline.extend([(r["start"], 1), (r["end"], -1)])
    live = 0
    prev = 0
    time_at = collections.defaultdict(float)
    for t, step in sorted(timeline):
        time_at[live] += t - prev
        live += step
        prev = t
    return dict(
        requests=len(rows),
        tokens=n,
        seconds=elapsed,
        tps=n / elapsed,
        rps=len(rows) / elapsed,
        ttft=stats(ttft),
        tpot=stats(tpot),
        e2e=stats(e2e),
        chunk_gap=stats(itl),
        delay=stats(delay),
        outstanding=dict(time_at),
    )


async def probe(d, cl, token_lists):
    sem = asyncio.Semaphore(6)

    async def single(i, ids):
        async with sem:
            q = dict(
                model="q4",
                prompt=ids,
                temperature=0,
                seed=13,
                ignore_eos=True,
                max_tokens=128,
                logprobs=5,
                return_token_ids=True,
                return_tokens_as_token_ids=True,
            )
            async with cl.post(URL + "/v1/completions", json=q) as r:
                if r.status != 200:
                    raise ValueError((await r.text())[:250])
                c = (await r.json())["choices"][0]
            lp = c["logprobs"]
            expected = c["token_ids"]
            assert len(expected) == len(lp["top_logprobs"]) == len(lp["tokens"]) == 128
            return dict(
                i=i,
                prompt_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                ids=expected,
                tokens=lp["tokens"],
                top5=lp["top_logprobs"],
            )

    data = await asyncio.gather(
        *(single(i, row[1]) for i, row in enumerate(token_lists))
    )
    save(d, data)
    print(d, len(data))


async def http(mode, frames, d, pair):
    import aiohttp

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=180), trust_env=False
    ) as cl:
        await replay(cl, frames["warm"], 4 if mode == "mtp" else 6)
        if mode == "mtp":
            names = ["c4-21", "c4-79", "repeat-345", "repeat-987"]
            if pair % 2:
                names.reverse()
            await asyncio.sleep(3)
            for name in names:
                before = await prom(cl)
                r = aggregate(await replay(cl, frames[name], 4))
                await asyncio.sleep(2.4)
                metrics = diff(before, await prom(cl))
                r["acceptance"] = (
                    1
                    + metrics["vllm:spec_decode_num_accepted_tokens_total"]
                    / metrics["vllm:spec_decode_num_drafts_total"]
                )
                save(d / f"{name}.json", r)
        elif mode == "queue":
            save(
                d / "queue.json",
                aggregate(await replay(cl, shuffled(frames, 5502 + pair), 6)),
            )
        else:
            for trial in (1, 2):
                for seed in (502, 503):
                    await probe(
                        d / f"{trial}-{seed}.json", cl, shuffled(frames, seed)[:96]
                    )
            if mode == "free":
                for name in ("waves", "jitter"):
                    rows = await replay(cl, frames[name], 0)
                    result = aggregate(rows)
                    result["reordered"] = sum(
                        i != r["i"]
                        for i, r in enumerate(sorted(rows, key=lambda x: x["start"]))
                    )
                    save(d / f"{name}.json", result)


def closed(frames, d):
    from vllm import LLM, SamplingParams

    prompts = [ids for seed in (502, 503) for _, ids, _ in shuffled(frames, seed)[:96]]
    head = [67, 81, 122, 123]
    order = head + [i for i in range(len(prompts)) if i not in head]
    llm = LLM(
        model=os.environ["MODEL"],
        tensor_parallel_size=1,
        seed=13,
        trust_remote_code=os.environ.get("TRUST_MODEL_CODE") == "1",
        language_model_only=True,
        enable_prefix_caching=False,
        max_num_seqs=12,
        max_model_len=4096,
        max_num_batched_tokens=8192,
        performance_mode="interactivity",
        generation_config="vllm",
        gpu_memory_utilization=0.80,
    )
    sampling = SamplingParams(
        temperature=0,
        seed=13,
        max_tokens=128,
        ignore_eos=True,
        detokenize=False,
        logprobs=5,
    )
    for width, total in [(6, 192), (5, 35), (7, 35)]:
        rows = []
        for i in range(0, total, width):
            inds = order[i : i + width]
            args = [{"prompt_token_ids": prompts[j]} for j in inds]
            assert sum(len(prompts[j]) for j in inds) <= 8192
            responses = llm.generate(args, sampling, use_tqdm=False)
            for j, res in zip(inds, responses, strict=True):
                assert list(res.prompt_token_ids) == prompts[j]
                y = res.outputs[0]
                assert len(y.logprobs) == len(y.token_ids) == 128
                rows.append(
                    dict(
                        i=j,
                        ids=list(y.token_ids),
                        logp=[{k: v.logprob for k, v in m.items()} for m in y.logprobs],
                    )
                )
        save(d / f"c{width}.json", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["free", "free-only", "closed", "mtp", "queue"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    frames = {
        **json.loads(Path("same_inputs.json").read_text()),
        **json.loads(Path("repeat_inputs.json").read_text()),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    if args.mode == "closed":
        closed(frames, args.output)
    else:
        asyncio.run(http(args.mode, frames, args.output, args.pair))


if __name__ == "__main__":
    main()
