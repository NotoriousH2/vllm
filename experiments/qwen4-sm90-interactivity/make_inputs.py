# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Generate identical, open-loop variable workloads and closed-loop MTP workloads."""

import hashlib
import json
import random
from pathlib import Path

from transformers import AutoTokenizer


def main():
    import os

    raw = Path("evaldata/test.jsonl").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
    )
    data = list(map(json.loads, raw.splitlines()))
    tok = AutoTokenizer.from_pretrained(
        str(Path(os.environ["MODEL"]).resolve()),
        trust_remote_code=os.environ.get("TRUST_MODEL_CODE") == "1",
        local_files_only=True,
    )

    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    corpus = [
        enc("Problem: " + r["question"] + "\nSolution: " + r["answer"] + "\n\n")
        for r in data
    ]
    prompts = [enc("Problem: " + r["question"] + "\nSolution:") for r in data]
    frames = {}

    def rows(plan, seed):
        rng = random.Random(seed)
        out = []
        for i, (t, length, steps) in enumerate(plan):
            prefix = enc(
                "Practice set "
                + str(seed * 1000 + i)
                + ". Read the examples and solve the last problem step by step.\n"
            )
            prompt = rng.choice(prompts)
            while len(prompt) + len(prefix) + 4 > length:
                prompt = rng.choice(prompts)
            extra = []
            while len(extra) + len(prefix) + len(prompt) < length:
                extra += rng.choice(corpus)
            ids = prefix + extra[: length - len(prefix) - len(prompt)] + prompt
            assert len(ids) == length
            out.append([round(t, 6), ids, steps])
        return out

    frames["warm"] = rows([(0, 384, 80)] * 12, 34)
    for c in (1, 2, 4, 5, 6, 7):
        for seed, L in [(21, 512), (79, 1536)]:
            frames[f"c{c}-{seed}"] = rows([(0, L, 256)] * (c * 5), c * 100 + seed)
    for name, seed in (("waves", 101), ("jitter", 307)):
        g = random.Random(seed)
        plan = []
        if name == "waves":
            for wave in range(16):
                for j in range([6, 8, 5, 7, 9, 4, 7, 6][wave % 8]):
                    plan.append(
                        (
                            wave * 1.28 + j * 0.036 + g.random() * 0.016,
                            g.choice([160, 256, 320, 480, 640]),
                            g.choice([112, 168, 224, 256, 304]),
                        )
                    )
        else:
            t = 0
            for _ in range(108):
                plan.append(
                    (
                        t,
                        g.choice([160, 224, 384, 512, 768]),
                        g.choice([144, 176, 208, 240, 288]),
                    )
                )
                t += g.uniform(0.069, 0.283)
        frames[name] = rows(plan, seed)
    payload = json.dumps(frames, ensure_ascii=False, separators=(",", ":")).encode()
    if Path("same_inputs.json").exists():
        assert Path("same_inputs.json").read_bytes() == payload
    else:
        Path("same_inputs.json").write_bytes(payload)
    follow = {
        f"repeat-{seed}": rows([(0, length, 256)] * 64, seed)
        for seed, length in [(345, 512), (987, 1536)]
    }
    Path("repeat_inputs.json").write_text(json.dumps(follow, separators=(",", ":")))
    print(
        len(payload),
        hashlib.sha256(payload).hexdigest(),
        {k: len(v) for k, v in frames.items()},
    )


if __name__ == "__main__":
    main()
