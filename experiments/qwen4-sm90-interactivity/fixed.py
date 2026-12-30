# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Benchmark one already-running server, then replay the mixed queue."""

import os
import subprocess
import sys
import time
from pathlib import Path

ORDERS = [(6, 5, 7, 4), (4, 7, 5, 6), (5, 6, 4, 7), (7, 4, 6, 5)]


def main(label):
    index = int(label[0])
    if label != f"{index}{'ACCACAAC'[index]}":
        raise ValueError("Expected 0A, 1C, 2C, 3A, 4C, 5A, 6A or 7C")
    d = Path("fixed") / label
    d.mkdir(parents=True, exist_ok=False)
    model = os.environ["MODEL"]
    pair = index // 2
    for c in ORDERS[pair]:
        n = c * (16 if c == 4 else 30)
        cmd = [
            "vllm",
            "bench",
            "serve",
            "--model",
            model,
            "--tokenizer",
            model,
            "--served-model-name",
            "q4",
            "--base-url",
            "http://127.0.0.1:18136",
            "--backend",
            "openai",
            "--dataset-name",
            "random",
            "--num-prompts",
            str(n),
            "--num-warmups",
            str(c),
            "--random-input-len",
            "256",
            "--random-output-len",
            "192",
            "--random-range-ratio",
            "0",
            "--max-concurrency",
            str(c),
            "--ignore-eos",
            "--temperature",
            "0",
            "--seed",
            str(1515 + pair),
            "--save-result",
            "--save-detailed",
            "--result-dir",
            str(d),
            "--result-filename",
            f"c{c}.json",
            "--tokenizer-mode",
            "hf",
        ]
        if os.environ.get("TRUST_MODEL_CODE") == "1":
            cmd.append("--trust-remote-code")
        subprocess.run(cmd, check=True)
        time.sleep(3)
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("replay.py")),
            "queue",
            str(d / "mixed"),
            "--pair",
            str(pair),
        ],
        check=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
