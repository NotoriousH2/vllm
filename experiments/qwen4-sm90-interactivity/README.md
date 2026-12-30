# Qwen4 on one H200: SM90 interactivity at 5–7 rows

**Experimental fork, held for further testing.** Revision C improved output
throughput at fixed concurrency. The gain fell below 0.4% on both staggered
arrival traces. Revision D fixed a numerical counterexample on unaligned
inputs. **D has no serving speed measurement.** Both revisions had at least
one first-disagreement failure on asynchronous HTTP requests.

## What changed

The [existing SM90 plans](https://github.com/vllm-project/vllm/pull/72187)
cover the draft and verification sizes for three speculative tokens at up to
four concurrent requests. Without speculation, five to seven concurrent
requests can instead use five to seven rows. The existing router and GDN
B/A projections then fall back to BF16 `F.linear`.

One warp computes a 16 × 8 output tile in Triton. It accumulates 32
successive blocks of 64 inputs in FP32. An earlier parallel reduction changed
696 of 24,576 greedy decisions under fixed token histories and was discarded.
The new operation is limited to SM90, TP1, interactivity, no speculative
configuration, BF16, K=2048 and N=64 or 256. The row-count check can also
match short prefill or mixed batches. The scheduler stays unchanged.

| Revision | Commit | Scope |
| --- | --- | --- |
| A | [61a780da](https://github.com/vllm-project/vllm/commit/61a780da7105ca6720080773c1aa3f5762691549) | Baseline |
| C | [86c8a097](https://github.com/NotoriousH2/vllm/commit/86c8a097b96f3eceb80fb17b7d9c0afb40a26d3c) | Measured sequential accumulator |
| D | [a476e90d](https://github.com/NotoriousH2/vllm/commit/a476e90db9b17ea78bf2a545e2eafa63983cfd54) | Require a row stride divisible by eight and two 16-byte-aligned pointers |

## Serving results for C relative to A

Four pairs of fresh Rust servers ran in AC, CA, CA, AC order. Each pair
shared a seed and benchmark order. Values are geometric means across
server starts. Latencies are in ms. A negative latency delta is faster.
The eight servers completed 6,528 measured requests including the queue.

| Concurrency | Output tokens/s A → C | Change | Median TPOT A → C | p99 TTFT Δ | p99 E2E Δ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 (inactive) | 800.2 → 800.1 | −0.01% | 4.150 → 4.150 | −2.68% | +4.04% |
| 5 | 838.9 → 854.1 | +1.81% | 5.131 → 5.029 | +4.36% | −0.97% |
| 6 | 976.6 → 998.1 | +2.21% | 5.271 → 5.166 | −3.79% | −5.25% |
| 7 | 1107.3 → 1126.7 | +1.75% | 5.461 → 5.366 | −3.26% | −1.46% |

All 12 targeted throughput comparisons were positive. At concurrency six
the paired deltas were +3.29%, +1.76%, +2.04% and +1.75%. An approximate
95% t interval on four log ratios is +1.05% to +3.38%. At concurrency five
the p99 time to first token rose from 170.7 to 178.1 ms. One pair rose
22.24%. Tail estimates are sensitive to outliers, even on the inactive path.

- **Mixed queue.** 212 requests with up to six outstanding. Output throughput
  rose 1.04%, mean completion latency fell 1.19% and its median rose 1.20%.
  Tied arrival times led to different submission orders despite identical
  request sets. Completion latency excludes time waiting for a client slot.
- **Staggered arrivals.** A single AC pair kept submission order. For 104
  bursty requests, throughput rose 0.38% and p99 completion latency rose
  0.24%. For 108 irregular requests, throughput rose 0.33% and p99 fell
  1.59%. Clients had five to seven outstanding requests for about 32% and
  3% of these runs. A separate instrumented C server counted 1,046 and 83
  graph replays in that row range. No instrumented timings enter the table.
  These data provide little evidence for a general serving gain.
- **MTP control.** Two AC/CA pairs at concurrency four, with three
  speculative tokens. The new method was absent from all four server logs.
  At 64 requests per input length, throughput changed +0.01%, median TPOT
  −1.79%, p99 completion latency +2.43% and mean acceptance length
  3.138 → 3.139. This is an inactive-path check with limited power.

## Correctness and remaining concerns

| Comparison | Instances | Different sequences | Failed first-disagreement checks |
| --- | ---: | ---: | ---: |
| A1 vs A2 | 192 | 116 | 0 |
| C1 vs C2 | 192 | 132 | 0 |
| D1 vs D2 | 192 | 63 | 0 |
| A1 vs C1 | 192 | 102 | 1 |
| A2 vs C2 | 192 | 84 | 0 |
| A1 vs D1 | 192 | 125 | 2 |
| A2 vs D2 | 192 | 85 | 0 |

At the first different token, the recorded HTTP test used the repository's
`check_logprobs_close` helper with the top five candidates. The compact
replay checks mutual membership at that position. On one prompt, C's choice
was missing from A1's top five but tied for second on A2. D was compared
later against those same A responses. Scheduling and batch composition
vary. The cause of these failures remains unresolved.

- **Closed batches.** Greedy generation of 128 tokens with batches of 5, 6
  and 7 used 35, 192 and 35 instances respectively. The smaller runs reuse
  prompts. Both C and D matched A at all 33,536 token positions including
  the top-five log probability mappings. These runs included the C HTTP
  outlier. This does not guarantee asynchronous equivalence.
- **Fixed histories.** A separate instrumented replay at six rows compared C
  with A. All 24,576 choices and top-five logits matched. No differences
  appeared in 296,509,440 BF16 values or 975,360 expert sets. The historical
  continuations and instrumentation are excluded from this public kit.
- **Layouts.** C differed from the reference at 257 of 829,440 values,
  all with a row stride of 2,051 and offset one. CUDA graph replay reproduced
  the differences. D matched on all tested values, passed 21 fallback cases
  and passed operator registration checks. C passed 233 repository kernel
  tests with 357 skipped. D passed 15 targeted tests.
- **GSM8K.** A scored 1,118/1,319 (84.76%) and C scored 1,127/1,319
  (85.44%). A alone was correct on 65 questions and C alone on 74.
  Generated text differed on 967 questions. Each ran once. D was not scored.

Before considering upstream review, investigate the asynchronous failures,
rerun throughput and quality on D, and evaluate other SM90 and library
combinations. Compilation cost and portability remain open questions.

## Reproduction

[results.json](results.json) contains aggregate metrics only. For a
CPU-only summary, run `python compare.py` in this directory. The public
drivers consolidate the individual experiments. The comparisons were
checked against the original local measurements. The consolidated workflow
has not been rerun from scratch on a second GPU.

For GPU tests use a fresh Linux checkout of this branch, one H200 and
Python 3.13.13. The measured stack used driver 595.112.07, torch 2.14.0,
Triton 3.8.0, cuBLAS 13.1.1.3, FlashInfer 0.7.7, CUTLASS DSL 4.8.0
and Transformers 5.27.1. The following uses the pinned prebuilt wheel
for binaries and the tracked Python sources for each revision. Run the
setup once at the checkout root. Review the pinned model code before
allowing it to execute. Keep generated inputs and outputs outside Git.

```bash
export LAB="$PWD/experiments/qwen4-sm90-interactivity"
export RUN="$(mktemp -d)"
export MODEL="$RUN/model"
A=61a780da7105ca6720080773c1aa3f5762691549
C=86c8a097b96f3eceb80fb17b7d9c0afb40a26d3c
D=a476e90db9b17ea78bf2a545e2eafa63983cfd54
uv venv --python 3.13.13 "$RUN/env"
source "$RUN/env/bin/activate"
uv pip install "https://wheels.vllm.ai/$A/vllm-0.36.0rc1.dev1087%2Bg61a780da7-cp311-abi3-manylinux_2_28_x86_64.whl" \
  torch==2.14.0 triton==3.8.0 transformers==5.27.1 flashinfer-python==0.7.7 \
  nvidia-cutlass-dsl==4.8.0 nvidia-cublas==13.1.1.3 pytest==9.2.0
uv pip check
for arm in A C D; do
  git worktree add --detach "$RUN/$arm" "${!arm}"
  cp -an "$RUN/env/lib/python3.13/site-packages/vllm/." "$RUN/$arm/vllm/"
  git -C "$RUN/$arm" diff --exit-code
done
cd "$RUN"
export CUDA_HOME="$RUN/env/lib/python3.13/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
mkdir ld evaldata
ln -s "$CUDA_HOME/lib/libcudart.so.13" ld/libcudart.so
export LIBRARY_PATH="$RUN/ld:$CUDA_HOME/lib"
export LD_LIBRARY_PATH="$LIBRARY_PATH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=8
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_LOG_STATS_INTERVAL=2
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir "$MODEL" \
  --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e
curl -fLsS https://vllm-public-assets.s3.us-west-2.amazonaws.com/ci-datasets/gsm8k/test.jsonl \
  -o evaldata/test.jsonl
export TRUST_MODEL_CODE=1 HF_HUB_OFFLINE=1
python "$LAB/make_inputs.py"
sha256sum -c - <<'SUMS'
73ae64fa5d95b18f6a51acc4ca044024a7dc335ca9e311c9db5455b0aa73ca00  same_inputs.json
877bd684bd2943859d39d92ee4f6ebe10f98d87fc7b2edbf84e1903143db6c16  repeat_inputs.json
SUMS
```

Run the following in Bash with the same environment. Use `select_arm`
before starting each server or offline model. Each output directory must
be new. The client must inherit the same environment and working directory.
Stop the server between arms.

```bash
select_arm() {
  export PYTHONPATH="$RUN/$1" VLLM_CACHE_ROOT="$RUN/cache-$1"
  python -c 'import vllm; print(vllm.__file__)'
}
serve_arm() {
  VLLM_USE_RUST_FRONTEND=1 vllm serve "$MODEL" --host 127.0.0.1 --port 18136 \
    --served-model-name q4 --trust-remote-code -tp 1 --cudagraph-metrics "$@"
}
interactive() {
  serve_arm --language-model-only --max-model-len 4096 --max-num-seqs 12 \
    --performance-mode interactivity --generation-config vllm \
    --gpu-memory-utilization 0.80 "$@"
}
select_arm A
interactive --seed 13 --no-enable-prefix-caching
```

1. **Fixed and mixed.** Run `python "$LAB/fixed.py" 0A` against that
   server. Repeat with fresh servers for `1C 2C 3A 4C 5A 6A 7C`, selecting
   the letter in each label. Run `python "$LAB/compare.py" --fixed fixed`.
   The client uses 256 input and 192 output tokens, seeds 1515–1518 and
   one warmup per slot. It saves detailed output locally.
2. **HTTP.** Start fresh interactive servers as above. Run
   `python "$LAB/replay.py" free http-A` on A and use `free http-C` on C.
   Use `free-only http-D` on D. Compare with
   `python "$LAB/compare.py" --http http-A http-C` and repeat with D.
   These outputs contain generated tokens and should stay local.
3. **GSM8K.** Start C then A with
   `interactive --seed 42 --enable-prefix-caching`. For each run use
   `python "$RUN/A/tests/evals/gsm8k/gsm8k_eval.py" --port 18136 --num-shots 5 --num-questions 1319 --temperature 0 --max-tokens 256 --max-concurrency 6 --seed 42`.
4. **MTP.** Use the command below with the same `serve_arm` function.
   Start separate servers in AC then CA order. Run
   `python "$LAB/replay.py" mtp mtp-0A --pair 0`, changing the output
   name each time and using `--pair 1` for the second pair.
   Compare the geometric means across input lengths by request count.
   Acceptance length is one plus accepted tokens per draft.

```bash
serve_arm --seed 13 --enable-prefix-caching --max-model-len auto \
  --disable-flashinfer-autotune --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 --enable-auto-tool-choice \
  --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

With all servers stopped, run these offline checks. The layout test
intentionally fails on C after writing its report.

```bash
for arm in A C D; do
  select_arm "$arm"
  VLLM_ENABLE_V1_MULTIPROCESSING=0 python "$LAB/replay.py" closed "closed-$arm"
done
python "$LAB/compare.py" --closed closed-A closed-C
python "$LAB/compare.py" --closed closed-A closed-D
select_arm D
(cd "$RUN/D" && python -m pytest -q tests/kernels/test_bf16_skinny_gemm.py -k qwen4_exp_sm90_interactive)
python "$LAB/stress.py"
mv stress.json stress-D.json
select_arm C
(cd "$RUN/C" && python -m pytest -q tests/kernels/test_bf16_skinny_gemm.py -k qwen4_exp)
python "$LAB/stress.py"
```

AI assistance was used to generate and revise code, tests, experiment
drivers, analysis and documentation. This branch records an experiment
and has no upstream pull request.
