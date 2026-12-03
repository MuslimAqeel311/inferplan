# InferPlan

**Find the cheapest way to serve your LLM without breaking your latency limit —
by measuring a few settings on your own GPU and working out the rest.**

[![PyPI](https://img.shields.io/pypi/v/inferplan)](https://pypi.org/project/inferplan/)
[![Python](https://img.shields.io/pypi/pyversions/inferplan)](https://pypi.org/project/inferplan/)
[![License](https://img.shields.io/pypi/l/inferplan)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24770350.svg)](https://doi.org/10.5281/zenodo.24770350)

```bash
pip install inferplan

inferplan sweep --sweep knee --reference-every 4   # measure  (~15 min)
inferplan fit                                      # learn, and show its error
inferplan plan --rate 20 --p99-ms 2000             # decide
```

The last command prints a `vllm serve` line you can paste, how many GPUs that
traffic needs, the cost per 1000 requests, and the command to check it.

---

## Table of contents

- [Who this is for](#who-this-is-for)
- [The situation, in plain words](#the-situation-in-plain-words)
- [What it actually does](#what-it-actually-does)
- [Installing](#installing)
- [Your first session, step by step](#your-first-session-step-by-step)
- [Measured results](#measured-results) ← the benchmarks
- [How to check it isn't lying to you](#how-to-check-it-isnt-lying-to-you)
- [About the reference control](#about-the-reference-control)
- [Command reference](#command-reference)
- [Troubleshooting](#troubleshooting)
- [Developing and contributing](#developing-and-contributing)

---

## Who this is for

**You are serving an open LLM with vLLM and want it to cost less.** You have at
least one NVIDIA GPU and you can run `vllm serve`. You do not need to know
anything about performance modelling — the tool measures your machine and tells
you what it found.

**You do not need this** if you are using a hosted API (OpenAI, Anthropic,
Bedrock), if you have exactly one configuration that must be used for other
reasons, or if your traffic is so low that one GPU is idle most of the time.

**New to serving?** Read the next section. If you already know what
`--max-num-seqs` does, skip to [Installing](#installing).

---

## The situation, in plain words

When you run `vllm serve`, you choose about a dozen settings. Four of them
dominate the cost:

| Setting | What it controls | Why it matters |
|---|---|---|
| `--max-num-seqs` | how many requests share the GPU at once | the single biggest lever on throughput **and** on tail latency |
| `--quantization` / `--dtype` | the number format of the weights | 4-bit weights are a quarter of the bytes to read per token |
| `--gpu-memory-utilization` | how much VRAM the engine may claim | decides how much key–value cache fits, and therefore how many requests do |
| prefix caching | whether a repeated prompt prefix is recomputed | a long shared system prompt can be most of your bill |

These interact. Raising the number of co-resident requests raises throughput,
but it also raises the latency your slowest users see, and the point where that
trade stops being worth it depends on your model, your prompt shape, and your
exact card. There is no default that is right everywhere.

Testing honestly means dozens of benchmark runs: each configuration needs a
server restart, a warm-up, and several passes. On our measurements a restart
alone took 40 seconds on a laptop and up to 256 seconds on a hosted T4. So in
practice most teams try three or four combinations, keep the best, and move on.
That is a reasonable thing to do, and on the configurations measured here it
left a factor of **two to three in cost** on the table.

InferPlan measures a handful of settings, learns how *your* GPU behaves from
those measurements, and then prices the combinations it did **not** run.

---

## What it actually does

### 1. Measures

It starts a vLLM server, sends it real streaming requests, and records
time-to-first-token (TTFT), time-per-output-token (TPOT), inter-token latency,
end-to-end latency at the median and the 99th percentile, sustained throughput,
and the cost. Then it stops the server and does the next setting.

Each setting is benchmarked three times; the median pass is kept and the spread
across passes is recorded as that setting's own measurement noise.

### 2. Checks that your machine stayed still

Before, during and after every sweep it re-measures one fixed reference setting
and reports how far those readings moved. If they moved more than the tolerance,
the sweep is marked contaminated and excluded from the fit.

This matters more than it sounds. See [About the reference
control](#about-the-reference-control) for the measurement that led to it — and
for an honest account of what the control does and does not catch.

### 3. Learns four things

Each is fitted where its own effect dominates:

- **Decode step time** as the number of co-resident requests `b` grows:
  `step = c0 + c1 × b^alpha`. The intercept `c0` is dominated by the time to
  read the model weights once — across five fits it came out at 1.37–1.77× the
  roofline bound for that read, which is consistency rather than proof, but a
  coefficient absorbing unrelated noise would not land in so narrow a window.
- **First-token time**, split between prompt tokens the cache had to compute
  and prompt tokens it served from memory. The split is only reported when the
  sweep actually varied those two independently.
- **Queue wait** when more requests arrive than the server has slots:
  `c_q × output_tokens × step × max(0, concurrency/slots − 1)`. A waiting
  request needs a slot to be *released*, which happens when an occupying
  request finishes all its tokens.
- **Capacity saturation** against slot count, as a bounded curve
  `T = T_max × s/(s+k)`. Bounded on purpose: a planner that extrapolates a
  straight line will promise capacity your card does not have.

### 4. Decides

You give it your constraints — traffic rate, latency ceiling, accuracy you can
afford to lose, budget — and it searches the space, ranks by cost, and prints
the command. GPUs are counted in whole units, because a GPU is rented by the
hour and not by the request: a plan that needs 1.2 GPUs needs two.

It also refuses in four situations:

- a setting outside the measured range is labelled an **extrapolation** and
  penalised;
- a setting whose coefficients were **borrowed** from a neighbouring number
  format ranks *below* any measured setting, even when it prices cheaper;
- a cost gap **smaller than the measured noise floor** is reported as a tie
  rather than ranked;
- a measurement ledger that **fails an audit** stops the planner with an
  explanation instead of producing a confident wrong answer.

---

## Installing

```bash
pip install inferplan            # the tools
pip install "inferplan[serve]"   # and vLLM, if it should start servers too
```

**Requirements**

| | |
|---|---|
| Python | 3.10 or newer |
| GPU | NVIDIA, with `nvidia-smi` on `PATH` |
| OS | Linux. On Windows use WSL2, because vLLM needs Linux |
| vLLM | any recent version, already installed or via the `[serve]` extra |

The only hard dependency is `aiohttp`, for the concurrent streaming load
generator. There is no numpy: the least squares and the statistics are standard
library.

**Check it is working:**

```bash
inferplan --version
inferplan --help
nvidia-smi            # must print your GPU
```

**Point it at a server someone else started** instead of starting one yourself:

```bash
inferplan bench --url http://localhost:8000
```

---

## Your first session, step by step

### Step 1 — measure (about 15 minutes)

Nine settings, each benchmarked three times, with a reference check every fourth
one:

```bash
inferplan sweep --sweep knee --reference-every 4
```

Leave the machine otherwise idle while this runs — no browser, no training job,
no video call. At the end it tells you whether the reference held steady. **If
it did not, rest the machine and run it again rather than using the numbers.**

Useful flags:

```bash
--model Qwen/Qwen2.5-7B-Instruct     # which checkpoint to sweep
--repeat 3                           # passes per configuration
--reference-every 4                  # re-measure the reference every N configs
--reference-tolerance-pct 5          # reject the sweep above this dispersion
--reference-rest-seconds 900         # cool-down before a reference reading
--max-model-len 2048                 # reserved context
--vllm-bin vllm                      # if your binary is elsewhere
```

Sweeping a different checkpoint is the same command with `--model`:

```bash
inferplan sweep --sweep knee --model Qwen/Qwen2.5-7B-Instruct \
                --max-model-len 2048 --reference-every 4
```

`--model` applies to every configuration in the sweep, so it is refused for
the `quant` sweep, which pairs each weight format with a checkpoint built for
it — stamping one model over all of them would hand an AWQ configuration a
non-AWQ checkpoint. Sweep one checkpoint at a time instead.

To reproduce one specific plan's workload rather than the sweep's defaults,
override both the completion length and the shared prefix — these apply to
every configuration in the sweep:

```bash
inferplan sweep --slots 32 --max-tokens 500 --shared-prefix-tokens 409 \
                --reference-every 1 --repeat 3
```

### Step 2 — learn (no GPU needed)

```bash
inferplan fit
```

This reads the measurements from step 1, fits the four laws, and then **scores
itself**: it holds out each run in turn, refits without it, predicts it, and
reports the error. Read the error table before trusting anything below it.

### Step 3 — decide

```bash
inferplan plan --rate 20 --input-tokens 512 --output-tokens 128 --p99-ms 2000
```

| Flag | Meaning |
|---|---|
| `--rate` | requests per second you expect (**the only required input**) |
| `--input-tokens` / `--output-tokens` | your typical prompt and reply length |
| `--p99-ms` | the latency ceiling you must not cross |
| `--prefix-overlap 0.8` | fraction of the prompt that repeats, e.g. a system prompt |
| `--budget-per-1k` | your cost ceiling per 1000 requests |
| `--max-gpus` | how many devices you are willing to rent |
| `--max-accuracy-drop-pct` | how much output quality you can lose to quantization |
| `--price-per-gpu-hour` | your actual price (the default is an assumption) |

It prints the `vllm serve` command, the GPU count, the cost per 1000 requests,
and a verify command.

### Step 4 — verify before you deploy

The plan ends with the exact command. **Run it.** A prediction is an estimate
until it is measured:

```bash
inferplan sweep --slots 32 --reference-every 1 --repeat 3 --max-tokens 128
```

Note the two error figures this tool reports are not the same quantity:

- **Interpolation error** (`inferplan fit`) asks how well the model reproduces a
  setting from the same sweep and the same machine state. On our measurements
  that was 1.5–2.7% for latency.
- **Deployment error** (step 4) asks how well a plan survives being executed
  later, possibly on a drifted machine and a shifted workload. On our
  measurements that reached 30%.

**Size your latency margin from the second number, not the first.**

### Measuring more

Each sweep adds a dimension the planner can then price:

```bash
inferplan sweep --sweep slots        --reference-every 1   # bigger batches
inferplan sweep --sweep prefix       --reference-every 4   # prompt caching on/off
inferplan sweep --sweep prefix_curve --reference-every 4   # caching vs prefix length
inferplan sweep --sweep quant        --reference-every 4   # number formats
inferplan sweep --sweep kvcache      --reference-every 4   # KV cache dtype
```

### Measuring output quality

If you are considering a quantized model, price the quality too:

```bash
inferplan serve Qwen/Qwen2.5-1.5B-Instruct
inferplan quality --label fp16_baseline --set-baseline
inferplan serve --stop

inferplan serve Qwen/Qwen2.5-1.5B-Instruct-AWQ --quantization awq
inferplan quality --label int4
inferplan serve --stop
```

This reports perplexity and top-1 next-token agreement against the stored
baseline, **and the smallest difference the corpus could have detected** — so
you can tell a real quality change from a coin flip. Compare the *same
checkpoint* at two precisions; comparing two different models measures the
models, not the quantization.

---

## Measured results

Everything below was produced by the commands above. Nothing is simulated.
`controlled` means the sweep was bracketed by the reference control; `direct`
means the server and benchmark were invoked without it, and is reported as a
single-session observation.

> 📊 **[BENCHMARKS.md](BENCHMARKS.md) has the complete tables** — every pass,
> every reference-dispersion reading, the device instrumentation during the
> drift excursion, and a section on what is still missing. The summary below is
> the part worth reading first.

Cost figures assume **$0.35 per GPU-hour**, which is a common yardstick and not
a bill — pass `--price-per-gpu-hour` for yours. Ratios between settings are
robust to that constant; absolute dollars are not.

### Platforms

| ID | Hardware | Model | Format | Protocol |
|---|---|---|---|---|
| **L** | NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB, WSL2 | Qwen2.5-0.5B-Instruct | FP16 | controlled |
| **C1** | Tesla T4, 15 GB (Google Colab free tier) | Qwen2.5-0.5B-Instruct | FP16 | controlled |
| **C2** | Tesla T4 (Colab) | Qwen3-4B | FP16 | direct |
| **K1** | Tesla T4 (Kaggle) | Qwen2.5-0.5B-Instruct | FP16 | controlled |
| **K2** | 2 × Tesla T4, tensor-parallel 2 (Kaggle) | Qwen2.5-7B-Instruct | FP16 | direct |
| **K3** | Tesla T4 (Kaggle) | Qwen2.5-7B-Instruct-AWQ | INT4 | direct |

Common T4 settings: Python 3.13, CUDA 13.0, `--dtype half` (the T4 has no
bfloat16), `--max-model-len 2048`, `--gpu-memory-utilization` 0.7 for the 0.5B
model and 0.85 for the 7B models, 128 max output tokens, three passes.

### Finding the knee — Tesla T4 (C1)

Nine settings, 21.8 minutes, reference dispersion 3.0%:

| `--max-num-seqs` | clients | tok/s | p99 (ms) | $/1K req | meets 2 s SLO |
|---:|---:|---:|---:|---:|:---:|
| 8 | 4 | 590 | 836–906 | 0.0191 | yes |
| 8 | 8 | 1068 | 923–1004 | 0.0106 | yes |
| 8 | 16 | 1103 | 1891–2049 | 0.0102 | borderline |
| 16 | 8 | 1041 | 938–1056 | 0.0108 | yes |
| 16 | 16 | 1698 | 1127–1356 | 0.0066 | yes |
| 16 | 32 | 1761 | 2432–2591 | 0.0064 | **no** |
| 32 | 16 | 1663 | 1149–1355 | 0.0068 | yes |
| **32** | **32** | **2598** | **1519–1902** | **0.0043** | **yes** ← best |
| 32 | 64 | 2619 | 3497–3748 | 0.0043 | **no** |

**Going from 8 to 32 slots raised throughput 2.4× and cut cost 2.5×.** Pushing
client concurrency past the slot count bought nothing (2619 vs 2598 tok/s, inside
the noise) while nearly doubling the tail. **The knee is at concurrency equal to
the slot count** — and that held on both platforms we measured it on.

### The same rule on a laptop GPU (L)

Nine settings, 14.9 minutes, reference dispersion 1.7%:

| slots | clients = slots | clients = 2 × slots | throughput gain | p99 at 1× | p99 at 2× |
|---:|---:|---:|---:|---:|---:|
| 8 | 1014 tok/s | 1047 tok/s | +3.3% | 989 ms | 1944 ms |
| 16 | 1872 tok/s | 1953 tok/s | +4.3% | 1040 ms | 2066 ms |
| 32 | 3208 tok/s | 3457 tok/s | +7.8% | 1242 ms | 2332 ms |

Oversubscription buys 3–8% throughput for roughly double the tail latency. Two
different vendors' cards, same answer.

### How far slots keep helping (L, controlled)

Fitted on 8–64 slots, then checked against counts the fit never saw:

| slots | measured tok/s | fitted | error | measured p99 | predicted | error |
|---|---:|---:|---:|---:|---:|---:|
| 32 (in fit) | 3236 | 3272 | +1.1% | 1226 | 1280 | +4.4% |
| 64 (in fit) | 4714 | 4483 | −4.9% | 1806 | 1856 | +2.8% |
| 96 (**held out**) | 5062 | 5114 | +1.0% | 2539 | 2431 | −4.3% |
| 128 (**held out**) | 5339 | 5501 | +3.0% | 3248 | 3007 | −7.4% |

Fitted ceiling `T_max = 7116 tok/s`, `k = 37.6 slots`. Going from 64 to 128
slots buys **13.3% more throughput and 11.7% lower cost for 79.8% more p99
latency** — which is the trade the planner exists to make explicit.

> ⚠️ The same curve fitted on a ledger that mixed controlled and uncontrolled
> runs claimed `T_max = 12061` and predicted 7181 tok/s at 128 slots, against
> 5339 measured — a **35% overestimate of capacity, in the direction that
> under-provisions production**. Three-fifths of that was fixed by restricting
> the fit to drift-controlled runs; two-fifths by repairing a record-pairing
> bug. Every improvement in data provenance *lowered* the promised capacity.

### Prompt-prefix caching (L, controlled, dispersion 0.2–0.3%)

A long shared system prompt is the most common shape in production, and the
largest single effect measured here:

| shared prefix | caching **off** | caching **on** | benefit |
|---:|---:|---:|---:|
| 0 tokens | 993 tok/s | 998 tok/s | +0.5% ← control condition |
| 128 | 889 | 933 | +4.9% |
| 256 | 875 | 979 | +11.8% |
| 512 | 759 | 952 | +25.5% |
| 1024 | 617 | 887 | **+43.7%** |
| 2048 | 491 | 864 | **+76.0%** |

With nothing repeating there is nothing to cache, and the measured benefit falls
to +0.5% — the instrument does not manufacture an effect where the mechanism is
absent.

**This result replicated.** The 1024-token point measured **+42.9%** in an
independent sweep two weeks earlier under a different protocol, against +43.7%
here — a 0.8 percentage-point difference on a machine whose uncontrolled
readings span a factor of 5.9.

On the T4 (C1) the same comparison gave 988 vs 947 tok/s at 128 tokens, 941/925
at 256, 881/806 at 512, and **668 vs 324 tok/s at 2048** ($0.0161 vs $0.0332 per
1K). That sweep's reference dispersion was 10.1%, above tolerance, so the tool
excluded it from the fit and we report it as observation only.

### The decode-step law across platforms

| ID | model / hardware | fitted `c0` (ms) | roofline bound | ratio | fit error |
|---|---|---:|---:|---:|---:|
| L | 0.5B, RTX 3050 | 7.50 | 5.15 | 1.46× | 2.1% |
| C1 | 0.5B, 1 × T4 | 5.47 | 3.09 | 1.77× | 1.9% |
| K1 | 0.5B, 1 × T4 | 5.35 | 3.09 | 1.73× | 1.2% |
| C2 | 4B, 1 × T4 | 38.8 | 25.0 | 1.55× | — |
| K2 | 7B, 2 × T4 (TP=2) | 32.6 | 23.8 | 1.37× | — |

The roofline figure is a **lower** bound, so exceeding it is not a result in
itself. What is informative is that across three model sizes, two GPU
generations, and one- and two-device deployments the ratio stays inside a
1.3-fold window instead of varying wildly.

Note also: **the two T4 hosts agree on `c0` to within 2.2% while their measured
throughputs differ by 14%.** Same card, different host — and that decomposition
is exactly what the model is for. Kaggle ran about 14% faster than Colab at the
identical configuration, with tighter percentiles.

### Prediction accuracy, and a baseline

`inferplan fit` holds out each run, refits without it, and predicts it:

| ledger | TPOT | E2E | cost/1K | TTFT | noise floor |
|---|---:|---:|---:|---:|---:|
| L, 24 controlled runs | **1.9%** | **2.3%** | 8.1% | 17.3% | 5.2% |
| L, 9 controlled runs (one 15-min session) | **0.8%** | **1.1%** | 6.2% | 12.5%\* | 1.4% |
| C1, 9 controlled runs | **2.6%** | **2.7%** | 11.2% | 20.2%\* | 6.7% |
| C1, 17 runs (adds an out-of-tolerance sweep) | 6.1% | 6.8% | 11.6% | 43.0%\* | 6.7% |
| K1, 9 controlled runs | **1.5%** | **1.5%** | 8.0% | 7.9%\* | 4.8% |

\* *not a valid test of the first-token law: those ledgers held prompt length
constant, so the model fell back to a constant prediction. Only the 24-run L
figure (17.3%, a median miss of 4.6 ms on a typical 40.0 ms) is a real test.*

**Is a model better than a straight line?** Two nominal rules scored under
exactly the same held-out procedure, on exactly the same nine C1 measurements:

| quantity | nearest neighbour | log-linear interpolation | **InferPlan** |
|---|---:|---:|---:|
| cost per 1000 requests | 21.2% | 16.3% | **11.2%** |
| throughput | 19.3% | 16.4% | — |
| latency | 38.8% (p99) | 17.0% (p99) | 2.7% (E2E)† |

† *the model is scored on end-to-end latency and the baselines on p99, so this
row is indicative rather than a like-for-like ratio.*

**On cost — the objective, and the one row scored identically for all three —
the model improves on interpolation by 1.5× and on nearest neighbour by 1.9×.**
That is real and modest. Two caveats we would rather state than have you
discover: nearest neighbour's *median* cost error is 3.1% against a mean of
21.2%, meaning it interpolates the interior of the grid nearly as well and fails
at the edges; and on the better-behaved L grid, log-linear interpolation already
reaches 2.9% on throughput. **The model earns its place at the boundary of the
measured region and on the cost objective, not uniformly.**

### Plans, and what happened when we ran them

| ID | quantity | predicted | measured | error |
|---|---|---:|---:|---:|
| C1 | E2E p99 (ms) | 1445 | 1474–2066 | −2 to −30% |
| C1 | capacity (req/s) | 20 | 22–24 | −9 to −17% |
| K1 | E2E p99, no prefix (ms) | 1302 | 1356–1372 | −4% |
| K1 | E2E p50, **with** prefix (ms) | 1302 | 1536 | −15% |
| K1 | E2E p99, **with** prefix (ms) | 1302 | 1733 | −25% |
| K1 | capacity (req/s) | 23 | 21.9 | +5% |
| L | throughput at 128 slots (tok/s) | 5501 | 5339 | +3% |
| L | E2E p99 at 128 slots (ms) | 3007 | 3248 | −7% |

Error is `(predicted − measured) / measured`, so negative means the prediction
was optimistic. **Read the pessimistic rows.** On C1 one verification pass in
twelve crossed the 2000 ms objective it had been planned against; the ranking was
right and the headroom was thin. On K1 the plan assumed an 80% shared prefix, and
a bug in the emitted verify command meant the controlled verification ran
*without* it — so the honest figures for that plan are the −15% and −25% rows,
not the −4% one. The bug is fixed; the numbers stay as measured.

Only the two L rows concern a configuration withheld from the fit. On C1 and K1
the selected 32-slot setting had already been measured in the knee sweep, so
those rows test reproducibility and calibration rather than extrapolation.

### Larger models (direct, single sessions)

**Qwen3-4B on one T4 (C2)** — a model that does not comfortably fit a 2-second
budget:

| clients | tok/s | TPOT p50 | TTFT p50 | E2E p50 / p99 | $/1K |
|---:|---:|---:|---:|---:|---:|
| 1 | 12.7 | 78.6 ms | 65 ms | 10.0 / 11.0 s | 0.981 |
| 4 | 91.9 | 42.5 ms | 107 ms | 5.5 / 6.1 s | 0.136 |
| 8 | 170.5 | 45.1 ms | 159 ms | 5.9 / 6.7 s | 0.073 |
| 32 | 467.3 | 65.7 ms | 298 ms | 8.7 / 9.0 s | 0.027 |

Throughput rises 37× from 1 to 32 clients while cost per request falls 36× —
and end-to-end latency *falls* from 10.0 s to 8.7 s, because at one client the
GPU idles between tokens. (The concurrency-1 TPOT of 78.6 ms is higher than at
concurrency 4 and we cannot explain it; it is excluded from the fit and
reported anyway.)

**Qwen2.5-7B FP16 across 2 × T4, tensor-parallel (K2)**, Alpaca prompts:

| clients | tok/s | TPOT | TTFT p50 |
|---:|---:|---:|---:|
| 1 | 26.2 | 36.1 ms | 66 ms |
| 4 | 109.0 | 35.0 ms | 119 ms |
| 8 | 198.9 | 37.2 ms | 126 ms |
| 16 | 353.1 | 41.5 ms | 140 ms |
| 32 (16 slots) | 355.0 | 41.6 ms | **4387 ms** |

- **Batching is nearly free until the slots run out.** Throughput rises 13.5×
  from 1 to 16 clients while TPOT rises 15%. At 32 clients against 16 slots,
  throughput stops dead and TTFT rises 31× — the work does not get slower, the
  waiting gets longer.
- **Prefill and decode are bound by different resources.** A 1065-token prompt
  with one output token had TTFT 670 ms, about **1590 prompt tokens/s**, against
  about **28 tok/s** for single-stream decode — a 57× ratio.
- **Prefix caching pays more on big models.** 409 shared tokens at 8 clients:
  186.2 vs 155.1 tok/s (+20%), TTFT p95 349 vs 1083 ms, E2E p99 5.23 vs 6.61 s.
  A chatbot-shaped test with a 340-token system prompt: **2.55 vs 1.91 req/s
  (+34%)**, TTFT p50 145 vs 286 ms.
- **CUDA graphs matter.** `--enforce-eager` raised single-client TPOT from 36.1
  to 61.1 ms — **+69%**, larger than several knobs the planner does model.

**Qwen2.5-7B-AWQ 4-bit on one T4 (K3)**, 8 clients: 250.2 tok/s, 2.49 req/s,
TTFT p50 107 ms, TPOT 28.5 ms, E2E p50 3.67 s / p99 4.80 s. The 4-bit build fits
on **one** T4 where FP16 needed two.

Against FP16 on two devices at the same concurrency: **TPOT 28.5 vs 37.2 ms
(−23%) and about 2.5× the throughput per device** (250 vs ≈99 tok/s), which at
the assumed price is $0.039 vs $0.099 per 1000 requests.

> ⚠️ Read that comparison carefully: the two arms differ in **both** weight
> format and device count, so it mixes the benefit of 4-bit weights with the
> avoided cost of the tensor-parallel interconnect. Output quality was not
> measured for this pair. A 4× reduction in weight bytes produced only a 23%
> reduction in step time, which is expected — the weight read is only 56–73% of
> the step, and the rest (KV cache, activations, dequantisation) does not
> shrink.

### Output quality

On a 1369-word corpus: Qwen2.5-0.5B-Instruct FP16 scored perplexity **64.22**
with **28.4%** top-1 agreement; Qwen2.5-1.5B-Instruct-AWQ scored **44.88** and
**29.8%**. The corpus resolves a top-1 difference of about **3.2 percentage
points** at 95% confidence, so the 1.4-point gap is below resolution while the
30.1% perplexity gap is not.

Note this compares two *different models*, not one checkpoint at two precisions —
it demonstrates the instrument's differing sensitivities and is **not** a
measurement of what quantization costs. For that, run the same checkpoint both
ways.

---

## How to check it isn't lying to you

A fair question to ask of anything that predicts a number. Four answers, all
built in.

**1. It scores itself, out of sample.** `inferplan fit` holds out each measured
run, refits without it, predicts it, and reports the error — so the score is on
runs the model never saw:

```
TPOT                    1.9 %
                 median miss 0.15 ms on a typical 8.3 ms
TTFT                   17.3 %       OVER TARGET
                 median miss 4.60 ms on a typical 40.0 ms
E2E latency             2.3 %
                 median miss 22.90 ms on a typical 1058.1 ms
cost per 1K             8.1 %
                 median miss $0.00065 on a typical $0.0112
```

Your numbers will differ, because they describe your GPU and your model — which
is the whole idea.

The absolute miss sits next to every percentage on purpose. TTFT's 17% looks
alarming until you read it as 4.6 ms on a 40 ms quantity, about half of one
decode step. **A percentage without a magnitude is a verdict without evidence.**

**2. It tells you its own noise floor.** If repeated passes of the same setting
disagree by 5%, then a 3% difference between two settings is not a result, and
the planner says so rather than ranking them. (The floor is reported as the
largest pass-to-pass dispersion in the ledger, which is the most permissive
definition — discount it accordingly.)

**3. It refuses when it should.** The four refusal rules are listed
[above](#4-decides). Each one exists because its absence produced a confident
wrong answer during development.

**4. It hands you the check.** Every recommendation ends with the exact command
that verifies it, at the planned workload, under the reference control.

---

## About the reference control

While building this, **one single unchanged setting measured 4730, 3083 and 801
tokens/s within 25 hours** on the same laptop — and each of those readings
repeated to within 0.2% across three passes. Nothing in the configuration
changed. The machine drifted, and recovered fully after fifteen minutes idle.

Somebody testing one setting per sitting across an afternoon would have credited
a 5.9× platform effect to whichever knob they happened to be turning, with
excellent internal consistency to back it up. That is not carelessness. It is
unavoidable without a control that returns to a previous setting and checks.

So every sweep brackets its measurements with reference readings. If the machine
moved *during the sweep*, you are told while it is still running.

**Two honest qualifications**, because this tool is supposed to be the one that
does not oversell:

1. **The control as shipped checks within a sweep, not across sittings.** The
   5.9× excursion above unfolded over 25 hours and *between* sessions, where the
   within-sweep control never looks. It was found because one setting happened
   to be re-measured across sittings as a separate experiment. A control adequate
   to that phenomenon has to persist the reference's *absolute level* and compare
   each new sweep against a stored baseline. The within-sweep control is still
   necessary — it rejected one sweep outright and flagged three more — but it is
   demonstrably not sufficient. Use `inferplan merge` and compare reference
   levels across sessions by hand until this lands.

2. **We could not identify the mechanism.** The throttle-reason bitmask read
   `0x24` identically in the fast and the slow runs, so it carries no
   information on that board. The fastest run drew 29.8 W at 945 MHz while the
   slow runs drew 20.0 W at 1395–1410 MHz, which argues against simple thermal
   clamping — but a power ceiling flat to three significant figures is also what
   a lowered cap looks like, so it cuts both ways. Temperature and the enforced
   power limit were not logged, and the decisive test (pinning clocks with
   `nvidia-smi --lock-gpu-clocks`) was never run and may not work inside WSL2.
   **It may well be specific to a 4 GB laptop part.**

Which is the point. The same control reported **0.7–0.9% on Kaggle** and
**3.0–10.1% on Colab**. The magnitude you face is a property of your platform,
not a constant you can assume — and one extra configuration per sweep is what it
costs to find out which regime you are in.

**Automating the sweep is convenience. Automating the control is the point.**

---

## Command reference

| command | what it does |
|---|---|
| `inferplan serve MODEL` | start exactly one server and wait until it answers |
| `inferplan bench` | measure the running server |
| `inferplan sweep` | measure many settings, under the reference control |
| `inferplan fit` | learn from the measurements and report the held-out error |
| `inferplan plan` | search, rank by cost, print the serve and verify commands |
| `inferplan quality` | measure what a number format costs in output quality |
| `inferplan watch` | sample the GPU during a run and say what it saw |
| `inferplan merge` | combine measurements from several machines or sessions |
| `inferplan repair` | re-pair measurements with their own benchmark records |

Every command takes `--help`, and every command explains its own output.

---

## Troubleshooting

| symptom | what to do |
|---|---|
| a server was left running | `inferplan serve --stop` |
| the GPU is behaving oddly | `inferplan watch --seconds 60` |
| the measurements look mismatched | `inferplan repair` |
| `nvidia-smi: command not found` | no GPU is attached to this session — on Colab or Kaggle, select a GPU accelerator and restart the runtime |
| `Torch not compiled with CUDA enabled` | the runtime is CPU-only; attach a GPU and restart |
| the sweep reports a drifting reference | rest the machine 15 minutes and run it again; do not use the numbers |
| `inferplan` runs an old version | check for a second install: `which -a inferplan`, and prefer a clean virtual environment |
| vLLM will not start | run `vllm serve <model>` by hand first; InferPlan reports its stderr but cannot fix a broken install |

**Reporting a bug:** include the output of `inferplan --version`,
`nvidia-smi`, `pip show vllm`, and the full sweep log. The reference-dispersion
line at the end of a sweep is the single most useful thing to paste.

---

## Developing and contributing

```bash
git clone https://github.com/MuslimAqeel311/inferplan.git
cd inferplan
python -m venv .venv && source .venv/bin/activate
pip install -e ".[serve]"
python -m pytest tests/ -q
```

The test suite needs no GPU and no server. It walks the abstract syntax tree of
every module to catch the class of defect that shipped in 0.1.0: a sibling
import that was left absolute inside a function body, a third-party import that
was never declared as a dependency, and a version number stated in two places
that disagreed with itself.

### Pushing your changes

```bash
cd ~/inferplan

git status                       # see what changed
git add README.md BENCHMARKS.md  # or: git add -A
git commit -m "docs: add measured benchmarks across six platforms"
git push origin main
```

If this is a fresh clone or a new machine:

```bash
git remote -v                    # confirm the remote
git pull --rebase origin main    # take other people's work first
git push origin main
```

### Cutting a release

Publishing is handled by GitHub Actions through PyPI trusted publishing, so no
token lives in the repository. CI checks that the git tag and the version in
`pyproject.toml` agree before it builds.

```bash
# 1. bump the version in pyproject.toml, e.g. 0.1.0a4 -> 0.1.0a5
#    and commit it
git add pyproject.toml
git commit -m "chore: bump version to 0.1.0a5"
git push origin main

# 2. tag that commit and push the tag — this is what triggers the release
git tag v0.1.0a5
git push origin v0.1.0a5

# 3. watch it
gh run watch          # or open the Actions tab
```

To undo a tag you pushed by mistake, **before** the workflow publishes:

```bash
git tag -d v0.1.0a5
git push origin :refs/tags/v0.1.0a5
```

A version that has been published to PyPI can never be replaced — bump to the
next one instead.

---

## License

MIT. See [LICENSE](LICENSE).
