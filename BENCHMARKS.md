# InferPlan — measured results

Every number here was produced by the commands in the [README](README.md).
Nothing is simulated, and nothing has been rounded in a flattering direction.

**How to read the protocol column.** `controlled` means the sweep was bracketed
by reference-control readings and the reported dispersion is given.  `direct`
means `inferplan serve` and `inferplan bench` were invoked by hand, with no
control, and the result is a single-session observation rather than evidence
admitted to a fit.

**On money.** Cost figures assume **$0.35 per GPU-hour**. That is a yardstick,
not a bill. Ratios between settings are robust to the constant; absolute dollars
are not. Pass `--price-per-gpu-hour` for yours.

**On reproducing these.** Platform drift is the subject of this project, so none
of these numbers should be expected to reproduce exactly on another host. The
reference dispersion quoted with each sweep is what makes a non-reproducing
number interpretable.

---

## 1. Platforms

| ID | Accelerator | Host | Model | Format | Protocol |
|---|---|---|---|---|---|
| **L** | NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB GDDR6, 128-bit | Local, Ubuntu 22.04 under WSL2 on Windows 11, vLLM 0.33.0, mains power, otherwise idle | Qwen2.5-0.5B-Instruct | FP16 | controlled |
| **C1** | NVIDIA Tesla T4, 15 GB | Google Colab free tier, driver 580.82.07 | Qwen2.5-0.5B-Instruct | FP16 | controlled |
| **C2** | NVIDIA Tesla T4 | Google Colab free tier | Qwen3-4B | FP16 | direct |
| **K1** | NVIDIA Tesla T4 | Kaggle, driver 580.178.04 | Qwen2.5-0.5B-Instruct | FP16 | controlled |
| **K2** | 2 × NVIDIA Tesla T4, tensor-parallel 2 | Kaggle, vLLM 0.34.0 | Qwen2.5-7B-Instruct | FP16 | direct |
| **K3** | NVIDIA Tesla T4 | Kaggle | Qwen2.5-7B-Instruct-AWQ | INT4 (AWQ) | direct |

Common Tesla T4 settings: Python 3.13, CUDA 13.0, `--dtype half` (the T4 has no
bfloat16), `--max-model-len 2048` (4096 for the prefix sweep),
`--gpu-memory-utilization` 0.7 for the 0.5B model and 0.85 for the 7B models,
128 maximum output tokens, three passes per configuration. vLLM selected the
`TRITON_ATTN` attention backend on Colab.

Model revisions were not pinned, so the Hugging Face Hub default at the time of
each session applies. The Alpaca subset was drawn without a fixed seed. For
Qwen3-4B the thinking mode was left at its default, under which every completion
in C2 ran to the 128-token limit.

### What the reference control recorded, sweep by sweep

| sweep | reference dispersion | within 5%? | within 10%? |
|---|---:|:---:|:---:|
| L prefix sweep | 0.2% | ✅ | ✅ |
| L prefix curve | 0.3% | ✅ | ✅ |
| K1 knee sweep | 0.7% | ✅ | ✅ |
| K1 verification | 0.9% | ✅ | ✅ |
| L knee sweep | 1.7% | ✅ | ✅ |
| C1 knee sweep | 3.0% | ✅ | ✅ |
| C1 verification 2 | 4.5% | ✅ | ✅ |
| C1 verification 1 | 5.2% | ❌ | ✅ |
| C1 verification 4 | 8.7% | ❌ | ✅ |
| C1 verification 3 | 9.7% | ❌ | ✅ |
| C1 prefix sweep | 10.1% | ❌ | ❌ |

The tolerance in force when these were collected was 10%, so only the C1 prefix
sweep was rejected. **5% is the stricter setting now recommended**, under which
four of the eleven would be rejected — including three of the four C1
verification sweeps, which is why the C1 verification interval in §6 is as wide
as it is.

---

## 2. Platform non-stationarity

One unchanged configuration — 64 slots, client concurrency 64, 128 requests, 128
completion tokens, 2048-token reserved context — re-measured on an otherwise
idle platform L, three passes each time.

| reading | elapsed | machine state | throughput | spread within the reading |
|---|---:|---|---:|---:|
| R1 | 0 h | after 15 min idle | **4730 tok/s** | 0.2% |
| R2 | 24.6 h | under sustained load | **3083 tok/s** | 0.2% |
| R3 | 25.1 h | after longer sustained load | **801 tok/s** | 0.2% |
| R4 | 25.6 h | after 15 min idle | **4749 tok/s** | — |

Ratio between extremes: **5.9×**. Fully reversible.

### Device instrumentation during the excursion

| run | core clock | power draw | throughput | throttle-reason mask |
|---|---:|---:|---:|---|
| 64 slots | 945 MHz | 29.8 W | 3083 tok/s | `0x24` |
| 96 slots | 1410 MHz | 20.0 W | 1051 tok/s | `0x24` |
| 128 slots | 1395 MHz | 20.0 W | 1213 tok/s | `0x24` |

`0x24` = `SW_POWER_CAP` + `SW_THERMAL_SLOWDOWN`, asserted identically in all
three including the fastest, so on this board it carries no discriminating
information.

The power and clock columns admit two readings and we give both. The fastest run
drew the *most* power at the *lowest* clock, which is the opposite of what a
thermally or power-limited device does — but the two slow runs sit at exactly
20.0 W, and a ceiling flat to three significant figures is also what a lowered
power cap looks like. The three rows differ in slot count, so they are not a
controlled comparison.

**Not logged, and needed to settle it:** temperature, `power.limit`, memory
clock, and a repeat with clocks pinned by `nvidia-smi --lock-gpu-clocks` (which
may be unavailable inside WSL2, where the driver is paravirtualised).

**What the control does and does not catch.** Platform L shows the *tightest*
within-sweep dispersion of any platform here (0.2–1.7%) and is also where the
5.9× happened. There is no contradiction: a sweep takes 15–22 minutes and the
excursion unfolded over 25 hours, between sittings, where the within-sweep
control never looks. The excursion was found because one configuration happened
to be re-measured across sittings as a separate experiment. A control adequate
to the phenomenon must persist the reference's **absolute level** and compare
each new sweep against a stored baseline.

---

## 3. The configuration knee

### C1 — Tesla T4, 9 configurations, 21.8 min, dispersion 3.0%

Reference held 1690–1741 tok/s throughout.

| `--max-num-seqs` | clients | tok/s | p99 (ms) | $/1K req | meets p99 ≤ 2000 ms |
|---:|---:|---:|---:|---:|:---:|
| 8 | 4 | 590 | 836–906 | 0.0191 | yes |
| 8 | 8 | 1068 | 923–1004 | 0.0106 | yes |
| 8 | 16 | 1103 | 1891–2049 | 0.0102 | borderline |
| 16 | 8 | 1041 | 938–1056 | 0.0108 | yes |
| 16 | 16 | 1698 | 1127–1356 | 0.0066 | yes |
| 16 | 32 | 1761 | 2432–2591 | 0.0064 | no |
| 32 | 16 | 1663 | 1149–1355 | 0.0068 | yes |
| **32** | **32** | **2598** | **1519–1902** | **0.0043** | **yes** |
| 32 | 64 | 2619 | 3497–3748 | 0.0043 | no |

8 → 32 slots: throughput **×2.4**, cost **÷2.5**. Concurrency 64 adds nothing
over 32 (2619 vs 2598, inside the noise) and nearly doubles the tail.

### L — RTX 3050 Laptop GPU, 9 configurations, 14.9 min, dispersion 1.7%

| slots | clients = slots | clients = 2 × slots | gain | p99 at 1× | p99 at 2× |
|---:|---:|---:|---:|---:|---:|
| 8 | 1014 tok/s | 1047 tok/s | +3.3% | 989 ms | 1944 ms |
| 16 | 1872 tok/s | 1953 tok/s | +4.3% | 1040 ms | 2066 ms |
| 32 | 3208 tok/s | 3457 tok/s | +7.8% | 1242 ms | 2332 ms |

### K1 — Tesla T4 (Kaggle), dispersion 0.7%

Reference held 1875–1888 tok/s. At 32 slots:

| clients | tok/s | p99 (ms) | $/1K req | meets SLO |
|---:|---:|---:|---:|:---:|
| 16 | 1899 | 1049–1059 | 0.0059 | yes |
| 32 | 2958 | 1341–1399 | 0.0038 | yes |
| 64 | 3066 | 2550–2683 | 0.0037 | no |

**Kaggle ran ≈14% faster than Colab at the identical configuration**, with
tighter percentiles. Same nominal card, different host.

---

## 4. Capacity saturation (L, controlled)

Equation fitted on slot counts 8–64, then evaluated against counts the fit never
saw. Noise floor for that session: 5.6%.

| slots | measured tok/s | fitted | error | measured p99 (ms) | predicted | error |
|---|---:|---:|---:|---:|---:|---:|
| 32 — in the fit | 3236 | 3272 | +1.1% | 1226 | 1280 | +4.4% |
| 64 — in the fit | 4714 | 4483 | −4.9% | 1806 | 1856 | +2.8% |
| 96 — **held out** | 5062 | 5114 | +1.0% | 2539 | 2431 | −4.3% |
| 128 — **held out** | 5339 | 5501 | +3.0% | 3248 | 3007 | −7.4% |

Fitted ceiling **T_max = 7116 tok/s**, **k = 37.6 slots**.

64 → 128 slots: **+13.3% throughput, −11.7% cost, +79.8% p99 latency.**

### What contaminated data did to the same fit

| fitted on | T_max | predicted at 128 slots | vs 5339 measured |
|---|---:|---:|---:|
| a mixed ledger | 12 061 | 7181 | **+35%** |
| drift-controlled runs only | 9116 | 6108 | +14% |
| drift-controlled **and** repaired | 7116 | 5501 | +3% |

Approximately **three-fifths of the correction is attributable to the drift
control and two-fifths to a record-pairing defect** in the measurement store.
Every improvement in data provenance *lowered* the promised capacity, never the
reverse — contaminated observations are drawn disproportionately from
favourable device states.

---

## 5. Prompt-prefix caching

### L — controlled, dispersion 0.2–0.3%

| shared prefix | caching off | caching on | benefit |
|---:|---:|---:|---:|
| 0 tokens | 993 tok/s | 998 tok/s | +0.5% |
| 128 | 889 | 933 | +4.9% |
| 256 | 875 | 979 | +11.8% |
| 512 | 759 | 952 | +25.5% |
| 1024 | 617 | 887 | **+43.7%** |
| 2048 | 491 | 864 | **+76.0%** |

The zero-prefix row is the control condition inside the experiment: with nothing
repeating there is nothing to cache, and the measured benefit falls inside the
noise.

**Replication.** The 1024-token point measured **+42.9%** in an independent
sweep two weeks earlier under a different protocol, against +43.7% here — a 0.8
percentage-point difference on a platform whose uncontrolled readings span 5.9×.

### C1 — dispersion 10.1%, above tolerance, excluded from the fit

8 slots, 8 clients, 8 configurations, 15.5 min:

| shared prefix | caching off | caching on | notes |
|---:|---:|---:|---|
| 128 | 947 tok/s | 988 tok/s | within noise at this dispersion |
| 256 | 925 | 941 | within noise |
| 512 | 806 | 881 | |
| 2048 | 324 | 668 | $0.0332 → $0.0161 per 1K; p99 ≈3.5 s → ≈1.5 s |

### K2 — 7B FP16 across 2 × T4, 409 shared tokens, 8 clients

| metric | caching off | caching on | change |
|---|---:|---:|---:|
| throughput | 155.1 tok/s | 186.2 tok/s | **+20%** |
| TTFT p95 | 1083 ms | 349 ms | −68% |
| TPOT | 46.2 ms | 39.3 ms | −15% |
| inter-token p99 | 168.8 ms | 64.5 ms | −62% |
| E2E p99 | 6.61 s | 5.23 s | −21% |

Chatbot-shaped test, ≈340-token system prompt plus Alpaca, 8 clients:

| metric | caching off | caching on | change |
|---|---:|---:|---:|
| request rate | 1.91 req/s | 2.55 req/s | **+34%** |
| TTFT p50 | 286 ms | 145 ms | −49% |
| TPOT | 53.1 ms | 40.6 ms | −24% |
| E2E p99 | 7.4 s | 5.5 s | −26% |

The caching-off result repeated to within 1% in an earlier session.

---

## 6. The decode-step law

`step = c0 + c1 × b^alpha`, where `b = min(concurrency, slots)`.

| ID | model / hardware | fitted law | fit error | batches measured |
|---|---|---|---:|---|
| L | 0.5B, RTX 3050 | `7.50 + 0.0169 × b^1.42` ms | 2.1% | 4–128 |
| C1 | 0.5B, 1 × T4 | `5.47 + 0.165 × b` ms | 1.9% | 8–32 |
| K1 | 0.5B, 1 × T4 | `5.35 + 0.140 × b` ms | 1.2% | 16–64 |
| C2 | 4B, 1 × T4 | `38.8 + 0.84 × b` ms | — | 4–32 |
| K2 | 7B, 2 × T4 TP=2 | `32.6 + 0.50 × b` ms | — | 4–16 |

### Intercept against the roofline bound

| ID | fitted `c0` | roofline weight-read bound | ratio | roofline share of the step |
|---|---:|---:|---:|---:|
| L | 7.50 ms | 5.15 ms | 1.46× | 69% |
| C1 | 5.47 ms | 3.09 ms | 1.77× | 56% |
| K1 | 5.35 ms | 3.09 ms | 1.73× | 58% |
| C2 | 38.8 ms | 25.0 ms | 1.55× | 64% |
| K2 | 32.6 ms | 23.8 ms | 1.37× | 73% |

The roofline figure is a **lower** bound, so a measured step exceeding it is
near-guaranteed and is not by itself a result. What is informative is that the
ratio stays inside a 1.3-fold window across three model sizes, two GPU
generations and one- and two-device deployments. The K2 bound divides by the
aggregate bandwidth of two devices and so treats the tensor-parallel
interconnect as free, which understates it.

The exponent `alpha` has **no** first-principles derivation: attention cost
grows with context length, not batch size, so `b^1.42` is an empirical shape
parameter absorbing scheduler overhead, KV-cache traffic and kernel-launch
effects. Only the intercept is interpretable.

### Stability of the coefficients

On K1, between a six-run fit (`5.11 + 0.1655 b`) and a nine-run fit
(`5.35 + 0.1395 b`), the **intercept moved 4.7% and the slope 15.7%**. The
intercept is a property of the card; the slope needs high-batch data to pin
down. The two T4 hosts agree on the intercept to **2.2%** while their measured
throughputs differ by **14%**.

### Queue coefficient

Fitted at **0.98–0.99** on L and **0.97 / 1.01** on C1 against the value of 1.0
implied by Little's Law. Treat this as a wiring check, not a validation: every
measurement here used a closed-loop generator at fixed client concurrency `N`,
in which the number of requests in the system is `N` by construction, so a
coefficient near one is close to unavoidable.

The K2 oversubscription measurement is the real arithmetic check on the form:
at 32 clients against 16 slots, TTFT rose by **4247 ms**, against
`output_tokens × step = 102 × 41.5 = 4233 ms`, giving a coefficient of
**1.003**.

---

## 7. Prediction accuracy

Leave-one-out: each run is withheld, the model refitted without it, and the
withheld run predicted. All figures are therefore out of sample.

| ledger | TPOT | E2E | cost/1K | TTFT | noise floor |
|---|---:|---:|---:|---:|---:|
| L — 24 controlled runs | **1.9%** | **2.3%** | 8.1% | 17.3% | 5.2% |
| L — 9 controlled runs, one 15-min session | **0.8%** | **1.1%** | 6.2% | 12.5%\* | 1.4% |
| C1 — 9 controlled runs | **2.6%** | **2.7%** | 11.2% | 20.2%\* | 6.7% |
| C1 — 17 runs, adds the out-of-tolerance prefix sweep | 6.1% | 6.8% | 11.6% | 43.0%\* | 6.7% |
| K1 — 9 controlled runs | **1.5%** | **1.5%** | 8.0% | 7.9%\* | 4.8% |

\* **Not a valid test of the first-token law.** Those ledgers held prompt length
constant, so the model fell back to a constant prediction (56 ms on K1, 80 ms on
C1) and was scored against a workload of constant length. Only the 24-run L
figure tests it: **17.3%, a median miss of 4.6 ms on a typical 40.0 ms.**

Median absolute misses for L (24 runs): TPOT 0.15 ms on a typical 8.3 ms; E2E
22.9 ms on 1058 ms; cost $0.00065 on $0.0112; TTFT 4.6 ms on 40.0 ms.

Note that the 9-run single-session ledger predicts **better** than the 24-run
ledger accumulated across sessions. Accumulating measurements helps only when
the sessions are known to be comparable.

The noise floor is reported as the **largest** pass-to-pass dispersion in a
ledger, which is the most permissive definition available and makes "error below
the noise floor" easier to satisfy than a median-based definition would.

### Against a baseline

Two nominal rules, scored under exactly the same leave-one-out procedure on
exactly the same nine C1 measurements. No extra GPU time is needed to reproduce
this — see `baseline.py`.

- **B1, nearest neighbour** — predict a held-out setting with the measured value
  of the closest setting in `(log slots, log concurrency)` space.
- **B2, log-linear interpolation** — regress `log(value)` on `log(slots)` and
  `log(concurrency)` over the remaining points.

| quantity | B1 nearest | B2 log-linear | **InferPlan** |
|---|---:|---:|---:|
| cost per 1000 requests | 21.2% | 16.3% | **11.2%** |
| throughput | 19.3% | 16.4% | — |
| latency | 38.8% (p99) | 17.0% (p99) | 2.7% (E2E)† |

† The model is scored on end-to-end latency and the baselines on p99, so this
row is indicative rather than a like-for-like ratio.

**On cost — the objective, and the one row scored identically for all three —
the model improves on interpolation by 1.5× and on nearest neighbour by 1.9×.**

Two qualifications. Nearest neighbour's *median* cost error is 3.1% against a
mean of 21.2%: it interpolates the interior of the grid almost as well as the
model and fails badly at the edges, which is where a planner has to work. And on
the better-behaved six-point L grid, log-linear interpolation already reaches
2.9% on throughput and 4.1% on p99. **The model earns its place at the boundary
of the measured region and on the cost objective, not uniformly.**

Still unmeasured, and the comparisons a reviewer would reasonably ask for next:
the **vLLM default configuration**, **Bayesian optimisation** at an equal
measurement budget, and **Vidur** (MLSys 2024) on both accuracy and device-hours.

---

## 8. Plans, and their verification

Error is `(predicted − measured) / measured` throughout, so a negative value
means the prediction was optimistic.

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

**Only the two L rows concern a configuration withheld from the fit.** On C1 and
K1 the selected 32-slot setting had already been measured in the knee sweep, so
those rows test reproducibility and calibration rather than extrapolation.

**C1.** For 20 req/s, 512 in / 128 out, p99 ≤ 2000 ms the tool recommended one
GPU at 32 slots, predicting 1445 ms and $0.0049 per 1K. Four verification runs
(12 passes) measured 2585–2807 tok/s, p99 1474–2066 ms, $0.0040–0.0044 per 1K.
**One pass in twelve crossed the SLO.** Those four sweeps carried reference
dispersions of 5.2, 4.5, 9.7 and 8.7%, so under the 5% tolerance three would be
discarded and the interval would be narrower.

The apparent "cost over-prediction" is not an independent result: at one device
the cost identity reduces to price ÷ rate, and $0.35/h at 20 req/s is exactly
$0.00486 per 1K. The measured $0.0040–0.0044 corresponds to the 22–24 req/s the
configuration actually sustained. **It restates the capacity row.**

**K1.** For 16 req/s with 80% prefix sharing the tool recommended one GPU at 32
slots, predicting 1302 ms and 23 req/s capacity. A controlled verification
(dispersion 0.9%) gave 2975 tok/s at p99 1356–1372 ms — but a defect meant the
emitted verify command logged `--shared-prefix-tokens 0`, so that run did **not**
carry the prefix the plan was written for. The direct run that did carry the
409-token prefix measured 21.9 req/s, TTFT p50 61 ms, TPOT 12.7 ms, 100%
goodput, and p50/p99 of 1536/1733 ms. **On the workload the plan was actually
for, the latency prediction missed by 15% and 25%.** The defect is fixed; the
numbers stand as measured.

---

## 9. Larger models (direct, single sessions)

### C2 — Qwen3-4B on one Tesla T4

`--max-num-seqs 32`, 9.8 GB used, 128 max tokens (every request used all 128).

| clients | tok/s | TPOT p50 | TTFT p50 | E2E p50 / p99 | $/1K |
|---:|---:|---:|---:|---:|---:|
| 1 | 12.7 | 78.6 ms | 65 ms | 10.0 / 11.0 s | 0.981 |
| 4 | 91.9 | 42.5 ms | 107 ms | 5.5 / 6.1 s | 0.136 |
| 8 | 170.5 | 45.1 ms | 159 ms | 5.9 / 6.7 s | 0.073 |
| 8, 409-token shared prefix | 146.2 | 52.9 ms | 240 ms | 7.0 / 7.3 s | 0.085 |
| 32 | 467.3 | 65.7 ms | 298 ms | 8.7 / 9.0 s | 0.027 |

Throughput rises **37×** from 1 to 32 clients and cost falls **36×**, while
end-to-end latency *falls* from 10.0 s to 8.7 s — at one client the GPU idles
between tokens.

A 2000 ms SLO is unreachable for this model on one T4 (128 tokens already take
about 5 s); raised to 5000 ms it still failed above 4 clients.

Two things we cannot explain and do not smooth over: the concurrency-1 TPOT of
78.6 ms is **higher** than the 42.5 ms at concurrency 4, which no form of the
step law produces, so it is excluded from the fit; and the shared-prefix row is
not a caching comparison, because only the on-condition was run.

### K2 — Qwen2.5-7B FP16 across 2 × Tesla T4, tensor-parallel 2

Per device: 7.23 GiB weights and non-torch memory, 5.01 GiB KV cache (2400
blocks). `--max-num-seqs 16`.

Synthetic prompts:

| clients | tok/s | TPOT |
|---:|---:|---:|
| 1 | 25.8 | 38.6 ms |
| 4 | 107.8 | 34.7 ms |
| 8 | 202.8 | 36.3 ms |
| 16 | 364.0 | 40.6 ms |

Alpaca instructions (46 prompt tokens, ≈102 completion tokens) — agrees with the
synthetic benchmark to about 2%:

| clients | tok/s | TPOT | TTFT p50 |
|---:|---:|---:|---:|
| 1 | 26.2 | 36.1 ms | 66 ms |
| 4 | 109.0 | 35.0 ms | 119 ms |
| 8 | 198.9 | 37.2 ms | 126 ms |
| 16 | 353.1 | 41.5 ms | 140 ms |
| 32 (against 16 slots) | 355.0 | 41.6 ms | **4387 ms** |

- Throughput rises **13.5×** from 1 to 16 clients; TPOT rises 15% relative to
  concurrency 1 and 19% relative to its minimum at concurrency 4.
- At 32 clients against 16 slots throughput saturates while TTFT rises **31×** —
  slot-limited queueing in its pure form.
- **Prefill vs decode:** a 1065-token prompt with one output token had TTFT p50
  670 ms, that is ≈**1590 prompt tokens/s**, against ≈**28 tok/s** for
  single-stream decode — a **57×** ratio. Prefill is roughly compute-bound,
  decode memory-bound.
- **CUDA graphs:** `--enforce-eager` raised concurrency-1 TPOT from 36.1 to
  **61.1 ms (+69%)** — larger than several knobs the planner does model.

### K3 — Qwen2.5-7B-Instruct-AWQ, 4-bit, one Tesla T4

`--quantization awq`, `--max-num-seqs 16`, `--gpu-memory-utilization 0.85`
(11.8 GB of device memory in use — that is the engine's reservation, not the
model's footprint), Alpaca prompts, 8 clients.

| metric | value |
|---|---:|
| throughput | 250.2 tok/s |
| request rate | 2.49 req/s |
| TTFT p50 | 107 ms (p99 1398 ms, an outlier) |
| TPOT | 28.5 ms |
| E2E p50 / p99 | 3.67 s / 4.80 s |

Against FP16 on two devices at the same concurrency:

| | FP16, 2 × T4 | AWQ INT4, 1 × T4 | change |
|---|---:|---:|---:|
| TPOT | 37.2 ms | 28.5 ms | **−23%** |
| throughput per device | ≈99 tok/s | 250 tok/s | **≈2.5×** |
| cost per 1K requests | $0.099 | $0.039 | **≈2.5× cheaper** |

**Three qualifications.** The two arms differ in weight format *and* device
count, so the measured advantage mixes 4-bit weights with the avoided
tensor-parallel interconnect, and this experiment cannot apportion it. The
11.8 GB is a reservation, not a footprint. And a 4× reduction in weight bytes
produced only a 23% reduction in step time, which is consistent with the model
rather than in tension with it: the weight read is 56–73% of the step, and the
KV-cache traffic, activations and AWQ dequantisation do not shrink with the
weight format.

**Output quality was not measured for this pair**, so the comparison omits
exactly the quantity that governs a deployment decision.

---

## 10. Output quality

Measured on a 1369-word corpus against a stored full-precision baseline.

| model | perplexity | top-1 next-token agreement |
|---|---:|---:|
| Qwen2.5-0.5B-Instruct, FP16 | 64.22 | 28.4% |
| Qwen2.5-1.5B-Instruct-AWQ, INT4 | 44.88 | 29.8% |

The corpus resolves a top-1 difference of about **3.2 percentage points** at 95%
confidence, so the 1.4-point gap is below resolution while the 30.1% perplexity
gap is not. On an earlier 266-token corpus the resolution was 7.9 points.

**This compares two different models, not one checkpoint at two precisions.** It
demonstrates that perplexity is the sensitive instrument and top-1 agreement the
coarse one; it is **not** a measurement of what quantization costs. For that,
run `inferplan quality` on the same checkpoint in FP16 and in AWQ.

Two caveats on the top-1 instrument as implemented: the interval is a Wilson
interval computed as though the two measurements were independent samples,
whereas they are the same tokens scored by two models and therefore paired
(McNemar's test is the correct procedure and would be more sensitive, so the
quoted resolutions are conservative); and agreement with a baseline measures
only whether the ranking of the most likely token is preserved, which is far
from sufficient for preserved task performance.

---

## 11. What is still missing

Stated here rather than left for a reader to notice.

| gap | why it matters |
|---|---|
| **No control ablation** | the 2.3–2.5× degradation from adding the out-of-tolerance C1 sweep is confounded: those runs differ in dispersion **and** in workload. Isolating the control needs controlled and control-failing sweeps over an *identical* workload. |
| **No cross-sitting control** | the shipped control checks within a sweep. The 5.9× excursion happened between sittings and was found by a separate experiment, not by the control. |
| **No open-loop load** | the planner accepts an arrival rate λ and so models an open system, but every measurement used a closed-loop generator at fixed concurrency, which cannot queue beyond its concurrency and therefore understates tail latency. |
| **No modern datacentre GPU** | two accelerators only, and all controlled sweeps use a single 0.5B checkpoint. An L4, A10, A100 or H100 with a 7B–8B model under the full protocol is needed before the step law can be said to generalise. |
| **No strong baseline** | nearest neighbour and log-linear only. vLLM defaults, Bayesian optimisation and Vidur are unrun. |
| **Hosted data provenance** | the primary record files for C1, C2, K1, K2 and K3 did not survive the free-tier session restarts; what remains is the complete console transcript of each session. Platform L records are intact. |
| **Unpinned versions** | model revisions were not pinned, the Alpaca subset was unseeded, and vLLM versions were recorded only for L (0.33.0) and K2 (0.34.0). |
| **Larger-model runs are hand-run** | at the time these were collected `inferplan sweep` had no `--model` flag and always swept the 0.5B default, which is why C2, K2 and K3 are `direct` rather than `controlled`. The flag exists from 0.1.0a5, so those three can now be re-measured under the reference control. |

---

## Reproducing any of this

```bash
pip install inferplan

# the knee sweep that produced §3
inferplan sweep --sweep knee --reference-every 4

# the fit and the held-out error table of §7
inferplan fit

# the baseline comparison of §7, from the numbers above, no GPU needed
python baseline.py

# the prefix curve of §5
inferplan sweep --sweep prefix_curve --reference-every 4

# the slot sweep of §4
inferplan sweep --sweep slots --reference-every 1
```

Your numbers will differ, because they describe your GPU and your model. That
is the whole idea — run `inferplan fit` and read your own.
