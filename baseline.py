#!/usr/bin/env python3
"""A baseline for the cost model: what do you get without a model?

Two rules are scored under exactly the leave-one-out procedure used for the
fitted model, on exactly the measurements reported in the paper.

  B1  nearest neighbour  - predict a held-out configuration with the measured
                           value of the closest configuration in
                           (log slots, log concurrency) space.
  B2  log-linear interpolation - regress log(value) on log(slots) and
                           log(concurrency) across the remaining points and
                           evaluate at the held-out one.  With two regressors
                           and a constant this is the cheapest thing anyone
                           would try before building a physical model.

No GPU time is needed: both read the same nine-configuration knee sweeps that
Table 2 and Fig. 2 already report.
"""
import itertools
import math

# --- C1, Colab T4, nine configurations (Fig. 2) -------------------------
C1 = [  # slots, concurrency, tok/s, p99 ms, $/1k
    (8, 4, 590, 871, 0.0191),
    (8, 8, 1068, 964, 0.0106),
    (8, 16, 1103, 1970, 0.0102),
    (16, 8, 1041, 997, 0.0108),
    (16, 16, 1698, 1242, 0.0066),
    (16, 32, 1761, 2512, 0.0064),
    (32, 16, 1663, 1252, 0.0068),
    (32, 32, 2598, 1711, 0.0043),
    (32, 64, 2619, 3623, 0.0043),
]

# --- L, RTX 3050, six configurations with both concurrencies (Table 2) ---
L = [
    (8, 8, 1014, 989), (8, 16, 1047, 1944),
    (16, 16, 1872, 1040), (16, 32, 1953, 2066),
    (32, 32, 3208, 1242), (32, 64, 3457, 2332),
]


def solve(A, y):
    """Least squares by Gaussian elimination on the normal equations."""
    n = len(A[0])
    M = [[sum(A[r][i] * A[r][j] for r in range(len(A))) for j in range(n)]
         + [sum(A[r][i] * y[r] for r in range(len(A)))] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            return None
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r == c:
                continue
            f = M[r][c] / M[c][c]
            for k in range(c, n + 1):
                M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


def loo(rows, col, rule):
    errs = []
    for i in range(len(rows)):
        train = rows[:i] + rows[i + 1:]
        truth = rows[i][col]
        pred = rule(train, rows[i], col)
        if pred is None or pred <= 0:
            continue
        errs.append(abs(pred - truth) / truth * 100)
    errs.sort()
    n = len(errs)
    return (sum(errs) / n, errs[n // 2], max(errs), n)


def nearest(train, held, col):
    s, c = math.log(held[0]), math.log(held[1])
    best = min(train, key=lambda r: (math.log(r[0]) - s) ** 2
               + (math.log(r[1]) - c) ** 2)
    return best[col]


def loglinear(train, held, col):
    A = [[1.0, math.log(r[0]), math.log(r[1])] for r in train]
    y = [math.log(r[col]) for r in train]
    b = solve(A, y)
    if b is None:
        return None
    return math.exp(b[0] + b[1] * math.log(held[0]) + b[2] * math.log(held[1]))


print("Baseline leave-one-out error, same procedure as the fitted model")
print()
hdr = f"{'dataset / quantity':<28}{'B1 nearest':>12}{'B2 log-linear':>16}"
print(hdr)
print("-" * len(hdr))

for name, rows, cols in (("C1 (T4)", C1, {"throughput": 2, "p99 latency": 3,
                                          "cost per 1K": 4}),
                         ("L (RTX 3050)", L, {"throughput": 2,
                                              "p99 latency": 3})):
    for q, col in cols.items():
        m1 = loo(rows, col, nearest)
        m2 = loo(rows, col, loglinear)
        print(f"{name+' '+q:<28}{m1[0]:>11.1f}%{m2[0]:>15.1f}%")

print()
print("Per-quantity detail for the log-linear rule on C1 "
      "(mean / median / worst, %):")
for q, col in (("throughput", 2), ("p99 latency", 3), ("cost per 1K", 4)):
    m = loo(C1, col, loglinear)
    print(f"  {q:<14} {m[0]:6.1f} {m[1]:6.1f} {m[2]:6.1f}   (n={m[3]})")

print()
print("Per-quantity detail for the nearest-neighbour rule on C1:")
for q, col in (("throughput", 2), ("p99 latency", 3), ("cost per 1K", 4)):
    m = loo(C1, col, nearest)
    print(f"  {q:<14} {m[0]:6.1f} {m[1]:6.1f} {m[2]:6.1f}   (n={m[3]})")
