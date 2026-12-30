"""Block version of the Dobrushin criterion for the plaquette measure.

Weight: lam^|T| q0^(adjacent pairs) a^(vertices with no plaquette of T around them).
This weight is log-supermodular, so for two boundary conditions differing at one plaquette the expected number of
block plaquettes where a monotone coupling disagrees is the sum of the differences of the occupation probabilities.
Uniqueness holds if  sum over outside plaquettes of the largest such number  <  size of the block.
(Cluster weights of clusters with plaquettes are left out here; they are bounded separately.)

Usage:  python check_blocks.py ROWS COLUMNS STEP
The value used in the paper is  python check_blocks.py 2 2 0.005  (about two minutes).
"""
import itertools
import math
import sys

import numpy as np


def bits(n):
    return ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.float64)


def block_sum(m, n, q0, a, grid):
    inner = [(i, j) for i in range(m) for j in range(n)]
    ring = [(i, j) for i in range(-1, m + 1) for j in range(-1, n + 1) if (i, j) not in inner]
    si, sr = bits(len(inner)), bits(len(ring))
    idx_i = {p: k for k, p in enumerate(inner)}
    idx_r = {p: k for k, p in enumerate(ring)}

    def adjacent(p, q):
        return abs(p[0] - q[0]) + abs(p[1] - q[1]) == 1

    pairs = np.zeros(len(si))
    for p, q in itertools.combinations(inner, 2):
        if adjacent(p, q):
            pairs += si[:, idx_i[p]] * si[:, idx_i[q]]
    cross = np.zeros((len(sr), len(si)))
    for p in inner:
        for q in ring:
            if adjacent(p, q):
                cross += np.outer(sr[:, idx_r[q]], si[:, idx_i[p]])
    iso = np.zeros((len(sr), len(si)))
    for x in range(m + 1):
        for y in range(n + 1):
            empty_in = np.ones(len(si))
            empty_out = np.ones(len(sr))
            for p in ((x - 1, y - 1), (x - 1, y), (x, y - 1), (x, y)):
                if p in idx_i:
                    empty_in *= 1 - si[:, idx_i[p]]
                else:
                    empty_out *= 1 - sr[:, idx_r[p]]
            iso += np.outer(empty_out, empty_in)
    base = math.log(q0) * (cross + pairs) + math.log(a) * iso
    size = si.sum(axis=1)

    worst = (0.0, None)
    for loglam in grid:
        w = base + loglam * size
        w -= w.max(axis=1, keepdims=True)
        np.exp(w, out=w)
        w /= w.sum(axis=1, keepdims=True)
        total = w @ size  # expected number of occupied block plaquettes, per boundary condition
        s = 0.0
        eta = np.arange(len(sr))
        for k in range(len(ring)):
            low = eta[(eta >> k) & 1 == 0]
            s += float(np.max(total[low | (1 << k)] - total[low]))
        if s > worst[0]:
            worst = (s, loglam)
    return worst, len(inner)


if __name__ == "__main__":
    q0 = (2 + math.sqrt(2)) ** 2 / 4  # Ising category
    a = 1 + ((2 - math.sqrt(2)) / (2 + math.sqrt(2))) ** 4
    m, n = int(sys.argv[1]), int(sys.argv[2])
    step = float(sys.argv[3])
    grid = np.arange(-10, 8 + step / 2, step)
    (s, at), size = block_sum(m, n, q0, a, grid)
    print(f"q0={q0:.6f} a-1={a - 1:.3e} block {m}x{n}: influence sum {s:.4f}, needs < {size}; worst at ln lam={at:.2f}")
