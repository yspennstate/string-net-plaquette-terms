"""Constants and row sums of the single-plaquette criterion in the paper (the table of section 7).

Each category is given by its fusion matrices; characters are the joint eigenvectors.
w(u, k) - 1 = sum over characters chi != d of (f_chi / D^2)^u (chi(R) / Delta)^k.
"""
import math
import numpy as np


def fusion_fib():
    n = np.zeros((2, 2, 2))
    n[0] = np.eye(2)
    n[1] = [[0, 1], [1, 1]]
    return "Fibonacci", n


def fusion_reps3():
    n = np.zeros((3, 3, 3))
    n[0] = np.eye(3)
    n[1] = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]
    n[2] = [[0, 0, 1], [0, 0, 1], [1, 1, 1]]
    return "Rep(S3)", n


def fusion_su2_even(level):
    spins = list(range(0, level + 1, 2))  # twice the spin
    size = len(spins)
    n = np.zeros((size, size, size))
    for i, a in enumerate(spins):
        for j, b in enumerate(spins):
            for m, c in enumerate(spins):
                if abs(a - b) <= c <= min(a + b, 2 * level - a - b) and (a + b + c) % 2 == 0:
                    n[i, j, m] = 1
    return f"PSU(2)_{level}", n


def characters(n):
    rng = np.random.default_rng(1)
    mix = sum(rng.uniform(1, 2) * n[i] for i in range(len(n)))
    _, vecs = np.linalg.eig(mix)
    chars = []
    for j in range(len(n)):
        v = vecs[:, j]
        chi = v / v[0]
        for i in range(len(n)):
            assert np.allclose(n[i] @ chi, chi[i] * chi), "not a joint eigenvector"
        chars.append(chi.real)
    chars.sort(key=lambda c: -c.sum())
    return chars


def run(name, n):
    chars = characters(n)
    d = chars[0]
    Delta, D2 = d.sum(), (d * d).sum()
    q0 = Delta * Delta / D2
    others = [((c * c).sum() / D2, c.sum() / Delta) for c in chars[1:]]

    def excess(u, k):
        return sum(f ** u * r ** k for f, r in others)

    a_minus_1 = excess(-1, 4)
    ln_a = math.log1p(a_minus_1)

    def eta(k):
        # u >= -1 for clusters with plaquettes and f <= 1, so u = -1 is the largest term
        return math.log1p(excess(-1, k))

    def pair(dx, dy):
        k1 = 2 * (max(2, abs(dx) + 1) + max(2, abs(dy) + 1))  # clusters that contain p or q
        k2 = 2 * (max(2, abs(dx)) + max(2, abs(dy)))          # clusters joining their corners only
        return (eta(k1) + 4 * eta(k2)) / 4

    cut = 40
    tail = sum(pair(x, y) for x in range(-cut, cut + 1) for y in range(-cut, cut + 1) if (x, y) != (0, 0))
    row = 4 * math.tanh((math.log(q0) + 2 * ln_a) / 4) + 4 * math.tanh(ln_a / 4) + tail
    print(f"{name:10s} q0={q0:.6f} D2={D2:.6f} a-1={a_minus_1:.6g} clusters={tail:.3g} rowsum={row:.6f}")


def fusion_e6():
    n = np.zeros((3, 3, 3))  # 1, x, y with x x = 1 + 2x + y, x y = x, y y = 1
    n[0] = np.eye(3)
    n[1] = [[0, 1, 0], [1, 2, 1], [0, 1, 0]]
    n[2] = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    return "E6/2", n


for name, n in (fusion_fib(), fusion_reps3(), fusion_su2_even(5), fusion_e6()):
    run(name, n)
