"""Computed figures of the paper: each function writes one TikZ file fig_*.tex.

Run  python make_figures.py  in this folder (numpy needed, about a minute).
The sample pictures use the random seed 20261225.
"""
import itertools
import math

import numpy as np

SQ2 = math.sqrt(2.0)
PHI = (1 + math.sqrt(5.0)) / 2


def categories():
    """name, TeX name, q0, a (weight of a vertex with no plaquette)."""
    def from_chars(chars):
        d = np.array(chars[0], float)
        delta, d2 = d.sum(), (d * d).sum()
        a = 1 + sum(((np.dot(c, c) / d2) ** -1) * (np.sum(c) / delta) ** 4 for c in chars[1:])
        return delta ** 2 / d2, a, d2

    s7 = [math.sin(j * math.pi / 7) for j in (1, 3, 5)]
    out = [
        ("fib", "Fibonacci") + from_chars([[1, PHI], [1, 1 - PHI]]),
        ("reps3", r"$\mathrm{Rep}(S_3)$") + from_chars([[1, 1, 2], [1, 1, -1], [1, -1, 0]]),
        ("psu", r"$PSU(2)_5$") + from_chars(psu_chars()),
        ("e6", r"$E_6/2$") + from_chars(e6_chars()),
        ("ising", "Ising") + from_chars([[1, 1, SQ2], [1, 1, -SQ2], [1, -1, 0]]),
    ]
    return out


def joint_characters(mats):
    rng = np.random.default_rng(1)
    mix = sum(rng.uniform(1, 2) * m for m in mats)
    _, vecs = np.linalg.eig(mix)
    chars = [(vecs[:, j] / vecs[0, j]).real for j in range(len(mats))]
    chars.sort(key=lambda c: -c.sum())
    return [list(c) for c in chars]


def psu_chars():
    spins = [0, 2, 4]
    mats = []
    for a in spins:
        m = np.zeros((3, 3))
        for j, b in enumerate(spins):
            for k, c in enumerate(spins):
                if abs(a - b) <= c <= min(a + b, 10 - a - b):
                    m[j, k] = 1
        mats.append(m)
    return joint_characters(mats)


def e6_chars():
    mats = [np.eye(3), np.array([[0, 1, 0], [1, 2, 1], [0, 1, 0]], float),
            np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], float)]
    return joint_characters(mats)


# ---------------------------------------------------------------- influences

def adjacent(p, q):
    return abs(p[0] - q[0]) + abs(p[1] - q[1]) == 1


def block_tables(m, n, q0, a):
    """log-weights of the m x n block for every condition on the surrounding ring."""
    inner = [(i, j) for i in range(m) for j in range(n)]
    ring = [(i, j) for i in range(-1, m + 1) for j in range(-1, n + 1) if (i, j) not in inner]

    def bits(k):
        return ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1).astype(np.float64)

    si, sr = bits(len(inner)), bits(len(ring))
    pairs = np.zeros(len(si))
    for p, q in itertools.combinations(range(len(inner)), 2):
        if adjacent(inner[p], inner[q]):
            pairs += si[:, p] * si[:, q]
    cross = np.zeros((len(sr), len(si)))
    for p, x in enumerate(inner):
        for q, y in enumerate(ring):
            if adjacent(x, y):
                cross += np.outer(sr[:, q], si[:, p])
    iso = np.zeros((len(sr), len(si)))
    for x in range(m + 1):
        for y in range(n + 1):
            e_in, e_out = np.ones(len(si)), np.ones(len(sr))
            for c in ((x - 1, y - 1), (x - 1, y), (x, y - 1), (x, y)):
                if c in inner:
                    e_in *= 1 - si[:, inner.index(c)]
                else:
                    e_out *= 1 - sr[:, ring.index(c)]
            iso += np.outer(e_out, e_in)
    base = math.log(q0) * (cross + pairs) + math.log(a) * iso
    return inner, ring, base, si.sum(axis=1)


def influences(tables, loglam):
    """for each ring plaquette the largest change of the expected number of occupied block plaquettes"""
    inner, ring, base, size = tables
    w = base + loglam * size
    w -= w.max(axis=1, keepdims=True)
    np.exp(w, out=w)
    w /= w.sum(axis=1, keepdims=True)
    total = w @ size
    eta = np.arange(len(total))
    out = []
    for k in range(len(ring)):
        low = eta[(eta >> k) & 1 == 0]
        out.append(float(np.max(total[low | (1 << k)] - total[low])))
    return out


# ---------------------------------------------------------------- drawing

def axes(x0, x1, y1, width, height, xlabel, ylabel, xticks, yticks):
    def pt(x, y):
        return ((x - x0) / (x1 - x0) * width, y / y1 * height)
    lines = [r"\draw[->] (0,0) -- (%.2f,0) node[right] {%s};" % (width + 0.25, xlabel),
             r"\draw[->] (0,0) -- (0,%.2f) node[above] {%s};" % (height + 0.25, ylabel)]
    for t in xticks:
        x, _ = pt(t, 0)
        lines.append(r"\draw (%.3f,0) -- (%.3f,-0.08) node[below] {\small $%g$};" % (x, x, t))
    for t in yticks:
        _, y = pt(x0, t)
        lines.append(r"\draw (0,%.3f) -- (-0.08,%.3f) node[left] {\small $%g$};" % (y, y, t))
    return pt, lines


def curve(pt, xs, ys, style):
    body = " -- ".join("(%.3f,%.3f)" % pt(x, y) for x, y in zip(xs, ys))
    return r"\draw[%s] %s;" % (style, body)


def write(name, lines, options="scale=1"):
    with open(name, "w", newline="\n") as f:
        f.write("\\begin{tikzpicture}[%s]\n" % options)
        f.write("\n".join(lines))
        f.write("\n\\end{tikzpicture}\n")


def fig_rows(cats):
    xs = np.arange(-7, 5.01, 0.1)
    styles = {"fib": "thick", "reps3": "thick,dashed", "psu": "thick,dotted", "e6": "thick,dashdotted",
              "ising": "thick,blue!70!black"}
    pt, lines = axes(-7, 5, 1.2, 9.0, 4.6, r"$\ln\lambda$", "single plaquette", range(-6, 5, 2),
                     [0.25, 0.5, 0.75, 1.0])
    lines.append(r"\draw[gray] (0,%.3f) -- (9,%.3f);" % (pt(0, 1)[1], pt(0, 1)[1]))
    summary = []
    for i, (key, name, q0, a, _) in enumerate(cats):
        tables = block_tables(1, 1, q0, a)
        ys = [sum(influences(tables, x)) for x in xs]
        lines.append(curve(pt, xs, ys, styles[key]))
        lines.append(r"\draw[%s] (9.6,%.2f) -- (10.3,%.2f) node[right,black] {\small %s};"
                     % (styles[key], 4.2 - 0.5 * i, 4.2 - 0.5 * i, name))
        summary.append((key, max(ys)))
    write("fig_rows.tex", lines)
    return summary


def fig_blocks(cats):
    q0, a = [(c[2], c[3]) for c in cats if c[0] == "ising"][0]
    xs = np.arange(-7, 5.01, 0.2)
    pt, lines = axes(-7, 5, 1.2, 9.0, 4.6, r"$\ln\lambda$", "influence per plaquette", range(-6, 5, 2),
                     [0.25, 0.5, 0.75, 1.0])
    lines.append(r"\draw[gray] (0,%.3f) -- (9,%.3f);" % (pt(0, 1)[1], pt(0, 1)[1]))
    summary = []
    for i, ((m, n), style) in enumerate(zip([(1, 1), (2, 2), (2, 3)], ["thick,dashed", "thick", "thick,dotted"])):
        tables = block_tables(m, n, q0, a)
        ys = [sum(influences(tables, x)) / (m * n) for x in xs]
        lines.append(curve(pt, xs, ys, style))
        lines.append(r"\draw[%s] (9.6,%.2f) -- (10.3,%.2f) node[right] {\small block $%d\times %d$};"
                     % (style, 3.6 - 0.5 * i, 3.6 - 0.5 * i, m, n))
        summary.append(((m, n), max(ys) * m * n))
    write("fig_blocks.tex", lines)
    return summary


def fig_ring(cats):
    q0, a = [(c[2], c[3]) for c in cats if c[0] == "ising"][0]
    tables = block_tables(2, 2, q0, a)
    values = influences(tables, -1.76)
    inner, ring = tables[0], tables[1]
    lines = []
    for (i, j), v in zip(ring, values):
        lines.append(r"\fill[blue!%d] (%d,%d) rectangle ++(1,1);" % (int(round(v * 120)), i, j))
        lines.append(r"\node at (%.1f,%.1f) {\small %.3f};" % (i + 0.5, j + 0.5, v))
    for i, j in inner:
        lines.append(r"\fill[black!25] (%d,%d) rectangle ++(1,1);" % (i, j))
    lines.append(r"\draw (-1,-1) grid (3,3);")
    lines.append(r"\draw[very thick] (0,0) rectangle (2,2);")
    lines.append(r"\node[fill=black!25,inner sep=1.5pt] at (1,1) {$V$};")
    write("fig_ring.tex", lines, "scale=1.15")
    return sum(values)


def fig_q0(cats):
    data = [("$\\mathrm{Vec}_{\\mathbb Z_2}$", 2.0), ("Fib.", cats[0][2]), ("$E_6/2$", cats[3][2]),
            ("$\\mathrm{Rep}S_3$", cats[1][2]), ("$PSU(2)_5$", cats[2][2]), ("Ising", cats[4][2]),
            ("$\\mathrm{Vec}_{\\mathbb Z_3}$", 3.0)]
    lines = [r"\draw[->] (0,0) -- (11.6,0);", r"\draw[->] (0,0) -- (0,4.6) node[above] {$q_0$};"]
    for t in range(1, 7):
        lines.append(r"\draw (0,%.2f) -- (-0.08,%.2f) node[left] {\small %d};" % (0.7 * t, 0.7 * t, t))
    for k, (name, q) in enumerate(data):
        x = 0.35 + 1.5 * k
        lines.append(r"\fill[black!30] (%.2f,0) rectangle (%.2f,%.3f);" % (x, x + 0.8, 0.7 * q))
        lines.append(r"\node[above] at (%.2f,%.3f) {\small %.3f};" % (x + 0.4, 0.7 * q, q))
        lines.append(r"\node[below] at (%.2f,0) {\small %s};" % (x + 0.4, name))
    crit = 3 + 2 * SQ2
    lines.append(r"\draw[dashed] (0,%.3f) -- (11.4,%.3f) node[above left] {\small $3+2\sqrt2$};"
                 % (0.7 * crit, 0.7 * crit))
    write("fig_q0.tex", lines)


def sample(q0, a, d2, beta, size, sweeps, rng):
    lam = math.expm1(beta) / d2 / q0 ** 4
    t = np.zeros((size, size), int)
    for _ in range(sweeps):
        u = rng.random((size, size))
        for i in range(size):
            for j in range(size):
                im, ip, jm, jp = (i - 1) % size, (i + 1) % size, (j - 1) % size, (j + 1) % size
                n = t[im, j] + t[ip, j] + t[i, jm] + t[i, jp]
                lonely = 0
                for x, y in ((im, jm), (im, jp), (ip, jm), (ip, jp)):
                    if t[x, y] + t[x, j] + t[i, y] == 0:
                        lonely += 1
                odds = lam * q0 ** n * a ** (-lonely)
                t[i, j] = 1 if u[i, j] < odds / (1 + odds) else 0
    return t


def fig_samples(cats):
    q0, a, d2 = cats[0][2], cats[0][3], cats[0][4]
    rng = np.random.default_rng(20261225)
    size, betas = 30, (1.5, 2.65, 3.8)
    lines, density = [], []
    for k, beta in enumerate(betas):
        t = sample(q0, a, d2, beta, size, 300, rng)
        dx = k * 5.2
        for i in range(size):
            for j in range(size):
                if t[i, j]:
                    lines.append(r"\fill[black!55] (%.3f,%.3f) rectangle ++(0.152,0.152);"
                                 % (dx + 0.15 * i, 0.15 * j))
        lines.append(r"\draw (%.2f,0) rectangle ++(4.5,4.5);" % dx)
        lines.append(r"\node[below] at (%.2f,0) {$\beta=%g$};" % (dx + 2.25, beta))
        density.append(float(t.mean()))
    write("fig_samples.tex", lines)
    return density


if __name__ == "__main__":
    cats = categories()
    for key, name, q0, a, d2 in cats:
        print(f"{key:6s} q0={q0:.6f} a-1={a - 1:.6g} D2={d2:.6f}")
    print("largest single-plaquette influence sums:", fig_rows(cats))
    print("largest block influence sums:", fig_blocks(cats))
    print("ring sum at ln lambda = -1.76:", fig_ring(cats))
    fig_q0(cats)
    print("sample densities:", fig_samples(cats))
