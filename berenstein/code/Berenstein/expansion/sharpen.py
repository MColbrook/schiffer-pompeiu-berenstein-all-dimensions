"""Upper bounds for the coefficients of the reference polynomial at orders 44 and 76."""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
from math import comb
from pathlib import Path

sys_path = str(Path(__file__).resolve().parent)
import sys

sys.path.insert(0, sys_path)
from four import bounds
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions required")
np.seterr(over="raise", invalid="raise", divide="raise")
K = int(sys.argv[1]) if len(sys.argv) > 1 else 76
assert 20 <= K <= 88 and np.finfo(np.float64).eps == 2.0**-52
N = 5 * K + 8
L = 32
t = 16
sig = 2.0**-11
b = 0.3840001
d = 1.8150001
s = d / 2
spowers = [1.0]
for _ in range(2 * K):
    spowers.append(spowers[-1] * s)


def up(x):
    # A nonnegative evaluation with at most 100000 rounding factors
    # between successive upper roundings.
    return (x + 1e-280) * (1 + 2.0**-30)


C = up(np.array([4.315] + [4 * 8.0**j for j in range(1, K + 1)]) * sig ** np.arange(K + 1))
Z = 2 * K + 1
Pas = np.zeros((Z, Z))
for j in range(Z):
    for i in range(j + 1):
        Pas[i, j] = comb(j, i) * float(L) ** (i - j)
Pas = up(Pas)
Dif = np.triu(Pas, 1)
green = np.zeros((Z, Z))
for i in range(1, Z):
    for j in range(i + 1, Z):
        green[i, j] = (
            comb(j, i - 1) * float(L) ** (i - 1 - j) * (1.732051 if (j - i) % 2 == 0 else 1)
        )
green = up(green)
R = np.zeros((K + 1, Z, Z))
cc = np.zeros((Z, Z))
R[0, 0, 0] = cc[0, 0] = 1
val = up(float(L) ** (-np.arange(Z, dtype=float)))
for k in range(1, K + 1):
    r = R[k]
    y = R[k - 1, 0].copy()
    y[1:] += L * R[k - 1, 0, :-1]
    y[0] += C[k - 1] / 2
    if k > 1:
        y += Pas @ (C[: k - 1] @ R[k - 1 : 0 : -1, 0])
    y = up(sig * y)
    for i in range(2 * k, 0, -1):
        r[0, i] = up(
            L * (y[i - 1] + green[i, i + 1 : 2 * k + 1] @ r[0, i + 1 : 2 * k + 1]) / (1.7320508 * i)
        )
    r[0, 0] = up(1.1547006 * (r[0, 1:] @ val[1:]))
    for m in range(1, 2 * k + 1):
        y = cc[m - 1].copy()
        y[1:] += L * cc[m - 1, :-1]
        r[m] = up((t / m) * ((Dif @ r[m - 1]) + sig * 0.5 * y))
        r[m, 2 * k - m + 1 :] = 0
    cc = up(r + sig * (16 * cc + np.vstack((np.zeros(Z), t * cc[:-1]))))
    cc[2 * k + 1 :] = 0
j = np.arange(N, dtype=float)


def Euler(Y):
    v = j[:, None] * Y
    v[2:] += d * Y[:-2]
    return v


def right_P(Y):
    v = Y * (0.0)
    v[:, :-1] = d * Y[:, 1:]
    v[:, 1:] += j[None, 1:] * Y[:, :-1]
    return v


T = np.zeros((K + 1, N, N))
T[0] = np.eye(N)
U = [T[0]]
for k in range(1, K + 1):
    V = [np.zeros_like(T[0])]
    for l in range(1, 2 * k + 1):
        Y = np.zeros_like(T[0])
        if l < len(U):
            Y += 2 * Euler(U[l]) + (l - 1) * U[l]
        if l >= 2:
            Y += right_P(right_P(U[l - 2])) / l
        if l <= len(U):
            q = right_P(U[l - 1])
            Y += (b / l) * (Euler(q) + (l - 1) * q)
        V.append(up(sig * Y))
    U = V
    T[k] = up(sum(V))
del U, V
h, inv, slope, Area, expo = np.zeros((5, K + 1, N))
h[0, 2] = s
inv[0, 0] = 0.5
Area[0, 0] = expo[0, 0] = 1
h[1, :5] = up(sig * np.array([s, 2 * b * s, 8, 4 * b * s * s, 4.75 * s * s]))
Y, V, Yn, Vn, Tail2, Pure = np.zeros((6, K + 1, Z, N))
E2 = np.zeros_like(h)
E3 = np.zeros_like(h)


def prod(a, b):
    return np.convolve(a, b)[:N]


def make(k, lim=False):
    if k:
        g = sum(prod(h[l], inv[k - 1 - l]) + C[l] * inv[k - 1 - l] for l in range(k))
        inv[k] = up(sig * 0.5 * g)
        expo[k] = up(sum(l * prod(h[l], expo[k - l]) for l in range(1, k + 1)) / k)
    slope[k] = up(sum(prod(inv[l], np.r_[j[1:] * h[k - l, 1:], 0]) for l in range(k + 1)))
    if k >= 2:
        g = sum(prod(slope[l], slope[k - 2 - l]) for l in range(k - 1))
        area = sig**2 * 4 * prod(g, [1, b, 1])
        Area[k] = up(0.5 * (area + sum(prod(Area[l], Area[k - l]) for l in range(1, k))))
    # Split the two pure powers a=h-S and the residual (a-degree>2).
    # The E2 and E3 arrays majorize the degree >=2,>=3 parts of exp(a).
    if k >= 2:
        E2[k] = up(sum(l * prod(h[l], expo[k - l]) for l in range(1, k)) / k)
    if k >= 3:
        E3[k] = up(sum(l * prod(h[l], E2[k - l]) for l in range(1, k)) / k)
    Pow[0, k] = Area[k]
    for a in (1, 2):
        Pow[a, k] = up(sum((prod(h[l], Pow[a - 1, k - l]) for l in range(1, k + 1)), np.zeros(N)))
    Yn[k, 0] = up(sum(prod(Area[l], E3[k - l]) for l in range(k + 1)))
    last = 0 if lim else 2 * (K - k)
    for m in range(last + 1):
        if m:
            Yn[k, m] = up(
                (
                    prod(h[0, :3], Yn[k, m - 1])
                    + sum(prod(h[l, : 3 * l + 3], Tail2[k - l, m - 1]) for l in range(1, k + 1))
                )
                / t
            )
        pure = np.zeros(N)
        for a in range(3):
            vec = np.zeros(N)
            for v in range(min(a, m) + 1):
                u = 2 * (m - v)
                vec[u:] += (
                    comb(m, v) * spowers[m - v] / factorial(a - v) / t**m * Pow[a, k, : N - u]
                )
            pure += vec
            if a == 2:
                Tail2[k, m] = up(Yn[k, m] + vec)
        Pure[k, m] = up(pure)
        Y[k, m] = up(Yn[k, m] + pure)
    Vn[k, : last + 1] = up(
        Yn[k, : last + 1]
        + sum((Yn if l <= amount else Y)[k - l, : last + 1] @ T[l].T for l in range(1, k + 1))
    )
    V[k, : last + 1] = up(
        Vn[k, : last + 1]
        + Pure[k, : last + 1]
        + sum(Pure[k - l, : last + 1] @ T[l].T for l in range(1, min(k, amount) + 1))
    )


def positive_powers(z, n):
    v = np.ones(n)
    for i in range(1, n):
        v[i] = v[i - 1] * z
    return v


def pure(U, cols, m, positive):
    from math import factorial
    from flint import fmpq, fmpq_poly

    def square_root(f):
        g = [fmpq(1 if f[0] == 1 else 2)]
        for i in range(1, U + 1):
            g.append((f[i] - sum(g[l] * g[i - l] for l in range(1, i))) / (2 * g[0]))
        return fmpq_poly(g)

    X = fmpq_poly([0, 1])
    rc = square_root(
        2 * (1 + X) * (1 + 3 * X) + 2 * square_root(fmpq_poly([1, 2, 4, 12, 9])).truncate(U + 1)
    )
    C = np.array([float(int(rc[i + 1].p) / int(rc[i + 1].q) / 2) for i in range(U)])
    if positive:
        C = -np.abs(C)
    n = cols + 4 * U + 2
    us = 3 * U + m + 3
    p = U + 1
    H = np.zeros((us + 1, us + 2 * n, p, p))
    q = H[0]
    ix = np.arange(-us, 2 * n)
    norm = np.array([0, 1, 1, 0, -1, -1], float)
    q[:, 0, 0] = norm[ix % 6]

    def get(t):
        return norm[t % 6] * (t > 0)

    pos = get(ix[:, None] - ix[None, :]) * (ix[None, :] > 0)
    neg = get(ix[None, :] - ix[:, None]) * (ix[None, :] <= 0)
    green = pos + neg
    if positive:
        green = np.abs(green)
        q[:, 0, 0] = np.abs(q[:, 0, 0])
    half = 0.5 if positive else -0.5
    for a in range(1, p):
        W = (np.abs(ix[:, None] - 1) if positive else ix[:, None] - 1) * q[:, a - 1]
        z = q[:, a - 1 :: -1]
        L = np.roll(z, 1, axis=0) + np.roll(z, -1, axis=0)
        W -= (L * C[None, :a, None]).sum(axis=1)
        W[:, 1:] += half * L[:, 0, :-1]
        q[:, a] = green @ W
    for r in range(1, us + 1):
        W = np.zeros_like(q)
        base = np.roll(H[r - 1], 1, axis=0)
        g = H[r - 1] * (np.abs(2 - ix - r) if positive else 2 - ix - r)[:, None, None]
        if r > 1:
            g += np.roll(H[r - 2], 1, axis=0)
        for a in range(1, p):
            W[:, a] = g[:, a - 1] / 2 - (W[:, a - 1 :: -1] * C[None, :a, None]).sum(axis=1)
            W[:, a, 1:] += half * W[:, a - 1, :-1]
        H[r] = (base + W) / r
    H = H[:, us::2]
    mu = np.zeros((2 * U + 1, p, p, n))
    mu[0, 0, 0] = 1
    i = np.arange(n)
    for l in range(1, 2 * U + 1):
        for a in range((l + 1) // 2, p):
            mu[l, a] = (1 if positive else -1) * (2 * i + l - 1) * mu[l, a - 1]
            mu[l, a, 1:] += (i + l - 1) * mu[l - 1, a - 1, :-1]
            if l >= 2:
                mu[l, a] += (l - 1) * mu[l - 2, a - 1]
    for l in range(1, 2 * U + 1):
        mu[l] *= np.array([comb(t + l, l) for t in range(n)], float)
    L = np.zeros((p, n, cols))
    for a in range(p):
        rmax = 3 * a
        F = np.zeros((6 * a + 1, p, cols, 3 * a + 1))
        for sft in range(-2 * a, 4 * a + 1):
            mn = max(0, -sft)
            rows = slice(mn + sft, cols + sft)
            y = F[sft + 2 * a, :, mn:]
            for l in range(abs(sft) % 2, 2 * a + 1, 2):
                v = (sft + l) // 2
                if v < 0:
                    continue
                for h0 in range((l + 1) // 2, a + 1):
                    out = mu[l, h0, :, rows]
                    h1 = a - h0
                    gain = comb(m + v, m) / (2**v)
                    w = H[m + v, rows, h1, : h1 + 1] * gain
                    y[:, :, v : v + h1 + 1] += out[:, :, None] * w[None, :, :]
        for sft in range(4 * a, -2 * a - 1, -1):
            mn = max(0, -sft)
            y = F[sft + 2 * a]
            for l in range(1, (sft + 2 * a) // 2 + 1):
                y[:, :, l:] += F[sft - 2 * l + 2 * a, :, :, :-l] / (2**l * factorial(l))
            g = (
                np.abs(y)
                * positive_powers(b, p)[:, None, None]
                * positive_powers(d, 3 * a + 1)[None, None, :]
            ).sum(axis=(0, 2))
            L[a, np.arange(mn + sft, cols + sft), np.arange(mn, cols)] = g[mn:] * sig**a
    return L


def resid(k):
    make(k, True)
    r = R[1 : k + 1].reshape((-1, Z)).T
    v = V[k - 1 :: -1].copy()
    for i in range(1, min(k, amount) + 1):
        n = k - i
        m = 2 * i + 1
        v[i - 1] = Vn[n]
        for l in range(amount + 1 - i, min(amount, n) + 1):
            v[i - 1, :m] += Pure[n - l, :m] @ T[l].T
    a = up(r @ v.reshape((-1, N)))
    y = np.zeros(N)
    for q in range(2 * k, -1, -1):
        u = y * j
        u[2:] += d * y[:-2]
        y = up(a[q] + (2 / L) * u)
    out = up((Vn[k, 0] + y) * 1.1547006)
    for i in range(min(k, amount) + 1):
        for a in range(count + 1):
            out[: lin[a].shape[1]] += lin[a][i] @ Pow[a, k - i, : lin[a].shape[2]]
    return up(out)


def mass(k):
    assert np.all(np.isfinite(h[k]))
    top = 3 * k + 3
    if k % 10 and k < K - 1:
        return
    print(
        k,
        *[
            round(np.polynomial.polynomial.polyval(x, h[k, :top]) ** (1 / k) / sig, 4)
            for x in (1.6, 1.785, 2.05, 2.5)
        ],
        flush=True,
    )


amount = 6
from math import factorial

count = 2
Pow = np.zeros((count + 1, K + 1, N))
cols = 3 * K + 2 * count + 3
lin = [
    up(pure(amount, cols, m, False) + 2.0**-30 * pure(amount, cols, m, True))
    for m in range(count + 1)
]
hh = [
    [1, 1, 9, 2, 4, 0],
    [8, 13, 88, 42, 104, 33, 32, 0, 1],
    [55, 137, 917, 794, 2096, 1235, 1592, 548, 488, 1, 1, 0],
    [493, 1623, 12221, 15888, 41267, 50530, 56742, 32220, 32185, 10038, 5967, 30, 24, 0, 1],
]
assert bounds() == hh
make(0)
make(1)
for i in range(2, 5):
    h[i, : len(hh[i - 1])] = np.array(hh[i - 1]) * sig**i
    make(i)
for k in range(5, K + 1):
    if k > 5:
        f = resid(k)
        for m in range(2, 3 * k, 3):
            den = d if m == 2 else (2 * (2 * m - 1) * (m - 2) - (m + 1) * d) / 3
            h[k - 1, m] = up(f[m] / sig / (den if m != 2 else 1.815))
        make(k - 1)
    mass(k - 1)
    g = resid(k)
    h[k, : 3 * k + 2] = g[: 3 * k + 2]
    h[k, 2::3] = 0
    make(k)
mass(K)

assert np.all(np.isfinite(h)) and np.all(h >= 0)


def shape():
    from flint import arb as A, ctx

    ctx.prec = 160
    outputs = []
    for d0 in ("2.5", "2.04"):
        weight = A(d0)
        for order in range(3):
            vals = [
                sum(A(float(c)) * weight**j * j**order for j, c in enumerate(row))
                * (A(2048) / 30000) ** k
                for k, row in enumerate(h)
            ]
            outputs.append(sum(vals[1:]))
    print("Positive graph sums", [t.str(5) for t in outputs], flush=True)
    assert outputs[0] < A(".014") and outputs[1] < A(".06")


shape()
if "--save" in sys.argv:
    p = Path(__file__).resolve().with_name("height" + str(K) + ".npy")
    np.save(p, h, allow_pickle=False)
if K == 76:
    from shape import verify, masses

    verify(h)
    masses(h)
    masses(h, True)
    from saturation import check

    check(h)
