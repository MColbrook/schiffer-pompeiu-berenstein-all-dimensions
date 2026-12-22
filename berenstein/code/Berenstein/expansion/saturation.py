"""Bivariate majorants of the retained surface moments."""

import sys
import numpy as np
from flint import arb as A, ctx

if not __debug__:
    raise RuntimeError("Assertions required")
ctx.prec = 160


def powers(x, n):
    a = np.ones(n)
    for i in range(1, n):
        a[i] = a[i - 1] * x
    return a


def grow(v):
    return (v + 1e-280) * (1 + 2.0**-30)


def scalar(Q, V, K):
    q, r = A(".004"), A(".064")
    D = A("1.815")
    assert Q < A("2.5")
    assert V**2 * A(".57") / A(".43") < Q * Q
    assert A(".284") ** 2 * A(".43") * A(".57") > A(".14") ** 2
    g = A("4.315") + 32 * q / (1 - 8 * q)
    assert g < A("4.45")
    assert 2 / (1 - q * g / 2) < A("2.02")
    assert A("3.5") / (1 - q * g / 2) < 4
    # The two scalar perturbations of V''=V'-V.
    h = (4 * r * (1 + r) + 2 * q + q * q) / (2 - q * g) ** 2
    t = q * (1 + g) / (2 - q * g)
    a = q / (2 - q * g)
    assert 1 + h + t < A("1.15")
    assert a < A(".005") and h + t + 1 < A("1.15")
    assert 1 + (2 * r + q) / (2 - q * g) < A("1.08")
    # A zero in each three consecutive unperturbed Green factors.
    theta = A(".71")
    R = 1 + theta * (2 * r + A("3.25") * q) / (1 - q * g / 2)
    assert (R + R**2) / (1 + R + R**2) < theta
    assert (2 + A("1.225")) / (2 + A("3.25")) < theta
    assert (A(".284") / Q + A(".5") / Q**2) / (1 - 2 * r) + 2 * theta / (1 - q * g / 2) < A("1.85")
    assert A("5.5") * theta / (1 - q * g / 2) < 4
    assert A("1.05") * (A("1.54") / A(".9")).sqrt() < A("1.4")
    assert A("1.4") * A("1.08") / D**2 < A(".5")
    # Transfer to actual unit data at j<=800*p/30000.
    assert 1 - A(1600) / A(30000) / A(".92") > A(".9")
    assert (2 + A(3200) / 30000) / 2 < A("1.08")
    assert 1 + A(1600) / 60000 < A("1.05")
    # Above the scalar cutoff: m=800*v, rho=1/(30000*v).
    z = Q / A("2.5") * (A(2004) / 30000).exp()
    assert z < 1 and z * (1 + A(1) / 800) ** 10 < 1
    assert A("1.15") * A("5.7") / (1 - A(".005") * A("5.7")) < 7
    tail = 20 * A(7).exp() * z**800 / (1 - z * (1 + A(1) / 800) ** 10)
    z = Q / A("2.5")
    m = 800 - 2 * K
    assert m >= 600 and z * (1 + A(1) / m) ** 11 < 1
    tail += 2 * A(24).exp() * z**m * (m + 1) / (1 - z * (1 + A(1) / m) ** 11)
    return tail


def estimate(h, scale="1.66", V="1.44", target=True):
    assert np.all(np.isfinite(h)) and np.all(h >= 0)
    assert np.all((h == 0) | (h > 1e-180))
    K = len(h) - 1
    assert 20 <= K <= 88
    tail = scalar(A(scale), A(V), K)
    p = 30000
    Q = float(scale) + 1e-9
    width = 801
    T = K + 1
    n = T + 1
    H = np.zeros((n, width))
    assert h.shape[1] < width
    # True nonzero entries have degree <=3*k+2.
    xp = powers(Q, width)
    ep = powers(2048 / p, n)
    for i, row in enumerate(h):
        lim = 3 * i + 3
        assert np.all(row[lim:] == 0)
        H[i, :lim] = grow(row[:lim] * ep[i] * xp[:lim])
    H[K, 2] += 20 * powers(1000 / p, n)[K]
    H[T, :3] += 20 * powers(1000 / p, n)[K + 1]
    H = grow(H)

    def mul(a, b):
        return np.convolve(a, b)[:width]

    def prod(a, b):
        c = np.zeros_like(H)
        for l in range(n):
            for i in range(l + 1):
                c[l] += mul(a[i], b[l - i])
        acc = np.zeros(width)
        for i in range(1, n):
            acc += b[n - i]
            c[T] += mul(a[i], acc)
        return grow(c)

    def geo(vec):
        assert 0 <= vec[0] < 0.01
        z = np.zeros(width)
        z[0] = grow(1 / (1 - vec[0]))
        for i in range(1, width):
            z[i] = grow((vec[1 : i + 1] @ z[:i][::-1]) / (1 - vec[0]))
        return z

    def inv(a):
        x = np.zeros_like(H)
        x[0] = geo(a[0])
        for r in range(1, T):
            rhs = grow(sum(mul(a[l], x[r - l]) for l in range(1, r + 1)))
            x[r] = grow(mul(x[0], rhs))
        acc = np.zeros(width)
        for l in range(1, n):
            acc += x[T - l]
            x[T] += mul(a[l], acc)
        x[T] = grow(mul(grow(x[T]), geo(grow(a.sum(axis=0)))))
        return x

    def exponential(v):
        assert 0 <= v[0] < 0.01
        x = np.zeros(width)
        x[0] = grow(1 / (1 - v[0]))
        u = v * np.arange(width)
        for i in range(1, width):
            x[i] = grow((u[1 : i + 1] @ x[:i][::-1]) / i)
        return x

    def exp(a):
        x = np.zeros_like(H)
        x[0] = exponential(a[0])
        for r in range(1, T):
            x[r] = grow(sum(l * mul(a[l], x[r - l]) for l in range(1, r + 1)) / r)
        acc = np.zeros(width)
        for l in range(1, n):
            acc += x[T - l]
            x[T] += mul(a[l], acc)
        x[T] = grow(mul(grow(x[T]), exponential(grow(a[1:].sum(axis=0)))))
        return x

    def step(a):
        x = np.zeros_like(H)
        x[1:] = a[:-1] / p
        x[T] += a[T] / p
        return grow(x)

    C = H.copy()
    C[:, 0] += powers(8.0 / p, n) * 5
    G = inv(step(C * 0.5))
    dH = np.zeros_like(H)
    dH[:, :-1] = H[:, 1:] * np.arange(1, width) / Q
    y = step(prod(grow(dH), G))
    y = prod(y, y)
    for l in range(n):
        y[l] = mul(y[l], [1, 0.2840001 * Q, Q**2])
    B = inv(grow(y))
    M = prod(B, exp(grow(1.15 * prod(H, inv(grow(0.005 * H))))))
    assert np.all(np.isfinite(M)) and np.all(M >= 0)
    U = A(0)
    for m in range(width):
        loc = A(0)
        z = A("1.85") * m * m + 4 * m
        cap = A(".004") if m < 16 else A(".064") / m
        for k in range(T + 1):
            t = T - k
            rho = cap if m == 0 else min(cap, A(t) / z)
            rho = max(A(1) / p, rho)
            loc += A(float(M[k, m])) * (z * rho).exp() / (p * rho) ** t
        U += loc
    bound = A(".5") * U + tail
    print("Remaining norm divided by tau^2", bound.str(8), flush=True)
    print("After multiplication by 30000^4", (bound * p**4).str(8), flush=True)
    print("After multiplication by 30000^10", (bound * p**10).str(8), flush=True)
    if target:
        assert bound * p**4 < A("1e-37")
    return bound


def check(h):
    assert len(h) == 77
    for scale, V, cap in [
        ("1.66", "1.44", "1.1e-62"),
        ("1.7271", "1.5", "7e-61"),
        ("1.7961", "1.56", "4.9e-59"),
    ]:
        print("Weight", V, "Q =", scale, flush=True)
        assert estimate(h, scale, V) < A(cap)


if __name__ == "__main__":
    check(np.load(sys.argv[1], allow_pickle=False))
