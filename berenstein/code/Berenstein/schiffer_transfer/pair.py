"""Finite surface problem. Each pass is checked afresh with Arb and integer windows."""

import argparse
import csv
from math import isqrt

import windows
from angular import _even, _odd, diagonal, remote
from verify_transfer import HERE, B, prim

if not __debug__:
    raise RuntimeError("Assertions required")


def sources(n, N, C, R):
    # For the square only we can bound the radial coefficient itself.
    s = 2 - n % 2
    P = N // s
    a, b = 0, 1 << 166
    U = [(0, 1)]
    for i in range(2, 2 * N + 1):
        a, b = b, ((n + 2 * i - 4) * C * b >> 181) - a
        assert abs(b) < 2**169
        if i % (2 * s) == 0:
            if i == N:
                U.append((0, 1))
            else:
                z = abs(a - ((i - 1) * C * b >> 181)) - 2**44
                assert z > 0
                U.append((abs(b) + 2**41, z))
    X = XU = Z = ZU = top = B(0)
    count = 0
    for j, x, y in (_odd if n % 2 else _even)(n, N):
        assert x > 0 and y > 0 and 0 <= j <= P
        e = (B(j) / P).exp()
        h = (x * y).sqrt()
        X += e * x
        Z += e * h
        top = top.max(h / e)
        if 2 * j == P:
            beta = x
            assert x.overlaps(y)
        else:
            num, den = U[j]
            cost = (n - 1) / R + B(num) / den
            XU += e * x * cost
            ZU += e * h * cost
        count += 1
    assert count == len(U) == P + 1 and B("1e-8") < beta < 100
    return beta, X, XU, Z, ZU, top


def offdiag(N, records, margins):
    if not records:
        return B(0)
    w = [B(r.bound) / m for r, m in zip(records, margins)]
    a = b = 0
    z = best = B(0)
    for i, r in enumerate(records):
        while b < len(records) and records[b].degree <= r.degree + N:
            z += w[b]
            b += 1
        while records[a].degree < r.degree - N:
            z -= w[a]
            a += 1
        if b - a > 1:
            best = best.max(z - w[i])
    return best


def bounds(base, a, cut, amplitude, depth, cap):
    n, N, R, d, last, angular, coeff, dg = base
    beta, X, XU, Z, ZU, top = angular
    s = 2 - n % 2
    P, t = N // s, B(n - 2) / (2 * s)
    assert t < 200 and P >= 800
    r = B(amplitude)
    rho = 2 + r
    assert 0 < r <= B(".5") and type(depth) is int and depth >= 1
    u = abs(d) / beta
    M = (P + t) * B(".5").exp()
    C0 = t * (P + 1)
    V = B(cap)
    assert 0 < V < B(".0140001")
    y = u * rho * M
    p = y + u * C0 * V
    ht = u * (B("1.285") * rho * (P + t) + (2 * P + t + 2) * V)
    curv = u * N**2 * (rho * (P + t) + (11 * P + B("2.17") * t) * V)
    if not (p < B(".01") and ht < B(".0021") and curv < R / 2):
        return False, "size", float(p), float(ht), float(2 * curv / R)
    if any(v.degree <= max(2 * depth + 2, cut + 1) * N for v in a.records):
        return False, "near"
    diag = windows.diagonal_bounds(a, R, d / beta, dg, xlo=2 - r, xhi=rho)
    if not all(abs(z) > 0 for z in diag):
        return False, "diagonal"
    margins = tuple(abs(z).lower() for z in diag)
    F = B(1)
    for z in margins:
        F = F.max(1 / z)
    extra = 4 * (N + 1) + 4 * int(float(R) ** (1 / 3) + 2) + isqrt((int(float(R)) + 2) * N) + 1
    assert extra > 4 * (N + 1) + 3 * R ** (B(1) / 3) + (R * N).sqrt()
    Qo = B(a.regular + extra)
    Qok = B(a.adjacent + (extra if any(v.degree + N > last for v in a.records) else 0))
    Qk = B(windows.weighted(a, margins)) if margins else B(0)
    Qkk = offdiag(N, a.records, margins)
    if not (Qo < 2**63 and Qk < 2**63 and F < 2**63):
        return False, "Q"
    C = t / (1 - B(-1).exp())
    Co, Ck = C * Qo, C * Qk
    m2, mfar = coeff
    mult = B("1.0001")

    def block(near, m, X, XU):
        go = (m * Qo).max(near)
        gk = m * Qk
        g0 = m * Qok
        g1 = m * Qkk

        def higher(g, C, f):
            return (9 * p * u * (rho * g + V * C)).min(
                B("7.55") * f * p**2 + u * (rho * g + V * C) * (B(".000102") * p + 160 * p**2)
            )

        Ho, Hk = higher(go, Co, 1), higher(gk, Ck, F)
        bo = mult * u * V * Co + Ho
        bk = mult * u * V * Ck + Hk
        a = mult * u * rho * go + bo
        b = mult * u * rho * g0 + bo
        c = mult * u * rho * gk + bk
        e = mult * u * rho * g1 + bk
        L = (a + e + ((a - e) ** 2 + 4 * b * c).sqrt()) / 2
        det = (1 - a) * (1 - e) - b * c
        if not (a < 1 and e < 1 and det > 0):
            return L, None, None
        Jo, Jk = (1 - e + c) / det, (1 - a + b) / det
        S = u * rho**2 * XU / 2
        h = mult * u * rho * go
        Y = B(0)
        for _ in range(depth):
            Y = S + h * Y

        def T(g, f):
            return u**2 * rho**3 * X * (3 * g).min(B("2.516") * f * M + (B(".000034") + 40 * y) * g)

        Do = T(go, 1) + h**depth * S + Y * (mult * u * V * Co / 2 + Ho)
        Dk = T(gk, F) + Y * Hk
        return L, Y + Jo * Do + Jk * Dk, Jo.max(Jk)

    L, W, J = block(B(".5").exp() * t * a.near, mfar, X, XU)
    if W is None:
        return False, "ordinary", float(L)
    W *= B("1.01")
    if not (0 < W < V and J < 10**10):
        return False, "radius", float(L), float(W)
    Lh, wh, _ = block(B(0), m2, Z, ZU)
    if wh is None:
        return False, "auxiliary", float(Lh)
    T = rho**2 * Z + (2 * rho * M + C0 * W) * wh
    err = (
        rho * top * wh
        + B("3.55") * (t * W * wh).min((P + t) * wh**2)
        + (B(".0001") + 40 * p) * u * (rho * top + t * W) * T
    ) / beta
    ok = rho + wh < B("4.14") and err + B(".00102") < r * (1 - r / 2)
    return (
        bool(ok),
        "scalar",
        *(float(z) for z in (err, L, Lh, W, wh, J, p, ht, 2 * curv / R, Qo, Qk, F)),
        len(a.records),
    )


def verify(row, reference=False):
    n, N, k, cut, tau, depth = (int(row[key]) for key in ("n", "N", "k", "cut", "tau", "depth"))
    assert 149 <= n <= 179 and N % (2 * (2 - n % 2)) == 0 and 3 <= cut <= 51
    R, d, last, C = prim(n, N, k)
    assert B(2) ** -100 < abs(d) < B("1e-6") and 52 * N <= last
    angular = sources(n, N, C, R)
    scan = windows.scan(n, N, last, C, tau, cut, reference=reference)
    base = n, N, R, d, last, angular, remote(n, N, cut), diagonal(n, N, cut)
    result = bounds(base, scan, cut, row["radius"], depth, row["cap"])
    assert result[0], (n, result)
    return result[2:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dimensions", nargs="*", type=int)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--verify", default="pair_149_179.csv")
    args = parser.parse_args()
    with (HERE / args.verify).open(newline="") as f:
        cases = list(csv.DictReader(f))
    ns = [int(row["n"]) for row in cases]
    assert ns and len(ns) == len(set(ns)) and set(args.dimensions) <= set(ns)
    for row in cases:
        n = int(row["n"])
        if not args.dimensions or n in args.dimensions:
            print(n, *(format(x, ".10g") for x in verify(row, args.reference)), flush=True)
