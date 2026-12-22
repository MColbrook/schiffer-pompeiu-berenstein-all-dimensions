"""Check the surface and transfer inequalities with the prescribed angular cutoffs."""

import argparse
import csv
import sys
from math import isqrt
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions are required")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from angular import remote

from criteria import B, check, fast, low_bounds, prim, products


def evaluate(n, N, k, kind, cut=10):
    """A successful return requires every interval test to pass."""
    assert 55 <= n <= 400 and kind == ("J" if n % 2 else "D")
    s = 1 if n % 2 else 2
    assert N % (2 * s) == 0 and isinstance(cut, int) and 3 <= cut <= 51
    P = N // s
    R, d, last, C = prim(n, N, k)
    assert 2 ** (-100) < abs(d) < B("1e-6") and 52 * N <= last
    qa = fast(n, N, (cut + 1) * N, C, s == 2)[1]
    peak = fast(n, N, last, C, s == 2)[1]
    Q = peak + 4 * (N + 1) + 4 * int(float(R) ** (1 / 3) + 2) + isqrt((int(float(R)) + 2) * N) + 1
    assert Q > peak + 4 * (N + 1) + 3 * R ** (B(1) / 3) + (R * N).sqrt()
    assert Q < 2**63 and qa <= peak
    beta, b, c, _, t = products(n, N, s, kind)
    assert B("1e-8") < beta < 100 and P >= 800 and t < 200
    low = low_bounds(n, N, C, s)
    assert len(b) == len(c) == len(low) == P + 1
    gu = hu = g = h = hstar = B(0)
    step = (1 / B(P)).exp()
    v = B(1)
    for weight, x, y in zip(low, b, c):
        z = (x * y).sqrt()
        gu += v * weight * x
        hu += v * weight * z
        g += v * x
        h += v * z
        hstar = hstar.max(z / v)
        v *= step
    del b, c, low
    M2, Mfar = remote(n, N, cut)
    gamma = (B("1.65") * t * qa).max(Mfar * Q)
    gamma2 = M2 * Q
    u = abs(d) / beta
    C0, C1 = t * (P + 1), B("1.6") * t * Q
    r, V, A0 = B("2.1"), B(".014"), B("4.14")
    M = B("1.65") * (P + t)
    p = u * (r * M + C0 * V)
    ht = u * (B("1.285") * r * (P + t) + (2 * P + t + 2) * V)
    if not (p < B(".0003") and ht < B(".00027") and 9 * N**2 * ht < R / 2):
        return False, "size", float(p), float(ht), float(18 * N**2 * ht / R)

    def majorants(X, XU, gamma_j):
        F = u * (r * gamma_j + C1 * V)
        S = B(".505") * u * r * r * XU + 3 * u**2 * r**3 * X * gamma_j
        L0 = B("1.01") * u * r * gamma_j + 9 * F * p
        return S, L0

    S, L0 = majorants(g, gu, gamma)
    Sh, Lh0 = majorants(h, hu, gamma2)
    L2 = B("7.1") * u * C1
    # Find a radius by iteration. Only the strict tests below certify it.
    W = B(0)
    for _ in range(26):
        W = S + L0 * W + L2 * W**2 / 2
        if not W < V:
            break
    W *= B("1.005")
    L = L0 + L2 * W
    Lh = Lh0 + L2 * W
    if not (0 < W < V and L < B(".8") and Lh < 1 and S + L0 * W + L2 * W**2 / 2 < W):
        return False, "contract", float(L), float(W), float(L0), float(Lh)
    Z = Sh / (1 - Lh)
    T = r * r * h + (2 * r * M + C0 * W) * Z
    err = (
        r * hstar * Z
        + B("3.55") * (t * W * Z).min((P + t) * Z**2)
        + (B(".0001") + 40 * p) * u * (r * hstar + t * W) * T
    ) / beta
    ok = err < B(".09") and r + Z < A0
    return bool(ok), "bounds", *(float(z) for z in (L, W, Z, err, ht, p, Lh)), qa, peak


def verify(row):
    n, N, k = (int(row[key]) for key in ("n", "N", "k"))
    family = row["family"]
    if "cut" in row:
        result = evaluate(n, N, k, family, int(row["cut"]))
    else:
        result = check(n, N, k, family)
    assert result[0], (n, result)
    return result[2:8]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dimensions", type=int, nargs="*")
    wanted = set(parser.parse_args().dimensions)
    rows = []
    for name in ("surface.csv", "transfer.csv"):
        with (HERE / name).open(newline="") as fp:
            rows.extend(csv.DictReader(fp))
    ns = {int(row["n"]) for row in rows}
    assert len(rows) == len(ns) and wanted <= ns
    for row in sorted(rows, key=lambda row: int(row["n"])):
        n = int(row["n"])
        if not wanted or n in wanted:
            print(n, *(format(x, ".10g") for x in verify(row)), flush=True)
