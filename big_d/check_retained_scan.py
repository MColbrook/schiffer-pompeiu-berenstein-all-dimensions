"""Finite mark superset and loss sums for Supplement C4.

Run with assertions enabled on an IEEE binary64 platform. Cell phase comparisons
use exact integer increments with explicit allowance for binary64 initialization.
All charges, maxima and budget comparisons after selection are integer operations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import sys

from flint import arb, ctx
import numba as nb
import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions.")
ctx.prec = 128
FIRST = 60000
STOP = 1400000
GAP_LIMIT = 207
CELL_LIMIT = 1250


def approx(x):
    """Check the exact binary value of the rounded table entry."""
    y = float(x)
    num, den = y.as_integer_ratio()
    assert abs(arb(num) / den - x) < abs(x) * arb(2) ** -51
    return y


def lower(x):
    return int(x.floor().unique_fmpz())


def upper(x):
    return int(x.ceil().unique_fmpz())


def tables():
    pi = arb.pi()
    u = arb(3).sqrt() / 2
    constants = (
        approx(pi),
        approx((u - pi / 6) / pi),
        approx(3 * u / pi + arb(1) / 4),
        approx(pi / u),
    )
    # At edge b of a cell, top[b] is the floor in units of 2^-40 in v.
    top = np.zeros(538, dtype=np.int64)
    data = np.zeros((538, 9))
    for b in range(2, 538):
        t = arb(b) / 512
        top[b] = lower((t.cos() - arb(1) / 2) * 2 ** 40)
        if b == 537:
            break
        th = t + arb(1) / 1024
        c, q = th.cos(), th.sin()
        w = 1 - 1 / (4 * c * c)
        L = q * (1 + arb(".03064") * w) / (8 * c ** 3)
        M = 1 + w / 4 + arb(".00383") * w * w
        zm = t.sin() - arb("1e-8")
        zp = (t + arb(1) / 512).sin() + arb("1e-8")
        chi = t.cos() + arb("1e-8")
        z = chi / zm
        E = (z + 5 * z ** 3 / 3) / 8
        W = (1 - 1 / (4 * chi ** 2)) ** 2
        width = q * arb(".000977") + arb(".00000049")
        data[b] = [approx(x) for x in (c, q, L, M, zm, zp, E, W, width)]
        assert zm > arb(".00389") and zp < arb(".87")
        assert c > arb(".499") and 0 < L < 1 and arb(".99") < M < arb("1.20")
        assert 0 < W < 1 and 0 < E < 3600000
        assert width < arb(".00086")
    assert top[537] < 0 and int(top[2]) * STOP > (STOP // 2 - 12) * 2 ** 40
    assert STOP * 2 ** 39 < 2 ** 63  # endpoint products
    assert STOP // 4 == 350000
    assert 2 * 350000 * 340000 * 15000000 + 1000 * STOP < 2 ** 63
    assert (arb(144000000) * 16 * STOP / 2).log() < arb(".17") * GAP_LIMIT
    assert constants[1] * STOP + constants[2] < 154000
    assert np.all(top[2:-1] > top[3:])
    charge = np.zeros((32768, 3), dtype=np.int64)
    for s in range(65, 32768):
        x = arb(s) / 65536
        D = upper(10000 * (80000000 * (1 + 1 / x) ** 2).log())
        C = upper(
            10000
            * (arb(".4651") + (((1 + x) / x) * ((arb(".55") + x) / (arb(".45") + x))).log() / 2)
        )
        T = max(100000, (14502 * 65536 + s - 1) // s)
        assert 0 < D < 340000 and 0 < C < 42000 and 0 < T < 15000000
        charge[s] = (D, C, T)
    return constants, top, data, charge


@nb.njit
def cost(n, j, k, charge):
    """Total cost in 10^-9 units, including propagation of an early loss."""
    h = k - j
    if h > GAP_LIMIT:
        return 0
    assert 0 < h
    s = (131072 * j) // n
    assert 65 <= s < 32768
    D, C, T = charge[s]
    delta = 0
    if 20000 * j < 1661 * n and 20000 * k >= 1069 * n:
        delta = 730 if 20000 * k < 1299 * n else (1340 if 20000 * j >= 1450 * n else 1430)
    if 20000 * j < 2601 * n and 20000 * k >= 1499 * n:
        delta += 1280
    xi = 4400
    return min(h * C, max(0, D - h * (xi - delta))) * T


TICK = float(1 << 50)
MASK = np.uint64((1 << 50) - 1)


@nb.njit
def scan(n, d, pi, top, data, charge):
    p = n / 2
    x = 879 * 879 * n
    j = int(math.sqrt(x / 2000000))
    if j * j * 2000000 > x:
        j -= 1
    if (j + 1) * (j + 1) * 2000000 <= x:
        j += 1
    assert j * j * 2000000 <= x < (j + 1) * (j + 1) * 2000000
    last = n // 4 - 6
    assert (131072 * j) // n >= 65 and (131072 * last) // n < 32768
    previous = -100000
    lo = 0
    hi = 0
    for b in range(536, 1, -1):
        if j > last:
            break
        stop = min(((n * top[b]) >> 41) + 1, last + 1)
        if stop <= j:
            continue
        assert j > (n * top[b + 1]) >> 41 and stop - j <= CELL_LIMIT
        if 200000 * j > 17405 * n and 200000 * (stop - 1) < 23395 * n:
            j = stop
            continue
        # Maximum allowed threshold on this cell.
        if 2000 * (stop - 1) <= 80 * n or 2000 * j >= 300 * n:
            A = 20
        elif 2000 * (stop - 1) <= 148 * n:
            A = 40
        else:
            A = 85

        # The polynomial in the site offset i has values
        # g0 + i*g1 + (i choose 2)*g2 in turns of pi.
        c, q, L, M, zm, zp, E, W, width = data[b]
        th = (2 * b + 1) / 1024
        nu = p - 1 + 2 * j
        X = n + 3 + d * M
        de = nu - X * c
        den = X * q
        Y = E / nu
        a = d * L
        g0 = (den - nu * th + de * de / (2 * den) + a * (j / p - (c - 0.5)) - Y) / pi + 0.25
        g1 = (-2 * th + (2 * de + 2) / den + a / p) / pi
        g2 = 4 / (pi * den)
        zmax = math.sqrt(zp * zp + 14 / n)
        r = n * width + 6.6
        rem = r * r * r / (6 * n * n * zm * zm * zm)
        tol = (zmax * ((2.6 * A + 24) / p + 0.0072 * W) + Y + rem + 0.00012) / pi
        assert n < X < n + 6 and 230 < den < STOP + 6 and abs(de) < 1250
        assert abs(g0) < 1000000 and abs(g1) < 2 and 0 < g2 < 1
        assert 0 < tol < 10000
        # Shift by rad so distance <= rad is one unsigned comparison.
        start = np.uint64(np.int64((g0 - round(g0)) * TICK))
        step = np.uint64(np.int64(g1 * TICK))
        acc = np.uint64(np.int64(g2 * TICK))
        rad = np.uint64(np.int64(min(0.5, tol) * TICK))
        start += rad
        while j < stop:
            possible = (start & MASK) <= rad + rad
            start += step
            step += acc
            k = j
            j += 1
            if not possible or 17405 * n < 200000 * k < 23395 * n:
                continue
            val = cost(n, previous, k, charge)
            if 10 * previous < n:
                lo += val
            else:
                hi += val
            previous = k
    assert j > last
    return lo, lo + hi


@nb.njit(nogil=True)
def sweep(n0, n1, constants, top, data, charge):
    pi, alpha, beta, scale = constants
    m1, m2, a1, a2 = -1, -1, 0, 0
    tests = 0
    labels = 0
    for n in range(n0, n1):
        x = alpha * n + beta
        seen = 0
        k0 = math.floor(x)
        for k in (k0, k0 + 1):
            d = (k - x) * scale
            if abs(d) > 1.817:
                continue
            seen += 1
            lo, total = scan(n, d, pi, top, data, charge)
            assert 0 <= lo <= total
            # Ceilings in units of 10^-6 after division by p.
            z1 = (2 * lo + 1000 * n - 1) // (1000 * n)
            z2 = (2 * total + 1000 * n - 1) // (1000 * n)
            if z1 > m1:
                m1, a1 = z1, n
            if z2 > m2:
                m2, a2 = z2, n
        assert seen >= 1
        tests += seen
        labels += 1
    assert labels == n1 - n0
    return m1, a1, m2, a2, tests, labels


@nb.njit
def probe():
    # Binary64 and wraparound assumptions used in C4.
    u = np.uint64(np.int64(-13))
    q = np.uint64(17)
    return ((u + q) & MASK), math.sqrt(2.0), 1.0 + 2.0 ** (-53)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--start", type=int, default=FIRST, help="first n, inclusive")
    ap.add_argument("--stop", type=int, default=STOP, help="end n, exclusive")
    args = ap.parse_args()
    if not (FIRST <= args.start < args.stop <= STOP) or args.workers < 1:
        ap.error("Require 60000 <= start < stop <= 1400000 and positive workers.")
    assert sys.float_info.mant_dig == 53 and sys.float_info.rounds == 1
    assert probe() == (4, float.fromhex("0x1.6a09e667f3bcdp+0"), 1.0)
    args0 = tables()
    sweep(args.start, args.start + 1, *args0)

    def part(n):
        return sweep(n, min(n + 1000, args.stop), *args0)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        blocks = list(pool.map(part, range(args.start, args.stop, 1000)))
    m1, n1 = max(((z[0], z[1]) for z in blocks), key=lambda z: z[0])
    m2, n2 = max(((z[2], z[3]) for z in blocks), key=lambda z: z[0])
    tests = sum(z[4] for z in blocks)
    labels = sum(z[5] for z in blocks)
    assert labels == args.stop - args.start and labels <= tests <= 2 * labels
    print("n in [%d,%d), %d labels, %d detunings" % (args.start, args.stop, labels, tests))
    print("  initial <= %d/10^6 at n=%d, total <= %d/10^6 at n=%d" % (m1, n1, m2, n2), flush=True)
    assert m1 < 10500 and m2 < 12500
    print("All requested finite loss comparisons passed.")


if __name__ == "__main__":
    main()
