"""Six-band count by Bessel recurrence for 60000 <= n <= 360000."""

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

from math import sqrt
import numpy as np
from numba import njit, prange, set_num_threads


@njit
def val(x, y, k2, t):
    a = k2 * t * t
    c = 1 - a * (1 / 2 - a * (1 / 24 - a * (1 / 720 - a / 40320)))
    s = t * (1 - a * (1 / 6 - a * (1 / 120 - a * (1 / 5040 - a / 362880))))
    return (c / 2 - k2 * s) * x + (c + s / 2) * y


@njit
def charge(j, u, p, D):
    h = u - j
    rate = 0.44
    if u >= 0.16 * p - 1 and j < 0.255 * p + 1:
        rate = 0.24
    c = max(0.0, D - rate * h)
    t = j / p
    if t >= 0.23:
        upper = 1.20
    elif t >= 0.15:
        upper = 1.55
    elif t >= 0.10:
        upper = 1.80
    elif t >= 0.05:
        upper = 2.15
    elif t >= 0.02:
        upper = 2.60
    elif t >= 0.01:
        upper = 2.95
    elif t >= 0.005:
        upper = 3.30
    elif t >= 0.002:
        upper = 3.75
    else:
        upper = 5.0
    if t < 0.15001:
        upper += 0.068
    end = 0.255
    return min(c, upper * h) * max(1.0, (0.15 * p) / j) * min(1.0, (end * p) / j)


@njit
def scan(n1, n2, B_lo, B_hi, slices, D, ic):
    worst = np.zeros(2)
    short = 1000000
    total_roots = 0
    first_charge = 1000000
    for n in range(n1, n2 + 1):
        p = n / 2
        root_arg = (
            0.8660254037844386 * n - 1.0471975511965976 * (p - 1)
        ) / 3.141592653589793 + 0.25
        for k in (int(root_arg), int(root_arg) + 1, int(root_arg) + 2):
            tan = (k - root_arg) * 3.6275987284684357
            if tan < 0.68 or tan > 4.32:
                continue
            total_roots += 1
            dd = tan + (0.113 - (1 + tan / 2) ** 2 / 3.4641016151377544) / (0.8660254037844386 * p)
            d = dd - 2.5 - 0.6875 / p
            R = n + dd
            # (y,x)=(q_{-1},q_0). The test at j uses (q_{2j-1},q_{2j}).
            y = -1.0
            x = 0.0
            prev = np.full(slices, ic, np.int64)
            paid = np.zeros(slices)
            lo = (183 * n + 1999) // 2000
            hi = (231 * n) // 2000
            end = (499 * n + 1999) // 2000
            for j in range(1, end + 1):
                y = ((n + 4 * j - 6) / R) * x - y
                x = ((n + 4 * j - 4) / R) * y - x
                if j <= ic or (j > lo and j < hi):
                    continue
                if j == hi:
                    for l in range(slices):
                        prev[l] = j
                    continue
                if j == lo or j == end:
                    for l in range(slices):
                        paid[l] += charge(prev[l], j, p, D)
                    continue
                # Larger threshold at either shared endpoint. The strip is skipped.
                currA = (
                    25
                    if 2000 * j < 100 * n
                    else 40
                    if 2000 * j < 150 * n
                    else 60
                    if 2000 * j <= 183 * n
                    else 40
                    if 2000 * j <= 265 * n
                    else 25
                    if 2000 * j <= 320 * n
                    else 15
                )
                w = y - (p + 2 * j - 1.5) / R * x
                kap2 = 1 - ((p + 2 * j - 1) / R) ** 2
                v = sqrt(x * x + w * w)
                t = j / p
                g = t * (1 + t) / (1 + 2 * t) ** 2
                factor = 1.23 if d < 0.0 else 1.001
                tol = ((factor * currA * (abs(d) + 0.15 / p) + 4) * v + 0.45 / sqrt(kap2)) / p
                # Conservative first screen at the two-parameter midpoint.
                center = (B_lo + B_hi) / 2
                rad = (B_hi - B_lo) / 2
                if abs(val(x, w, kap2, d * (g + 3 * center * g * g))) > tol + 1.7 * abs(d) * v * (
                    1.2 / p + 3 * rad * g * g
                ):
                    continue
                e = 1 / p
                f = t * (1 + t - e) / ((1 + 2 * t - 2 * e) * (1 + 2 * t))
                gp = (t + e) * (1 + t - e) / ((1 + 2 * t) ** 2 - e**2)
                gm = t * (1 + t - 2 * e) / ((1 + 2 * t - 2 * e) ** 2 - e**2)
                f0 = (gp + gm) / 2
                f2 = (
                    2 * f * f + (gp * g + gm * (t - e) * (1 + t - e) / (1 + 2 * t - 2 * e) ** 2) / 2
                )
                for l in range(slices):
                    b2 = B_lo + (2 * l + 1) * rad / slices
                    if (
                        abs(val(x, w, kap2, d * (f0 + b2 * f2)))
                        < tol + 1.7 * abs(d) * v * f2 * rad / slices
                    ):
                        if prev[l] == ic:
                            short = min(short, j - ic)
                        if 0.24 * (j - prev[l]) < D - 1.0e-10:
                            first_charge = min(first_charge, prev[l])
                        paid[l] += charge(prev[l], j, p, D)
                        prev[l] = j
            for l in range(slices):
                if paid[l] / p > worst[0]:
                    worst[0] = paid[l] / p
                    worst[1] = n
    return worst, short, total_roots, first_charge


@njit(parallel=True)
def test(st, en):
    chunks = (en - st + 1000) // 1000
    res = np.empty((chunks, 5))
    for i in prange(chunks):
        start = st + 1000 * i
        end = min(start + 999, en)
        w, sh, roots, first = scan(start, end, 0.025, 0.081, 16, 22.0, 55)
        res[i, 0] = w[0]
        res[i, 1] = w[1]
        res[i, 2] = sh
        res[i, 3] = roots
        res[i, 4] = first
    return res


if __name__ == "__main__":
    from sys import argv
    from numba import get_num_threads

    set_num_threads(min(4, get_num_threads()))
    args = [int(argv[1]), int(argv[2])] if len(argv) > 1 else [60000, 360000]
    result = test(*args)
    worst = result[result[:, 0].argmax(), :2]
    first = result[:, 4].min()
    short = result[:, 2].min()
    print(args, worst, short, first, int(result[:, 3].sum()))
    assert worst[0] < 0.00949
    assert short >= 111
    assert first >= 170
