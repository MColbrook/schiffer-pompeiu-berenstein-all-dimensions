"""A posteriori two-sided norm bounds using a local approximate inverse."""

import numpy as np
from numba import njit
from flint import arb as A
import fast_lu as lu

if not __debug__:
    raise RuntimeError("Enable assertions")


@njit
def tilted(a, ratios):
    x = a.copy()
    n = len(a)
    m = (a.shape[1] - 1) // 2
    for k in range(n):
        t = 1.0
        for j in range(1, min(n - k, m + 1)):
            t *= ratios[k + j - 1]
            x[k, m + j] /= t
            x[k + j, m - j] *= t
    return x


@njit
def inspect_band(a, b, reach):
    n = len(a)
    m = (a.shape[1] - 1) // 2
    # local solves supply the columns x of an arbitrary test matrix.
    x = np.zeros(n)
    prod = np.zeros(n)
    mass = np.zeros(n)
    rows = np.zeros(n)
    residuals = np.zeros(n)
    cb = cr = 0.0
    for j in range(n):
        left = max(0, j - reach)
        right = min(n, j + reach + 1)
        lo = max(0, left - m)
        hi = min(n, right + m)
        for i in range(lo, hi):
            x[i] = 0.0
            prod[i] = 0.0
            mass[i] = 0.0
        x[j] = 1.0
        for i in range(j, right):
            v = x[i]
            for k in range(1, min(m + 1, right - i)):
                x[i + k] -= b[i + k, m - k] * v
        for i in range(right - 1, left - 1, -1):
            v = x[i]
            for k in range(1, min(m + 1, right - i)):
                v -= b[i, m + k] * x[i + k]
            x[i] = v / b[i, m]
        u = 0.0
        # Compute the full product A x, including outside the solve window.
        prod[j] = -1.0
        mass[j] = 1.0
        for k in range(left, right):
            v = x[k]
            if not abs(v) < 1.0e30:
                return -1.0, -1.0, -1.0, -1.0
            rows[k] += abs(v)
            u += abs(v)
            for i in range(max(0, k - m), min(n, k + m + 1)):
                z = a[i, m + k - i] * v
                prod[i] += z
                mass[i] += abs(z)
        cb = max(cb, u)
        t = 0.0
        for i in range(lo, hi):
            z = abs(prod[i]) + 2.0e-14 * mass[i] + 1.0e-290
            t += z
            residuals[i] += z
        cr = max(cr, t)
    return rows.max(), cb, residuals.max(), cr


def direct(band, ratios, maxreach=2048, verbose=False):
    n = len(band)
    assert 200 <= n <= 30000 and band.shape[1] <= 109
    a = tilted(band, ratios)
    assert np.isfinite(a).all() and np.max(abs(a)) < 55
    b = np.pad(a, ((0, 0), (0, 7)))
    if not lu.factor(b):
        return A(0)
    for reach in (96, 256, 640, 1024, 2048, 4096):
        if reach > maxreach:
            break
        vals = inspect_band(a, b, reach)
        if verbose:
            print("Test matrix", n, reach, *vals, flush=True)
        if not all(0 <= q < 1.0e40 for q in vals):
            return A(0)
        y, z, r, t = [(A(q) + A("1e-270")) * A("1.000000001") for q in vals]
        norm = (y * z).sqrt()
        cost = (r * t).sqrt()
        if cost < A(".8") and norm > 0:
            # 55 times 55 roundings at unit roundoff < 5e-13.
            return 4 * ((1 - cost) / norm - A("5e-13"))
    return A(0)
