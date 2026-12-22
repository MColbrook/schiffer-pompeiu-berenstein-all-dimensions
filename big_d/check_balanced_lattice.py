"""Inertia tests for both inverse bounds in dimensions 1,000 through 59,999.

Each negative entry in the two result columns requires a separate column
test in check_balanced_columns.py. Run with assertions and binary64 arithmetic.
"""

import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

if not __debug__:
    raise RuntimeError("Enable assertions")


@njit(inline="always")
def two_sum(a, b):
    c = a + b
    d = c - a
    return c, (a - (c - d)) + (b - d)


@njit(inline="always")
def two_prod(a, b):
    x = 134217729.0 * a
    y = 134217729.0 * b
    h = x - (x - a)
    k = y - (y - b)
    r = a - h
    s = b - k
    c = a * b
    return c, (((h * k - c) + r * k) + s * h) + r * s


@njit(inline="always")
def plus(a, b, c, d):
    x, y = two_sum(a, c)
    return two_sum(x, y + (b + d))


@njit(inline="always")
def times(a, b, c, d):
    x, y = two_prod(a, c)
    return two_sum(x, y + (a * d + b * c))


@njit
def miller(p, R, r, g0, g1, put):
    # Miller recurrence with starting pair (1,0) at order p+2J+80.
    t = 2.0 / R
    a, b = times(R, r, t, 0.0)
    x, y = plus(2.0, 0.0, -a, -b)
    t, w = two_sum(t, x / R)
    U = 1.0
    u = 0.0
    V = 0.0
    v = 0.0
    J = len(g0)
    for k in range(2 * J + 80, -1, -1):
        a, b = times(p + k, 0.0, t, w)
        x, y = times(a, b, U, u)
        X, z = plus(x, y, -V, -v)
        V, v = U, u
        U, u = X, z
        if U > 2.0**100:
            U *= 2.0**-100
            u *= 2.0**-100
            V *= 2.0**-100
            v *= 2.0**-100
        if put and k % 2 == 0 and k // 2 < J:
            g0[k // 2] = U
            g1[k // 2] = V
    return V / U


@njit
def radial(n, g0, g1):
    p = n * 0.5
    c = (n + 2.0) * (n + 4.0)
    C = math.sqrt(c)
    A, B = two_prod(C, C)
    a, b = plus(c, 0.0, -A, -B)
    C, t = two_sum(C, a / (2 * C))
    y = math.sqrt(C * C - p * p) - p * math.acos(p / C) - 3 * math.pi / 4
    R = C + (round(y / math.pi) * math.pi - y) / math.sqrt(1 - (p / C) ** 2)
    r = 0.0
    for _ in range(3):
        v = miller(p, R, r, g0, g1, False)
        R, r = plus(R, r, -v, 0.0)
    z = miller(p, R, r, g0, g1, True)
    d, _ = plus(R, r, -C, -t)
    return R, d, z


@njit
def height(e, d, b, data):
    q = 1.0
    for j in range(5, 15, 3):
        q *= 1 + (j + 1) * d / (2 * (2 * j - 1) * (j - 2))
    powers = np.ones((4, 68))
    for k in range(1, 67):
        powers[0, k] = powers[0, k - 1] * e
        powers[1, k] = powers[1, k - 1] * (e / (q * q))
        powers[2, k] = powers[2, k - 1] * b
        powers[3, k] = powers[3, k - 1] * d
    # Sum the 256 bins for each degree in pairs.
    h = np.zeros((256, 31))
    for t in range(len(data)):
        r = data[t]
        i, j, m, k, l = int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4])
        v = r[5] * powers[i, j] * powers[2, m] * powers[3, k]
        h[t % 256, l] += v
        if k == 1:
            h[t % 256, 0] -= v * e / (1 + e)
            h[t % 256, 1] -= v * 2 * b * e / (1 + 2 * e)
    size = 256
    while size > 1:
        size //= 2
        for i in range(size):
            for k in range(31):
                h[i, k] += h[size + i, k]
    return h[0]


@njit
def tiers(n):
    if n < 1250:
        return 196, 218, 1.25
    if n < 1500:
        return 192, 222, 1.20039
    if n < 2000:
        return 189, 225, 1.16771
    if n < 3000:
        return 185, 229, 1.12716
    if n < 6000:
        return 180, 232, 1.08666
    return 176, 237, 1.04561


@njit
def edges(n, step, b):
    J = (n + 1) // 2
    K = J + 160
    l = n // 2
    h = n - l
    T = math.sqrt(h / l)
    low, high, L = tiers(n)
    j0 = low * n // 2000
    j1 = (high * n + 1999) // 2000
    # z[i] is the orthonormal edge i <-> i+1
    z = np.zeros(K)
    beta = np.zeros(K)
    t = np.ones(K)
    for i in range(K - 1):
        a = n + 4 * i
        up = T * ((n * (h + 2 * i) * (n + 2 * i - 2)) / (h * a * (a - 2)))
        dn = T * ((2 * (i + 1) * n * (l + 2 * i)) / (h * a * (a + 2)))
        z[i] = math.sqrt(up * dn)
        beta[i] = b * (4 * i * (n + 2 * i - 2) / (a * (a - 4)))
        if i < j0:
            t[i] = 1.45 * math.sqrt(up / dn)
        if i >= j1:
            t[i] = L * math.sqrt(up / dn)
    N = (J + step - 1) // step
    tilt = np.ones(N)
    for i in range(N - 1):
        tilt[i] = t[step * i]
        if step == 2:
            tilt[i] *= t[step * i + 1]
    a = np.zeros(K)
    off = np.zeros(K)
    # padding allows a uniform inner loop
    for i in range(K - 82):
        k = i + 80
        if step == 1:
            a[k] = beta[i]
            off[k] = z[i]
        elif 2 * i + 1 < K:
            a[k] = z[2 * i] * z[2 * i] + (z[2 * i - 1] * z[2 * i - 1] if i else 0.0)
            off[k] = z[2 * i] * z[2 * i + 1]
    return a, off, tilt


@njit
def matrix(n, step, R, g0, g1, h, diag, edge, q, m):
    # M is the half-bandwidth in the active index
    M = m // step
    N = (len(g0) + step - 1) // step
    table = np.zeros((q + 1, m + 1))
    table[0, 0] = 1.0
    for i in range(q):
        for j in range(m + 1):
            for l in range(min(30, m - j) + 1):
                table[i + 1, j + l] += table[i, j] * h[l]
    out = np.empty((N, 2 * M + 1))
    s = np.zeros(q + 3)
    x = np.zeros(2 * M + 8)
    y = x.copy()
    vals = np.empty(M + 1)
    mid = M + 2
    for i in range(N):
        ll = 2 * i * step
        ai = g0[i * step]
        bi = g1[i * step]
        tt = (ll / R) * ai - bi
        fac = math.sqrt(ai * ai + tt * tt)
        s[0] = ai / fac
        s[1] = ((n + ll - 1) / R * ai - bi) / fac
        for k in range(q - 1):
            s[k + 2] = (
                (n - 2 * k - 1) / R * (k + 1) * s[k + 1]
                - (1 + (n * (1 - k - ll) + k * k - 1 - ll * (ll - 2)) / (R * R)) * s[k]
                - 2 / R * s[k - 1]
                - 1 / (R * R) * s[k - 2]
            ) / ((k + 1) * (k + 2))
        for j in range(M + 1):
            vals[j] = s[0] * table[0, step * j]
        for k in range(1, q + 1):
            for j in range(M + 1):
                vals[j] += s[k] * table[k, step * j]
        x[mid] = vals[M]
        for t in range(1, M + 1):
            x[mid - t - 1] = 0.0
            x[mid - t] = 0.0
            x[mid + t] = 0.0
            x[mid + t + 1] = 0.0
            start = i + 80 - mid
            for j in range(mid - t, mid + t + 1):
                k = start + j
                y[j] = diag[k] * x[j] + edge[k] * x[j + 1] + edge[k - 1] * x[j - 1]
            y[mid] += vals[M - t]
            x, y = y, x
        for l in range(2 * M + 1):
            out[i, l] = x[2 + l]
    return out


@njit
def inertia(A, R, shift):
    J = len(A)
    m = A.shape[1] // 2
    # symmetric dilation stored in upper-band layout
    B = 2 * m + 2
    S = np.zeros((2 * J, B))
    for k in range(J):
        S[2 * k, 0] = shift
        S[2 * k + 1, 0] = shift
        S[2 * k, 1] = A[k, m]
        t = 1.0
        for j in range(1, min(J - k, m + 1)):
            t *= R[k + j - 1]
            S[2 * k, 2 * j + 1] = A[k, m + j] / t
            S[2 * k + 1, 2 * j - 1] = A[k + j, m - j] * t
    bound = np.zeros(2 * J)
    u = np.zeros(B)
    v = np.zeros(B)
    xp = np.zeros(B)
    yp = np.zeros(B)
    for k in range(0, 2 * J, 2):
        a = S[k, 0]
        b = S[k + 1, 0]
        c = S[k, 1]
        det = c * c - a * b
        if not (det > 1e-32 and det < 1e36 and max(abs(a), abs(b), abs(c)) < 1e16):
            return -k - 1.0
        inv = 1.0 / det
        lam = (c * c + abs(a * b)) * inv
        if not lam < 1e7:
            return -k - 1.0
        t = min(2 * J - k, B)
        x1 = 0.0
        y1 = 0.0
        for i in range(2, t):
            x = S[k, i]
            y = S[k + 1, i - 1]
            x1 += abs(x)
            y1 += abs(y)
            xp[i] = x
            yp[i] = y
            u[i] = (c * y - b * x) * inv
            v[i] = (c * x - a * y) * inv
        f = (abs(b) * x1 + abs(c) * y1) * inv * (2 * m + 7 + 4 * lam)
        g = (abs(c) * x1 + abs(a) * y1) * inv * (2 * m + 7 + 4 * lam)
        for i in range(2, t):
            bound[k + i] += abs(xp[i]) * f + abs(yp[i]) * g
            a1 = u[i]
            b1 = v[i]
            for j in range(i, t):
                S[k + i, j - i] -= a1 * xp[j] + b1 * yp[j]
    return (bound.max() + 55 * (2 * m + 10)) * 1.12e-16


bounds = np.array(
    (
        [
            (6, 16),
            (8, 18),
            (9, 20),
            (10, 22),
            (11, 24),
            (12, 24),
            (12, 26),
            (13, 28),
            (14, 30),
            (15, 30),
            (15, 32),
            (16, 34),
            (17, 34),
            (17, 36),
            (18, 38),
            (18, 38),
            (19, 40),
            (20, 40),
            (20, 42),
            (21, 44),
        ],
        [
            (7, 18),
            (9, 20),
            (10, 24),
            (11, 26),
            (12, 26),
            (13, 28),
            (14, 30),
            (15, 32),
            (16, 34),
            (16, 34),
            (17, 36),
            (18, 38),
            (18, 40),
            (19, 40),
            (20, 42),
            (20, 42),
            (21, 44),
            (22, 46),
            (22, 46),
            (23, 48),
        ],
        [
            (9, 22),
            (11, 24),
            (12, 28),
            (13, 30),
            (14, 32),
            (15, 34),
            (16, 34),
            (17, 36),
            (18, 38),
            (19, 40),
            (19, 42),
            (20, 42),
            (21, 44),
            (21, 46),
            (22, 48),
            (23, 48),
            (23, 50),
            (24, 52),
            (25, 52),
            (25, 54),
        ],
    )
)


@njit
def certify(n, data):
    p = n / 2
    J = (n + 1) // 2
    step = 2 - n % 2
    g0 = np.empty(J)
    g1 = np.empty(J)
    R, d, z = radial(n, g0, g1)
    tau = abs(d)
    if not (1.0e-7 < tau < 1.81499 and abs(z) < 1.0e-19 and n + 0.5 < R < n + 5):
        return (0.0, d, z, -99.0, -99.0, 0.0, 0.0)
    b = 2 * (n % 2) / math.sqrt(n * n - n % 2)
    h = height(1 / p, d, b, data)
    base, edge, et = edges(n, step, b)
    u = 500 / p
    e = 1.00001 * tau * u**3 * math.sqrt(len(et)) / 2.4e8
    f = 1.00001 * tau * u**2 * 4.0e-9
    rho = min(8e-8, tau * 0.3 / p)
    v0 = 0.0
    h0 = 0.0
    cs = 0
    bin = int(tau * (20.0 / 1.815) + 1e-7)
    for level in range(3):
        q, m = bounds[level][bin]
        tol = (5e-9, 1e-10, 5e-13)[level] + 8.0e-11
        if level < 2 and rho < 3 * tol:
            continue
        A = matrix(n, step, R, g0, g1, h, base, edge, q, m)
        for side in range(2):
            if (side == 0 and v0 > 0) or (side == 1 and h0 > 0):
                continue
            et0 = et if side == 0 else np.ones(len(et))
            threshold = (e if side == 0 else f) + tol
            shift = max(threshold * 1.02, min(rho, (8e-8, 5e-9, 7e-10)[level]))
            r = inertia(A, et0, shift)
            cs += 1
            if r >= 0.0 and shift > 1.001 * (threshold + r):
                val = shift / (threshold + r)
            else:
                val = -shift
            if side == 0:
                v0 = val
            else:
                h0 = val
        if v0 > 0 and h0 > 0:
            break
    return (float(cs), d, z, v0, h0, e, f)


@njit(parallel=True)
def batch(first, end, data):
    a = np.empty((end - first, 7))
    for i in prange(end - first):
        a[i] = certify(first + i, data)
    return a


def run(first=1000, end=60000, threads=6):
    assert 1000 <= first < end <= 60000 and threads > 0
    set_num_threads(min(threads, get_num_threads()))
    root = Path(__file__).resolve().parent
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    data = np.load(root / "balanced_coefficients.npy")
    assert data.shape == (16548, 6) and data.dtype == np.float64
    ahash = hashlib.sha256(data.tobytes()).hexdigest()
    assert ahash == "cb2dc5f02a1f0d3a3fac4a2387e47f7e3c443d0983be6ddbd3fa58636d9b2c39"
    out = root / "verification_balanced"
    out.mkdir(exist_ok=True)
    print("SHA256", source, "data", ahash, "threads", get_num_threads(), flush=True)
    t = time.time()
    bad = []
    pos = first
    while pos < end:
        last = min(end, pos + max(144, min(1200, 1200000 // pos)))
        vals = batch(pos, last, data)
        assert np.isfinite(vals).all()
        reject = np.nonzero((vals[:, 3] <= 0) | (vals[:, 4] <= 0))[0] + pos
        bad.extend(reject)
        dest = out / ("test_%05d_%05d.npz" % (pos, last))
        np.savez(dest, first=pos, end=last, certificate=vals, source=source, datahash=ahash)
        print(
            pos,
            last,
            "unresolved",
            len(reject),
            list(map(int, reject))[:20],
            "seconds",
            round(time.time() - t, 1),
            flush=True,
        )
        pos = last
    print("Entire range", first, end, "unresolved", len(bad), list(map(int, bad)), flush=True)
    assert source == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return bad


if __name__ == "__main__":
    if run(*map(int, sys.argv[1:])):
        print("A supplementary test is needed on the stated indices.")
