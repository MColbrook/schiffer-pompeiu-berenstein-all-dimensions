"""Supplementary local right inverses at the same radii and splits.
Check the full product for each side left open by check_balanced_lattice.py.
"""

import hashlib
import math
import sys
from fractions import Fraction
from pathlib import Path

import check_balanced_lattice as c
import numpy as np
from numba import njit


def clipped(n, t):
    # Only the first tier uses the exact clipped plateau.
    if n >= 1250:
        return t
    j2 = (218 * n + 1999) // 2000
    g = Fraction(145, 100)
    L = Fraction(125, 100)
    rem = (L / g) ** (2 * j2)
    u = []
    a = n // 2
    for j in range(j2 - 1, -1, -1):
        q = (
            Fraction(
                (n + 4 * j + 2) * (n + 2 * j - 2) * (n - a + 2 * j),
                (n + 4 * j - 2) * (2 * j + 2) * (a + 2 * j),
            )
            * g**2
        )
        rem *= q
        u.append(min(q, max(1, rem)))
    u = u[::-1]
    z = t.copy()
    step = 2 - n % 2
    for i in range(0, j2, step):
        v = math.sqrt(float(u[i]))
        if step == 2:
            if i + 1 == j2:
                j = i + 1
                q = Fraction(
                    (n + 4 * j + 2) * (n + 2 * j - 2) * (n - a + 2 * j),
                    (n + 4 * j - 2) * (2 * j + 2) * (a + 2 * j),
                )
                v *= math.sqrt(float(q * L**2))
            else:
                v *= math.sqrt(float(u[i + 1]))
        z[i // step] = v
    return z


@njit
def scaled_band(A, t):
    N = len(A)
    m = A.shape[1] // 2
    S = np.zeros_like(A)
    for i in range(N):
        S[i, m] = A[i, m]
        v = 1.0
        for j in range(1, min(N - i, m + 1)):
            v *= t[i + j - 1]
            S[i, m + j] = A[i, m + j] / v
            S[i + j, m - j] = A[i + j, m - j] * v
    return S


@njit
def factor(A):
    N = len(A)
    m = A.shape[1] // 2
    B = A.copy()
    for i in range(N):
        for j in range(1, min(m + 1, N - i)):
            r = B[i + j, m - j] / B[i, m]
            B[i + j, m - j] = r
            for k in range(1, min(m + 1, N - i)):
                B[i + j, m + k - j] -= r * B[i, m + k]
    return B


@njit
def product(A, B, width):
    N = len(A)
    m = A.shape[1] // 2
    chunk = 32
    X = np.zeros((2 * width + chunk, chunk))
    v = np.zeros(chunk)
    q = np.zeros(chunk)
    z = np.zeros(chunk)
    allowance = 0.0
    norm = 0.0
    worst = 0
    for base in range(0, N, chunk):
        end = min(N, base + chunk)
        h = end - base
        l = max(0, base - width)
        r = min(N, end + width)
        # Generate the next slab of the inverse candidate
        for i in range(l, r):
            for t in range(chunk):
                X[i - l, t] = 1.0 if i == base + t else 0.0
        for i in range(base, r):
            for j in range(max(base, i - m), i):
                f = B[i, m + j - i]
                for t in range(chunk):
                    X[i - l, t] -= f * X[j - l, t]
        for i in range(r - 1, l - 1, -1):
            for j in range(i + 1, min(i + m + 1, r)):
                f = B[i, m + j - i]
                for t in range(chunk):
                    X[i - l, t] -= f * X[j - l, t]
            f = 1.0 / B[i, m]
            for t in range(chunk):
                X[i - l, t] *= f
        # Validate the absolute column sums of X and AX-I on the full section
        for t in range(chunk):
            q[t] = 0.0
            v[t] = 0.0
        for i in range(l, r):
            for t in range(chunk):
                v[t] += abs(X[i - l, t])
        for i in range(max(l - m, 0), min(r + m, N)):
            for t in range(chunk):
                z[t] = 0.0
            for j in range(max(l, i - m), min(r, i + m + 1)):
                f = A[i, m + j - i]
                for t in range(chunk):
                    z[t] += f * X[j - l, t]
            if base <= i < end:
                z[i - base] -= 1.0
            for t in range(chunk):
                q[t] += abs(z[t])
        for t in range(h):
            if not (q[t] < 1.0e50 and v[t] < 1.0e50):
                return 1.0e60, 1.0e60, -1
            if q[t] > allowance:
                allowance = q[t]
                worst = base + t
            norm = max(norm, v[t])
    return norm, allowance, worst


def verify(n, side, data, verbose=False):
    p = n / 2
    J = (n + 1) // 2
    g0 = np.empty(J)
    g1 = np.empty(J)
    R, d, z = c.radial(n, g0, g1)
    assert 1e-7 < abs(d) < 1.81499 and abs(z) < 1e-19 and n + 0.5 < R < n + 5
    step = 2 - n % 2
    b = 2 * (n % 2) / math.sqrt(n * n - n % 2)
    h = c.height(1 / p, d, b, data)
    base, edge, t = c.edges(n, step, b)
    t = clipped(n, t) if side == 0 else np.ones_like(t)
    q, m = c.bounds[2][int(abs(d) * (20.0 / 1.815) + 1.0e-7)]
    raw = c.matrix(n, step, R, g0, g1, h, base, edge, q, m)
    A = scaled_band(raw, t)
    B = factor(A)
    cost = (
        1.00001 * abs(d) * (500 / p) ** 3 * (1 / 2.4e8 if side == 0 else 4.0e-9 * math.sqrt(len(t)))
    )
    for width in (96, 256, 640, 1600, 4000):
        v, r, i = product(A, B, width)
        test = r + (cost + 8.4e-11) * v
        if verbose:
            print("local", n, side, width, v, r, i, test, flush=True)
        if test < 0.999:
            return v, r, i, width, test
        if width >= len(t) or (test >= 1.0 and r < 1.0e-5):
            break
    return v, r, i, -width, test


def rejects(path):
    for f in sorted(path.glob("test_*.npz")):
        with np.load(f) as a:
            pos = int(a["first"])
            b = a["certificate"]
            for i, j in np.argwhere(b[:, 3:5] <= 0):
                yield pos + int(i), int(j)


def run(first=1000, end=60000):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert 1000 <= first < end <= 60000
    root = Path(__file__).resolve().parent
    data = np.load(root / "balanced_coefficients.npy")
    out = root / "verification_balanced"
    rows = [(n, side) for n, side in rejects(out) if first <= n < end]
    print(first, end, len(rows), "supplementary tests", flush=True)
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    lattice = hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()
    table = hashlib.sha256(data.tobytes()).hexdigest()
    ans = []
    for n, side in rows:
        v, r, i, w, test = verify(n, side, data)
        ans.append((n, side, v, r, i, w, test))
        print(n, side, "cost", test, "norm", v, "error", r, "width", w, flush=True)
    a = np.asarray(ans, dtype=float).reshape(-1, 7)
    assert source == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dest = out / ("columns_%05d_%05d.npz" % (first, end))
    assert np.isfinite(a).all() and np.all(a[:, 5] > 0) and np.all(a[:, 6] < 0.999)
    np.savez(
        dest, first=first, end=end, certificate=a, source=source, lattice=lattice, datahash=table
    )


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
