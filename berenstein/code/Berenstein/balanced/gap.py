"""Radial data and angular bands for a dyadic trial polynomial.

All paths are formed before angular projection.
"""

from pathlib import Path
import math
import sys
import numpy as np
from flint import arb as A, arb_series as Series, ctx
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "big_d"))
import check_balanced_lattice as sch

if not __debug__:
    raise RuntimeError("Use assertions")
ctx.prec = 112
MMAX, QMAX = 54, 32
ctx.cap = MMAX + 1


@njit
def lines(n, center):
    p = 0.5 * n - 1.0
    J = n // 2
    a = np.empty(J)
    b = np.empty(J)
    phase = math.sqrt(center * center - p * p) - p * math.acos(p / center) - 3 * math.pi / 4
    R = center + (round(phase / math.pi) * math.pi - phase) / math.sqrt(1 - (p / center) ** 2)
    r = 0.0
    for it in range(3):
        z = sch.miller(p, R, r, a, b, False)
        R, r = sch.plus(R, r, -z, 0.0)
    z = sch.miller(p, R, r, a, b, True)
    return R, r, z, a, b


def radial(n):
    assert type(n) is int and 1000 <= n <= 60000
    assert ctx.prec >= 100
    root = (
        (A((n + 2) * (n + 6)) + A(n**4 + 4 * n**3 + 16 * n**2 + 96 * n + 144).sqrt()) / 2
    ).sqrt()
    R, r, z, a, b = lines(n, float(root.mid()))
    if not (
        n + 0.5 < R < n + 5
        and abs(r) <= 2.0**-53 * R
        and abs(z) < 1.0e-19
        and np.isfinite(a).all()
        and np.isfinite(b).all()
    ):
        raise ArithmeticError("Uncertified Miller output")
    radius = A(R) + A(r) + A(0, A("1e-18"))
    assert n < radius < n + 5
    return radius, radius - root, R, a, b


def angular_b(n):
    return A(2 * (n % 2)) / A(n * n - n % 2).sqrt()


def seed(n, d):
    # Example input only. No moment residual assertion for this seed.
    p = A(n) / 2
    return [-d / (2 * (p + 1)), -d * angular_b(n) / (p + 2), d / 2]


def radial_bound():
    S = [A(1), A(1)]
    for k in range(79):
        v = (k + 1) * S[-1] + A("1.1") * S[-2]
        if k >= 1:
            v += A(".002") * S[-3]
        if k >= 2:
            v += A("1e-6") * S[-4]
        S.append(v / ((k + 1) * (k + 2)))
    return S


def parts(x, h, hp, R, n, b, positive):
    if positive:
        G = 4 * (1 + b * x + x * x) * hp**2
        inv = 1 / (R - h)
        w = (1 - G * inv**2).sqrt()
        return 2 - w, G * inv**3 / w, n * hp * inv**2 / w
    G = 4 * (1 + b * x - x * x) * hp**2
    inv = 1 / (R + h)
    w = (1 + G * inv**2).sqrt()
    return w, -G * inv**3 / w, n * hp * inv**2 / w


def polynomials(h, parts, q):
    w, c, j = parts
    power = Series([1])
    prev = Series([0])
    for k in range(q + 1):
        yield (k * prev * w + power * c, power * j)
        prev, power = power, power * h


def tables(n, coeff, radius, step, tilted, tolerance):
    assert ctx.prec >= 100 and ctx.cap == MMAX + 1
    s = [A(c) for c in coeff]
    assert 1 <= len(s) <= 256 and all(c.is_finite() for c in s)
    if step == 2:
        assert n % 2 == 0 and all(c == 0 for c in s[1::2])
    b = angular_b(n)
    x = Series([0, 1])
    L, K = (A("1.46"), 2) if tilted else (A("1.005"), 1)
    major = [abs(t).upper() for t in s]
    diff = [j * t for j, t in enumerate(major) if j]
    H = sum((t * L**i for i, t in enumerate(major)), A(0))
    Hp = sum((t * L**i for i, t in enumerate(diff)), A(0))
    if not (H < A("2.25") and Hp < 10):
        raise ArithmeticError("Trial outside the scalar majorant range")
    S = radial_bound()
    w, c, j = parts(L, H, Hp, radius, n, b, True)
    mass = S[0] * (c + 4 * L * j)
    for k in range(1, 81):
        mass += S[k] * (k * w + H * (c + 4 * L * j)) * H ** (k - 1)
    if not K * mass < 200:
        raise ArithmeticError("Band exceeds the dilation budget")
    # Rigorous cost of discarded radial orders and angular coefficients.
    pm = Series(major)
    P = parts(x, pm, Series(diff), radius, n, b, True)
    total = Series([0])
    partial = []
    for k, (a, j) in enumerate(polynomials(pm, P, QMAX)):
        total = total + S[k] * (a + 4 * x * j)
        assert total.prec == MMAX + 1
        partial.append(total)

    def dropped(q, m):
        kept = sum(partial[q][r] * L**r for r in range(m + 1))
        return K * (mass - kept + A("1e-55"))

    tol = A(tolerance)
    m = MMAX
    while m > 2 and dropped(QMAX, m - 2) < tol:
        m -= 2
    q = QMAX
    while q > 2 and dropped(q - 1, m) < tol:
        q -= 1
    trunc = dropped(q, m)
    # Coefficients of the actual two polynomial multipliers.
    M = m // step
    U = np.zeros((q + 1, M + 1))
    V = np.zeros_like(U)
    hs = Series(s)
    hp = Series([i * t for i, t in enumerate(s) if i])
    T = parts(x, hs, hp, radius, n, b, False)
    taberr = A(0)
    for k, (a, j) in enumerate(polynomials(hs, T, q)):
        assert a.prec == MMAX + 1 and j.prec == MMAX + 1
        for l in range(M + 1):
            u = a[l * step]
            U[k, l] = float(u.mid())
            taberr += S[k] * abs(u - A(float(U[k, l]))) * L ** (step * l)
            if l < M:
                v = j[l * step + step - 1]
                V[k, l] = float(v.mid())
                taberr += S[k] * 4 * abs(v - A(float(V[k, l]))) * L ** (step * (l + 1))
    error = trunc + K * taberr
    assert error.is_finite() and error < A(".01")
    # Rounding through the radial recurrence, synthesis and tilt.
    rounding = A(2) ** -53 * (200 + 70 * q + 20 * m) * (K * (mass + taberr) + 1)
    return U, V, error + rounding + A("1e-130"), m, q


@njit
def synthesis(n, step, R, g0, g1, U, V):
    b = 2 * (n % 2) / math.sqrt(n * n - n % 2)
    diag, edge, tilt = sch.edges(n, step, b)
    diag1, edge1, unused = sch.edges(n, 1, b)
    J = len(g0)
    N = (J + step - 1) // step
    q, M = U.shape[0] - 1, U.shape[1] - 1
    f = np.zeros(q + 3)
    aa, cc = np.empty(M + 1), np.empty(M + 1)
    mid = M + 2
    xa, xc = np.zeros(2 * M + 8), np.zeros(2 * M + 8)
    ya, yc = xa.copy(), xc.copy()
    tm, t0, tp = np.empty(N), np.empty(N), np.empty(N)
    for i in range(N):
        j = i * step
        l = 2.0 * (n + 2 * j - 2) / n
        r = -4.0 * j / n
        if step == 1:
            tm[i] = l * edge[i + 79]
            tp[i] = r * edge[i + 80]
            t0[i] = diag[i + 80]
        else:
            tm[i] = l * edge[i + 79]
            tp[i] = r * edge[i + 80]
            t0[i] = l * edge1[j + 79] ** 2 + r * edge1[j + 80] ** 2
    band = np.zeros((N, 2 * M + 1))
    for i in range(N):
        j = step * i
        u, v = g0[j], g1[j]
        w = u + ((1 - 2 * j) / R) * v
        fac = math.sqrt(v * v + w * w)
        f[0], f[1] = v / fac, w / fac
        eig = (2 * j) * (n - 2 + 2 * j)
        for k in range(q - 1):
            f[k + 2] = (
                ((n - 1 - 2 * k) / R) * (k + 1) * f[k + 1]
                + ((k * (n - k) + eig - n + 1) / (R * R) - 1.0) * f[k]
                - (2.0 / R) * f[k - 1]
                - (1.0 / (R * R)) * f[k - 2]
            ) / ((k + 1) * (k + 2))
        for l in range(M + 1):
            aa[l], cc[l] = 0.0, 0.0
        for k in range(q + 1):
            for l in range(M + 1):
                aa[l] += f[k] * U[k, l]
                cc[l] += f[k] * V[k, l]
        xa[mid], xc[mid] = aa[M], cc[M]
        for t in range(1, M + 1):
            for l in (mid - t - 1, mid - t, mid + t, mid + t + 1):
                xa[l], xc[l] = 0.0, 0.0
            for l in range(mid - t, mid + t + 1):
                k = i + 80 - mid + l
                ya[l] = diag[k] * xa[l] + edge[k] * xa[l + 1] + edge[k - 1] * xa[l - 1]
                yc[l] = diag[k] * xc[l] + edge[k] * xc[l + 1] + edge[k - 1] * xc[l - 1]
            ya[mid] += aa[M - t]
            yc[mid] += cc[M - t]
            xa, ya = ya, xa
            xc, yc = yc, xc
        for l in range(max(0, i - M), min(N, i + M + 1)):
            k = mid + l - i
            band[i, l + M - i] = (
                xa[k] + xc[k - 1] * tm[l] + xc[k] * t0[l] + xc[k + 1] * tp[l]
            ) * 0.25
    return band, tilt[:N]
