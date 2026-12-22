"""Compensated Bessel recurrence, Jacobi coefficients and band inertia."""

import math
import numpy as np
from numba import njit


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
    # downward line, initial pair (1,0) at order p+2J+80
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
