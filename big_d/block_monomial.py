"""Direct Schiffer moment certificates for 200 <= n < 1000.
NumPy generates candidates only. All acceptance tests are in Arb.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
if not __debug__:
    raise RuntimeError("Enable assertions")
import math

import numpy as np
from flint import arb as A
from flint import arb_mat as M
from flint import arb_poly as Poly
from flint import ctx

ONE = A(1)
Z = A(0)


def root(n):
    p = n / 2
    x = math.sqrt((n + 2) * (n + 4))
    y = math.sqrt(x * x - p * p) - p * math.acos(p / x) - 3 * math.pi / 4
    x = A(x + (round(y / math.pi) * math.pi - y) / math.sqrt(1 - (p / x) ** 2))
    ctx.prec = 2 * n + 120
    for i in range(6):
        x = (x - x.bessel_j(p) / x.bessel_j(p - 1)).mid()
    ctx.prec = 5 * n + 600
    for i in range(5):
        x = (x - x.bessel_j(p) / x.bessel_j(p - 1)).mid()
    e = A(2) ** (-3 * n - 300)
    assert (x - e).bessel_j(p) * (x + e).bessel_j(p) < 0
    R = x + A(0, e)
    d = R - A((n + 2) * (n + 4)).sqrt()
    assert 0 < abs(d) < A("1.815") and n < R < n + 5
    return R, d


def radial(n, J, q, bits):
    R, d = root(n)
    v = [ONE, Z]
    for k in range(2 * J):
        v.append((n + 2 * k) * v[-1] / R - v[-2])
    ctx.prec = bits
    R = R + 0
    d = d + 0
    P = []
    step = 2 - n % 2
    t = 1 / R
    t2 = t * t
    for j in range(0, J, step):
        l = 2 * j
        a = v[l] + 0
        b = v[l + 1] + 0
        z = a * l * t - b
        s = (a * a + z * z).sqrt()
        a = a / s
        b = b / s
        assert a.is_finite() and b.is_finite()
        y = [Z, Z, a, (n + l - 1) * t * a - b]
        for k in range(q - 1):
            y.append(
                (
                    (n - 2 * k - 1) * (k + 1) * t * y[-1]
                    - (1 + (n * (1 - k - l) + k * k - 1 - l * (l - 2)) * t2) * y[-2]
                    - 2 * t * y[-3]
                    - t2 * y[-4]
                )
                / ((k + 1) * (k + 2))
            )
        P.append(y[2:])
    return R, d, P


def jac(n, K):
    l = n // 2
    h = n - l
    T = (A(h) / l).sqrt()
    b = T - 1 / T
    u = []
    v = []
    z = []
    eta = [ONE]
    for i in range(K + 1):
        a = n + 4 * i
        u.append(T * (n * (h + 2 * i) * (n + 2 * i - 2)) / (h * a * (a - 2)))
        v.append(T * (2 * i * n * (l + 2 * i - 2)) / (h * (a - 4) * (a - 2)))
        z.append(b * (4 * i * (n + 2 * i - 2)) / (a * (a - 4)))
        if i:
            eta.append(eta[-1] * (v[-1] / u[i - 1]).sqrt())
    return T, u, v, z, eta


def projection(L, step, u, v, z):
    x = [ONE] + [Z] * (L + 1)
    F = [x[: L + 1 : step]]
    for k in range(1, L + 1):
        y = [Z] * (L + 2)
        for j in range(k - 1, -1, -step):
            y[j + 1] += u[j] * x[j]
            if j:
                y[j - 1] += v[j] * x[j]
            if step == 1:
                y[j] += z[j] * x[j]
        if k % step == 0:
            F.append(y[: L + 1 : step])
        x = y
    return list(map(list, zip(*F)))


def powers(h, L, q):
    pol = Poly(h)
    x = Poly([ONE])
    out = [[ONE] + [Z] * L]
    for i in range(q + 1):
        x = (x * pol).truncate(L + 1)
        r = x.coeffs()
        out.append(r + [Z] * (L + 1 - len(r)))
    return out


def mv(C, x):
    return (M(C) * M(len(x), 1, x)).entries()


def trial(d, P, g, step, K, L0=92, q=40):
    l = L0 // step
    k = K // step + 1
    F = [f[: l + 1] for f in g[:k]]
    P = [r[: q + 1] for r in P[:k]]
    D = M(P)
    D1 = M([[a / (i + 1) for i, a in enumerate(row)] for row in P])
    h = [Z] * k
    h[2 // step] = d / 2
    for _ in range(5):
        X = powers(h, l, q)
        C = (D * M(X[:-1])).tolist()
        C1 = (D1 * M(X[1:])).tolist()
        m = [sum(a * b for a, b in zip(row, f)) for row, f in zip(C1, F)]
        Dr = M(
            [
                [v[i] for i in range(l, l + k)]
                for v in [Poly(row[::-1]) * Poly(f) for row, f in zip(C, F)]
            ]
        )
        delta = Dr.mid().solve(M(k, 1, m).mid()).entries()
        h = [(a - b).mid() for a, b in zip(h, delta)]
    return h


def bands(W, step, u, v, z, m):
    # row Horner accumulation in endpoint coordinates
    N = len(W)
    M0 = m // step
    if step == 2:
        a = [u[i] * u[i + 1] for i in range(0, len(u) - 1, 2)]
        c = [v[i] * v[i - 1] for i in range(0, len(u) - 1, 2)]
        b = [u[i] * v[i + 1] + v[i] * u[i - 1] for i in range(0, len(u) - 1, 2)]
    else:
        a, c, b = u, v, z
    ans = []
    for j, row in enumerate(W):
        line = [Z] * (2 * M0 + 3)
        mid = M0 + 1
        line[mid] = row[M0]
        for k in range(1, M0 + 1):
            i = max(-j, -k)
            i0 = j + i
            hi = mid + k + 1
            lo = mid + i
            x = [Z] * (2 * M0 + 3)
            # row times X, padded for the left endpoint
            for l in range(lo, hi):
                x[l] = line[l - 1] * c[i0] + line[l] * b[i0] + line[l + 1] * a[i0]
                i0 += 1
            x[mid] += row[M0 - k]
            line = x
        ans.append(
            [Z] * max(0, j - M0)
            + line[max(1, mid - j) : min(2 * M0 + 2, mid + N - j)]
            + [Z] * max(0, N - 1 - j - M0)
        )
    return ans


def rowcol(C, euclid):
    c = [sum(map(abs, a)).abs_upper() for a in zip(*C)]
    out = max(c)
    if euclid:
        out = (out * max(sum(map(abs, a)).abs_upper() for a in C)).sqrt()
    return out, c


def inverse(Q, V, m, tail, euclid, cut=0.0):
    N = len(V)
    C = [
        [Z] * max(0, j - m)
        + [r[k] * V[j] / V[k] for k in range(max(0, j - m), min(j + m + 1, N))]
        + [Z] * max(0, N - 1 - j - m)
        for j, r in enumerate(Q)
    ]
    I = np.linalg.inv(np.array(C, dtype=float))
    assert np.isfinite(I).all()
    I[np.abs(I) < cut] = 0.0
    Y = M(I.tolist())
    B, c = rowcol(Y.tolist(), euclid)
    R = (Y * M(C)).tolist()
    for j in range(N):
        R[j][j] -= 1
    err = rowcol(R, euclid)[0] + B * tail
    return err, B, c


def norm(v, b):
    return sum(abs(t) * b**k for k, t in enumerate(v))


def true_data(h, P, g, WV, step, T, B, Cmax, q, L, m):
    # Construct enclosure in the unnormalized endpoint basis
    pow0 = powers(h, L // step, q)
    U = [max(v.abs_upper() for v in col) for col in zip(*P)]
    sg = (T * B) ** step
    hh = norm(h, sg)
    assert hh < 20
    # tail past L in powers of h
    loss = [Z]
    for row in pow0[:-1]:
        prod = Poly(row) * Poly(h)
        loss.append(
            loss[-1] * hh
            + sum(prod[t].abs_upper() * sg**t for t in range(L // step + 1, prod.length()))
        )
    H = M(P)
    W = (H * M(pow0[:-1])).tolist()
    C = (H * M([[a / (k + 1) for a in row] for k, row in enumerate(pow0[1:])])).tolist()
    r = [sum(a * b for a, b in zip(row, f)).abs_upper() for row, f in zip(C, g)]
    V = WV[::step]
    r = [x * w for x, w in zip(r, V)]
    xcost = mv(list(map(list, zip(*g))), V[: len(g)])
    Dtail = sum(
        max(a.abs_upper() for a in col) * x
        for j, (col, x) in enumerate(zip(zip(*W), xcost))
        if j * step > m
    )
    dloss = Cmax * sum(a * b for a, b in zip(U, loss))
    rloss = Cmax * sum(a * b / (k + 1) for k, (a, b) in enumerate(zip(U, loss[1:])))
    e = A(90).exp() * (hh / 30) ** (q + 1) / (1 - hh / 30)
    return W, r, rloss + Cmax * e * hh / (q + 2), 2 * (Dtail + dloss + Cmax * e), U


def cert(n, K=44, L=128, q=84, m=54, gi=185, mi=234, level=0, bi=0, bits=164, cut=1e-22):
    step = 2 - n % 2
    J = (level * n + 19) // 20
    assert 200 <= n < 1000 and 10 <= level <= 15 and 120 <= bi <= min(150, gi)
    assert 2 <= K < J and K <= L and 2 <= m <= L and L >= 92 and 40 <= q
    assert L % step == m % step == K % step == 0
    R, d, P = radial(n, J, q, bits)
    tau = abs(d)
    T, u, v, z, eta = jac(n, max(L, J + m + 4))
    g = projection(L, step, u, v, z)
    B = A(bi) / 100
    G = A(gi) / 100
    h = trial(d, P, g, step, K)
    H = mv([f[: len(h)] for f in g[: len(h)]], h)
    mid = (mi * n + 1999) // 2000
    assert 1 <= mid < J
    V = [(G**i).min(B**mid * eta[i] / eta[mid]) if i < mid else B**i for i in range(max(J, L + 1))]
    assert all(V[i] ** 2 > i for i in range(len(V))) and B**2 > 1 + ONE / len(V)
    Cmax = max((V[i] / B**i).abs_upper() for i in range(mid + 1))
    W, r, rerr, Derr, U = true_data(h, P, g, V, step, T, B, Cmax, q, L, m)
    Hnorm = norm(H, G**step) + A("1e-4")
    assert Hnorm < 20
    t = Hnorm / 30
    Hess = 4 * (
        sum(k * x * Hnorm ** (k - 1) for k, x in enumerate(U) if k)
        + A(90).exp() / 30 * t**q * (q + 1 - q * t) / (1 - t) ** 2
    )
    ctx.prec = 88
    Q = bands([row[: m // step + 1] for row in W], step, u, v, z, m)
    E, ZB, c = inverse(Q, V[:J:step], m // step, Derr, False, cut)
    Eb, Zb, _ = inverse(Q, eta[:J:step], m // step, Derr, True, cut)
    A1 = ZB / (1 - E)
    y = (sum(a * b for a, b in zip(r, c)) + ZB * rerr) / (1 - E)
    size = 2 * y
    cond = Hess * A1 * size
    s = ((1 - Eb) / Zb - Hess * size) / tau

    if not (E < 1 and Eb < 1):
        raise ArithmeticError("inverse", float(E), float(Eb))
    if not (size < A("0.00005") and cond < 1 and s > A("1e-9")):
        raise ArithmeticError("contraction", float(size), float(cond), float(s))
    ratio = physical_tests(n, J, bi, H, step, size, tau, s)
    return [float(x) for x in (d, E, Eb, ZB, Zb, size, cond, s, ratio)]


def physical_tests(n, J, bi, H, step, movement, tau, s_star):
    """All comparisons are made in Arb before conversion for the log."""
    p = A(n) / 2
    B = A(bi) / 100
    w = A("1.001")
    s = s_star.min(A(".001"))
    assert 120 <= bi <= 150 and p <= J <= (3 * n + 3) // 4
    assert s > A("1e-9") and 0 < tau < A("1.815")

    def cost(b, k=0):
        assert b is B or b < B
        return (
            sum((step * i) ** k * b ** (step * i) * abs(x) for i, x in enumerate(H))
            + movement * (J - 1) ** k
        )

    assert abs(H[2 // step]) > tau / 10 + movement
    assert cost(w) < A("1.4") and cost(w, 1) < 3 and cost(w, 2) < 7
    assert cost(B) < 2 * tau and cost(B, 1) < A("4.5") * tau
    q_star = (w / B) / (1 - 10 / p)
    assert q_star < 1
    ratio = 10**12 * p**2 * (w / B) ** J / (s**2 * (1 - q_star))
    assert ratio < A(".58"), (n, ratio)
    return ratio
