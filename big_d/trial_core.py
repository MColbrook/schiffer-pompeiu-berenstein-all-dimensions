"""Exact polynomial recurrences for A2 and A3. Arithmetic in Q[b,d,x]."""
import math
import functools
from flint import fmpq, fmpq_mpoly_ctx

A = fmpq_mpoly_ctx.get(["b", "d", "x"])
b, d, x = A.gens()
o = b ** 0
z = b * 0


def deg(P):
    return int(P.degrees()[2])


def byx(P):
    q = {}
    for (i, j, k), a in P.terms():
        q.setdefault(int(k), {})[(i, j, 0)] = a
    return {k: A.from_dict(v) for k, v in q.items()}


def hard(P):
    return A.from_dict({ijk: a for ijk, a in P.terms() if ijk[2] % 3 != 2})


def soft(P):
    return P - hard(P)


def conv(P, Q):
    return [sum((P[i] * Q[k - i] for i in range(k + 1)), z) for k in range(N + 1)]


def prep(n, m):
    """Build radial and inverse Jacobi tables through order n and angular index m."""
    global N, M, rad, H, S
    N, M = n, m
    tr.cache_clear()
    S = d * x ** 2 / 2
    # D and inv are the series for epsilon R and its reciprocal.
    D = [2 * o, 3 * o]
    for j in range(2, N + 1):
        D.append(((8 if j == 2 else 0) - sum(D[i] * D[j - i] for i in range(1, j))) / 4)
    D[1] += d
    inv = [o / 2]
    for j in range(1, N + 1):
        inv.append(-sum(D[i] * inv[j - i] for i in range(1, j + 1)) / 2)
    # Initial values of the regular Bessel pair.
    qm = [o] + [z] * N
    q = [z] * (N + 1)
    # Start with the value and first derivative of the pressure.
    rad = []
    H = []
    for j in range(M + 1):
        l = 2 * j
        v = conv(inv, qm)
        u = [
            [z] * (N + 1),
            qm,
            [2 * v[k] + ((l - 1) * v[k - 1] if k else z) - q[k] for k in range(N + 1)],
        ]
        # rad[j][s] contains the order series for the s-th derivative of I_j at 0.
        # Pressure equation in A3 with denominators cleared.
        for a in range(j // 2 + 2 * N + 3):
            hh = u
            u = hh[1:]
            v = conv(inv, u[a + 1])
            v2 = conv(inv, conv(inv, u[a]))
            v3 = conv(inv, u[a - 1]) if a else [z] * (N + 1)
            v4 = conv(inv, conv(inv, u[a - 2])) if a > 1 else [z] * (N + 1)
            hh.append(
                [
                    -u[a][k]
                    + 2 * v[k]
                    - (
                        (2 * a + 1) * v[k - 1] + 2 * (1 - a - l) * v2[k - 1] + 2 * a * v3[k - 1]
                        if k >= 1
                        else z
                    )
                    - (
                        (a * a - 1 - l * (l - 2)) * v2[k - 2] + a * (a - 1) * v4[k - 2]
                        if k >= 2
                        else z
                    )
                    for k in range(N + 1)
                ]
            )
            u = hh
        rad.append(u)
        for mm in range(l, l + 2):
            vv = conv(inv, q)
            qm, q = q, [2 * vv[k] + (2 * mm * vv[k - 1] if k else 0) - qm[k] for k in range(N + 1)]

        # Inverse Jacobi coefficients.
        U = {-1: [z] * (N + 1), 0: [o] + [z] * N}
        for a in range(1, 2 * N + 1):
            U[a] = [z]
            for k in range(1, N + 1):
                U[a].append(
                    -(2 * j + a - 1) * U[a][-1]
                    + (a + j - 1) * b * U[a - 1][k - 1]
                    + (a - 1) * U[a - 2][k - 1]
                )
        H.append([[c * math.comb(j + l, j) for c in U[l]] for l in range(2 * N + 1)])


@functools.lru_cache(None)
def tr(r, k, m):
    """Transformed transfer coefficient for x^r, epsilon order k and derivative m."""
    if k == 0:
        u = [1, -1, 0][(r + m - 1) % 3]
        return (u * (-1 if m % 2 == 0 else 1) * x ** r) if m else z
    vals = []
    for j in range(max(0, r - 2 * k), min(M, r + 4 * k) + 1):
        v = z
        for l in range(max(0, r - j), 2 * k + 1):
            u = j + l - r
            if u % 2:
                continue
            y = u // 2
            total = sum((H[j][l][h] * rad[j][y + m][k - h] for h in range((l + 1) // 2, k + 1)), z)
            v += total * (d / 2) ** y / math.factorial(y)
        vals.append(v * x ** j)
    s = sum(vals, z)
    return capx(s * sum(S ** i / math.factorial(i) for i in range(3 * k + 1)), r + 4 * k)


def capx(P, D):
    return A.from_dict({ijk: a for ijk, a in P.terms() if ijk[2] <= D})


def dlim(P, K):
    return A.from_dict({ijk: a for ijk, a in P.terms() if ijk[1] <= K})


def eval_jet(h, K):
    F = tr(0, K, 0)
    DH = [o] + [z] * K
    for m in range(1, K + 1):
        DH = [z] + [sum((DH[j] * h[i - j] for j in range(i)), z) / m for i in range(1, K + 1)]
        for k in range(K - m + 1):
            if m == 1 and not k:
                continue
            for r, c in byx(DH[K - k]).items():
                F += c * tr(r, k, m)
    return F


def solve_exact():
    """Return the numerators and common base Q for the exact rows through order five."""
    prep(6, 36)
    D = o
    for j in range(5, 15, 3):
        D *= 1 + (j + 1) * d / (2 * (2 * j - 1) * (j - 2))
    Q = D * D
    h = [S] + [z] * N

    def val(h, K):
        F = tr(0, K, 0) * Q ** K
        DH = [o] + [z] * K
        for m in range(1, K + 1):
            DH = [z] + [sum((DH[j] * h[i - j] for j in range(i)), z) / m for i in range(1, K + 1)]
            for k in range(K - m + 1):
                if m == 1 and not k:
                    continue
                for r, c in byx(DH[K - k]).items():
                    F += c * tr(r, k, m) * Q ** k
        return F

    for k in range(1, N + 1):
        F = val(h, k)
        if k > 1:
            y = z
            for j, c in byx(soft(F)).items():
                a0 = (2 * j - 1) * (j - 2)
                q = 3 * c / ((2 * a0 + (j + 1) * d) * Q)
                assert q * (2 * a0 + (j + 1) * d) * Q == 3 * c
                y += q * x ** j
            h[k - 1] += y
            F = val(h, k)
        assert not soft(F)
        h[k] = sum(
            (co * (-1 if j % 3 == 0 else 1) * x ** j for j, co in byx(F).items() if j % 3 != 2), z
        )
    assert all(deg(h[i]) <= 4 * i for i in range(1, 6))
    return h[:6], Q
