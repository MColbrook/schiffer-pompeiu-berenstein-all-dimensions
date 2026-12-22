"""Positive Jacobi product and remote angular bounds for n = 2m+1 >= 9.

Use angular degree N (even) for primary(n,N). Other degree arguments
are Jacobi indices, equal to *half* the physical degree. Set exact=True
only for small cases. Numerical calculations require python-flint.
"""
from fractions import Fraction

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def _params(n, exact):
    assert n >= 9 and n % 2
    if exact:
        T = Fraction
    else:
        from flint import arb

        T = arb
    a = T(n - 3) / 4
    b = T(n - 5) / 4
    return a, b, a + b + 1, a - b


def abc(j, a, b, s, d):
    x = 2 * j + s
    return (
        2 * (j + a + 1) * (j + s) / (x * (x + 1)),
        -d * (s - 1) / ((x - 1) * (x + 1)),
        2 * j * (j + b) / (x * (x - 1)),
    )


def norms(n, last, exact=False):
    a, b, s, d = _params(n, exact)
    h = [s * 0 + 1]
    for j in range(last):
        h.append(
            h[-1]
            * ((j + 1) * (j + b + 1) * (2 * j + s))
            / ((j + a + 1) * (j + s) * (2 * j + s + 2))
        )
    return h


def _leading(j, a, s, exact):
    if exact:
        v = Fraction(1)
        for k in range(j):
            v *= (s + j + k) / (2 * (a + 1 + k))
        return v
    return (s + j).rising(j) / ((a + 1).rising(j) * (s * 0 + 2) ** j)


def product(n, m, l, exact=False):
    """Return (minimum index, list of coefficients of Z_m Z_l)."""
    if m > l:
        return product(n, l, m, exact)
    assert 0 <= m <= l
    a, b, s, d = _params(n, exact)
    r, t = l - m, l + m
    zero = s * 0
    if not m:
        return r, [zero + 1]
    Lm = _leading(m, a, s, exact)
    Ll = _leading(l, a, s, exact)
    ratio = zero + 1
    for j in range(r, l):
        ratio *= (j + 1) * (j + b + 1) * (2 * j + s) / ((j + a + 1) * (j + s) * (2 * j + s + 2))
    p = [None] * (2 * m + 1)
    p[0] = ratio * Lm * _leading(r, a, s, exact) / Ll
    p[-1] = Lm * Ll / _leading(t, a, s, exact)
    u = (t + s) ** 2

    def factors(j):
        C = d * sign(j) / (2 * ((2 * j + s) ** 2 - 1))
        D = abc(j + 1, a, b, s, d)[2] * (u - (j + 1) ** 2) * ((j + 1) ** 2 - r * r) / (j + 1)
        if j == r:
            return zero, C, D
        q = j - 1 + s
        B = abc(j - 1, a, b, s, d)[0] * (u - q ** 2) * (q ** 2 - r * r) / q
        return B, C, D

    # 4 G is an integer at these parameters. Choose the direction
    # using an exact integer for the sign, even in interval mode.
    s2 = n - 2
    S2 = m * (2 * m + s2) + l * (2 * l + s2)

    def sign(j):
        x2 = j * (2 * j + s2)
        return 3 * x2 ** 2 + (s2 - 2 - 2 * S2) * x2 - S2 * (s2 - 2) - (2 * t + s2) ** 2 * r ** 2

    j = r
    while j < t - 1 and sign(j) <= 0:
        B, C, D = factors(j)
        prev = zero if j == r else p[j - r - 1]
        p[j - r + 1] = (B * prev - C * p[j - r]) / D
        j += 1
    for k in range(t, j + 1, -1):
        assert sign(k) > 0
        B, C, D = factors(k)
        nxt = zero if k == t else p[k - r + 1]
        p[k - r - 1] = (C * p[k - r] + D * nxt) / B
    return r, p


def remote(n, m, exact=False):
    """Return max cosine-exponential coefficient for degree m."""
    a, b, s, d = _params(n, exact)
    z = s * 0
    v = _leading(m, a, s, exact) / (z + 2) ** m
    nxt = z
    for r in range(m, 0, -1):
        nxt, v = v, (2 * d * r * v + (m * (m + s) - (r + 1) * (r + 1 - s)) * nxt) / (
            (m - r + 1) * (m + r - 1 + s)
        )
    return max(v, nxt) if exact else v.max(nxt)


def remote_bound(n, N, L):
    """Upper bound on E_N times any E_l with physical even l >= L.
    Both N and L use even physical degrees. Requires python-flint."""
    from flint import arb

    assert N > 0 and N % 2 == 0 and L >= 0 and L % 2 == 0
    a, b, s, d = _params(n, False)
    m, u = N // 2, L // 2
    v = _leading(m, a, s, False) / arb(2) ** m
    nxt = arb(0)
    ratios = [arb(1)]
    for j in range(u, u + m):
        ratios.append(
            ratios[-1]
            * (j + a + 1)
            * (j + s)
            * (2 * j + s)
            / ((j + b + 1) * (j + 1) * (2 * j + s + 2))
        )
    upper = v * ratios[m].sqrt()
    for r in range(m, 0, -1):
        nxt, v = v, (2 * d * r * v + (m * (m + s) - (r + 1) * (r + 1 - s)) * nxt) / (
            (m - r + 1) * (m + r - 1 + s)
        )
        upper = upper.max(v * ratios[r - 1].sqrt())
    return (N + s) * upper


def primary(n, N, exact=False):
    """Return diagonal, all square products, all linear returns,
    and the limiting distant upper bound, in the (2j+nu)Z_j basis."""
    assert N % 2 == 0 and N >= 2
    a, b, s, d = _params(n, exact)
    m = N // 2
    _, p = product(n, m, m, exact)
    h = norms(n, 2 * m, exact)
    sq = [(N + s) ** 2 * q / (2 * i + s) for i, q in enumerate(p)]
    back = [(2 * i + s) * q * h[i] / h[m] for i, q in enumerate(p)]
    return sq[m], sq, back, (N + s) * remote(n, m, exact)


def _check():
    # Independent exact check by forward multiplication by x.
    def by_recurrence(n, m, l):
        a, b, s, d = _params(n, True)
        row = [Fraction(0)] * (l + m + 1)
        old = row[:]
        row[l] = Fraction(1)
        for j in range(m):
            A, B, C = abc(j, a, b, s, d)
            y = [-B * v - C * u for v, u in zip(row, old)]
            for k, q in enumerate(row):
                if not q:
                    continue
                x0, x1, x2 = abc(k, a, b, s, d)
                y[k + 1] += q * x0
                y[k] += q * x1
                if k:
                    y[k - 1] += q * x2
            old, row = row, [v / A for v in y]
        return row

    count = 0
    for n in (9, 11, 15, 31, 61, 101, 201):
        for m in range(12):
            for l in range(m, m + 6):
                r, p = product(n, m, l, True)
                assert all(v > 0 for v in p)
                assert sum(p) == 1
                assert p == by_recurrence(n, m, l)[r:]
                h = norms(n, l + m, True)
                v = remote(n, m, True)
                assert all(q * q * h[i] <= v * v * h[l] for i, q in enumerate(p, r))
                count += 1
    print(count, "exact Jacobi rows verified")
    from flint import ctx

    ctx.prec = 160
    for n, N in ((51, 6000), (101, 6002), (151, 10002)):
        b, sq, back, f = primary(n, N)
        assert b > 0 and sq[N // 2].overlaps(back[N // 2])
        print(n, N, b.str(14), f.str(14), remote_bound(n, N, 200 * N).str(14))


if __name__ == "__main__":
    _check()
