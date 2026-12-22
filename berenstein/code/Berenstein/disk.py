"""Berenstein disk data and pole products."""

from flint import arb as B
from flint import ctx

ctx.prec = 288


def floor(x):
    return int(x.floor().unique_fmpz())


def root(n, k):
    nu = B(n) / 2 - 1
    z = B.pi() * (k + (n - 3) / B(4))
    r = z - (nu**2 - B(1) / 4) / (2 * z)
    for _ in range(5):
        r = (r + r.bessel_j(nu) / r.bessel_j(nu + 1)).mid()
    e = B(2) ** -220
    a, b = r - e, r + e
    assert a.bessel_j(nu) * b.bessel_j(nu) < 0
    return a.union(b)


def prim(n, N, k):
    R = root(n, k)
    assert 3 <= n <= 400 and n / R < B("0.00005") and 750000 < R < 2**34
    assert N >= 1600 and N % 2 == 0 and 600 * N < R and N < 2**22
    last = 2 * floor((R - B(n - 2) / 2) / 2)
    assert last + B(n - 2) / 2 < R < last + 2 + B(n - 2) / 2
    C = floor(2**181 / R)
    assert C < 2**181 / R < C + 1
    a, b = 0, 1 << 166
    for i in range(2, N + 1):
        a, b = b, ((n + 2 * i - 4) * C * b >> 181) - a
        assert abs(b) < 2**169
    x, y = B(a, 2**41), B(b, 2**41)
    d = x / y + (1 - N) / R
    assert 0 < abs(d) < B("1e-6")
    return R, d, last, C


def beta0(n, N, s=1):
    assert N % (2 * s) == 0 and (s == 1 or (n % 2 == 0 and s == 2))
    v = B(n - 2) / (2 * s)
    P = N // s
    m = P // 2
    beta = (P + v) ** 2 * (2 * v).gamma() / v.gamma() ** 2
    beta *= (3 * m + 2 * v).gamma() / (3 * m + v + 1).gamma()
    beta *= ((m + v).gamma() / B(m + 1).gamma()) ** 3
    beta *= (B(P + 1).gamma() / (P + 2 * v).gamma()) ** 2
    if n == 3:
        beta *= (2 * P + 1) ** B(".5") / (P + v)
    return beta
