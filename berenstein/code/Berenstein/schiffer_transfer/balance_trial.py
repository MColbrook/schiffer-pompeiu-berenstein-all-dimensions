"""Enclose the low modes and the analytic tails of a dyadic trial."""

from balance_fit import HERE, A, Trial, ctx, fit, gap
from flint import arb_poly as Pol, arb_series as Series

ROOT = HERE / "balanced_data"
if not __debug__:
    raise RuntimeError("Assertions required")


def shape(a):
    def triple(s):
        b = [(i, abs(x) * A(s) ** i) for i, x in a]
        return [sum(i**j * u for i, u in b) for j in range(3)]

    h, k, m = triple("1.41")
    c = abs(dict(a)[2])
    return triple("1.15") + [
        h,
        k,
        m,
        h - (A("1.41") ** 2 - A("1.48")) * c,
        k - (2 * A("1.41") ** 2 - A("2.38")) * c,
    ]


def normal(n, j, depth):
    return A(1).max((A(n) / 2 + 2 * j) / (n - A(depth)))


def common(n, K, Q, R):
    inv = 1 / R
    v = inv**2
    eig = 2 * (K - 1) * (n - 2 + 2 * (K - 1))
    S = [A(1), A(1)]
    for k in range(Q - 1):
        u = (k * (n - k) - n + 1) * v - 1
        z = abs(n - 1 - 2 * k) * inv * (k + 1) * S[-1] + abs(u).max(abs(u + eig * v)) * S[-2]
        if k >= 1:
            z += 2 * inv * S[-3]
        if k >= 2:
            z += v * S[-4]
        S.append(z / ((k + 1) * (k + 2)))
    return S


def tail(f, h):
    n, K, Q, R = f.n, f.K, f.Q, f.R
    ctx.cap = K
    L = f.base * (A(n - n // 2) / (n // 2)).sqrt()
    H = [abs(a).upper() for a in h.coeffs()]
    P = Pol(H)
    B = gap.parts(Series([0, 1]), Series(H), Series(P.derivative().coeffs()), R, n, f.b, True)[0]
    A0, A1 = P(L), P.derivative()(L)
    if not (A0 < A("2.5") and A1 < 10):
        raise ArithmeticError("large monomial norm")
    large = gap.parts(L, A0, A1, R, n, f.b, True)[0]
    S = common(n, K, Q, R)
    mass = large * Pol(S)(A0)
    v = Series([S[Q]])
    z = Series(H)
    for k in range(Q - 1, -1, -1):
        v = v * z + S[k]
    v = v * B
    assert v.prec == K
    kept = Pol([v[j] for j in range(K)])(L)
    high = A("1e6")
    for t in (10, 15, 20, 25, 30, 35, 40):
        rate = normal(n, K - 1, t)
        high = high.min(
            A("1.5") * (t * rate).exp() * (1 - t / R) ** (-A(n - 1) / 2) * (A0 / t) ** (Q + 1)
        )
    assert high < A("1e6")
    return (mass - kept + large * high).upper()


def pole(f, h):
    return [
        (i, sum(h[k] * v for k, v in zip(f.idx, row) if k >= i))
        for i, row in zip(f.idx, f.proj)
        if i <= h.degree()
    ]


def big_tail(n, pole_h, K, base, depth):
    p = A(n) / 2
    best = A("1e100")
    for m in range(27, 65):
        s = A(m) / 20
        H = sum(abs(v) * s**i for i, v in pole_h)
        if not H < 12:
            continue
        deriv = sum(i * abs(v) * s**i for i, v in pole_h) / p
        square = 2 * deriv**2 * (1 - H / n) ** -2
        if not square < A(".8"):
            continue
        B = 2 - (1 - square).sqrt()
        E = (1 - H / n) ** (-A(n - 1) / 2)
        t = depth + H
        r = t.max(A(6))
        rate = normal(n, K, r)
        ratio = (A(1) + 1 / p) * (base / s) * (2 * t / (n - r)).exp()
        if not ratio < A(".95"):
            continue
        best = best.min(4 * E * B * (1 + K / p) * (t * rate).exp() * (base / s) ** K / (1 - ratio))
    assert best < A("1e90")
    return best.upper()


def replay(f, h, I=None, depth=4):
    n, K, R = f.n, f.K, f.R
    p = A(n) / 2
    I = I if I is not None else (n + 1) // 2
    assert f.base > 1 and I > 0 and n < R < n + 5 and 2 * (I - 1) + p - 1 > R
    assert 0 < h.degree() < K and f.prec >= 256 and 0 < depth <= 6
    if f.step == 2:
        assert all(h[k] == 0 for k in range(1, K, 2))
    assert abs(h(A(1)) - h(A(0))) > A(".3") * abs(f.d)
    a = pole(f, h)
    errors = tail(f, h)
    r = f.evaluate(h)
    low = sum((abs(v) for i, v in zip(f.idx, r) if i < I), A(0))
    high = A(0)
    mx = A(1)
    for i, v in zip(f.idx, r):
        if i < I:
            continue
        rate = normal(n, i, depth)
        cost = (1 + i / p) * (2 + rate) * (depth * rate).exp()
        high += abs(v) * cost
        mx = mx.max(cost)
    big = big_tail(n, a, K, f.base, depth)
    return [q.upper() for q in (low, high, errors * mx, big)], a


def job(n, K, Q, prec, data):
    f = Trial(n, K=K, Q=Q, prec=prec, base="1.005")
    h = Pol([A(int(m)) * A(2) ** e for m, e in data["dyadics"]])
    assert fit.record(f, h) == data
    bounds, a = replay(f, h)
    return f, h, bounds, a
