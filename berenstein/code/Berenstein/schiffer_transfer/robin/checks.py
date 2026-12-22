"""Weights and Newton bounds for the retained equations."""

from fractions import Fraction as Q
from math import prod
from gap import exp_upper as exp

if not __debug__:
    raise RuntimeError("Assertions must be enabled")


def log_lo_hi(x):
    # log(x) = 2 atanh((x-1)/(x+1))
    y = (x - 1) / (x + 1)
    assert abs(y) < 1
    t, total = y, Q(0)
    for k in range(1, 101, 2):
        total += 2 * t / k
        t *= y * y
    error = 2 * abs(t) / (101 * (1 - y * y))
    return total - error, total + error


def entropy(x, j):
    return ((1 + x) * log_lo_hi(1 + x)[j] - x * log_lo_hi(x)[1 - j]) / 2


def weights():
    ratios = []
    for n in range(900, 1000):
        p, J = Q(n, 2), n // 2
        lo, hi = 196 * n // 2000, (218 * n + 1999) // 2000
        v2 = Q("1.45") ** (2 * lo) * prod(
            Q(n + 4 * i - 2, n + 4 * i + 2) * Q(J + 2 * i, n - J + 2 * i) * (i + 1) / (p - 1 + i)
            for i in range(lo, hi)
        )
        ratio = v2 / Q("1.249") ** (2 * hi)
        assert ratio > 1
        ratios.append((ratio, n))
    minimum, dimension = min(ratios)
    print("V comparison 900 <= n < 1000: minimum ratio", float(minimum), "at n =", dimension)
    assert exp(Q(99, 450)) < Q("1.249")
    assert Q("1.00112") * exp(Q(99, 450)) < Q("1.251")
    table = [
        (500, 196, 218, "1.25"),
        (625, 192, 222, "1.20039"),
        (750, 189, 225, "1.16771"),
        (1000, 185, 229, "1.12716"),
        (1500, 180, 232, "1.08666"),
        (3000, 176, 237, "1.04561"),
    ]
    for p0, a, b, r in table:
        r = Q(r)
        l = Q(a, 1000) - Q(1, p0)
        c = Q(b, 1000) + Q(1, p0)
        xi = 1 / (4 * p0 * (Q(".5") + l) - 1)
        margin = (
            l * log_lo_hi(Q("1.45"))[0]
            - c * log_lo_hi(r)[1]
            - entropy(c, 1)
            + entropy(l, 0)
            - xi * (c - l)
        )
        assert margin > Q(".000043")
        assert r >= max(exp(Q(111, p0)), Q("1.045"))
        assert exp(Q(111, p0)) * Q("1.00112") < Q("1.251")
        print("V comparison", p0, float(margin))
    assert Q("1.006") ** 2 * 57 < Q("1.16") ** 2 * 43


def fit():
    p, tau = Q(450), Q("1.815")
    assert 4 * 500 * 10**18 < Q("5e10") ** 2
    assert 30000 < (Q("5e13") * Q("3.5e-12")) ** 2
    z = Q("1.68")
    assert (Q("1.45") + 1 / (4 * Q("1.45"))) * Q("1.00112") < z
    eps = 7 * 30000 * Q("1e-20")
    assert eps <= Q("2.1e-15")
    assert (Q("1.62") + eps / p) * tau < Q("3.12")
    assert (Q("3.3") + eps) * tau / p < Q(".014")
    assert (
        (1 + Q(".0023") * z + z * z) * (Q("3.3") / z) ** 2 + 4 * Q("3.3") * eps + 2 * eps**2
    ) < 18
    h = Q("3.12")
    R = 2 * p - h
    C, B, S, G = Q("1.01"), Q("1.001"), 18 * (tau / p) ** 2, Q(".014")
    assert (2 * p / R) ** 2 < C and 1 / (1 - C * S) < B
    b1 = B * C * (2 * G + S / R)
    assert b1 < Q(".03")
    assert B * (C * (2 + 8 * G / R + 3 * S / R**2) + b1**2) < Q("2.1")
    k = Q("1.15")
    assert Q("1.25") + Q("2.25") * ((2 * p / R) ** 2 - 1) < k * k
    assert exp(h * p / R) < Q("4.8") and p / R < Q(".51")
    F = Q("1.5") * Q("4.8") * exp(k * h)
    for i, limit in enumerate([270, 450, 800]):
        assert F * (k + Q(".51")) ** i < limit
    assert 7 * (B * 800 + 2 * Q(".03") * 450 + Q("2.1") * 270) < 10000
    assert Q("5e13") * 10000 * Q("1e-20") <= Q(".005")
    assert max(Q("5e10") * Q("1e-31"), Q("5e13") * Q("1e-36")) <= Q("5e-21")
    extra = Q("3e-7")
    assert 30000**3 * Q("1e-20") <= extra
    for x, m0, m1, m2, m3, r in [
        ("1.251", Q("1.62"), "3.3", "7.3", "12.5", "1.68"),
        ("1.16", Q("1.16") ** 2 / 2 + Q(250, 30000), "4.5", "10", "10", "2.04"),
    ]:
        v = Q(x) / Q("2.04")
        assert 2 * v >= 1 and 3 * v / 2 < 1
        assert m0 + extra < Q("1.71") and Q(x) / Q(r) * Q(m1) + extra < Q("2.64")
        assert Q(x) / Q(r) * Q(m2) + extra < Q("6.5") and 2 * v * v * Q(m3) + extra < 12
    # Direct L2 bounds for retained directions
    u, v, s = Q("1.415"), 10 / (2 * p), 100 / (2 * p) ** 2
    assert u * u > 2 and C * (u * v + s / R) < Q(".03")
    assert C * (u + 2 * (1 + u) * v / R + 3 * s / R**2) + Q(".03") ** 2 < 2
    assert B * 800 + 2 * Q(".03") * 450 + 2 * 270 < 10000
    assert Q("1e-9") - Q("1e-16") > Q("9e-10")
    assert Q("3.5e-12") - Q("1e-16") > Q("3e-12")
    assert Q(1, 6750) - 10000 * Q("1.5e-26") * 30000**2 > Q("1e-4")
    print("finite Newton and fitted graph inputs passed")


if __name__ == "__main__":
    weights()
    fit()
