"""Exact rational comparisons for the geometric weights in Section 13.

Each row applies to the full range p >= P. Run with assertions enabled.
"""

from fractions import Fraction as Q
from math import lcm

if not __debug__:
    raise RuntimeError("Enable assertions.")

tiers = (
    (500, 196, 218, "1.25"),
    (625, 192, 222, "1.20039"),
    (750, 189, 225, "1.16771"),
    (1000, 185, 229, "1.12716"),
    (1500, 180, 232, "1.08666"),
    (3000, 176, 237, "1.04561"),
)


def exp_upper(x):
    """Geometric remainder after degrees 0 through 120."""
    assert 0 < x < 122
    term = total = Q(1)
    for k in range(1, 121):
        term *= x / k
        total += term
    return total + term * x / 121 / (1 - x / 122)


def exact_power(q, exponent):
    assert exponent.denominator == 1
    return q**exponent.numerator


def check():
    g, h = Q("1.45"), Q("1.03")
    E = exp_upper(Q("42.71"))
    for P, l, m, value in tiers:
        s = Q(value)
        a = Q(l, 1000) - Q(1, P)
        b = Q(m, 1000) + Q(1, P)
        delta = 1 / (4 * P * (Q(".5") + a) - 1)
        assert 0 < a < b < 1 and l * P >= 98000 and m > l
        assert h <= s < g and (s / Q("1.001")) ** P > E * P**11
        D = 2 * lcm(1000, P)

        def F(v):
            return exact_power(1 + v, (1 + v) * D / 2) / exact_power(v, v * D / 2)

        lhs = exact_power(g, a * D) * F(a) / (exact_power(s, b * D) * F(b))
        assert lhs > exp_upper(D * (delta * (b - a) + Q(".000043")))
        print(P, l, m, value, "passed")
    assert g * g > 2 and h**196 > 98 and 98 * h * h > 99
    print("All geometric plateau inequalities passed.")


if __name__ == "__main__":
    check()
