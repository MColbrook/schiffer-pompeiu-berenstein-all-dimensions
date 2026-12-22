"""Rational bounds common to the surface-moment and collar arguments."""

from fractions import Fraction as F
from math import factorial


def exp_bounds(x):
    x = F(x)
    assert 0 <= x < 37
    lo = sum(x**j / factorial(j) for j in range(36))
    return lo, lo + x**36 / factorial(36) / (1 - x / 37)


def collar(t):
    a = F("1.001")
    B = 1 / (1 - (1 + t) / 1500000)
    I = 1 / (1 - 2 * t)
    C = F("1.25") * t * I
    X = (F("1.75") * t + 2 * t * C) * I
    nr = (I**2 - 1) * F("1.25") * t + t * t * I**2 + F("2.5") * t * t * I**3
    ns = a * (C * t + I * (2 * t * t + 4 * C * t * t + (X + F(".25")) * t * t))
    N = nr + ns + F(".000025") * B * (1 + C) + (B * B - 1) * (a * t + ns)
    z = 4 * a * t * t / (1 - 2 * t / 1500000) ** 2
    p = (1 + 4 * t) * z / 2 / (1 - z)
    return 2 * N + 3 * p


def surface(y):
    m = 1 + y + F("1.51") * y**2 + F(".51") * y**3 + 8 * y**4 / (1 - y)
    b = 1 + F("2.005") * y * y / ((1 - y / 750000) ** 2 - F("4.01") * y * y)
    return m * b - 1 - y - F("3.515") * y * y - (F("2.515") + F("4.01") / 750000) * y**3


def check():
    assert __debug__
    t = F(".0011")
    h = F(".00028")
    e, E = exp_bounds(1)
    assert (E + 1 / e) / 2 < F("1.55") and (E - 1 / E) / 2 < F("1.18")
    assert F("1.001") ** 2 * F("1.18") < F("1.55")
    assert 2 / (1 - 1 / exp_bounds("1.732")[0]) / F(".866") < 3
    dx = F("1e-8")
    L = (collar(t + dx) - collar(t)) / dx
    assert collar(t) + F("3.10") * h < t
    assert L < F(".09") and L * F("1.55") / (1 - L) < F(".16")
    y = F(".0003")
    assert surface(y) < 40 * y**4
    assert (surface(y + dx) - surface(y)) / dx < 160 * y**3
    assert F("2.516") + 40 * y < 3 and 3 * F("2.516") + 160 * y < 9
    assert exp_bounds(".5")[1] < F("1.65")
    assert 1 / (1 - 1 / e) < F("1.6")
    assert 64 / e**2 < 9
    print("collar", float(collar(t) + F("3.10") * h), "Lipschitz", float(L))
    print(
        "fourth-order remainder constants",
        float(surface(y) / y**4),
        float((surface(y + dx) - surface(y)) / dx / y**3),
    )


if __name__ == "__main__":
    check()
