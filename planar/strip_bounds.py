"""Shared exact strip comparisons in Sections 2 and 4."""
from fractions import Fraction as Q
from math import factorial

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

C = Q("1.16")
ANGULAR = Q("1.00001")


def exp_bounds(x):
    """Taylor sum through degree 35 and a geometric remainder."""
    x = Q(x)
    assert 0 < x < 37
    lo = sum(x ** j / factorial(j) for j in range(36))
    return lo, lo + x ** 36 / factorial(36) / (1 - x / 37)


def check_kernels():
    e, E = exp_bounds(1)
    assert Q("2.718") < e < E < Q("2.72")
    assert (E + 1 / e) / 2 < Q("1.55") and (E - 1 / E) / 2 < Q("1.18")
    assert ANGULAR - 1 / Q("4.001") ** 2 < 1
    assert C ** 2 > Q(4, 3) and Q(4, 3) < Q("1.34")
    assert C < Q("1.18")
    assert Q(4, 27) / 4 < Q(".0375")
    assert Q(4, 27) + 1 / e < Q(".52") and Q(1, 2) + 1 / e < 1


def majorant(L, v, f, k):
    """Bound the forcing. f is the total norm and k is its high part."""
    assert min(L, v, f, k) >= 0
    h, r = L + C * k, v + C * k
    assert 2 * h < 1
    D = 1 / (1 - 2 * h)
    X = L / 4 + Q("1.18") * v + Q(".0375") * h + 2 * f
    F = Q("1.55") * L + Q("1.18") * f + C * k
    F0 = X + 2 * h
    B = 2 * L * F + 2 * C * k * F0
    C1 = D * F0 + D ** 2 * B
    nr = (D ** 2 - 1) * X + 4 * h ** 2 * D ** 2 + B * D ** 3
    ns = ANGULAR * (
        Q(".52") * r * D * F0
        + D * (2 * r * (Q("1.55") * v + Q("1.18") * f) + 2 * D * F0 * r ** 2 + (1 + C1) * r ** 2)
    )
    q = 1 / (1 - (1 + h) / 4851)
    return (
        nr
        + ns
        + q * (1 + D * F) / 4851
        + (q ** 2 - 1) * (ANGULAR * (Q("1.18") * v + Q("1.34") * f) + ns)
    )


def at_corner(L, v, f, k):
    """Positive Taylor coefficients justify partial forward differences."""
    point = [L, v, f, k]
    value = majorant(*point)
    step = Q("1e-5")
    partials = []
    for j in range(4):
        y = point.copy()
        y[j] += step
        partials.append((majorant(*y) - value) / step)
    return value, partials
