"""Uniform scalar comparisons for the common Dirichlet argument (p >= 100).

Run with assertions enabled. All tests use exact fractions. For p >= 500
the single cutoff inequality follows from the tabulated analytic bounds.
For 100 <= p < 500 it is checked separately at the certified finite fits.
"""
from fractions import Fraction as Q
from math import factorial


def exp_bounds(x):
    """Positive Taylor sum and geometric remainder after scaling to [0, 2]."""
    x = Q(x)
    assert x >= 0
    n = 1
    while x > 2:
        n *= 2
        x /= 2
    lo = sum(x ** k / factorial(k) for k in range(32))
    hi = lo + x ** 32 / factorial(32) / (1 - x / 33)
    return lo ** n, hi ** n


def exp_upper(x):
    return exp_bounds(x)[1]


def product(*factors):
    """Polynomial coefficients in ascending order."""
    result = [1]
    for factor in factors:
        nxt = [0] * (len(result) + len(factor) - 1)
        for i, a in enumerate(result):
            for j, b in enumerate(factor):
                nxt[i + j] += a * b
        result = nxt
    return result


# Universal upper bounds on 1/p, tau, tau/p, R/p and delta.
x, t = Q(1, 100), Q("1.815")
u, r, dmax = t * x, 2 + 5 * x, Q("5e-6")
w = Q("1.001")
# Universal lower bound on a, upper bounds on A-1, B D^{-1} and C.
a, A, B, C = 1 - x, Q(".0021"), Q(".066"), Q("4.27")


def graphs():
    assert Q(".001") * t / 4 < Q(".0005") and Q(".0005") * x <= dmax
    inv = 1 / (2 - Q("1.4") * x)
    assert Q("1.4") * inv < Q(".71") and 3 * inv < Q("1.55")
    assert 7 * inv + 9 * x * inv ** 2 < Q("3.7")
    # The inclusions under graph motion use e^(-v) >= 1-v, e^v <= 1/(1-v).
    assert (1 + dmax) * 2 * x < Q(1, 2) and 2 * x < Q(1, 2)
    growth = exp_upper(2 * Q(".72") * x)
    assert r ** 2 * growth < C and (1 + A) * growth / 4 < Q(".26")
    assert 8 * Q("1.6") ** 2 * x ** 2 < A
    assert 4 * Q("1.6") * x + 16 * x ** 2 / a < B
    assert B + 3 * A < Q(".141")
    assert 2 * a * Q(".72") ** 2 > 1


def flux():
    lam = 1 + Q(".0005") * x
    # Rellich and volume weights. The square avoids rounding a square root.
    assert lam * r ** 2 * exp_upper(Q("2.88")) < 2 * (Q(".859") * Q("7.2")) ** 2
    # L1 = p H1(B;h)/(R-H0(B;h)). L2 <= (J-1)L1+L1^2/p.
    assert Q("4.5") / (2 - 2 * u) < Q("2.3")
    assert Q("1.5") + Q("2.3") * t * x * x < Q("1.501")
    assert 8 * Q("2.3") ** 2 * u < Q(".77")
    # D >= 2+39/p on the high inputs. 1/sqrt(3) < .58.
    assert 3 * Q(".58") ** 2 > 1
    high = Q("9.2") * (1 + Q("1.501") / 2) * Q(".58") + Q(".77") * Q("1.75")
    assert high < Q("10.7")
    full = Q("9.2") * (1 + Q("1.501") / a) + 3 * Q(".77") + lam * r ** 2 * (2 + u) / a ** 2
    assert full < 35
    # With X=1/p, clear the high contraction denominator (2+39X)^2.
    lhs = product([1, -4 - Q("10.7") * t], [2, 39], [2, 39])
    rhs = product([1, Q(".0005")], [2, 5], [2, 5], [1, t], [1, t])
    gap = [(lhs[j] if j < len(lhs) else 0) - v for j, v in enumerate(rhs)]
    assert gap[0] == 0 and gap[1] == Q("27.796")
    assert all(c < 0 for c in gap[2:])
    # After division by X the minimum occurs at X=1/100.
    assert sum(c * x ** j for j, c in enumerate(gap[1:])) > Q("1.78")
    trace = (Q(35, 4) * (1 + Q(".77") * u) / 2 + Q(".72") * Q("1.77") * x) / (1 - u)
    assert Q("7.2") * trace < 34
    # 1-q_* < 1/3, J >= p, B <= 1.5, p >= 100.
    assert 1 - w / Q("1.5") < Q(1, 3)
    assert (Q(120 * 34, 10 ** 6) * Q("1.5") ** 20) ** 2 * x / 3 < Q(".784") ** 2
    print("Weighted high contraction <= 1-4/p. Flux comparison ratio < .784.")


def green():
    H = Q("1.4")
    assert 3 + 4 * ((1 - H * x / 2) ** -2 - 1) < Q("1.75") ** 2
    assert exp_upper(Q("1.75") * H + H / (2 - H * x)) < 24
    assert Q("1.65") + 1 / Q("1.65") > Q("2.25")
    root = Q("1.733")
    assert root ** 2 > 3
    assert Q("1.65") + x * (exp_upper(2 * root * H) - 1) / (2 * root) < Q("2.02")
    assert r ** 2 * Q("2.02") * exp_upper(Q("1.4")) < 8 ** 2 * (1 - dmax) * Q(".75") ** 2
    assert Q(".75") + Q(24, 120) < 1 - Q(".001") * t / 120


def traces():
    # Since 4/(p+2J) < 10/p, q_*<1 puts the shifted base below B.
    # Integrate H1(B) in the logarithm of the base.
    assert Q("1.4") + Q(4, 3) * x * Q("4.5") * t <= Q("1.5089") < Q("1.6")
    H, F = 2 * t, Q("1.6")
    v, Z = 1 - H * x / 2, 2 + x
    rate, slope = Q("2.31"), Q("1.4")
    # c_j>1 and (1/2+sqrt(Z^2-v^2))/v < rate at the cutoff.
    assert 4 * (2 - x) > r ** 2
    assert rate * v > Q(".5") and Z ** 2 - v ** 2 < (rate * v - Q(".5")) ** 2
    # In the derivative estimate Z>=1.5, v<=1.
    assert Q("1.5") ** 2 < slope ** 2 * v ** 2 * (Q("1.5") ** 2 - 1)
    assert Q(4, 3) + slope * (H + F + 1 / rate) < 10
    # Normalized backward remainder is increasing in tau by its series.
    cost = (
        (1 + 2 * (Q("1.5") + x)) ** 2
        * exp_upper(rate * F)
        * (exp_upper(rate * H) - 1 - rate * H)
        / (rate * t) ** 2
    )
    assert cost < 161952 < 2 * 10 ** 5
    assert rate * cost < 374109 < 5 * 10 ** 5
    print("Trace factors for the value and derivative < 161952 and 374109.")


def large_cutoff():
    # (42.7+11 log p)/p decreases. Check the floors B and sp^2.
    assert exp_bounds(Q("6.215"))[0] > 500
    assert exp_bounds(Q("10.31"))[0] > 30000
    assert w * exp_upper((Q("42.7") + 11 * Q("6.215")) / 500) < Q("1.25")
    assert w * exp_upper((Q("42.7") + 11 * Q("10.31")) / 30000) < Q("1.007")
    for p, base in [(500, Q("1.03")), (30000, Q("1.007"))]:
        assert w / (base * (1 - Q(10, p))) < 1 - Q(1, p)
    scale = Q("9.9e-7")
    assert Q(".00088") / 60 > scale
    ratio = 10 ** 12 / (exp_bounds(Q("42.7"))[0] * scale ** 2 * 500 ** 4)
    assert ratio < Q("4.67e-6")
    # Trial-to-zero bounds in both ranges.
    assert Q(".001") - 23 * Q("1.25e-6") >= Q(".00088")
    assert Q("1e-6") - 23 * Q("2e-14") >= scale
    movement = Q("1.25e-6")
    assert Q("1.16") + movement * t < Q("1.17") < Q("1.4")
    assert Q("2.34") + movement * t < 3 and Q("4.78") + movement * t < 7
    assert Q("1.79") + movement < 2 and Q("3.70") + movement < Q("4.5")
    assert Q(".45") - movement > Q(".1")
    v = 1 - Q("1.17") / 1000
    assert 2 + (1 / v - 1) + 2 * (1 / v ** 2 - 1) < Q("2.04")
    assert Q("2.04") * exp_upper(Q("2.04") * Q("1.17")) < 23
    print("Single cutoff inequality for p >= 500. Ratio < 4.67e-6.")


def dirichlet():
    # Projection to j <= ceil(p)-2, and the complementary radial floor.
    ratio = Q("1.4")
    assert 1 + (1 - 2 * x) / (1 + x) > ratio ** 2
    assert ratio ** (-4) / (1 - ratio ** (-2)) < 1
    assert 3 - 3 * x >= Q("2.97")
    assert Q(".141") + C / Q("2.97") ** 2 < Q(".63")
    assert 2 * (a - x) * Q(".715") ** 2 > 1
    assert Q(".715") * (C / a ** 2 + B + A) < Q("3.2")
    assert 2 * exp_upper(Q("1.44")) * Q("3.2") / 4 < Q("6.76")
    assert C * Q("6.76") < 29
    assert (Q("3.2") * dmax + 29) / (1 - Q(".63")) < 79
    assert dmax / a + Q(".72") * 79 < 60

    # D_j^2 eta_j decreases since (1+1/(j+1))^4 <= 1+15/(j+1).
    assert 15 < 100 - 2
    # Each length ratio down to ceil(1.2p) is >=1.3.
    assert 1 + (1 - 2 * x) / (Q("1.2") + x) > Q("1.3") ** 2
    # exp(.001(p+1)) * 1.3^(1-.2p) decreases for p >= 100.
    assert exp_upper(Q(".005")) < Q("1.3")
    assert Q("3.42") ** 2 * exp_upper(Q(".101")) / Q("1.3") ** 19 < Q(".1")
    assert Q("3.4") ** 2 + Q(".1") < 12
    assert 1 / a + Q(".72") * Q("3.2") / Q(".37") < 8
    assert Q(".72") * 29 * 12 / Q(".37") < 700
    print("Dirichlet derivative factors 60/delta, or 8 and 700/delta.")


def iteration():
    # Angular derivative losses across sigma_k - sigma_(k+1) = 2 h_k.
    h = Q(".000124")
    assert ((w - 1) - (w - 1) ** 2 / 2) / 8 > h
    elow = Q("2.718")
    lo, hi = exp_bounds(1)
    assert elow < lo < hi < Q("2.72")
    assert 1 + 4 * (1 + x) <= Q("5.04")
    for m, bound in [(1, 66), (2, 15000)]:
        assert Q("5.04") ** m + (1 + 2 * m * x / (elow * h)) ** m < bound

    # Absolute sums for the first-order system and Picard series.
    radial = exp_upper(2 * x)
    assert (1 + B + 2 / a + C * radial / a ** 2) / (1 - A) < 8
    assert C * radial / (1 - A) < Q("4.4")
    assert 8 * 66 * Q("2.72") < 1500
    assert radial - 1 < Q(".021")
    assert Q(".021") * C / (1 - A) < Q(".1")
    assert Q("4.4") + Q(".1") < 5
    cost = Q(".26")
    residual = (cost + 5 * cost ** 2) / Q(".999")
    assert residual < 1 and 1500 * residual < 1000
    assert (1000 + 8 * 15000) * dmax + 700 < 701

    # T_* < 16*10^(-12) delta^2 by the single cutoff inequality.
    assert r + Q("1.4") * x < Q("2.1")
    zrel, zmax = Q(".0002"), Q("1e-9")
    assert Q("16e-12") * (60 * 2 * 10 ** 5 + Q("2.1") * dmax * 5 * 10 ** 5) < zrel
    assert zrel * dmax <= zmax
    assert 701 * zrel < Q(1, 6) and 4 * 701 * zrel < Q(".561")
    assert 1500 * cost * zmax < Q(".001")
    assert cost / (1 - Q(1, 6)) == Q(".312")
    assert Q(".312") * zrel < 1
    shift = cost * zmax / (elow * h) ** 2 / (1 - Q(4, 6))
    assert shift < Q(".007")
    assert Q(".71") + Q(".312") * zmax < Q(".72")
    assert Q("1.55") + shift < Q("1.6") and Q("3.7") + shift < 4
    assert 16 * x < 1
    assert r * exp_upper(Q(".72") * x) < Q("2.1")
    assert Q("2.1") * Q(".312") * zrel * Q(".001") * x / 4 < Q(".1")
    print("Quadratic factor 701/delta. Initial error < .0002 delta.")
    print("Gap, angular moments, primary and curvature preserved.")


def verify():
    graphs()
    flux()
    green()
    traces()
    large_cutoff()
    dirichlet()
    iteration()
    print("All common transfer comparisons passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions. Do not use -O or -OO.")
    verify()
