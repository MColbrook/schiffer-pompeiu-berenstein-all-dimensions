"""Rational inequalities for the invariant Robin spectral gap."""

from fractions import Fraction as Q


if not __debug__:
    raise SystemExit("Assertions must be enabled")


def exp_upper(x):
    """Upper bound at nonnegative x, using a positive geometric tail."""
    assert x >= 0
    if x > 2:
        return exp_upper(x / 2) ** 2
    value = term = Q(1)
    for k in range(1, 45):
        term *= x / k
        value += term
    return value + term * x / (45 - x)


def check():
    # Use p=450 for all comparisons monotone in 1/p.
    p, tau, tiny = Q(450), Q("1.815"), Q("0.000001")
    u = tau / p
    a = 1 - 1 / p
    s0, s1, s2, s3 = map(Q, [".86", "1.33", "3.3", "6.2"])
    m0, m1, m2, m3 = map(Q, ["1.71", "2.64", "6.5", "12"])
    assert max(Q("9e-10"), Q("3e-12"), Q("1e-4") / 30000**2) * u / 10 < tiny
    assert min(Q("9e-10") * 450**2, Q("3e-12") * 500**2, Q("1e-4")) / 10 >= Q("7.5e-8")
    assert Q(111, 30000) > Q(".001")
    # Logarithm and multipliers.
    z = 1 / (2 - m0 * u)
    assert m0 * z < s0 and m1 * z < s1
    assert m2 * z + u * (z * m1) ** 2 < s2
    assert m3 * z + 3 * u * z * z * m1 * m2 + 2 * u * u * (z * m1) ** 3 < s3
    assert m0 * tau < Q("3.12") and 2 * m1 * tau < 10
    assert 2 * s1 * u < Q(".011")
    A0 = 8 * s1**2 * u
    A1 = 16 * s1 * s2 * u
    Ap = A0 + 2 * A1 / (p - 1)
    L = 4 * (s1 + s2 / p)
    K = 4 * (s1 + 3 * s2 / (p - 1) + 2 * s3 / (p - 1) ** 2)
    P0 = 4 * s1 * A1 * u / (p * (1 - A0 * u))
    c = (2 + 5 / p) ** 2 * (1 + tiny)
    G = m0 + 2 * m1 / (p - 1)
    Cp = c * G * (1 + G * u / 4)
    interior = 4 * Ap + 2 * K + Cp / a**2
    boundary = ((L + 2 * A0 + P0) / a + (K + L / a) / 2) / (1 - A0 * u)
    assert A0 * u < Q(".001") and (L + P0) * u < Q(".022")
    assert interior + boundary < Q("28.921")
    print("perturbation coefficient", float(interior + boundary))
    # Graph, Rellich, and unweighted estimate.
    r = Q("3.12")
    upper = 2 + (5 + r) / p
    lower = 2 - r / p
    Hm, Hp = Q(".978"), Q("1.015")
    assert (1 + a - (L + P0) * u) / (upper * Q("1.001")) > Hm
    assert (2 + (L + P0) * u) / lower < Hp
    assert lower / Q("1.001") > 1
    assert exp_upper(s0 * tau) < Q("4.8")
    assert Q("1.001") * exp_upper(2 * s0 * tau) < 23
    rel = 23 * (upper * (1 + tiny + Hp**2) + 100 * Hp**2 / p**2 - 2 * a * Hm) / (2 * (1 - tiny))
    assert rel < 5**2
    factor2 = (c * Q("4.8") / (1 - 30 * u)) ** 2 / (2 * a)
    assert factor2 < 16**2 and 5**2 * factor2 < 80**2
    print("Rellich coefficient squared", float(rel))
    # High angular modes, including the tail of Bf.
    assert c / (a + Q("1.2")) ** 2 + 30 * u < Q(".96")
    assert (750 + A0 * (1 + 750 * u)) / a < 760
    # Synthesis and moment map.
    k = Q("1.15")
    assert 3**2 / lower**2 - 1 < k**2 and (2 / lower) ** 2 < 2
    assert 1 / lower < Q(".51") and Q("1.5") * exp_upper(k * r) < 55
    assert Q("4.8") * 55 * (k + Q(".51") + Hp + 30 / (p * lower**2)) < 800
    assert Q("1.65") ** 2 - Q("2.25") * Q("1.65") + 1 > 0
    synth = Q("1.65") * (1 + Q("2.5") / p + exp_upper(2 * k * r) / (4 * k * p))
    assert synth < Q("1.7") ** 2
    print("synthesis bound squared", float(synth))

    # At the lower endpoints of the three ranges the squared upper
    # bounds for the ratios are rational (including the last power).
    def tail_squared(p0, s, decay):
        return (800 * 760 * 80 * decay / s) ** 2 / p0

    for p0, coef, s, bound in [(450, 99, "9e-10", ".021"), (500, 111, "3e-12", ".048")]:
        # The reciprocal of a lower Taylor bound at x bounds exp(-x).
        x = Q(coef) * (Q(".4") - 1 / Q(p0))
        val = term = Q(1)
        for k in range(1, 141):
            term *= x / k
            val += term
        ratio = tail_squared(p0, Q(s), 1 / val)
        assert ratio < Q(bound) ** 2
        print("tail ratio squared at", p0, float(ratio))
    p0 = 30000
    assert Q(3, 2 * p0) < Q(".4") * Q(".006") / Q("1.006")
    ratio = tail_squared(p0, Q("1e-4") / p0**2, Q("1.006") ** (-11999))
    assert ratio < Q("2e-13") ** 2
    print("tail ratio squared at", p0, float(ratio))
    assert 1 - Q(".048") / 800 > Q(".99")
    assert Q("1.7") * 5 / 10 + Q(".048") < Q(".99")
    # Forced problem.
    eta = Q(".011")
    C = Q("11.5")
    assert C * (1 + 2 * eta) ** 2 / (a * (1 - eta)) < Q("3.5") ** 2
    assert C * Q("1.001") ** 2 / Q(".978") < Q("3.5") ** 2
    assert Q("3.5") ** 2 * (1 + tiny) < Q("3.6") ** 2
    assert 16 * Q("3.6") + 2 * tiny < 60
    assert 1 / (1 - 30 * u) < 2
    print("all gap comparisons passed")


if __name__ == "__main__":
    check()
