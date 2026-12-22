"""Rational comparisons in the proof of (M6)."""
from fractions import Fraction
from math import comb, factorial


def check():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    q = Fraction
    m = 2000  # all upper bounds below use m >= 2000 and X >= M >= m
    C0, C1 = q("35.25"), q("48.25")
    D = q("1.025")
    assert 1 + (C1 + 1) / m < D
    jmin = q(".86")
    assert 1 - D * q(".13") > jmin and q("1.5") + D * q(".13") < q("1.64")
    x = jmin * m
    assert x / (2 * x - 1) < q(".501") < q(".51")
    # At j=J-1, use m*((1+1/(m-1))**3-1) decreasing in m.
    assert q(".501") * m * ((1 + q(1, m - 1)) ** 3 - 1) < q("1.6")
    assert ((q("1.6") * D + q(".51") * m / (m - 1)) / (4 * C0 * (1 - q(1, m))) + q(".001")) < q(
        ".017"
    )
    assert 1 / (2 * D) + 1 / (8 * D ** 2) - q(1, 2) > q(".1")
    # At j=J+1 the lower bound on G uses 2m-j+1 > m/2.
    assert 3 * q(".501") < q("1.6")
    assert q("1.6") / (1 - q("1.6") / m) < q("1.61")
    assert 1 + q(1, 2 * m) < q("1.001")
    assert q("1.61") * D / (4 * C0) + q("1.001") / 1000 < q(".017")
    assert 1 / (2 - q(".034") - (C1 / m) ** 2) < q(".52")
    # Within .13d of the maximum, d/X < .52.
    assert q(".13") * q(".52") < q(".07")
    assert q(".501") * D * (1 / q(".36") + 1 / jmin) < q("2.1")
    assert q(".501") * D * m * ((1 + 1 / x) ** 3 - 1) < q("2.1")
    assert (1 + q("1.07")) / 2 < q("1.04")
    z = q("1.07") * C1
    assert q(".02") + q("1.04") * q(".13") + z / 1000 < q(".21")
    factor = 4 * z / (1 - q(".21") ** 2)
    assert q(".51") / q(".93") < q(".55")
    assert factor * q(".02") + q(".55") < 5
    assert factor * 2 * q("1.04") < 480
    assert q("2.1") * q(".065") * q("1.07") / q(".93") < 1
    # Integrate 1-y+y**2/2-y**3/6 with y=5.24t+240t**2.
    z, f = q(".065"), q("5.24")
    assert 5 + q(240, 1000) == f
    bound = 2 * sum(
        q((-1) ** k * comb(k, j) * 240 ** j, factorial(k) * (k + j + 1))
        * f ** (k - j)
        * z ** (k + j + 1)
        for k in range(4)
        for j in range(k + 1)
    )
    assert bound - q(".001") > q(".08126") > q(1, 13)
    print("The near-column comparisons and cubic integral in (M6) passed.")


if __name__ == "__main__":
    check()
