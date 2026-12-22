"""Uniform collar, field and trace inequalities for dimensions below 900."""

import sys
from fractions import Fraction as F
from pathlib import Path

from flint import arb as A
from flint import ctx

if not __debug__:
    raise RuntimeError("Assertions required")


def small():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from bounds import collar, surface

    t = F(".01")
    h = F("1e-8")
    slope = (collar(t + h) - collar(t)) / h
    assert slope < F(".638") and collar(t) < F(".003175")
    assert F("3.10") * F(".00215") + collar(t) < t
    assert F("1.55") * slope / (1 - slope) < F("2.75")
    assert surface(t) < F("19.25") * t**4
    assert (surface(t + h) - surface(t)) / h < F("77.17") * t**3
    assert F("2.516") + 20 * t < 3 and 3 * F("2.516") + 80 * t < 9
    assert A("3.51") * 1201 * A("-22.5").exp() < A("1e-6")
    assert 10**10 * A(-75).exp() < A("1e-21")
    assert A(".08") * A("2.75") + 10**10 * 2**152 * 15 * A(-200).exp() < A(".23")
    print("Collar and Taylor bounds passed.")


def balanced():
    assert A("1.005") * A(".125").exp() < A("1.15")
    assert A("1.005") * (A(".30") + A("3.25") / 90).exp() < A("1.41")
    for pars in [
        ("2.6", "6", "24", "2.10", "4.50", ".02953", "1.076", ".0096", "3.8", "8.1", ".79"),
        ("1.65", "3.8", "12", "1.65", "3.8", ".01859", "1.065", ".0038", "2.33", "4.9", ".53"),
    ]:
        h, j, l, m, k, d, c, u, e, t, a = map(A, pars)
        assert (1 - h / 180) ** -2 - 1 < d
        assert d + (A(180) / 176) ** 2 < c
        assert 2 * c * (j / 90) ** 2 < u
        assert A("1.01") * (90 * h / (180 - h)).exp() < e
        assert (
            A("1.18") * h
            + A("1.16") * (h + 4 * u) / (1 - u)
            + (4 + h) / (1 - u) * (A("2.25") * d + c * (3 * j / 90 + l / 8100))
        ) < t
        err = (
            (4 + h)
            / (1 - u)
            * (A("1.91") * d + u + c * (A("2.77") * k / 90 + l / (A("1.05") * 8100)))
        )
        err += A("1.5") * k / (A("1.05") * 90) + 4 * A("1.91") / (176 * A("1.05"))
        assert err < 2 * a
    c = A("1.076")
    assert (
        A(3) / 180
        + A("2.6") / (2 * A("177.4"))
        + c * (A(2) * (A(6) / 90) ** 2 / A("177.4") + A("1.01") * 6 / 90 * A(".006"))
    ) < A(".025")
    assert A(".525") + c * (A(6) / 90 + A(24) / 8100) < A(".60")
    assert 4 * A("7.54").exp() < 7600
    k = ((A(269) ** 2 - A(".25")) / 185**2 - 1).sqrt()
    assert k > A("1.05") and 2 / k < A("1.91")
    a = (1 + A("1.91") * ((A(176) / 172) ** 2 - 1)).sqrt()
    x = (8 * a * A("1.05")).exp()
    assert a * (x + 1) / (x - 1) < A("1.048")
    assert (A("2.20") + A("1.8") + A("2.8") * A("3.82")) / (A("1.8") - A("1.19")) < 25
    assert A("1.19") * 25 + A("2.20") < 32
    assert A("3.8") * (1 + A("1.91") * 57 * A("1.03") / 2 + A(".2")) < 230
    w = 4 - A("1.65") - 2 * A(".53") - 4 * A(".024")
    assert 16 / w < 14 and (A("10.88") + A("3.82") * A("1.03")) / w < 13 and A("3.82") * 5 / w < 16
    assert A("1.455") * (14 + 16 * 7600) + 4 * 7600 < 210000
    assert A("1.455") * 72 + 18 * A(".7475").exp() < 150
    print("Balanced field and trace bounds passed.")


def recovery():
    rate = A("2.56")
    normal = A("1.5") * (4 * rate).exp()
    assert normal < 43000 and rate * normal < 110000
    assert (
        110000
        + A("1.065")
        * (43000 * (2 * A(".043") + A(".044")) + (110000 + A(86000) / 176) * A(".0036"))
        < 120000
    )
    feedback = 91 * 230 * 152000 * A("-25.5").exp()
    assert feedback < A(".027")
    assert (9 * 200000 + 91 * 230 + 1) / (1 - feedback) < 2000000
    assert 9 / (1 - feedback) < 11 and 231 / (1 - feedback) < 250
    assert A("1.04") * 2 * A(".143") ** 2 < A(".045")
    assert 15 * (A("9.65") + A("9.65") * (A("2.04") + A("1.04") * A(".43")) / A(".955")) < 600
    e = A("4.35") * A("1.05")
    assert 4 * e.exp() / (1 - A("1.005") / A("1.41") * ((2 + e) / 90).exp()) < 1800
    assert (A("1.045") + A("1.04") * A(".143") + A(".51") + A("1.12")) * 1815 + A("1.03") * A(
        "2.5"
    ) < 6500
    assert A("1.5") * (A("1.75") * rate).exp() * A("2.5") * A("1.03") < 400
    assert 600 + 1815 + 6500 + 400 < 12000
    print("Boundary inverse and nonlinear bounds passed.")


if __name__ == "__main__":
    ctx.prec = 160
    small()
    balanced()
    recovery()
