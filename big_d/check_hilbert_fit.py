"""Scalar inequalities for the weighted Hilbert inverse and the finite fit.

Run with python-flint and assertions enabled. Directed matrix, weight and
short-fit estimates are inputs from the supplement. Decimals are parsed
as Arb balls from strings. No binary floats are used.
"""
from flint import arb, ctx

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
ctx.prec = 160


def a(x):
    if type(x) not in (int, str):
        raise TypeError(x)
    return arb(x)


def verify(name, values, cap):
    values = list(values)
    assert values and all(v < a(cap) for v in values), (name, values, cap)
    print(name, "<", cap, "   largest upper bound", max(v.upper() for v in values).str(12))


P = a(30000)
D = a("1.815")
M, M_S, M_INV = 42000, 50000, 45 * 10 ** 9


def transport():
    # B9. Split count and the direct singular value lower bound.
    assert a(".070") - 1 / P > a(".068")
    assert 74 * 10 ** 3 == 4625 * 16  # .000074/16 = .000004625
    # D8. The extra .009 pays for the change from .022 to .031.
    def factor(x):
        y = D * x * (8 * a(".009")).exp() / P
        return 1 - y - y * y / 2

    assert factor(86) > 0 and factor(75) > 0
    assert (D * a(".605")).exp() / (factor(86) * factor(75) * a(".000074")) < M

    # E1. Combine the directed sums for both polynomials even if the
    # largest sums are attained at different external indices.
    assert a(".815").exp() < a("2.3")
    h = D / P
    bounds = []
    for ell in (1320, 1070):
        x = h * ell
        bounds.append(1 + x + x * x / 2)
        assert 1 + a("1.15") * (x + x * x / 2) < a("1.10")
    product = bounds[0] * bounds[1]
    assert product < a("1.157")
    # In the diagonal term, all positive powers of tau gain tau/D.
    assert product * 10 ** 15 + a("2.3") * (product - 1) / D < 2 * 10 ** 15
    for transport, pressure, cap, threshold in [
        ("9.005", "1.30", 12, 20),
        ("23.005", "2.52", 30, 40),
        ("43.005", "10", 60, 85),
        ("5.005", "4.22", 15, 20),
    ]:
        assert a(pressure) + a("1.157") * a(transport) < cap
        assert 4 * cap <= 3 * threshold
    assert 85 * D / P < a(".1")
    assert 115 * 6 == 690  # 1.15*sqrt(3*12)=6.9
    print("Transport, pressure and triangular bounds passed.")


def separation():
    # C1--C2. The directed tests convert at cost 1.15.
    gain = a(".17")
    assert (-gain).exp() < a("1.15") * a(".74")
    assert 2 * a("1.15") * (a(".26") * a(".74")).sqrt() > 1
    # Consecutive nonordinary sites have equal weights.
    x = a(".17405")
    L = ((1 + x) * (a(".55") + x) / (x * (a(".45") + x))).log() / 2
    assert L + 2 / P + a("1.59").log() + a(".44") < 3
    assert a("1.8") * a(3).exp() < 144000000
    assert a(".99750") - a(".23395") > a(".70")
    direct = 2 * 16 * P * (2 * 10 ** 15) * P * (-gain * a(".70") * P).exp()
    assert gain * a(".70") * P > 2  # p^2 exp(-.119p) decreases
    assert M * direct < a(".001")
    assert 2 * M * 240 * 1000 == 140 * 144000000
    verify("Schur change", [a(".14") + M * direct], ".143")
    assert M / (1 - a(".143")) < M_S


def local_generators():
    # D3 and D4. Use both signs of each shift. Enlarging the bins by
    # .00015 includes the neighboring sites in a row or a column.
    e = 1 / P
    assert 4 * e < a(".00015")
    L, Q = [], []
    for i in range(5):
        lo = a(i) / 100 - a(".00015") if i else a(0)
        hi = a(i + 1) / 100 + a(".00015")
        c = a(".5") + hi
        up = a("1.59") * (
            (a(".55") + lo) * (1 + lo) / ((a(".45") * a(".55")).sqrt() * (1 + 2 * lo) ** 2) + 5 * e
        )
        down = (hi * (1 + hi) * (1 + a(".202") ** 2 / 4) / (1 + 2 * hi) ** 2 + 5 * e).sqrt()
        r = a(".101") * (1 - 1 / (1 + 2 * hi) ** 2) + 5 * e
        # For .5 <= c <= .551 the positive denominator 4c(1-2c^2)
        # decreases and the numerator 1-2(1-2c^2)^2 increases.
        assert c < a(".551") and 1 - 2 * c ** 2 > 0
        assert a(".5") - c + 1 / (2 * c) > a(".5")
        b2 = 1 / (4 * c * (1 - 2 * c * c))
        sig = 1 + (c * c - a(".25")) ** 2

        def ell(b):
            return ((4 * b * b + sig).sqrt() + sig.sqrt()) / 2 + a(".038")

        L.append(ell(1) * r * (up + down) + ell(b2) * (up ** 2 + down ** 2) / 2)
        q = a(".5") - (1 - 2 * (1 - 2 * c * c) ** 2) * b2
        assert q < 0
        Q.append(r * (up + down / 2) + (-q * up ** 2 + (1 - q) * down ** 2) / 2)
    verify("L through .05p", L, "2.64")
    verify("Q through .05p", Q, ".48")


def restoration():
    # At most two steps per generator, eight for the polynomial.
    assert a(".008") + 8 / P < a(".01")
    R = 1 + a("6.9") ** 2
    assert R < 49
    dmax = a("3.64") * D
    tail = 24 * (dmax - a(".17") * a(".004") * P).exp()
    tail += 7 * (a(1).exp() * dmax - a(".002") * P).exp()
    verify("Localization tail", [tail], ".001")
    for y, cap in [("2.64", "2.70"), (".48", ".60")]:
        assert (D * a(y)).exp() + a(".001") < (D * a(cap)).exp()
    ip = 26 / (a("1.8") * P).sqrt()

    def score(low, high):
        return ((4 * (D * a(low)).exp()) ** 2 + (ip * (D * a(high)).exp()) ** 2).sqrt()

    verify("Left", [score("2.70", "3.64")], 544)
    verify("Right", [score(".60", "2.98")], "27.68")
    direct = a("1.21") * a(".23") / P * (D * (a("3.64") + a("2.98"))).exp()
    verify("Direct term", [direct], 100)
    verify("Inverse constant", [a("1.21") * M_S * R * 544 * a("27.68") + 100], M_INV)


def jacobi():
    # F4. Uniform estimates of |beta'| and |c'| for v=i/p on [0,infinity).
    e = 1 / P
    A = (a(".45") * a(".55")).sqrt()
    assert a(".10") / A < a(".202")
    assert a(".202") * (1 + 1 / (1 - 2 * e)) < a(".41")
    assert (1 / (1 - e) + a(".1") / (1 - 2 * e) ** 2) / (2 * A) < a("1.12")
    assert a(".41") + 2 * a("1.12") < 3
    T = (a(11) / 9).sqrt()
    verify("Jacobi row base", [a("1.59") * (T + 3 * e)], "1.757971")
    C = 1 / (1 - 1 / a("1.007") ** 2).sqrt()
    assert C * ((1 + 1 / P).sqrt() + 2 / P.sqrt()) < 9


def nonlinear():
    # All adverse powers of p below decrease. A4 (5) for the pressure.
    inv = 1 / (1 - 26 / (2 * P))
    assert 1 + 1 / (2 * P) < a("1.003")
    assert inv + (a("1.003") + a("2.003") * (inv ** 2 - 1)) / a("1.63") < a("1.63")
    assert a(2).sqrt() < a("1.63")
    assert a("3.238") - D * a("1.84") ** 2 / 2 < a(".166")
    gy = a("1.3e-25")
    move = 225 * gy * P ** 5
    rho = a("3e-15")
    H = D * a("1.55") + a(".166") / 60 * (a("1.91") / a("1.84")) ** 20
    H += 2 * move * D / P ** 5 + 9 * rho * D / P ** 2
    verify("Height multiplier", [H], "2.83")
    verify("Pressure", [a("1.63") * (a("1.63") * a("2.83")).exp()], 170)
    lip = M_INV * 170 * (2 * move / P ** 3 + 9 * rho)
    start = M_INV * a("2.4e-24") / (P.sqrt() * rho)
    verify("Contraction", [lip], ".610")
    verify("Initial fraction", [start], ".208")
    verify("Contraction plus initial fraction", [lip + start], ".818")
    verify("Final displacement", [62 * gy * P ** 2 + rho * (1 + 1 / P).sqrt()], "1.026e-14")


if __name__ == "__main__":
    transport()
    separation()
    local_generators()
    restoration()
    jacobi()
    nonlinear()
    print("All weighted inverse and finite-fit scalar comparisons passed.")
