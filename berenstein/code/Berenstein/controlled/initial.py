"""Initial block in the 30000 argument. Run in this directory with python-flint."""

from flint import arb as a, ctx
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pressure

ctx.prec = 125
if not __debug__:
    raise RuntimeError("Assertions required")
e = a(1) / 30000
D = a("1.815")
E = a(0).union(e)
b = a(".16").union(a(".284"))
S = a("2.5").union(a("2.5") + e)


def norm(q, mu, C):
    z = mu - (1 - E / 2) / (2 + C * E) * q
    return (abs(q).upper() ** 2 + abs(z).upper() ** 2).sqrt()


def around(t):
    return a(0, abs(t).upper())


def fscale(j):
    # F_jj / epsilon
    def g(i):
        t = i * E
        return (
            i
            * (1 + t - 2 * E)
            / ((1 + 2 * t - 3 * E) * (1 + 2 * t - E))
            * (
                1
                + b**2 * t * (1 + t - 2 * E) / (1 + 2 * t - 2 * E) ** 2
                - b**2 * E * (1 - E) / (1 + 2 * t - 2 * E) ** 2
            )
        )

    beta = 2 * b * j * (1 + (j - 1) * E) / ((1 + 2 * j * E) * (1 + (2 * j - 2) * E))
    return (g(j) + g(j + 1) + E * beta**2) / 2


def root_mu(C):
    # p times derivative of the exact degree-4 detuning function
    R = 2 + E * C
    return -8 * (1 + E) * (1 + 3 * E) / R**3 + 96 * E * (1 + E) * (1 + 2 * E) / R**5


def radial(j, d):
    C = S + d
    i = 2 * j - 1
    T = max(3, 2 * j * j)
    z = (T * e).exp()
    q = a([0, 1, -1][j % 3]) + around(z - 1)
    if j % 3 == 2:
        if j == 2:
            m = d * root_mu(a(0).union(a(5)))
        else:
            m = i * (i - a(".5") - C) / (3 * (1 + E * C / 2)) + around(
                T**2 * e * z / 2 + i * (z - 1) / 2
            )
        mu = m * E
    else:
        mu = a([-1, 1, 0][j % 3]) + around(z - 1) - i * E * q / (2 + C * E)
    f = fscale(j)
    y = d * E * f
    assert abs(y) < a(".0035") and abs(q) < a("1.25") and abs(mu) < a("1.25")
    R = 2 + E * (C + around(y))
    al = (2 - E) / R
    be = (4 * j * E * (1 + (j - 1) * E) - 2 * E + (E * E)) / R**2 - 1
    assert abs(al) + abs(be) < a("2.01")
    n = norm(q, mu, C)
    assert n.is_finite()
    err = around(a("1.25") * ((a("2.01") * abs(y)).exp() - 1))
    dd = be * (q + err) + al * (mu + err)
    if j % 3 != 2:
        return abs(mu + y * dd).lower() / n.upper()
    if j == 2:
        return abs(root_mu(a(0).union(a(5))) + f * dd).lower() / n.upper()
    return (m + d * f * dd).lower() / (n.upper() * D)


def check():
    best = [a(10000)] * 3
    for j in range(56):
        k = 0 if j % 3 != 2 else (1 if j == 2 else 2)
        for l in range(-16, 16):
            d = (D * l / 16).union(D * (l + 1) / 16)
            x = radial(j, d)
            assert x.is_finite()
            best[k] = min(best[k], x.lower())
    print([float(x) for x in best])
    assert best[0] > a(".51") and best[1] > a("1.33") and best[2] > a("6.40")
    for j in range(8):
        t = pressure.box(j)
        assert pressure.assess(t, "plus")[0] < a(".81")
        assert pressure.assess(t, "minus")[0] < a(".58")

    assert a(".81") + a("1.106") * a("12.11") < a("14.3")
    assert a(".58") + a("1.106") * a(".031") < a(".62")
    assert a(".62") * a("14.3") * a("-.88").exp() / (8 * 30) < a(".016")
    B = a("14.316") * a("-.44").exp() + a(".636")
    assert B < 10 and a(".51") - 10 * e * D > a(".5")
    R = 2 * 100 * e * D
    assert R < a(".0122")
    d2 = a("1.33") - a(".636")
    H = a("14.316") * a("-1.32").exp() / (a("6.40") - a(".636"))
    H += (R + a(".636") / 30**3) / d2
    assert H < a(".69")
    assert (1 + 20 * e * D) ** 2 / (d2 * (1 - H)) < 5
    assert (
        a("14.316") * a("-1.32").exp() / (a("6.40") - a(".636"))
        + (a(".0122") + a(".636") / 30**3) / d2
    ) < a(".682")
    assert (1 + 20 * e * D) ** 2 / (d2 * (1 - a(".69"))) + 2 * e * D < a("4.66")
    print("Initial block checks passed.")


if __name__ == "__main__":
    check()
