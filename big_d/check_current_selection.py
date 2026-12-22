"""Part B. Integer inertia count and scalar bounds for the signed crossing.

The two reciprocal-radius bins use the integer routines in check_uniform_angular_inertia.
The 17-row calculation in check_inertia_low_mass supplies the residual allowance.
"""
from math import factorial

from flint import arb as a, ctx
import numpy as np

from check_inertia_low_mass import inv
from check_uniform_angular_inertia import count, getbounds, scalar_checks

if not __debug__:
    raise RuntimeError("Enable assertions.")
ctx.prec = 160
p = a(30000)
tau, beta, xi = map(a, ("1.815", ".0018", ".26"))


def angular_mass():
    assert a("1.8") * 17 ** 2 / p < a(1) / 16
    assert a("1.8") * (a(".70") + 1 / p.sqrt()) ** 2 < a(".90")
    skew = 1800 * (-xi * p).exp() * p ** 2 / tau
    assert a("1.6") * a(".363").exp() * a("1.43") * (beta / 16 + skew) < a("3.4") * beta / 16
    assert a("3.4") * beta * a(".9") < a(".006")
    # Factor p/tau at the second harmonic, p at the other soft rows.
    residual = a("3.4") * beta / (16 * p)
    scaled = [
        residual * k / 10000 * (1 if j == 2 else tau if j % 3 == 2 else tau / p)
        for j, k in enumerate(inv)
    ]
    assert len(scaled) == 17 and all(t < a("5e-8") for t in scaled)
    print("Largest scaled residual", max(t.upper() for t in scaled).str(10))

    # Pair direction at R. All remainders extremize at the left endpoint
    # after dividing by j^2/p for the lower bound.
    c = a(".506")
    assert (1 + a("1.4") / p.sqrt()) / 2 < c
    s = (1 - c * c).sqrt()
    z = c / s
    assert s > a(".86") and (z + 5 * z ** 3 / 3) / 4 < 1
    assert c ** 2 / (4 * p * s ** 2) < a(".001")
    lo = (2 - a("3.5") / 17) ** 2 / (4 + 10 / p) - (a("6.25") / (4 * a(".86")) + 2) / 17 ** 2
    hi = a(".70") ** 2 / a(".86") + 2 / p
    assert lo > a(".77") and hi < a(".571")
    assert hi.sin() / hi > a(".94")
    assert a(".94") * a(".77") * 17 ** 2 / (a("1.001") * 18) > a("10.6")
    assert a.pi() / 3 - hi > a(".47")
    assert a(".47").sin() / a("1.001") > a(".044") > a("10.6") * (a(".7") / p.sqrt() + 1 / p)

    m = a(".70") / p.sqrt() + 33 / p
    assert m < a(".0052") and a("2.02") * m.sqrt() + a(".404") * m < a(".18")
    assert a("1.01") ** 2 + a(".404") ** 2 * m / 2 < a("1.022")
    assert a("1.01") * a(".404") * m.sqrt() * (1 + a(19) / 18) / 2 < a(".034")
    assert a("1.01") ** 2 * (a(19) / 18).sqrt() / 2 < a(".525")
    t = a(".18")
    assert a(".97") + a(".202") * t + a("4.22") * t ** 2 + a(".368") * t ** 3 + a(
        "2.16"
    ) * t ** 4 < a("1.16")
    assert a("2.14") + a("1.16") / 18 < a("2.27")
    assert tau * a(".27") ** 2 / 2 + a(".037") < a(".15")
    t = a("1.155")
    assert factorial(17) * (1 - t / 18) > 10 ** 14
    mass = a(".006") * tau / (18 * p) + a("2.27") * tau * (
        1 + a(".15") * ((t.exp() - 1 - t) / t ** 2 + t ** 15 / 10 ** 14)
    )
    assert mass < a("4.7") and a(".20") ** 2 + (a("4.7") / a("10.6")) ** 2 < a(".25")
    t = a(".70") / p.sqrt()
    assert a(".70") * (1 + t) / (1 + 2 * t) ** 2 > a(".69")
    low = a(".75") * a(".69") ** 2
    assert low > a(".35") and a(".25") * a(".65") ** 2 < a(".30") * low
    print("Middle rows, lower mass factor", mass.str(10), low.str(10))


def localization():
    cost = (
        tau * a("1.143") * a(".56")
        + a(".14") * a(".56") / a("1.143")
        + (8 - tau * a("2.75") ** 2 / 2) / a("1.2")
    )
    assert cost < a("2.2")
    q = a("1.265")
    assert a("1.26") + a("2.26") * ((1 - a(".88") / 1000) ** -2 - 1) < q
    for radius, c, s, invcap, gamma in [
        (".88", "1.54", "1.04", "2.15", "2.25"),
        (".79", "1.43", ".91", "1.75", "2"),
    ]:
        x = q.sqrt() * a(radius)
        assert x.cosh() < a(c) and x.sinh() / q.sqrt() < a(s)
        assert 1 / (2 - x.cosh()) < a(invcap)
        assert a(invcap) * a(s) < a(gamma)
        assert a("2.2") * x.sinh() * q.sqrt() < a("2.9")
        assert a("2.2") * x.cosh() < a("3.4")
        assert (a("3.4") + a("2.9") * a(gamma)) * a(invcap) < 22
    assert 4 * (a("1.8") / p).sqrt() < a(".031")
    r = a("2.02") * (a(".031") / p).sqrt()
    assert r < a(".0021")
    for i in range(1, 31):
        assert r * (tau * a("1.113") + a(".166") * i * a("1.113") ** (i - 1) / a("1.84") ** i) < a(
            ".005"
        )
    assert (a(".795") * q.sqrt()).cosh() < a("1.5")
    assert 1 / (a("1.36") ** 2 - 1 + a(".009")).sqrt() > a("1.07")
    for x in (a("1.014"), a("1.36")):
        assert tau * abs(a(".05") - 1 / (16 * x * x)) < a(".04")
    assert tau * (a(".253") + 2 * a(".101") * a(".253").sqrt()) < a(".65")
    assert a("2.25") * (a(".03") / xi) ** 2 < a(".031")
    assert (a("4.5") * a("1.43") / a(".13899")) ** 2 + a("1.43") ** 2 < a("46.5") ** 2
    assert a("46.5") * a("4.30") < 200
    print("Height derivative", cost.str(10))


def inertia():
    scalar_checks()
    _, w = getbounds()
    assert np.max(w) <= 315000
    assert 1 / (2 * p) < a(".000020")
    upper = 0
    for q in (0, 10):
        val = max(
            int(count(q, q + 10, i, i + 363000, w, 20, 250))
            for i in range(-1815000, 1815000, 363000)
        )
        upper = max(upper, val)
        print("Reciprocal bin, integral numerator", q, q + 10, val, flush=True)
    assert upper <= 2773250
    assert 100518 * 2773250 < 6800 * 41000000
    assert a(".070") - 1 / p > a(".068")
    assert a(".03") / (a(".485") * a(".515")).sqrt() > a(".060")
    assert a(".1") / (a(".45") * a(".55")).sqrt() < a(".202")
    assert beta * tau / p < a("1e-5") and 2 * beta / a(".08") < a(".060")
    print("Excluded fraction of p at most", (a("1.00518") * upper / 41000000).str(12))


if __name__ == "__main__":
    angular_mass()
    localization()
    inertia()
