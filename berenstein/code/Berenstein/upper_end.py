"""Rational inequalities for the upper end of the angular spectrum."""

from fractions import Fraction as Q
from functools import lru_cache

if not __debug__:
    raise RuntimeError("Enable assertions")


@lru_cache(None)
def interval(x):
    """Positive exponential bounds by Taylor series and scaling."""
    x = Q(x)
    assert x >= 0
    times = 1
    while x > 3:
        x /= 2
        times *= 2
    y = term = Q(1)
    for n in range(1, 46):
        term *= x / n
        y += term
    den = 10**26
    return (
        Q(int(den * y), den) ** times,
        Q(1 + int(den * (y + term * x / (46 - x))), den) ** times,
    )


def up(x):
    return interval(x)[1]


def lo(x):
    return interval(x)[0]


def cosh(x):
    return (up(x) + 1 / lo(x)) / 2


def sinh(x):
    return (up(x) - 1 / up(x)) / 2


p = 30000
tau = Q("1.815")
d, e = Q(".216"), Q(".513")
T, b = Q("1.238"), Q(".43")
assert Q(605, 395) < T * T and Q(".21") ** 2 < Q(".395") * Q(".605") * b * b
assert b / 2 < d and (1 + b * b / 4) / 4 < e * e
assert d + 2 * e * up(".234") < Q("1.53")
assert d + 2 * e * up(".11") < Q("1.37")
r = Q("1.53") / Q("2.5")
for k in range(1, 12):
    assert 250 * k * r ** (k - 1) / Q("2.5") < 500
    if k > 1:
        assert 250 * k * (k - 1) * r ** (k - 2) / Q("2.5") ** 2 < 1000
assert r * Q(12, 10) < 1
for x, H, H1, G, F in [
    (Q("1.53"), Q("2.16"), Q("2.82"), 34, Q("4.4")),
    (Q("1.37"), Q("1.73"), Q("2.53"), 24, Q("3.5")),
]:
    assert tau * x * x / 2 + 250 * tau / p < H
    assert tau * x + 500 * tau / p < H1
    assert tau + 1000 * tau / p < 2
    C = 1 + b * x + x * x
    assert C * H1**2 < G
    assert 2 * C / p + x * H1 < F
    assert (2 * x + b) * H1**2 + 4 * C * H1 < 100
assert tau * T * T / 2 + 250 * tau / p < Q("1.41")
assert (1 - Q("2.16") / (2 * p)) ** -2 - 1 < Q(".000073")
assert Q("1.001") * 34 / p**2 < Q("4e-8")
assert Q("1.001") * up(Q("1.41") * p / (2 * p - Q("1.41"))) < Q("2.1")
for H, F, limit in [("2.16", "4.4", ".0003"), ("1.73", "3.5", ".00025")]:
    assert (Q(3, 2 * p) + Q(".5") * Q(H) / (2 * p - Q(H)) + Q("1.001") * Q(F) / p + Q("1e-6")) < Q(
        limit
    )
print("Angular and surface coefficient budgets passed")

k0, ks, k1 = Q(".14"), Q(".304"), Q("1.12")
assert (Q("2.02") * p / (2 * p + 5)) ** 2 - 1 - Q(3, 2 * p) > Q(".0198") > k0**2
assert Q("1.045") ** 2 - 1 < ks**2 and Q("1.5") ** 2 - 1 < k1**2
assert 1 + 1 / k0**2 < (p * Q(".00025")) ** 2
assert (1 + 1 / Q(".0198")) / (2 * 59850) + 2 / lo(300 * k0) < Q(".00045")
assert Q(3, 60000) / Q(".28") < Q(".00045")
gr = Q("4.4") * Q("1.545") / p
dpot = Q("2.16") * (Q("1.093") * Q(".000073") + Q("2.1") / (2 * p))
adj = Q("4.4") * Q("2.545") * Q("2.16") * Q("1.001") ** 2 / p
assert (
    dpot + Q("1.001") * gr + adj * (1 + Q("1.001") * gr) + Q("2.16") * (Q("4e-8") + Q("1.001") * gr)
) < Q(".002")
assert up("1.732") < Q("5.7")
assert up(Q("1.093") * Q("1.41") / 2 + Q(".002")) < Q("2.2")
moment = Q("1.37") * Q("2.53")
assert Q(".00025") * moment < Q(".0009")
assert Q("2.1") * moment / p < Q(".00025")
height = Q("1.73")
A = up(height * ks)
assert 1 + ks**2 < Q("1.05") ** 2
assert (Q(".0009") * ks + height * Q(".00025") * ks + Q(".002") * Q("1.05")) * A < Q(".0045")
assert Q("5.7") * (Q(".0045") + Q(".00045")) < Q(".029")
assert Q(".64") / A - Q("1.2") * Q(".029") - Q(".0003") * A > Q(".34")
assert Q(".34") * Q(".95") > Q(".32")
for k, m in [(ks, Q(".95")), (k1, Q(".66"))]:
    assert (1 + (k + Q(".00045")) ** 2) * m * m < 1
print("Regular slopes and compressed growth passed")


a = Q(".11")
sig = tau * T * T / 4
err = 250 * tau / p
s0 = tau / 2 * (4 * d * e * (cosh(a) - 1) + 2 * e * e * (cosh(2 * a) - 1))
s1 = tau / 2 * (4 * d * e * sinh(a) + 2 * e * e * sinh(2 * a))
assert sig < Q(".696") and s0 < Q(".0142") and s1 < Q(".1504")
assert s0 + sig + err < Q(".726") and s1 + err < Q(".166")
assert s0 + s1 + sig + err < Q(".90") and s0 + s1 + 2 * sig + err < Q("1.58")
l, u = Q(".64"), Q("1.62")
assert Q(".0009") * Q(".90") * u * up(Q(".90") * u) / 2 < Q(".003")
M, N = Q(".726") * u, Q(".166") * u
margin = 1 / up(M) - up(M) * (cosh(N) - 1)
assert margin > 0 and l * margin**2 > u * (Q(".114") + Q(".003")) ** 2
assert min(l / up(Q(".696") * l), u / up(Q(".696") * u)) > Q(".4")
D = Q("1.58")
nu = Q("1.13")
assert Q("2.25") * ((1 - D / (2 * p)) ** -2 - 1) + Q(3, 2 * p) < Q(".00018")
assert k1**2 + Q(".00018") < nu**2
assert up(nu * D) * (Q(".00045") + Q(".00018") * D) / nu < Q(".0041")
assert up(nu * D) < Q("6.1") and nu * up(nu * D) < Q("6.9")
elog = 3 * D / (2 * p) + D**2 / (4 * (2 * p - D))
assert up(D / 2 + elog) * (1 + Q("4e-8")) < Q("2.21")
assert up(D / 2) * (up(elog) * (1 + Q("4e-8")) - 1) < Q(".00021")
assert u * up(k1 * D) < 10
assert (
    Q("2.21") * (Q("1.63") * Q(".0041") + Q(".00025") * Q("6.1") + Q("1.001") * Q("6.1") * 7 / p)
    + Q(".00021") * 10
) < Q(".024")
assert Q(".66") * (Q(".114") * Q(".4") - Q(".024")) > Q(1, 80)
print("Exact derivative and weighted compression margins passed")

assert up(height * p / (2 * p - height)) * Q("1.001") < Q("2.4")
assert Q("2.4") * up(nu * height) * (nu + Q(".501") + Q("1.001") * 7 / p) < 30
assert Q("1.2") * Q("5.7") < 7
assert 80 * 30 / tau < 1360
assert Q("3.125") * 7 / tau < 13
assert 1 / lo(a * (Q(".025") * p - 1)) < Q("1e-26") / p**2
assert (Q("1.2") * Q("2.2")) ** 2 < 2 * 4
assert Q("5.7") * Q("6.25") + Q("2.2") < 40
assert Q("5.7") * (13 + 1 / tau) < 80
assert (40 * Q("1e-14") + 80 * Q("1e-26")) * tau < Q("1e-12")
z = up("2.16")
con = z * (1 + Q("1.001") * gr)
assert z + con < 20 and con + Q(".501") * z < 24
assert up(Q("2.16") * p / (2 * p - Q("2.16"))) * Q("1.001") < Q("3.1")
assert (Q("2.1") * (Q("1.2") * Q("2.2") * 3 * 20 + Q(".501") * 20 + 24) + Q("3.1") * 24) / tau < 400
assert 400 / lo(Q(".23") * (Q(".01") * p - 1)) < Q("1e-18") / p**2
assert Q("2.1") * (1 + 30 * 80) < 5100
assert Q("2.1") * (30 * 1360 * Q("1e-26") + Q("1e-18")) < Q("1e-17")
assert 5100 * Q("1e-14") + Q("1e-17") < Q("1e-10")
assert Q("2.1") * (2 + Q("1.2") * Q("2.2") * Q("6.25")) + 30 * Q("6.25") < 250
assert (Q("2.1") * Q("1.2") * Q("2.2") + 30) * 13 * Q("1e-26") + Q("1e-18") < Q("1e-17")
assert Q(".11") * Q(".025") > Q(2, p) and Q(".23") * Q(".01") > Q(2, p)
print("Tail, small-phase and bulk-comparison margins passed")


assert 30 * 80 / lo(a * (Q(".013") * p - 1)) < Q("1e-12")
assert 80 * (1 + Q("1e-12")) / lo(a * (Q(".012") * p - 1)) < Q("1e-13")
assert 1360 * (1 + 80 * Q("1e-5")) * Q("1e-26") < Q("1e-20")
assert 1 - (80 + Q("1e-13")) * Q("1e-5") - Q("1e-20") * tau / p**2 > Q(".999")
assert Q("2.1") * (1 + Q("1e-12") + 30 * Q("1e-13")) < Q("2.11")
assert Q("2.1") * (30 * Q("1e-20") + Q("1e-18")) < Q("1e-17")
assert Q("4.4") * Q("2.11") == Q("9.284")
assert Q(".999") - Q("4.4e-17") / Q("1e-15") > Q("9.284") * Q(".10")
print("High-residual removal and gap comparison passed")
