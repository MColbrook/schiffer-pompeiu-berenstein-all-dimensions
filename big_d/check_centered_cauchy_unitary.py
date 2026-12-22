"""Exact rational bounds for the centered Cauchy problem in Supplement B1 and B2."""
from fractions import Fraction as q


def verify(b):
    if not b:
        raise ArithmeticError("failed uniform margin")


def exp(x):
    x = q(x)
    if x < 0:
        return 1 / summ(-x)
    return summ(x) + term(x) * x / (120 - x)


def summ(x):
    a = tot = q(1)
    for k in range(1, 120):
        a *= x / k
        tot += a
    return tot


def term(x):
    a = q(1)
    for k in range(1, 120):
        a *= x / k
    return a


def co(x):
    return (exp(x) + exp(-x)) / 2


def sh(x):
    return (exp(x) - 1 / exp(x)) / 2


def vol(b, c, L):
    return ((exp((c + b) * L) - 1) / (c + b) - (1 - exp((c - b) * L)) / (b - c)) / (2 * b)


p = 500  # A lower bound in the radial estimates of B1.
t = q("1.815")
L = q(".88")
c = q(".6")

# B2, Section 2. Interpolate the two bounds on the trial remainder.
a = q("1.11")
verify(q("1.155") - t * a * a / 2 < q(".037"))
verify(q("2.333") - t * a * a < q(".097"))
verify(q("3.238") - t * q("1.84") ** 2 / 2 < q(".166"))
verify(a ** 47 * q("1.84") ** 3 > q("1.143") ** 50)
verify(q(".037") ** 47 * q(".166") ** 3 < q(".041") ** 50)
edge = q(".503")
verify(edge * edge > q(".253"))
for tilt, radius, error, limit in [("0", "1.11", ".037", ".79"), (".26", "1.143", ".041", ".88")]:
    z = q(tilt)
    verify(q(".101") + 2 * edge * co(z) < q(radius))
    first = 2 * q(".101") * edge * co(z)
    positive = q(".253") + q(".101") ** 2 / 2 - q(".20") + q(".253") * co(2 * z)
    negative = q(".20") + q(".005") * co(2 * z) + q(".20") * (co(2 * z) - 1)
    verify(t * (first + max(positive, negative)) + q(error) < q(limit))
print("Tilted multiplication bounds verified.")
verify(1 / (4 * (1 - q(2, p)) * (1 - q(1, (p - 2) ** 2)) ** 2) < q(".26"))
verify(q(".01") / (4 * (1 - q(2, p)) ** 3) < q(".003"))
verify(2250000 / q("997.5") ** 2 - 1 < q("1.28"))
verify(q("1.5") * exp(q("1.28") * q(".52")) < 3)
verify((1019 ** 2 - q(".25")) / q("1005.52") ** 2 > 1 + q(".14") ** 2)
verify((1019 ** 2 - q(".25")) / q("1007.5") ** 2 > 1)
verify((1500 / q("999.48")) ** 2 - 1 < q("1.26"))
verify(q("1.02") ** 2 - 1 < q(".05"))
verify((499 ** 2 - q(".25")) / q("1005.52") ** 2 > q(".24"))
for a in [q(".14"), q("1.13")]:
    verify(3 * exp(-q(".1") * 999 * q(".14")) + (1 + a * a) / (q(".95") ** 3 * 999 * a) < q(".009"))
verify(q("1.26") + q(".009") < q("1.14") ** 2)
verify(q(".21") ** 2 * 9 * (1 + q("1.14") ** 2) < 1)
g = (1 - L / 999) ** -2 - 1
verify(q("1.05") * g < q(".003") and q("2.26") * g < q(".006"))
verify(q(".872") ** 2 > q(".76") and vol(q(".872"), c, L) < q(".585"))
verify(vol(q("1.14"), c, L) < q(".607"))
verify((1 + q("1.12") * q(".585")) / (1 - q(".003") * q(".585")) < q("1.66"))
verify(exp(q(".54") * L) / (1 - q(".015") * q(".607")) < q("1.63"))
verify(q(".66") ** 2 + q(".63") ** 2 < q(".92") ** 2)
a = q("1.132")
verify(a * a > q("1.28") and exp(c * L) * sh(a * L) / a < 2 and exp(c * L) * co(a * L) < 3)
print("Riccati, Volterra and finite inverse bounds verified.")
verify(q(1501, 998) < q("1.51") and q(2, 998) <= q(1, 499))
verify(
    2 * L * (1 + c * L) * exp(2 * L * (c + q("1.51"))) / (1 - exp(-q(".52") + 2 * L / 499)) < 400
)
verify(400 * 13 ** 2 < 10 ** 5)
print("Two-sided symmetry defect verified.")

# Unsheared columns of B2, with a^2 > 1.28 as above.
for radius, change, inverse, gamma in [
    (q(".79"), q(".43"), q("1.75"), 2),
    (q(".88"), q(".54"), q(3), 4),
]:
    bound = co(a * radius) - 1
    solution = sh(a * radius) / a
    verify(bound < change and 1 / (1 - bound) < inverse)
    verify(solution < q("1.04") and solution / (1 - bound) < gamma)
verify(400 * 3 ** 2 <= 3600)
print("Ordinary and tilted unsheared bounds verified.")
