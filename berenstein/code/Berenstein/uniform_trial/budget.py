"""Scalar inequalities for the reference polynomial."""

from flint import arb as A, ctx

if not __debug__:
    raise RuntimeError("Assertions required")
ctx.prec = 180
D = A("1.815")
assert A(".43") * A(".57") * A(".284") ** 2 > A(".14") ** 2
assert A("1.65") ** 2 * A(57) / 43 < A("1.91") ** 2
assert D * (A("3.27") + A(".625") * D) < 8
assert A("2.5") - A(4) * 8 / 30000 / (1 - A(8) / 30000) > D
for s in [A(1) / 8, A(".001")]:
    h = 2 * s + 4 * s**2 + 12 * s**3 + 9 * s**4
    assert h < 1
    k = 2 * (4 * s + 3 * s**2 + 1 - (1 - h).sqrt())
    assert k < 4 and 2 - (4 - k).sqrt() < 4 * s
s = A(".001")
assert 1 - (1 - 4 * s) ** 2 < A(".0081")
g_err = A(0)
for j in [1, 2, 3]:
    delta = (1 + abs(j - 2) * s) / ((1 - abs(2 * j - 3) * s) * (1 - (2 * j - 1) * s)) * (
        1 + A(".25") * ((1 - 2 * (j - 1) * s) ** -2 - 1)
    ) - 1
    g_err += j * delta
assert g_err + s * (A("4.1") ** 2 + A("4.1") * A("2.1")) < A(".2")
assert 2 * 2 / (1 - 2 * s) < A("4.1")
assert 2 * 4 * (1 + s) / ((1 - 2 * s) * (1 - 4 * s)) < A("8.2")
# |q4| and |a|
r0, r1 = 2 - 4 * s, 2 + 4 * s
q4 = 4 * (1 - s) * (2 - 4 * s - 4 * s * (4 + 4 * s)) / r1**3
assert q4 > A(".96")
top = 16 * (1 + s) * (1 + 3 * s) / r0**3 + 192 * s * (1 + s) * (1 + 2 * s) / r0**5
assert top / (q4 * (1 - (10 * s + 13 * s**2) / r0**2) * A("3.8")) < 1
assert D * (A("2.5") ** 2 + 5 * s / (1 - 2 * s) + s / (1 - s)) < 12
assert 12 * (A(1) / 9) ** 25 / (1 - A(1) / 9) < A("1e-21")
assert A(".0241") * 18000 / D < 250
assert A(".0541") * 18000 / D < 550
for a, b in [(0, "2.2"), (1, "4.5"), (2, "10")]:
    ratio = A("2.04") / A("2.5")
    worst = max((i**a * ratio**i).upper() for i in range(200))
    assert A(".5") * A("2.04") ** 2 * 2**a + 250 * worst / 30000 < A(b)
print("Center and shape constants passed")

u = A(1) / 9000
assert A("4.315") + 4 * 8 * u / (1 - 8 * u) < A("4.4")
assert A(2) / (1 - A("2.2") * u) < A("2.01")
assert A("3.4") / (1 - A("2.2") * u) < 4
assert (2 + u) / (2 - 11 * u) + 1 + (4 * A(".064") * (1 + A(".064")) + 3 * u) / (
    2 - 11 * u
) ** 2 < A("2.1")
assert A("2.1") * A("5.7") < 12 and A("2.1") * A("3.7") < 8
assert (2 + u) / (2 - 11 * u) + 1 + (8 + 3 * u) / (2 - 11 * u) ** 2 < A("4.1")
assert A("4.1") * A("5.7") < 24
assert 4 * (1 + A(".88") * A("2.5") + A("2.5") ** 2) * 25 / (18000 - 11) ** 2 < A(".00001")
assert A(".395") * A(".605") * A(".43") ** 2 > A(".21") ** 2
assert A("1.65") ** 2 * A(605) / 395 < A("2.05") ** 2
assert 1 - A(2300) / (A(".92") * 30000) > A(".9")
for m, a, b, Q, beta, bound in [
    (100, 9000, "2", "1.91", ".284", ".99"),
    (250, 18000, "2.5", "1.91", ".284", ".805"),
    (1150, 18000, "2.5", "1.91", ".284", ".904"),
    (1150, 18000, "2.5", "2.05", ".43", ".96"),
]:
    q = A(Q)
    t = (A("2.01") * m + 4) / a
    t += (A(beta) / q + A(".5") / q**2) * m / (a - 2 * m)
    assert (q / A(b)) * t.exp() < A(bound)
low = 6 * A(8).exp() * 101
med = 6 * A(12).exp() * 2**26 * (A(".805") ** 101 / A(".195") + A(".904") ** 251 / A(".096"))
assert A("2.5") * (low + med) < A("1e7")
assert A("2.5") * 6 * A(12).exp() / A(".04") < A("1e8")
for q, c, degree in [("1.91", ".79", 22), ("2.05", ".83", 18)]:
    f = A(q) / A("2.5") / A(c)
    assert 1101 * f**1100 < 1 and f * 1102 / 1101 < 1
    assert A(c).log() * 100 < -degree
    assert 2 * A(24).exp() * A(c) ** 1100 / (1 - A(c)) < A("1e-74")
assert 26 * (1 - A(100) / 1150) > 22
for p, bound in [(700000, A("1e-42")), (5000000, A("1e-37") / 5000000**4)]:
    assert A("1e7") * (A(9000) / p) ** 26 + A("1e-74") < bound
assert A("1e8") * (A(18000) / 15000000) ** 26 + A("1e-74") < A("1e-37") / 15000000**4
print("Projection, transfer, residual and threshold constants passed")
