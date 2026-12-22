"""Inputs for Supplement C1 and C3 and scalar margins in C4."""
from flint import arb, ctx

if not __debug__:
    raise RuntimeError("Enable assertions")
ctx.prec = 128


def a(s):
    return arb(str(s))


p = a(30000)
d = a("1.815")
pi = arb.pi()


def weights():
    # Lower bounds for eta_i / eta_{i+1} with i/p <= x.
    def length(x):
        return ((1 + x - 1 / p) / (x + 1 / p)).sqrt()

    assert length(a(1)).log() > a(".34")
    assert length(a(".26")) > a("2.19")
    assert (a("2.19") * a(".88") * a("1.032")).log() > a(".34")
    assert a("1.758") > a("1.59") * (a(11) / 9).sqrt()
    assert a("1.59") / a("1.38") < a(".16").exp()
    assert a("1.28") * a(".134").exp() < a("1.59")
    assert (-a(".17")).exp() < a("1.15") * a(".74")
    assert 2 * a("1.15") * (a(".74") * a(".26")).sqrt() > 1


def pressure():
    # Absolute comparison with C=((1,1),(1,0)).
    def columns(t):
        z = t * a(5).sqrt() / 2
        u = z.cosh()
        v = z.sinh() / a(5).sqrt()
        return [(t / 2).exp() * ((u + s * v) ** 2 + 4 * v * v).sqrt() for s in [1, -1]]

    assert columns(a(".22"))[1] < a("1.06")
    col = columns(a(".5"))
    assert col[0] < a("2.26") and col[1] < a("1.34")
    assert 85 * d / p < a(".00515")
    for L, mu in [(a("1.06"), 2), (a("1.34"), a("2.53"))]:
        assert d * L / (1 - (a("2.26") + L) * a(".00515")) < mu
    b = a(".202")
    w = 1 - (1 + 2 * a(".17405")) ** (-2)
    assert d * (w / 4 + 3 * b * b * w * w / 16 + 6 / p) < a(".22")
    assert d * (a(".51") ** 2 + a(".101") ** 2 / 2) < a(".5")
    assert (a(38) / (2 * p - 14)).sqrt() * 19 < a(".49")
    assert (2 * p - 13) ** 2 - a(".25") > (2 * p - a("13.001")) ** 2
    assert a("2.53") * 85 / p * (a(".5") + 1 / a(26)) < 1 - 1 / a("1.01")
    assert a("1.01") * a("2.53") < a("2.6")
    assert a("2.1") * a("2.53") * 85 / p < 1


def phases():
    u = a(3).sqrt() / 2
    z = 1 / (2 * u)
    assert a("6.25") / (4 * u) + u / 4 + (z + 5 * z ** 3 / 3) / 4 < pi
    assert pi / u < a("3.63") and d + a("3.63") / p < a("1.816")
    assert a("1.816") * u / pi < a(".501")
    assert a(".25") + a("3.63") * a("1.27") + d * 6 < 17
    assert 3 * a(".202") ** 2 / 16 < 2 * a(".00383")
    assert d * a(".00383") < a(".0071")
    assert a(".5") + a(".88") / p.sqrt() < a(".506")
    q = (1 - a(".506") ** 2).sqrt()
    z = a(".506") / q
    assert q > a(".86") and (z + 5 * z ** 3 / 3) / 4 < 1
    j = a(58)
    assert (2 - a("3.5") / j) ** 2 / (4 + 10 / p) - a("6.25") / (4 * a(".86") * j * j) - 2 * (
        1 + 1 / j
    ) / j > a(".85")
    assert a(".85") * j * j > 64
    assert a(".88") ** 2 / a(".86") + 2 * (a(".88") / p.sqrt() + 1 / p) + 64 / p < pi / 3
    assert a("1.01") * 60 + 2 < 64


def scan_margins():
    # Compare with the table checks in check_retained_scan.py.
    N = 1400000
    width = a(".00086")
    assert a(1) / 1024 < a(".000977")
    assert a(1) / (2 * 1024 ** 2) + a(2) ** -40 < a(".00000049")
    assert a(1) / 1024 + a("1e-8") < a(".001")
    assert 2 * a(2) ** -40 < 2 * a(".00389") * a("1e-8")
    assert a(".001") + (a(14) / 60000).sqrt() < a(".017")
    assert 1 + a("1.20") * a("1.818") + 3 < a("6.6")
    assert a("1.03064") / a(".998") ** 3 < a("1.1")
    assert 6 * a("1.03064") / a(".998") ** 4 + a(".12256") / a(".998") ** 6 < 12
    assert a("1.818") * (6 * width ** 2 + a(".017") * a("1.1") * width) < a(".00005")
    assert N * width + a("6.6") < 1250 and 60000 * a(".00389") > 230
    assert 700000 * 2 * width + 1 < 1250

    # Binary64 arithmetic, allowing the certified table error b.
    u = a(3).sqrt() / 2
    b, r = a(2) ** -51, a(2) ** -53
    assert ((u - pi / 6) * N + 3 * u) / pi + a(".25") < 154000
    assert 154000 * ((1 + b) * (1 + r) ** 2 - 1) < a("2e-10")
    assert a("3.63") * (a("2e-10") + (1 + b) * (1 + r) ** 2 - 1) < a("1e-9")
    ex = a("1.2e-9") + 3 * ((1 + b) * (1 + r) - 1) + (N + 6) * r
    assert ex < a("2e-9")
    e = a("4e-9")
    assert ex + (N + 6) * ((1 + b) * (1 + r) - 1) + 1250 * r < e
    assert a("1e-9") + 2 * ((1 + b) * (1 + r) - 1) < a("2e-9")
    assert 120 * ((1 + b) * (1 + r) - 1) < a("1e-12")
    assert width * a("2e-9") + 2 * (b + 4 * r) < a("1e-11")
    assert a("2e-9") / p < a("1e-13")
    assert (1 + r) ** 20 / (1 - b) - 1 < a("5e-15")
    assert (N + 6) + N * a("1.05") + a(1250) ** 2 / 460 + 2 + 120 + 1 < 3000000
    assert a("2.1") + a(2502) / 230 + 2 / p < 14 and a(4) / 230 < a(".02")
    for grad, extra, mag, lim in [
        (a(1250) / 230 + (a(1250) / 230) ** 2 / 2, e + a("2e-11"), 3000000, "5e-7"),
        (a(2) / 230 + a(2502) / 230 ** 2, a("1e-13"), 14, "5e-10"),
        (a(4) / 230 ** 2, 0, a(".02"), "5e-13"),
    ]:
        assert (e * grad + extra + a("5e-15") * mag) / pi < a(lim)
    assert (1 - b) ** (-100) - 1 < a("1e-13")
    assert a("5e-7") + 1250 * a("5e-10") + 781250 * a("5e-13") + a(782501) / 2 ** 50 < a("2e-6")
    assert a("2e-6") + a("2e-9") + a(1) / 2 ** 50 < a(".00007") / pi
    assert (a(144000000) * 16 * 700000).log() < 207 * a(".17")
    assert 2 * 350000 * 340000 * 15000000 + 1000 * N < 2 ** 63


if __name__ == "__main__":
    weights()
    pressure()
    phases()
    scan_margins()
    print("The weight, pressure, phase and cell margins passed.")
