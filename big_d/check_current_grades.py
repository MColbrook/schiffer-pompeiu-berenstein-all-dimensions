"""Uniform scalar estimates for the graded current in B5 and B6.

Run with assertions enabled. The trial is generated exactly, with the
same order-two monic polynomial replacement as in A3.
"""
from flint import arb, ctx
from check_trial20 import init, b, d, x

if not __debug__:
    raise RuntimeError("Enable assertions")
ctx.prec = 160


def a(x):
    return arb(str(x))


e = arb(1) / 30000
B = a(".202")
T = a("1.815")


def trial():
    h, dt, Q = init()
    assert h[0] == d * x ** 2 / 2
    assert (
        h[1]
        == d * (-1 - b * x * 2 + (6 - 4 * b ** 2) * x ** 2) / 2
        + d ** 2 * (-10 * x ** 2 - 16 * b * x ** 3 + 19 * x ** 4) / 16
    )
    assert not dt[0] and not dt[1]
    low = a(1)
    for i in range(5, 15, 3):
        low *= 1 - (i + 1) * T / (2 * (2 * i - 1) * (i - 2))
    assert low > 0
    radius = a("1.25")
    # Corrections from replacing x^2 by P2 at orders zero and one.
    r0 = 2 * B * radius + a(".5") + (3 + 2 * B ** 2) * (2 * B * radius + 1)
    rx = 2 * B * (1 + 3 + 2 * B ** 2)
    rb = 2 * radius * (1 + 3 + 2 * B ** 2) + 4 * B * (2 * B * radius + 1)
    rc = 4 * B
    for row, divisor in [(h, a(1)), (dt, low ** 2)]:
        for i, F in enumerate(row[2:], 2):
            weight = e ** (i - 2) / divisor ** i
            for (j, k, l), z in F.terms():
                j, k, l = map(int, (j, k, l))
                assert k > 0 and (j + l) % 2 == 0
                if k == 1 and l < 2:
                    continue
                w = abs(arb(z)) * weight * B ** j * T ** (k - 1)
                power = radius ** l
                derivative = l * power / radius
                constant = int(l == 0)
                if k == 1:
                    assert l == 2
                    power += 2 * B * e * radius + e
                    derivative += 2 * B * e
                    rb += w * 2 * e * radius
                    constant = e
                r0 += w * power
                rx += w * derivative
                rb += w * j / B * power
                rc += w * j / B * constant
    for label, val, cap in [("R", r0, 300), ("R_x", rx, 950), ("R_b", rb, 300), ("R_b(0)", rc, 3)]:
        print(label, val.str(12), flush=True)
        assert val < cap


def bounds():
    def check(label, val, cap):
        assert val < a(cap), (label, val, cap)
        print(label, val.str(9), "<", cap, flush=True)

    g = a(".65") * e.sqrt()
    r = a("1.009")
    t = a("1.006")
    c = a("2.001")
    z, z0, zb = a("2.25"), a("1.12"), a("2.21")
    f = 2 * r * t
    assert 1 + e / g < r and 2 / (1 - 2 * e) < c and c * B < a(".405")
    assert (1 + B ** 2 / 4) / ((1 - 3 * e) * (1 - e)) < t ** 2
    check("diff U^2 / e", (1 + B ** 2 / 4) / (1 - 3 * e) ** 3 + B ** 2 / 4, "1.03")
    assert f < a("2.04") and f + B * c / 2 < z and c + B * f / 2 < zb
    assert (arb(11) / 9).sqrt() + (r - 1) * t < z0
    check("[Z,Z_b]", c * f * (1 + B ** 2 / 4) + B * r ** 2 * t ** 2, "4.4")
    assert 3 - 2 * B ** 2 - 5 * T / 8 > 0 and 3 + 5 * T / 8 < 5
    K = a(".5") + B * z0 + 5 * z0 ** 2 + B * T * z0 ** 3 + 19 * T * z0 ** 4 / 16
    K1 = B + 10 * z0 + 3 * B * T * z0 ** 2 + 19 * T * z0 ** 3 / 4
    check("H", T * (arb(11) / 18 - a(".20") + z0 * (r - 1) * t + e * K + 300 * e ** 2), ".82")
    check(
        "H_b",
        (z0 + e * K1 + 950 * e ** 2) * zb
        + e * z * (1 + 4 * B * z0 + T * z0 ** 2) / g.sqrt()
        + 300 * e ** 2 / g,
        "2.6",
    )
    DD = a("2.26")
    assert z + e * (B / g.sqrt() + z * (K1 - B) / z0) + 950 * e ** 2 / g.sqrt() < DD
    check("[H,H_b]", a("4.4") * DD ** 2, 23)
    # Series bounds for clamped coefficients.
    A = 2 + 6 * e
    U = a("2.44")
    w = a("2.46")
    kc = max(1 - ((1 - e) ** 2 - e ** 2 / 4) / A ** 2, U ** 2 / 4 - 1)
    check("kappa", kc + U ** 2 / 4 * ((1 - w * e / 2) ** -2 - 1), ".77")
    assert 4 * U / (2 - w * e) ** 2 < a("2.5")
    assert a("2.5") * a("2.04") * DD < 13
    r0 = a(".82")
    q = (1 - r0 * e / 2) ** -2
    assert r0 / (2 - r0 * e) < a(".42")
    check("M22", max(A / 2 - 1 / A, U / 2 - 1 / U) + e * q / 4 + U * (q - 1) / 2, ".82")
    assert A + q < a("3.01")
    m = a("2.01")
    assert (1 + 10 * e) * c < m and e < g
    assert a(".82") * m < a("1.66") and (a(".82") + a("3.01") / 4) * m < a("3.18")
    assert f * m < a("4.2") and f * a("1.66") / 2 < a("1.74")
    for name, u, v, cap, target in [("F", m, m, "5.3", 12), ("E", a("1.66"), a("3.18"), "18", 41)]:
        a0 = 0 if name == "F" else 2 * (a("1.03") * u + t ** 2 * v)
        a1 = r * B * m * t * u
        a2 = 2 * r ** 2 * t ** 2 * r.sqrt() * v
        check("[Z," + name + "]", a0 + a1 + a2, cap)
        assert DD * a(cap) < target
    # Positivity of the main term.
    assert f * r * t < 3 and (1 + 10 * e) * c * f / 2 < a("2.1")
    assert 8 + 3 * (1 + 10 * e) + 2 * c + B * f / 2 < a("18.3")
    check("linear", (a("18.3") + 4 * z ** 2) * e / g + a("2.1") * B, ".82")
    check(
        "remainder",
        T * (z ** 3 * e / g.sqrt() + 3 * B * z ** 2 * zb * e + 19 * z ** 2 * z0 * zb * e / 4)
        + 3 * (e / g) ** 2
        + 300 * e ** 2 * z / (a("1.25") * g * g.sqrt())
        + 950 * zb * e ** 2 / g,
        ".020",
    )


if __name__ == "__main__":
    bounds()
    trial()
    print("Verified B5 and B6.")
