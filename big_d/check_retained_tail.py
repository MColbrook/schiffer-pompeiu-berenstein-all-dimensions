"""Uniform cost of ordinary gaps for p >= 700000 (Supplement C5).

Compare a tridiagonal path with one of its sine modes. Only integer
operations and Arb enclosures enter the proof. Run with assertions enabled.
"""
from flint import arb as q, ctx

if not __debug__:
    raise RuntimeError("Enable assertions.")

ctx.prec = 128
P = 700000
K = 140


def margins():
    # H = log(144000000 * 16p)/.17 bounds every positive gap.
    logscale = q(144000000 * 16 * P).log()
    assert 2 < logscale < q(".17") * 207
    assert 80000000 * (1 / q(P).sqrt() + 1 / q(".88")) ** 2 < 144000000 * 16
    assert q(".1") + q(208) / P < q(".107")
    assert 2 * 207 + 113 < q(".88") * q(P).sqrt()
    assert q(2).sqrt() - 1 > q(".414")
    assert q(".414") - q(207) * (2 * 207 + 113) / P > q(".25")
    assert q(".17") * K > q(80000000 * 121).log()
    assert q(".44") * K > (80000000 * (1 + K / q(".25")) ** 2).log()
    assert q(".44") > 2 / (K + q(".25"))

    # Move P_i/P_i' from each X_i to the common radius Z.
    assert q("1.815") * q("1.1") * q("1.003") / 2 < q("1.002")
    assert 1 + q(".001") + 2 * q(".001") ** 2 < q("1.003")
    assert 253 * 85 == 21505
    assert (q("215.05") + q("1.002") * 207) / P < q(".001")
    factor = (1 + q("2.75") / P) / q(".997")
    assert factor * q("215.05") < 220
    assert factor * q("1.002") < q("1.1")
    assert 2 * (220 + q("1.1")) < P  # h = 1
    assert 220 + q("6.5") + q("3.1") * 2 < 226 + 4 * 2  # h >= 2
    print("Uniform localization and endpoint margins passed.")


def cap_loss(u, v):
    """Enclose delta, including all possible floored switches."""
    lift = 0
    if not (v < q(".1069") or u > q(".1661")):
        lift = 73 if v < q(".1299") else 134 if u > q(".145") else 143
    drop = 0 if v < q(".1499") or u > q(".2601") else 128
    return q(lift + drop) / 1000


def fee(u, v, h):
    """Round a common upper price per gap up to thousandths."""
    net = (80000000 * (1 + 1 / u) ** 2).log() - h * (q(".44") - cap_loss(u, v))
    if net < 0:
        return 0
    assert net > 0
    whole = h * (q(".4651") + ((1 + u) / u * (q(".55") + u) / (q(".45") + u)).log() / 2)
    cost = whole.min(net)
    if u < q(".14501"):
        cost *= q(".14502") / u
    else:
        assert u > q(".145")
    rounded = (1000 * cost).ceil().unique_fmpz()
    assert rounded is not None and rounded > 0
    return int(rounded)


def multiplicity(h, m, angle):
    """A positive separation on the orthogonal complement is required."""
    s = (m * angle).sin()
    B = 220 + q("1.1") * h
    D = h + B
    g = 4 * P * ((m - q(".5")) * angle).sin() * (angle / 2).sin()
    assert g > 2 * D, (h, m, g, D)
    radius = q(".5") + 2 * B * s * s / h + (h + B * s * (q(2) / h).sqrt()) ** 2 / (g - 2 * D)
    k = (radius / h).floor().unique_fmpz()
    assert k is not None and k >= 0
    return 1 + int(k), g - 2 * D


def price():
    sums, last, counts = [0, 0], [0, 0], [0, 0]
    examined = charged = 0
    separation = None
    for h in range(2, K + 1):
        angle = q.pi() / (2 * h)
        dev = q(2 * h + 113) / P
        for m in range(1, (2 * h - 1) // 3 + 1):
            examined += 1
            t = (m * angle).cos() - q(".5")
            u, v = t - dev, t + dev
            assert u > 0
            if u > q(".17405") and v < q(".23395"):
                continue
            assert v < q(".20") or u > q(".20")
            charge = fee(u, v, h)
            if not charge:
                continue
            number, gap = multiplicity(h, m, angle)
            separation = gap if separation is None else gap.min(separation)
            side = 0 if v < q(".20") else 1
            charged += 1
            sums[side] += charge * number
            counts[side] += number
            last[side] = h
    print("Pairs examined, charged", examined, charged)
    print("Smallest certified gap g-2D", separation)
    print("Multiplicity sums", *counts)
    print("Last charged gaps", *last)
    print("Costs in thousandths", *sums)
    assert examined == 6487 and charged == 862 and separation > q("182.9686")
    assert sums == [6621752, 3709018] and last == [124, 68]
    # C2 uses the sum over both intervals.
    total = sum(sums) + 60000
    assert total < 15 * P
    assert q(total) / (1000 * P) < q(".014843958")
    print("Bound for (S+60)/p", q(total) / (1000 * P))


if __name__ == "__main__":
    margins()
    price()
    print("Uniform tail cost bound passed.")
