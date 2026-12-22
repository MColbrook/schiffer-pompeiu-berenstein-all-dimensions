"""Bounds on the phase speed and the radial graph."""

import sys
import numpy as np
from flint import arb as A, ctx

ctx.prec = 160
if not __debug__:
    raise RuntimeError("Assertions required")


def verify(h):
    K = len(h) - 1
    D = A("1.815")
    p = A(30000)
    assert K >= 20

    def top(*v):
        return max(A(t).upper() for t in v)

    # A row is divided by delta before use. Cauchy on disks of radius .1
    # in b permits a factor ten for the derivative of any remainder.
    def budget(j, k):
        return sum(
            A(float(h[i, j])) * (2048 / p) ** i * p ** (k - 1) for i in range(k, K + 1)
        ) / D + (A("1e-18") if j <= 2 else 0)

    b = A(".284")
    bl = A(".16")
    assert (1 - 2 * A(".46")) ** 2 > bl**2 * A(".46") * A(".54")
    assert b**2 * A(".43") * A(".57") > A(".14") ** 2
    assert b + A(".1") < A(".3840001")
    # Bounds for C=(h/d-P2/2)/e. Terms in rows 0,1 start with e.
    a0 = budget(0, 3)
    a1 = budget(1, 3)
    assert 3 * D / 8 + A("2.75") + 2 * b * b + A(".5") + a0 < 20
    assert 4 * bl + 10 * a0 < 20 * bl
    assert b * (17 * D / 4 + A("4.5") + 4 * b * b + 2) + a1 < 60
    assert 17 * D / 4 + A("4.5") + 12 * b * b + 2 + 10 * a1 < 60
    assert A("3.25") + 5 * D / 8 + budget(2, 2) < A("4.5")
    assert (
        bl * (4 + (2 * (16 * D + A("2.5")) + 32 * b * b) / p) + 10 * budget(2, 3) / p
        < A("4.1") * bl
    )
    assert D * bl + budget(3, 2) < A("1.88") * bl
    assert D + 10 * budget(3, 2) < A("1.9")
    assert 19 * D / 16 + budget(4, 2) < A("2.3")
    assert 10 * budget(4, 2) < A(".03")
    tail = 10 * sum(
        j * (j - 1) * (j - 2) * A("1.56") ** (j - 3) * budget(j, 2) for j in range(5, 3 * K + 3)
    )
    print("Speed tail derivative", tail.str(10))
    assert tail < 250
    print("Speed and coefficient hypotheses passed.")


caps = [
    [2037, 5643, 13749, 28686, 49642, 9028, 44224, 232112, 1285706],
    [5759, 14047, 30017, 54947, 84064, 28093, 148161, 827863, 4850992],
    [11602, 25941, 50794, 85402, 120765, 59663, 328363, 1904843, 11554543],
    [17928, 37978, 70487, 112561, 151793, 94945, 535487, 3175328, 19660686],
    [33055, 64933, 111907, 166505, 210516, 181812, 1059161, 6468972, 41193409],
    [48516, 90941, 149731, 213369, 259618, 272822, 1620395, 10076479, 65300506],
    [263370, 404523, 552145, 671905, 765239, 1618090, 10452403, 71122947, 517370831],
]
inflated_caps = [
    [6903, 16462, 34388, 61563, 92261, 34159, 182230, 1028448, 6081770],
    [21819, 45111, 81745, 127579, 168466, 117012, 666997, 3993445, 24951793],
    [46986, 88417, 146128, 208978, 255068, 263742, 1563976, 9711123, 62839927],
    [75495, 134145, 209734, 284814, 332911, 434941, 2639798, 16757539, 110909096],
    [146703, 240927, 349460, 444092, 498271, 874902, 5483264, 35966504, 247381538],
    [222344, 348070, 483126, 593837, 667851, 1354265, 8667940, 58272111, 415459923],
    [
        2 * 10**14,
        8 * 10**15,
        3 * 10**17,
        12 * 10**18,
        45 * 10**19,
        41 * 10**15,
        81 * 10**17,
        17 * 10**20,
        34 * 10**22,
    ],
]


def masses(h, exponential=False):
    from math import factorial

    K = len(h) - 1
    p = A(30000)
    rates = [A(x) for x in ("1.6", "2", "2.3", "2.5", "2.8", "3", "4")]
    # Cauchy on the exact seed adds at most 1e-18 per coefficient.
    W = [
        sum(A(float(h[k, j])) * (2048 / p) ** k * p * p for k in range(2, K + 1))
        + (A("1e-18") if j <= 2 else 0)
        for j in range(3 * K + 3)
    ]
    print("Radius, x derivatives 0..4, Euler powers 1..4")
    output = []
    for r in rates:
        if exponential:
            r *= A(".26").exp()
        z = []
        for a in range(5):
            z.append(
                sum(
                    factorial(j) // factorial(j - a) * r ** (j - a) * W[j] for j in range(a, len(W))
                )
            )
        for a in range(1, 5):
            z.append(sum(j**a * r**j * W[j] for j in range(1, len(W))))
        print(r.str(4), *[round(float(v), 4) for v in z], flush=True)
        assert all(v < c for v, c in zip(z, (inflated_caps if exponential else caps)[len(output)]))
        output.append(z)
    return output


if __name__ == "__main__":
    h = np.load(sys.argv[1], allow_pickle=False)
    verify(h)
    masses(h)
    masses(h, True)
