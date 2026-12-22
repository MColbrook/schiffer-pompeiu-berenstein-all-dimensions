"""Marker tails at half-dimension 30000. Run with python-flint and assertions."""
from flint import arb as a, ctx

ctx.prec = 90
e = a(1) / 30000
b = a(".202")
d = a("1.815")


def maxbound(x, y):
    return a(x).max(a(y)).upper()


# Bins, additional step rates, and scaled path lengths at p=30000.
ranges = [
    (0, 20000, ".54", "216"),
    (0, 3200, ".60", "192"),
    (3000, 20000, ".60", "192"),
    (1640, 1900, ".615", "140.4"),
    (2100, 2460, ".615", "140.4"),
    (9850, 10060, ".75", "64.2"),
]
# Each tuple gives X, F, sum of separate generator maxima, pressure constants, tail.
limits = [
    ("4.686", "10.98", "36.16", "1", "1.63", ".0004"),
    ("4.976", "12.38", "40.75", "2.5", "1.003", ".0008"),
    ("2.82", "3.93", "10.72", "1", "1.63", ".0001"),
    ("3.021", "4.51", "31.91", "2", ".910", ".0001"),
    ("2.64", "3.45", "34.11", "2", ".910", ".0006"),
    ("2.89", "4.14", "9.25", "1", "1.63", ".0002"),
]


def angular():
    # [full auxiliary forward, reciprocal, Hilbert with absolute charge,
    # uncharged, full weight for low columns before reduction]
    m = [0] * 20
    mx = lx = tx = 0
    targets = [[[0] * 4 for i in range(2)] for j in ranges]
    for j in range(20001):
        lo = a(j) / 10000 - a(".000100")
        hi = a(j + 1) / 10000 + a(".000100")
        cc = lo.union(hi) + a(".5")
        orig = [
            (1070, "1.59"),
            (1300, "1.48"),
            (1450, "1.38"),
            (1500, "1.28"),
            (1580, "1.28"),
            (1660, "1.18"),
            (1710, "1.11"),
            (1740, "1.04"),
            (2600, "1.032"),
            (20001, "1.032"),
        ]
        opts = [
            (end, a(w))
            for (end, w), prev in zip(orig, [0] + [t[0] for t in orig])
            if j <= end + 1 and j >= prev - 2
        ]
        w = max(z for end, z in opts)
        w0 = [z * (a(".88") if 1500 < end <= 2600 else 1) for end, z in opts]
        up = (lo + a(".55")) * (1 + lo) / ((a(".45") * a(".55")).sqrt() * (1 + 2 * lo) ** 2) + 5 * e
        minup = (a(".5") + hi) * (1 + hi - e) / (a(".5") * (1 + 2 * hi) ** 2)
        v = (hi * (1 + hi) / (1 + 2 * hi) ** 2 * (1 + b * b / 4) + 5 * e).sqrt()
        r = b / 2 * (1 - 1 / (1 + 2 * hi) ** 2) + 5 * e
        uv = w * up
        if 1068 <= j <= 1661:
            uv = uv * (a(".16" if j <= 1451 else ".134").exp()).min(a("1.59") / w)
        low = v * v / (min(w0) * minup)
        cap = max(w0) * up
        assert low < v
        act = j <= 1791 or 2289 <= j <= 10000
        if act:
            ll = {}
            tt = {}
            for k in [1, -1, 2, -2]:
                H = 2 * cc * cc - 1
                l = 1 / (2 * k * cc * (1 if abs(k) == 1 else H))
                t = a(".5") - l * (H if abs(k) == 1 else 2 * H * H - 1)
                assert abs(l) < 6 and abs(t) < 6
                sig = 1 + (cc * cc - a(".25")) ** 2
                EE = a("6.25") * e * (2 + (2 * cc + a("6.25") * e) ** 2).sqrt()
                KK = ((4 + cc ** 4).sqrt() + cc * cc) / 2 + EE
                steps = 2 * abs(k)
                err = abs(l) * (
                    a("1.3") ** 2 * steps * KK ** (steps - 1) * EE + 4 * e * a("1.3") * KK ** steps
                )
                ll[k] = ((4 * l * l + sig).sqrt() + sig.sqrt()) / 2 + err
                mx = maxbound(mx, err)
                lx = maxbound(lx, abs(l))
                tx = maxbound(tx, abs(t))
                tt[k] = abs(t)

        for i, (l, h, rate, H) in enumerate(ranges):
            if not l <= j <= h:
                continue
            z = a(rate).exp()
            for s, (u, v1) in enumerate(
                [
                    (cap * a(".44").exp(), low / a(".44").exp()),
                    (low / a(".44").exp(), cap * a(".44").exp()),
                ]
            ):
                u *= z
                v1 *= z
                F = {1: r * u, -1: r * v1, 2: u * u / 2, -2: v1 * v1 / 2}
                B = [u + v1 + r, v * v * z * z + r * r / 2 + sum(F.values())] + [
                    sum(Y[k] * F[k] for k in F) if act else 0 for Y in (ll, tt)
                ]
                if act and l >= 9850:
                    B[2] = sum(
                        abs(1 / (2 * k * cc * (1 if abs(k) == 1 else 2 * cc * cc - 1)))
                        * F[k]
                        * a("1.02")
                        * (a("2.627") ** (2 * k) if k > 0 else a(".39") ** (-2 * k))
                        for k in F
                    )
                for m0, q0 in enumerate(B):
                    targets[i][s][m0] = maxbound(targets[i][s][m0], q0)

        vals = []
        for U, V, y in [
            (cap, low, 0),
            (low, cap, 0),
            (v, v, a(".031")),
            (uv, v, 0),
            (w * up, v, 0),
        ]:
            G = y.exp() if y else 1
            D = {1: r * G * U, -1: r * G * V, 2: (G * U) ** 2 / 2, -2: (G * V) ** 2 / 2}
            vals.extend([U + V + r, v * v + r * r / 2 + sum(D.values())])
            vals.extend([sum(Z[k] * D[k] for k in D) for Z in (ll, tt)] if act else [0, 0])
        for k, cost in enumerate(vals):
            m[k] = maxbound(m[k], cost)
    print("Angular maxima", [float(x) for x in m])
    print("transfer", float(mx), float(lx), float(tx))
    assert mx < a(".038") and lx < 6 and tx < 6
    bounds = [
        "1.76",
        "1.55",
        "2.77",
        "2.12",
        "1.76",
        "1.55",
        "2.77",
        "2.40",
        "1.09",
        ".61",
        ".924",
        ".800",
        "1.91",
        "1.55",
        "3.64",
        "2.98",
        "1.91",
        "1.55",
        "3.17",
        "2.98",
    ]
    assert all(x < a(y) for x, y in zip(m, bounds))
    # Beyond 2p only the global and high rows require extra markers.
    U = a(".62") * a("1.032")
    V = a(".51")
    beta = a(".101")
    assert U + V + beta < a("1.76") and (U + V + beta) ** 2 / 2 < a("1.55")
    assert (
        (a(".55") + 2 - 4 * e) * (3 - 4 * e) / ((a(".45") * a(".55")).sqrt() * (5 - 8 * e) ** 2)
        + 5 * e
    ) < a(".62")
    assert a(".25") * (1 + b * b / 4) + 5 * e < V * V
    assert 2 * V + beta < a("1.13") and (2 * V + beta) ** 2 / 2 < a(".64")
    for i, (l, h, rate, H) in enumerate(ranges):
        x, f, g, C, K, tail = map(a, limits[i])
        for X, F, L, Q in targets[i]:
            assert X < x and F < f and L + Q < g, (i, X, F, L + Q)
        if h == 20000:
            u = U * (a(rate) + a(".44")).exp()
            v = V * (a(rate) - a(".44")).exp()
            assert u + v + beta < x
            assert (u * u + v * v + beta * beta) / 2 + beta * (u + v) + V * V * (
                2 * a(rate)
            ).exp() < f
        r = max(a(1), x / 4)
        y = d * (f + 1000 * e * r ** 6)
        assert 500 * e * r ** 4 < 1 and y < 26 and a(rate) * a(H) > 1
        cost = C * (d * g + K * y - a(rate) * a(H)).exp() / e
        print("Path tail", i, cost)
        assert cost < tail
    assert 2 * sum(a(q[-1]) for q in limits) + a(".0005") < a(".005")


def scalars():
    # Global pressure at radius 26 and unrestricted difference.
    assert 1 / (1 - 26 * e / 2) + (a("1.003") + a("2.003") * ((1 - 26 * e / 2) ** (-2) - 1)) / a(
        "1.63"
    ) < a("1.63")
    D = a(".88").exp()
    assert (d * a("5.17") * D + a("1.63") * d * (a("1.55") * D + 1000 * e)).exp() < a("1e15")
    assert (18 - d * 8) / d * 500 < 1000
    assert a("1.76") * a(".44").exp() < 4
    # Oscillatory radial bound for every x in [0,.321] at the same radius.
    v = a(".321")
    assert 32 / (2 - 26 * e) < 17
    assert (
        4 * v * (1 + v) / 4 * ((1 - 31 * e / 2) ** (-2) - 1) + (4 * v + 2) * e / (2 - 26 * e) ** 2
    ) < 18 * e
    assert (18 + a("8.5")) / a(".57") + 17 < 70
    assert 1 + 70 * e < a("1.003")
    assert 1 - (v + a(".5")) ** 2 > a(".57") ** 2
    assert a("1.281") / a(".57") < a("2.5")
    assert 1 - a(".747") ** 2 > a(".66") ** 2
    assert a("1.281") / a(".66") < 2
    assert (a("1.25") - a(".663") ** 2).sqrt() + 70 * e < a(".910")
    # Evanescent order ratios and length factors.
    assert a(".985") - 3 * e > a(".984")
    assert 2 * (a("2.968") - e) / (2 + 5 * e) > a("2.967")
    assert 1 / (a("2.967") - a(".39")) < a(".39")
    y = a(0)
    assert 3 + 10 * e < a("3.001")
    for _ in range(8):
        y = 1 / (a("3.001") - y)
    assert y > 1 / a("2.627")
    assert a(".984") * 2 / (2 + 5 * e) > a(".983")
    assert ((1 + (1 - 1 / a("2.627")) ** 2) / (1 + (a(".983") - a(".39")) ** 2)).sqrt() < a("1.02")
    # Support and path regions.
    A, B, C = a(".179"), a(".229"), a(".99993")
    assert C + 2 * e < 1 and A + 2 * e < a(".1791") and B - 2 * e > a(".2289")
    H0, H, G, H1 = map(a, (".00720", ".00468", ".00640", ".00214"))
    assert a(".31") + 8 * e + H0 < a(".320") and a(".31") - 8 * e - H0 > a(".300")
    assert a(".17405") + 8 * e + H < A and a(".23395") - 8 * e - H > B
    assert a(".99750") + 8 * e + H1 < C
    assert a(".1723") + 8 * e + G < A and a(".2357") - 8 * e - G > B
    assert a(".9932") + 8 * e + G < C
    for j, k, lo, hi in [
        (".1723", ".17405", ".164", ".190"),
        (".23395", ".2357", ".210", ".246"),
        (".9932", ".99750", ".985", "1.006"),
    ]:
        assert a(j) - 8 * e - G > a(lo) and a(k) + 8 * e + G < a(hi)
    assert A + 100 * e < a(".18234") and B - 100 * e > a(".22566")
    assert G + 100 * e < a(".00974")
    # Marker restoration after extracting the two signed coefficients.
    assert (1 + 25 * e) * (1 + 4 * e / a("1.75")) ** 4 * a("1.75") + a("1.001") * (
        1 + 8 * e / a("1.75")
    ) ** 4 < a("1.75") ** 2
    assert a(".51") ** 2 * 9 + a(".101") ** 2 / 2 < a("2.4")
    assert a("1.75") ** 4 * (a("1.75") * d * a("2.4")).exp() < a("1e5")
    assert 10 ** 12 * 3 ** 8 * a(".7") ** (-4) * 10 ** 5 < a("1e22")
    assert a("1e22") / 3 ** 64 < a(".0005")
    print("Pressure, localization and restoration tests passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    scalars()
    angular()
