"""Bounds for truncating angular paths in the conjugated surface derivative."""

from flint import arb as a, ctx

ctx.prec = 105
if not __debug__:
    raise RuntimeError("Use assertions")
e = a(1) / 30000
d = a("1.815")
b = a(".284")


def upper(*values):
    return max(a(x).upper() for x in values)


def bound(j, step, settings=None):
    caplist = [
        (105, "1.54"),
        (135, "1.47"),
        (150, "1.31"),
        (160, "1.09"),
        (168, ".973"),
        (175, ".847"),
        (245, ".715"),
        (255, ".862"),
        (2000, "1.10"),
    ]
    lo = max(a(0), a(j) / 1000 - 4 * e)
    hi = a(j + 1) / 1000 + 4 * e
    halo_steps = 0
    x = lo.union(hi)
    c = x + a(".5")
    cr = hi + a(".5")
    opts = [
        a(w)
        for (end, w), prev in zip(caplist, [0] + [t[0] for t in caplist])
        if j <= end + halo_steps and j >= prev - 1 - halo_steps
    ]
    w = max(opts)
    vmin = (a(".54") + hi) * (1 + hi - e) / (a(".5") * (1 + 2 * hi) ** 2)
    minw = min(opts)
    up = (a(".57") + lo) * (1 + lo) / ((a(".57") * a(".43")).sqrt() * (1 + 2 * lo) ** 2) + 5 * e
    stay = b / 2 * (1 - 1 / (1 + 2 * hi) ** 2) + 5 * e
    edge = (hi * (1 + hi) / (1 + 2 * hi) ** 2 * (1 + b * b / 4) + 5 * e).sqrt()
    if j >= 2000:
        assert up < a(".65") and vmin > a(".5")
        up = a(".65")
        vmin = a(".5")
        edge = a(".506")
        stay = a(".143")
        w = minw = a("1.10")
    u = w * up * a(".44").exp()
    v = edge**2 / (vmin * minw * a(".44").exp())
    if settings == "hilbert":
        u = v = edge
    if settings == "actual":
        u = up * (
            a("1.56")
            if j <= 150
            else (a("1.20") if (159 <= j <= 168 or 245 <= j <= 255) else a("1.10"))
        )
        v = edge
    h = a(step).exp()
    u *= h
    v *= h
    if settings == "reverse":
        u = edge * h * a(".44").exp()
        v = edge * h / a(".44").exp()
    X = stay + u + v
    f = edge**2 * h * h + stay**2 / 2
    F = f + stay * (u + v) + (u * u + v * v) / 2
    if not ((lo < a(".1878") or hi > a(".2262")) and lo < 1):
        return [X, F, f, *([a(0)] * 4)]
    ldict = {}
    tdict = {}
    ndict = {}
    H = 2 * c * c - 1
    rt = (a(1) / 2).sqrt()
    rlo = lo + a(".5")
    rhi = hi + a(".5")
    pole = rt - rhi if j <= 190 else rlo - rt
    for k in (1, -1, 2, -2):
        s = 1 if k > 0 else -1
        l = 1 / (2 * k * c * (1 if abs(k) == 1 else H))
        t = a(".5") - l * (H if abs(k) == 1 else 2 * H * H - 1)
        sig = c**4
        ndict[k] = (
            ((4 * l * l + sig).sqrt() + sig.sqrt()) / 2
            + abs(l) * e * 30 * (1 + 2 * cr) * (1 + cr**2 / 2 + cr**4 / 8 + a(".003")) ** 3
        ).upper()
        ldict[k] = abs(l).upper()
        tdict[k] = abs(t).upper()

    G = []
    for side in [1, -1]:
        L = Q = a(0)
        for k, A in [(2, u * u / 2), (1, u * stay), (-1, v * stay), (-2, v * v / 2)]:
            L += A * ndict[k * side]
            Q += A * tdict[k * side]
        G.extend([L, Q])
    return [X, F, f, *G]


def calculate(I, J, rate, kappa, settings=None):
    X, F, f, l, q, lr, qr = [
        upper(*z) for z in zip(*(bound(j, rate, settings) for j in range(I, J + 1)))
    ]
    G = lr + qr if settings == "reverse" else l + q
    print(I, J, rate, settings, *[round(float(z), 3) for z in (X, F, f, l, q, lr, qr, G)], end=" ")
    if rate != "0":
        assert X < a("4.4") and F < a("9.4")
        assert F >= f and d * (F + a(".04")) < 18
        return 20 * (d * (G + a(kappa) * (F + a(".04")))).exp()
    return X, F, l, q, lr, qr


def check():
    for w in (None, "reverse"):
        for i, j, r, m, N in [
            (0, 2000, ".45", "1.65", 216),
            (0, 330, ".45", "1.01", 192),
            (300, 1100, ".60", "1.65", 105),
            (171, 193, ".65", ".92", 128),
            (219, 245, ".65", ".92", 128),
        ]:
            z = calculate(i, j, r, m, w) * 30000 / ((a(r) - a(".0001")) * N).exp()
            print("Tail", z.str(4))
            assert z < a(".001")
        X, F, l, q, lr, qr = calculate(0, 2000, "0", "1.65", w)
        assert X < 3 and F < 4
        assert 20 * (d * ((lr + qr if w else l + q) + a("1.65") * (F + a(".04")))).exp() < a("1e18")
        print()
    for w in ("hilbert", "actual"):
        X, F, l, q, lr, qr = calculate(0, 2000, "0", "1.65", w)
        if w == "hilbert":
            assert l < a(".97") and q < a(".90")
        print()


if __name__ == "__main__":
    check()
