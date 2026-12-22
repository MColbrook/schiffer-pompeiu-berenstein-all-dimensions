"""Rotation count after eliminating the first two shifts away from the pole."""

from flint import arb as A, ctx
from fractions import Fraction as Q
from itertools import groupby

ctx.prec = 110
if not __debug__:
    raise RuntimeError("Assertions required")
p = 30000
eps = A(1) / p
d = A("1.815")
b = A(".284")
a = A(".16")
c0 = A(".5").sqrt()
h = A(".05")


def hi(*values):
    return max(A(v).upper() for v in values)


def ab(v):
    return abs(v).upper()


def clip(v):
    if v < 0:
        return A(0)
    if v > 1:
        return A(1)
    return v.intersection(A(".5", ".5000001"))


def dot(A1, A2):
    return [[A1[i][0] * A2[0][j] + A1[i][1] * A2[1][j] for j in (0, 1)] for i in (0, 1)]


def plus(A1, A2):
    return [[A1[i][j] + A2[i][j] for j in (0, 1)] for i in (0, 1)]


def norm(M):
    return sum(ab(y) ** 2 for row in M for y in row).sqrt()


def diff_product(c, k):
    # Bound derivative in x=1/R at fixed c of transfer from i to i-k.
    X = A(0).union(eps / 2)
    s = 1 if k > 0 else -1
    U = [[1, 0], [0, 1]]
    U1 = [[0, 0], [0, 0]]
    for j in range(2 * abs(k)):
        r = -1 - s * (A(".5") + j)
        w = c + r * X
        M = [[w, s], [s * (w * w - 1), w]]
        M1 = [[r, 0], [2 * r * s * w, r]]
        U1 = plus(dot(M1, U), dot(M, U1))
        U = dot(M, U)
    return norm(U1) / 2


def local(c):
    # Use a real argument containing every c on the stencil.
    t = c - c0
    g = hi(0, (1 - 1 / (4 * c * c)) / 4)
    gp = 1 / (8 * c**3)
    B = 2 * b * g
    G = g * (1 + b * b * g)
    U = G.sqrt()
    Bp = 2 * b * gp
    Gp = gp * (1 + 2 * b * b * g)
    f = G + B**2 / 2
    fp = Gp + B * Bp
    top = clip((A("1.043") - c) / A(".043"))
    td = A(0) if c < 1 or c > A("1.043") else 1 / A(".043")
    pole = clip((t / h) ** 2)
    pd = A(0) if abs(t) > h else 2 * ab(t) / h**2
    l1 = top
    l2 = top * pole
    dl1 = td
    dl2 = td + pd
    w = 2 * c * c - 1
    e1 = ab(top / (2 * c))
    s1 = e1 * ab(w)
    ds1 = td * ab(c - 1 / (2 * c)) + 1 + 1 / (2 * c * c)
    if abs(t) > h:
        e2 = ab(top / (4 * c * w))
        de2 = (td + 1 / c + 4 * c / abs(w)) / (4 * c * abs(w))
        de2 = hi(de2)
    else:
        e2 = ab(t) / (8 * c * (c + c0) * h * h)
        de2 = hi((1 + ab(t) * (1 / c + 1 / (c + c0))) / (8 * c * (c + c0) * h * h))
    s2 = e2 * ab(2 * w * w - 1)
    ds2 = dl2 * ab(c - 1 / (2 * c)) + 1 + 1 / (2 * c * c) + de2
    res = ab(1 - l2) * G + ab(1 - l1) * 2 * B * U
    resp = dl2 * G + ab(1 - l2) * Gp
    if not c < 1:
        resp += td * 2 * B * U + ab(1 - l1) * (2 * Bp * U + B * Gp / U)
    Z = A("1.25") - c * c
    Y = d * (f + res) + A(".033") / Z
    DY = d * (fp + resp) + A(".066") * c / Z**2
    # Separate bounds for the absolute row and column tests.
    c1 = G + A(".0003")
    c2 = (G + A(".0003")).sqrt()
    c3 = B + A(".00019")
    w1 = (2 * c2 * c3).upper()
    w2 = c1
    p1 = ab(l1) + s1
    p2 = ab(l2) + s2
    P = d * (p1 * w1 + p2 * w2)
    Pprime = d * ((dl1 + A("2.1") + ds1) * w1 + (dl2 + A("2.1") + ds2) * w2)
    Pe = d * (
        w1 * e1 * hi(diff_product(c, 1), diff_product(c, -1))
        + w2 * e2 * hi(diff_product(c, 2), diff_product(c, -2))
    )
    Sh = d * (w1 * s1 + w2 * s2)
    gap = d * res + A(".033") / Z
    return [g, G, U, B, f, fp, Y, DY, w1, w2, P, Pprime, Pe, p1, p2, Sh, gap]


def bound():
    R = None
    for j in range(499, 1046):
        c = A(j) / 1000 + A(".0005", ".0007")
        z = local(c)
        R = [hi(t) for t in z] if not R else [hi(t, q) for t, q in zip(z, R)]
    print("maxima", [round(float(t), 6) for t in R])
    g, G, U, B, f, fp, Y, DY, w1, w2, P, Pprime, Pe, p1, p2, Sh, gap = R
    H = d * (f + w1 + w2 + 10 * eps)
    J = d * (w1 + 2 * w2)
    T = Sh + gap + d * (w1 + w2 + 10 * eps)
    T = hi(T, P)
    boundH = J * (DY + A("2.1") * Y)
    boundP = 2 * P * (DY + A("2.1") * Y)
    grad = A("1.4")
    direct = 2 * (p2 * A(".45") * grad + p1 * (A(".113") * grad + A(".45") * A(".55")))
    boundF = 2 * P * A("2.1") * H + d * d * direct * A("1.01") + Pprime * J
    w = A("1.095") * hi(Y, H) + 64 * eps
    weight = A("1.26") * (w.exp() - 1) / w
    start = A("1.26") * w.exp()
    cost = weight * (32 + 2 * T * 32 + boundH + hi(boundP, boundF)) + start * Pe + 12 * T + 6 + 120
    print(
        "H J T cH cP cF w weight start cost",
        [round(float(t), 6) for t in (H, J, T, boundH, boundP, boundF, w, weight, start, cost)],
    )

    assert cost < 750
    assert H < A(".91") and Y < A("1.12") and DY < 16
    assert P < 1 and Pe < 11 and Pprime < 27
    assert w < A("1.24") and T < 2 and J < A(".90")
    assert w1 < A(".098") and w2 < A(".197")
    assert p1 < A("1.51") and p2 < A("3.8") and Sh < A(".59")


arb = A


def run(P, H, lower, upper, margin, end, subdivisions=5000):
    # All settings are lower bounds on p, or exact rational data.
    r, s, m = map(Q, (lower, upper, margin))
    assert 0 < r < s < Q(1, 2)
    pi = arb.pi()
    b = (1 - 2 * arb(str(r))) / arb(str(r * (1 - r))).sqrt()
    assert b < arb(".50") and P >= 2000 and H >= 1
    m = arb(str(m))
    assert m <= arb(".20")
    N = subdivisions
    L = 2 * H + 1
    first = (N * P) // (2 * P + 5)
    last = int(Q(end) * N)
    assert Q(last, N) == Q(end)
    counts = []
    for j in range(first, last):
        a = arb(j) / N - arb(H) / P
        d = arb(j + 1) / N + arb(H) / P
        assert d < 1 and a > arb(".47")
        k = (1 - d * d).sqrt()
        K = (1 - a * a).sqrt()
        mid = arb(2 * j + 1) / (2 * N)
        e = arb(1) / (4 * P)
        A = e * (1 + (2 * d + e) / k)
        B = d / (P * k * k)
        assert 2 * A + A * A < arb(".05") and B < arb(".035")
        E = arb("1.01") * (2 * A + A * A) + arb("1.03") * B
        g = (1 - 1 / (4 * d * d)) / 4
        g0 = (1 - 1 / (4 * a * a)) / 4 if a > arb(".5") else arb(0)
        u = max(abs(mid - arb(".707106781")).lower() - arb(".002"), arb(0))
        l = max(arb(0), (arb(1) - (u / arb(".05")) ** 2).upper())
        den = arb("1.25") - d * d
        extra = arb("1.815") * g * (1 + arb(".284") ** 2 * g) * l
        W = 2 * extra + 2 * m / den
        center = arb("1.815") * (
            K * (g + 3 * arb(".284") ** 2 * g * g) - k * (g0 + 3 * arb(".16") ** 2 * g0 * g0)
        )
        W += arb(".0005")
        ell = K * W + center + 2 * H * (E + 1 / (N * k)) + H * (H + 1) / (P * k)
        if not ell < pi:
            counts.append(L)
            continue

        # Largest number of multiples 0,...,2H of alpha in a closed
        # arc of length ell modulo pi. For each candidate left endpoint
        # use necessary conditions on the positive and negative gaps.
        alpha = 2 * mid.acos()
        pos, neg = [0], [0]
        for h in range(1, L):
            phase = h * alpha
            t = (phase / pi).floor()
            if not t.is_exact():
                x, y = 1, 1
            else:
                z = phase - t * pi
                x = int(not z > ell)
                y = int(not (z > 0 and pi - z > ell))
            pos.append(pos[-1] + x)
            neg.append(neg[-1] + y)
        counts.append(1 + max(neg[u] + pos[L - 1 - u] for u in range(L)))

    # Sum by maximal runs of bins having the same upper bound. A run
    # of length t/N contains at most (p+5/2)t/N+1 centers.
    runs = [(q, len(list(seq))) for q, seq in groupby(counts)]
    bound = sum((Q(1) + Q(5, 2 * P)) * t * q / N + Q(q, P) for q, t in runs) / L
    # Initial H uncovered sites, and tail from c=end-H/p to 1+2/p.
    bound += Q(2 * H + 1, P) + (1 + Q(5, 2 * P)) * (1 + Q(2, P) - Q(end))
    splits = 2 * (s - r) - Q(1, P)
    up = (bound.numerator * 10**6 + bound.denominator - 1) // bound.denominator
    low = (splits.numerator * 10**6) // splits.denominator
    print(
        P,
        L,
        lower,
        upper,
        margin,
        end,
        len(runs),
        "hits <=",
        up,
        "ppm, splits >=",
        low,
        "ppm",
        flush=True,
    )
    return bound, splits


if __name__ == "__main__":
    bound()
    res, n = run(30000, 20, ".43", ".46", ".033", ".998")
    assert res < Q(56943, 10**6) and n >= Q(59966, 10**6)
    gg = lambda x: (1 - 1 / (1 + 2 * x) ** 2) / 4
    cap = [
        eps.upper()
        + A(str(Q(k + 1, 100))) ** 2
        + 300 * gg(A(str(Q(k + 1, 100)))) ** 2 * (A("1.25") - (A(".5") + A(k) / 100) ** 2) ** 2
        for k in range(55)
    ]
    print("max and total L^2", hi(*cap), sum(cap) * (A(".01") + eps))
    assert hi(*cap) < 3
    assert sum(cap) * (A(".01") + eps) * 2 * A(".0014") * d * A("1.001") < A(".007")
