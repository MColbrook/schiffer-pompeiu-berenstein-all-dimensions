"""Bounds on the two directed sums for the surface derivative."""

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

from flint import arb as a, arb_series as P, ctx


# Keys are (signed shift, radial derivative, power of d).
def signed_second(lo, hi, e, b):
    oldcap = ctx.cap
    ctx.cap = 3
    eps = a(0).union(e)
    cc = (lo - 20 * e + a(".5")).union(hi + 20 * e + a(".5"))
    c = P([cc, 1])
    v = c - a(".5")
    den = 1 + 2 * v
    beta = b / 2 * (1 - (1 - 2 * eps) / ((den - 2 * eps) * den))
    gamma = (
        v
        * (1 + v - 2 * eps)
        / ((den - 3 * eps) * (den - eps))
        * (1 + b * b / 4 * (1 - (den - 2 * eps) ** (-2)))
    )
    gp = gamma.derivative()
    g = [P([1]), gamma]
    for _ in range(10):
        g.append(g[-1] * gamma)
    f = gamma + beta * beta / 2
    H = 2 * c * c - 1

    def mon(k=0, m=0, z=0, x=1):
        return {(k, m, z): P([x]) if not isinstance(x, P) else x}

    def addto(R, I, x):
        R[I] = R[I] + x if I in R else x

    def add(*args):
        R = {}
        for A in args:
            for i, x in A.items():
                addto(R, i, x)
        return R

    def sc(A, x=1, m=0, z=0):
        return {(k, h + m, i + z): v * x for (k, h, i), v in A.items()}

    def mul(A, B):
        R = {}
        for (k, m, z), u in A.items():
            for (l, n, w), v in B.items():
                h = min(abs(k), abs(l)) if k * l < 0 else 0
                addto(R, (k + l, m + n, z + w), u * v * g[h])
        return R

    def comm(A, B):  # [A,B]/epsilon
        R = {}
        for (k, m, z), u in A.items():
            for (l, n, w), v in B.items():
                h = min(abs(k), abs(l)) if k * l < 0 else 0
                x = (l * u.derivative() * v - k * u * v.derivative()) * g[h]
                if h:
                    x += u * v * gp * g[h - 1] * (l * max(-k, 0) - k * max(-l, 0))
                addto(R, (k + l, m + n, z + w), x)
        return R

    F = {(k, 0, 0): P([a(".5")]) if abs(k) == 2 else beta for k in (-1, 1, -2, 2)}
    F[0, 0, 0] = f
    X = add(mon(1), mon(-1), mon(x=beta))
    X2 = sc(F, 2)
    K = add(
        mon(x=a("-.5")),
        sc(X, -b),
        sc(X2, a("3.25") - 2 * b * b),
        sc(X2, a("-.625"), z=1),
        sc(mul(X, X2), -b, z=1),
        sc(mul(X2, X2), a("1.1875"), z=1),
    )
    K0 = K
    G = mul(X, add(mon(1, x=a(".5") - c), mon(-1, x=a(".5") + c), mon(x=beta / 2)))
    K = add(sc(K, m=2), G)
    Q = {}
    D0 = a("2.5") + a(0).union(e)
    # Endpoint of the time segment is encoded by r=0 or 1.
    # The affine transfer with its y factor acting on the far right
    # is retained separately. Transfer differentiation also acts on y.
    left = [{}, {}]
    right = [{}, {}]
    leib = {}
    second = {}
    extra_leib = {}
    for k in (1, -1, 2, -2):
        s = 1 if k > 0 else -1
        L = 1 / (2 * k * c * (1 if abs(k) == 1 else H))
        t = a(".5") - L * (H if abs(k) == 1 else 2 * H * H - 1)
        A = mon(k, x=F[k, 0, 0])
        Q = add(Q, sc(A, t))
        z0 = -k * f.derivative()
        disp = add(sc(A, -z0, m=2, z=1), sc(A, t * z0, m=1, z=1))
        left[0] = add(left[0], disp)
        second = add(second, sc(disp, z0 / 6, m=1, z=1))
        for bit in [0, 1]:
            o = P([1 - bit])
            u = c - a(s) / 2 if bit == 0 else P([s])
            v, w = P([0]), -o / 2
            y, j = P([0]), -o * u / 2
            for n in range(1, 2 * abs(k)):
                v, w = w, 2 * c * w - v - (1 + s * n) * u
                y, j = j, 2 * c * j - y - c * u
                o, u = u, 2 * c * u - o
            aa = sc(A, -L * (w + D0 * j), m=bit)
            ww = sc(A, -L * j, m=bit)
            base = add(aa, sc(ww, z=1))
            leib = add(leib, ww)
            left[0] = add(left[0], base, sc(ww, f, z=1))
            left[1] = add(left[1], base)
            right[1] = add(right[1], sc(ww, z=1))
            extra_leib = add(extra_leib, sc(ww, z0 / 2, m=1, z=1))
            sec = add(sc(base, a(".5")), sc(ww, f / 3, z=1), sc(mul(ww, F), a(1) / 6, z=1))
            second = add(second, sc(sec, z0, m=1, z=1), sc(ww, z0 / 2, z=1))
    W = comm(Q, F)
    V = sc(W, m=1, z=1)
    B0 = left[0]
    B1 = add(left[1], mul(right[1], F), V)
    # A direct s=2 insertion from the pressure commutator.
    second = add(second, sc(comm(F, V), a(1) / 6, m=1, z=1))
    # Differentiate pressure terms including the affine transfer.
    B0 = add(sc(B0, m=1), leib)
    B1 = add(sc(B1, m=1), leib)
    second = add(
        sc(second, m=1), extra_leib, sc(mul(K0, K0), a(".5"), m=3, z=1), sc(mul(G, K0), m=1, z=1)
    )
    # Integrate t, then v in [0,t], collecting the two v endpoints.
    At = add(sc(B0, a(1) / 6), sc(B1, a(1) / 3))
    A0 = add(sc(K, a(".5")), sc(B0, a(1) / 8), sc(B1, a(5) / 24))
    A1 = add(sc(K, a(".5")), sc(B0, a(1) / 24), sc(B1, a(1) / 8))

    def act(A, r):
        hit = {(k, h - 1, i): x * h for (k, h, i), x in A.items() if h}
        R = add(mul(left[r], A), mul(leib, hit))
        if r:
            R = add(R, mul(A, V), mul(mul(right[r], A), F))
        return R

    second = add(
        second,
        sc(add(comm(Q, add(K, At)), sc(comm(add(K, At), F), m=1), act(A0, 0), act(A1, 1)), z=1),
    )
    assert all(
        v.prec >= 1 and abs(k) <= 8 and 0 <= m <= 5 and 0 <= j <= 3
        for (k, m, j), v in second.items()
    )
    result = {(k, m, j): v[0] for (k, m, j), v in second.items()}
    ctx.cap = oldcap
    return result


from math import factorial as fact

T = 24
ctx.prec = 90
ctx.cap = T + 2
d = a("1.815")
b = a(".284")
e = a(1) / 30000


# Series are nonnegative upper bounds in a commuting variable.
def const(x):
    return P([x])


def tail(x):
    return x - x[0]


def trim(x):
    return P([v.upper() for v in x.coeffs()])


def maxbound(x, y):
    return a(x).max(a(y)).upper()


def freeze(c, u, v, t, f0, tr0, kappa, little, Rema):
    # Jets at a variable point in [0,e], uniform over c in this bin.
    # Strip the physical edges only for the net displacement.
    eps = P([a(0).union(e), 1])
    asym = a(0).union(b)

    def ang(r):
        w = c - a(".5") + r * eps
        den = 1 + 2 * w
        B = asym / 2 * (1 - (1 - 2 * eps) / ((den - 2 * eps) * den))
        G = (
            w
            * (1 + w - 2 * eps)
            / ((den - 3 * eps) * (den - eps))
            * (1 + asym * asym / 4 * (1 - (den - 2 * eps) ** (-2)))
        )
        return B, G

    bg = {r: ang(r) for r in range(-6, 7)}

    def edgepair(k, j):
        # paired edges in a product whose first factor shifts by k.
        if k * j >= 0:
            return const(1)
        res = const(1)
        for m in range(min(abs(k), abs(j))):
            idx = -k + 1 + m if k > 0 else -k - m
            res *= bg[idx][1]
        return res

    def F(r):
        B, G = bg[r]
        return {
            2: const(a(".5")),
            1: (B + bg[r - 1][0]) / 2,
            0: (G + bg[r + 1][1] + B**2) / 2,
            -1: (B + bg[r + 1][0]) / 2,
            -2: const(a(".5")),
        }

    Fs = {k: F(-k) for k in range(-2, 3)}
    F0 = Fs[0]

    def tg(k, j):
        z = c - j * eps
        H = 2 * z * z - 1
        return a(".5") - (H if abs(k) == 1 else 2 * H * H - 1) / (
            2 * k * z * (1 if abs(k) == 1 else H)
        )

    def cost(k):
        return u**k if k >= 0 else v ** (-k)

    # First nonleading term of h.
    H = {0: const(1)}
    K = a(0)
    for cap in (b, a("4.39"), a(".516"), a("2.16")):
        B = {}
        for k, x in H.items():
            for j in [-1, 0, 1]:
                val = x * (bg[-k][0] if j == 0 else edgepair(k, j))
                B[k + j] = B.get(k + j, 0) + val
        H = B
        K += sum(cost(k) * abs(x[1]) * cap for k, x in H.items())
    # The leading area X times Dx/4, omitting the epsilon X+ term.
    area = a(0)
    for k in (-1, 0, 1):
        for j in (-1, 0, 1):
            v0 = bg[0][0] if k == 0 else const(1)
            v1 = bg[-k][0] if j == 0 else const(1)
            prod = v0 * v1 * (a(".5") - (c - k * eps) * j) * edgepair(k, j)
            area += cost(k + j) * abs(prod[1])
    # All sums divided by e, before multiplying by the pressure bound.
    cost1 = cost2 = cost3 = a(0)
    for k in [1, -1, 2, -2]:
        # tr0[k] bounds |u|+(5+dF)|w| with the pressure derivative charge.
        w = tr0[k] / 5
        aa = F0[k]
        cost1 += cost(k) * (abs(aa[1]) * tr0[k] + abs(aa[0]) * (1 + d * abs(F0[0][1]) / 2) * w)
        cost2 += cost(k) * abs((aa * (Fs[k][0] - F0[0]))[2]) * d / 2 * (kappa + t[k]) * kappa
        for j in [-2, -1, 0, 1, 2]:
            U = aa * Fs[k][j] * edgepair(k, j)
            V = F0[j] * Fs[j][k] * edgepair(j, k)
            cost1 += cost(k + j) * abs(U[1]) * w * d / 2
            cost3 += cost(k + j) * abs((tg(k, 0) * U - tg(k, j) * V)[2]) * d * kappa / 2
    return e * little * (kappa * (K + Rema) + area / kappa + cost1 + cost2 + cost3)


def local(j, sgn, narrow=False, tagged=False, xi=".44"):
    T = 4 if narrow or tagged else 24
    mirror = sgn == -1
    assert ctx.cap >= T + 2
    # external index in [j,j+1] in units of .001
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
    halo = a(".00330") if narrow else a(".010")
    halo_steps = 3 if narrow else 6
    kappa = (
        (a("1.25") - (a(".5") + a(j) / 1000 - halo) ** 2).sqrt() + a(".067")
        if j < 340
        else a("1.75")
    )
    wcost = a("1.282") / (1 - (a(".515") + a(j) / 1000) ** 2).sqrt() if j < 340 else a(1)
    lo = a(j) / 1000 - halo
    hi = a(j + 1) / 1000 + halo
    if j <= 190:
        hi = hi.min(a(".1866") if narrow else a(".1905"))
    else:
        lo = lo.max(a(".2274") if narrow else a(".2235"))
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
    uu = maxbound(w * up, edge)
    vv = edge**2 / (vmin * minw)
    if mirror:
        uu = vv = edge
    u = uu * (sgn * a(xi)).exp()
    v = vv * (-sgn * a(xi)).exp()
    if tagged:
        zt = a("1.32")
        u *= zt
        v *= zt
        edge *= zt
    t2 = zt**2 if tagged else a(1)
    D = 1 + 2 * lo - 5 * e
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
    # Iteratively form an envelope for all iterated commutators.
    rho = (1 / max(maxbound(x, 1) for x in tdict.values())).sqrt()
    h = const(0)
    U = const(u)
    V = const(v)
    for it in range(T + 1):
        den = 1 / (D - 2 * h)
        G1 = den**3
        G = a(".25") * tail(den**2)
        g = edge * edge + t2 * G * (a("1.021") + (a(".25") + G) * b * b)
        gp = t2 * G1 * (a("1.021") + b * b * (a(".25") + 2 * G))
        B = stay + 2 * b * G
        Bp = 2 * b * G1
        f = g + B * B / 2
        fp = gp + B * Bp
        Fk = {1: U * B, 2: U * U / 2, -1: V * B, -2: V * V / 2}
        F = f + sum(Fk.values())
        X = U + V + B
        l1 = 1 / (2 * (rlo - h))
        l2 = l1 / 2 + (1 / (pole - h) + 1 / (rlo + rt - h)) / 8
        l2p = l1**2 + (1 / (pole - h) ** 2 + 1 / (rlo + rt - h) ** 2) / 8
        L = {}
        t = {}
        tp = {}
        for k in Fk:
            second = abs(k) == 2
            L[k] = ldict[k] + tail(l2 if second else l1)
            t[k] = tdict[k] + h + tail(l1) + (tail(l2) if second else 0)
            tp[k] = 1 + 2 * l1 * l1 + (l2p if second else 0)
        Q = sum(t[k] * Fk[k] for k in Fk)
        if it == T:
            break
        R = sum(abs(k) * (maxbound(tdict[k], 1 / rho) + tail(t[k])) * Fk[k] for k in Fk)
        M = max(maxbound(x, 1 / rho) for x in tdict.values()) + tail(t[2])
        J = sum(tp[k] * Fk[k] for k in Fk)
        h = trim(R.integral())
        U = trim(u + (M * X * (gp + Bp * U) + J * U).integral())
        V = trim(v + (M * X * (gp + Bp * V) + J * V).integral())
    assert X[0] < a("3.88") and (tagged or X[0] < 3)

    # Absolute multiplier for the first positive order of the transfer.
    def err(k, m):
        s = 1 if k > 0 else -1
        C = cr + h
        Y = (5 + d * F + m / kappa) / 2
        if tagged:
            assert e * Y[0] < 1
        inv = 1 / (1 - e * Y)
        a0, a1 = const(1), C + a(".5") + kappa
        b0, b1 = const(0), (a(".5") + (C + a(".5")) * Y) * inv
        z0, z1 = const(0), b1 * Y
        for n in range(1, 2 * abs(k)):
            g = (abs(1 + s * n) + 2 * C * Y) * inv
            z0, z1 = z1, z0 + 2 * C * z1 + g * (b1 + Y * a1)
            b0, b1 = b1, b0 + 2 * C * b1 + g * (a1 + e * b1)
            a0, a1 = a1, a0 + 2 * C * a1

        # Exactly collect the affine term before majorizing.
        def coeff(v):
            return P([abs(x).upper() for x in v.coeffs()])(h)

        C = P([c, 1])
        J = 0
        for bit in range(2):
            o = const(1 - bit)
            u = C - a(s) / 2 if bit == 0 else const(s)
            v, w = const(0), -o / 2
            f, g = const(0), -o * u / 2
            for n in range(1, 2 * abs(k)):
                v, w = w, 2 * C * w - v - (1 + s * n) * u
                f, g = g, 2 * C * g - f - C * u
                o, u = u, 2 * C * u - o
            J += (coeff(w) + 2 * Y * coeff(g)) * kappa**bit
        return L[k] * (J + e * z1), L[k] * z1

    # Transfer at the top degree and the exact first correction at j=0.
    tr = {k: err(k, (2 * T + 1))[0] for k in Fk}
    small = {k: err(k, 1) for k in Fk}
    Lhat = sum(ndict[k] * Fk[k][0] for k in Fk)
    Z = {k: kappa * d * abs(k) * fp for k in Fk}
    Y = d * F[0] + a(".10")
    assert Y < 16 and (tagged or Y < 11)
    big = wcost * (d * (Q[0] + Lhat) + kappa * Y).exp()
    little = wcost * (kappa * d * f[0]).exp()
    # Error normalized by tau*e. Use the full exact height change for the first term.
    # Remainder in the centered height, normalized by tau*epsilon**2.
    R0 = (5, 8, 49, 24, 58, 19, 18, 1, 1)
    small0 = [R0[i] * X**i for i in range(9)]
    remh = sum(small0) + a(300) * (X / 4) ** 9 / (1 - X / 4)
    remd = sum(i * R0[i] * X ** (i - 1) for i in range(1, 9)) + a(75) * (X / 4) ** 8 * (
        9 / (1 - X / 4) + (X / 4) / (1 - X / 4) ** 2
    )
    Rema = remh[0]
    extra = remh * e
    E = a(".5") + b * X + a("4.39") * X**2 + a(".516") * X**3 + a("2.16") * X**4 + extra
    # The very first commutator is always ad(F), not ad(Q).
    W = X**2 * (2 * gp + 2 * Bp * X) * (max(maxbound(x, 1) for x in tdict.values()) + tail(t[2]))
    W += sum(abs(k) * Fk[k] for k in Fk) * sum(tp[k] * Fk[k] for k in Fk)
    Bdiag = B
    B = [const(0) for _ in range(T + 1)]
    error = 0

    def lag(pol, steps):
        for r in range(1, steps + 1):
            pol = pol.derivative() / r
        return pol

    from functools import lru_cache

    @lru_cache(None)
    def action(s, der, stop):
        co = lag(W, s - 1) * (d * kappa) ** s * rho ** (s - 1) / s
        for k in Fk:
            co += Fk[k] * (
                Z[k] ** s * (ndict[k] if stop else t[k] + kappa) / fact(s)
                + trans[der][k] * Z[k] ** (s - 1) / fact(s - 1)
            )
        return co

    trans = {(2 * T + 1): tr, 0: {k: small[k][0] for k in Fk}}
    for num in (1, 2, 3, 4, 5, 6, 7, 8):
        trans[num] = {k: err(k, num)[0] for k in Fk}
    # For a branch of grade q and shift length s the transfer sees at most 2*q+s derivatives.
    acts = {}
    for q in range(T):
        for s in range(1, T - q + 1):
            der = 2 * q + s
            acts[q, s] = action(s, der if der <= 8 else (2 * T + 1), q + s == T)
    # initial pressure term, and precise errors of the zero time first correction
    B[1] += W * (d * kappa**2)
    for k in Fk:
        B[1] += kappa * Fk[k] * (Z[k] * (t[k] + kappa) + small[k][0])
        error += kappa * Fk[k][0] * e * little * small[k][1][0]
    for s in range(2, T + 1):
        B[s] += kappa * acts[0, s]
    # Exact area input and the moved right gradient.
    Px = 1 + b * X + X**2
    dv = b + 2 * a("4.39") * X + 3 * a(".516") * X**2 + 4 * a("2.16") * X**3 + e * remd
    S = X + e * dv
    D0 = (hi + h) * U + (1 + hi + h) * V + Bdiag / 2
    y0 = (5 + d * (F + e * E)) / 2
    iv = 1 / (1 - e * y0)
    w0 = Px * (d * S * iv) ** 2
    assert e * e * w0[0] < a(".001") and e * y0[0] < a(".001")
    im = 1 / (1 - e * e * w0)
    area1 = d * Px * (S * iv) ** 2 * im
    area0 = (
        (dv * iv**2 * im + X * iv**2 * (2 * y0 + e * w0 * im)) * D0
        + X * iv**2 * im * U
        + e * Px * d * S**2 * iv**3 * im / 2
    )
    surf = area0 + kappa * area1
    GE = X * D0 + e * surf

    def initial(m):
        return kappa * E**m * (d ** (m - 1) * kappa**m / fact(m)) + GE * E ** (m - 1) * (
            d ** (m - 1) * kappa ** (m - 1) / fact(m - 1)
        )

    H = [const(0)] + [initial(m) for m in range(1, T + 1)]
    A = H.copy()
    # B is depth 1. Add the first action on H.
    for n in range(1, T + 1):
        for m in range(1, T):
            if m < n - 1:
                continue
            B[m + 1] += d * (1 + kappa * rho) * H[m].derivative() / n
            for s in range(1, T - m + 1):
                co = acts[m, s]
                B[m + s] += H[m] * co * (d / n)
        H = B
        B = [const(0) for i in range(T + 1)]
        for m in range(1, T + 1):
            A[m] += H[m]
    if tagged:
        assert all(A[i].prec > 0 for i in (1, 2, 3))
        tail_bound = little * sum(A[i][0] * e ** (i - 1) for i in (1, 2, 3)) / zt**78

        return tail_bound

    def acts_small(q, s):
        temp = const(0)
        der = 2 * q + s
        for k in Fk:
            temp += Fk[k] * (
                Z[k] ** s * (t[k] + kappa) / fact(s) + trans[der][k] * Z[k] ** (s - 1) / fact(s - 1)
            )
        return temp, lag(W, s - 1) * (d * kappa) ** s * rho ** (s - 1) / s

    # Time powers in the pressure commutator are integrated on the simplex
    # t1 >= ... >= tn >= 0.  Keep partial integrals of the monomials.
    mmax = 3 if narrow else 4
    Hsmall = {(q, ()): initial(q) for q in range(1, mmax + 1)}
    At = {q: Hsmall[q, ()] for q in range(1, mmax + 1)}

    def add(Q, I, V):
        Q[I] = Q.get(I, const(0)) + V

    for n in range(1, mmax + 1):
        B = {}
        for (m, r), B0 in Hsmall.items():
            if m == mmax:
                continue
            add(B, (m + 1, r + (0,)), d * (1 + kappa * rho) * B0.derivative())
            for s in range(1, mmax - m + 1):
                for ind, sub in enumerate(acts_small(m, s)):
                    add(B, (m + s, r + (ind * s,)), d * B0 * sub)
        if n == 1:
            for s in range(1, mmax + 1):
                for ind, sub in enumerate(acts_small(0, s)):
                    add(B, (s, (ind * s,)), kappa * sub)
        Hsmall = B
        for (m, r), B0 in B.items():
            den = 1
            for i in range(n):
                den *= n - i + sum(r[i:])
            At[m] += B0 / den
    for m in range(3, mmax + 1):
        A[m] = At[m]

    # Discarded height and transfer tails on the signed second grade.
    def rem(k, m):
        return err(k, m)[1] * e

    ZB = W * d * kappa + sum(Fk[k] * Z[k] * (t[k] + kappa) for k in Fk)
    R1 = sum(Fk[k] * small[k][0] for k in Fk)
    R2 = sum(Fk[k] * err(k, 3)[0] for k in Fk)
    J1 = sum(Fk[k] * small[k][1] * e for k in Fk)
    J2 = sum(Fk[k] * rem(k, 3) for k in Fk)
    # Omitted parts of the two initial displacements and the Leibniz terms.
    top = extra * kappa**2 + e * surf
    rest = d * kappa**3 * extra * E + d * kappa * (GE * extra + e * surf * E)
    rest += kappa * sum(Fk[k] * Z[k] * rem(k, 2) / 2 for k in Fk)
    rest += d * (1 + kappa * rho) * (top.derivative() + kappa * J1.derivative() / 2)
    rest += d * (
        (top + kappa * J1 / 2) * (ZB + R2) + (kappa**2 * E + GE + kappa * (ZB + R1) / 2) * J2
    )
    # Unsigned finite angular factors before the marker is restored.
    assert A[1][0] + e * A[2][0] < 10**12
    A[2] = rest
    vals = [little * A[i][0] * e ** (i - 1) for i in range(2, T)]
    last = big * A[T][0] * e ** (T - 1)
    assert all(A[i].prec > T - i for i in range(1, T + 1))
    if not narrow and (120 <= j <= 190 or 220 <= j <= 255):
        return local(j, sgn, True, xi=xi) + [
            sum(vals[2:]) + last,
            local(j, sgn, tagged=True, xi=xi),
        ]
    fr = e * little * surf[0] + kappa * freeze(
        c, u, v, tdict, f[0], {k: small[k][0][0] for k in Fk}, kappa, little, Rema
    )

    def signedbin(jl, ju, b0):
        S = signed_second(jl - 8 * e, ju + 8 * e, e, b0)
        sec = (
            e
            * little
            * sum(
                abs(x) * (u**k if k >= 0 else v ** (-k)) * kappa**m * d**j
                for (k, m, j), x in S.items()
            )
        )
        if j < 340:
            # Derivatives at one argument contracted before taking absolute sums.
            C = a(".5") + (jl - 8 * e).union(ju + 8 * e)
            X0 = C - a(".5")
            ee = a(0).union(e)
            R = 2 + a(".1").union(a("5.5")) * ee
            G = 4 * X0 * (1 + X0 - ee) - (2 - ee) * ee
            al = [(2 - ee) / R, -ee * (2 - ee) / R**2, 2 * ee * ee * (2 - ee) / R**3]
            br = [G / R**2 - 1, -2 * ee * G / R**3, 6 * ee * ee * G / R**4]

            def jet(v0, v1):
                v2 = br[0] * v0 + al[0] * v1
                v3 = br[0] * v1 + al[0] * v2 + br[1] * v0 + al[1] * v1
                v4 = (
                    br[0] * v2
                    + al[0] * v3
                    + 2 * br[1] * v1
                    + 2 * al[1] * v2
                    + br[2] * v0
                    + al[2] * v1
                )
                v5 = (
                    br[0] * v3
                    + al[0] * v4
                    + 3 * br[1] * v2
                    + 3 * al[1] * v3
                    + 3 * br[2] * v1
                    + 3 * al[2] * v2
                    - 24 * ee**3 * G / R**5 * v0
                    - 6 * ee**3 * (2 - ee) / R**4 * v1
                )
                return [v0, v1, v2, v3, v4, v5]

            A = jet(a(1), a(".5"))
            D0 = jet(a(0), (1 - C * C).sqrt())
            out = {}
            for (k, m, n), x in S.items():
                z = out.setdefault((k, n), [a(0), a(0)])
                z[0] += x * A[m]
                z[1] += x * D0[m]
            tmp = (
                e
                * little
                * sum(
                    (x * x + y * y).abs_upper().sqrt() * (u**k if k >= 0 else v ** (-k)) * d**n
                    for (k, n), (x, y) in out.items()
                )
            )
            sec = sec.min(tmp)
            if 120 <= j < 250:
                # Frozen radial rotations on the real segment
                omega = (1 - C * C).sqrt()
                fmin = X0 * (1 + X0 - 2 * ee) / (1 + 2 * X0) ** 2
                fi = fmin.union(f[0])
                shear = (1 - ee / 2) / (2 + a(".5").union(a(5)) * ee) - a(".5")
                h = 24 if j in (231, 232, 182) else 8
                M = 0
                for i in range(-h, h):
                    dd = (d * i / h).union(d * (i + 1) / h)
                    y = dd * fi
                    alpha = (y * omega).cos()
                    beta = (y * omega).sin()
                    rad = (120 * e * abs(y)).exp() - 1
                    values = {}
                    for (k, n), (x, r) in out.items():
                        t = values.setdefault(k, [a(0), a(0)])
                        t[0] += x * dd**n
                        t[1] += r * dd**n
                    V0 = a(0)
                    for k, (x, r) in values.items():
                        t0 = x * alpha - r * beta
                        t1 = (x * beta + r * alpha) / omega
                        budget = (
                            (t0 + shear * t1) ** 2 + t1**2
                        ).abs_upper().sqrt() + rad * wcost * (x * x + r * r).abs_upper().sqrt()
                        V0 += budget * (u**k if k >= 0 else v ** (-k))
                    M = maxbound(M, e * V0 * (y / 2).exp())
                sec = sec.min(M)
        return sec.upper()

    steps = 4 if j in (231, 232, 182) else 2 if 140 <= j <= 240 else 1
    left = a(".23041") if j == 230 else a(j) / 1000
    right = a(".18359") if j == 183 else a(j + 1) / 1000
    sec = max(
        signedbin(
            left + (right - left) * i / steps,
            left + (right - left) * (i + 1) / steps,
            (b * m / steps).union(b * (m + 1) / steps),
        )
        for m in range(steps)
        for i in range(steps)
    )
    if 184 <= j <= 229:
        sec = a(0)
    return [fr, error, vals[0], sec, vals[1]] + ([] if narrow else [sum(vals[2:]) + last])


def run(alpha=0, omega=1000):
    # Each range includes the entire window of external indices used in
    # a row sum and in a column sum. Half-dimension p >= 30000.
    bins = [
        (0, 7, a("4.6")),
        (0, 106, a("12.1")),
        (93, 156, 21),
        (143, 187, 30),
        (226, 271, 13),
        (258, 326, 10),
        (316, 999, a("2.3")),
    ]
    rev = [a(x) for x in (".003", ".021", ".06", ".4", ".6", ".16", ".19")]
    if not (0 <= alpha < omega <= 1000):
        raise ValueError("Invalid range")
    high = {}
    n = 0
    for j in range(alpha, omega):
        if 188 <= j < 226:
            continue
        for sgn in (1, -1):
            v = local(j, sgn)
            assert all(c.is_finite() and c >= 0 for c in v)
            t = sum(v)
            n += 1
            for ix, (lo, hi, m) in enumerate(bins):
                if lo <= j <= hi:
                    assert t < (m if sgn == 1 else rev[ix]), (j, sgn, t)
                    key = (lo, hi, sgn)
                    if key not in high or t.upper() > high[key][0].upper():
                        high[key] = (t, j)
    for key, (t, j) in high.items():
        print(key, t.upper().str(8), j, flush=True)
    print(alpha, omega, n, flush=True)
    for ix, (lo, hi, m) in enumerate(bins):
        for sgn in (1, -1):
            key = lo, hi, sgn
            if key in high:
                assert high[key][0] < (m if sgn == 1 else rev[ix])


if __name__ == "__main__":
    import sys

    run(*map(int, sys.argv[1:]))
