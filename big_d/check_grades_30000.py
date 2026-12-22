"""Signed transport at p >= 30000. Run with python-flint and assertions enabled."""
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
        sc(X2, 3 - 2 * b * b),
        sc(X2, a("-.625"), z=1),
        sc(mul(X, X2), -b, z=1),
        sc(mul(X2, X2), a("1.1875"), z=1),
    )
    K = sc(K, m=1)
    Q = {}
    D0 = 3 - eps
    # Endpoint of the time segment is encoded by r=0 or 1.
    # The affine transfer with its y factor acting on the far right
    # is retained separately. Transfer differentiation also acts on y.
    left = [{}, {}]
    right = [{}, {}]
    leib = {}
    second = {}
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
            sec = add(sc(base, a(".5")), sc(ww, f / 3, z=1), sc(mul(ww, F), a(1) / 6, z=1))
            second = add(second, sc(sec, z0, m=1, z=1), sc(ww, z0 / 2, z=1))
    W = comm(Q, F)
    V = sc(W, m=1, z=1)
    B0 = left[0]
    B1 = add(left[1], mul(right[1], F), V)
    # A direct s=2 insertion from the pressure commutator.
    second = add(second, sc(comm(F, V), a(1) / 6, m=1, z=1))
    second = add(second, sc(mul(K, K), a(".5"), z=1))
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
        second, sc(add(comm(Q, add(K, At)), sc(comm(At, F), m=1), act(A0, 0), act(A1, 1)), z=1)
    )
    assert all(
        v.prec >= 1 and abs(k) <= 8 and 0 <= m <= 4 and 0 <= j <= 3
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
b = a(".202")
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
            0: (G + bg[r + 1][1] + B ** 2) / 2,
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
        return u ** k if k >= 0 else v ** (-k)

    # First nonleading term of h.
    H = {0: const(1)}
    K = a(0)
    for cap in (b, a("4.22"), a(".37"), a("2.16")):
        B = {}
        for k, x in H.items():
            for j in [-1, 0, 1]:
                val = x * (bg[-k][0] if j == 0 else edgepair(k, j))
                B[k + j] = B.get(k + j, 0) + val
        H = B
        K += sum(cost(k) * abs(x[1]) * cap for k, x in H.items())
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
    return e * little * (kappa * (K + Rema) + cost1 + cost2 + cost3)


def local(j, sgn, narrow=False, tagged=False, xi=".44"):
    T = 4 if narrow or tagged else 24
    mirror = sgn == -1
    assert ctx.cap >= T + 2
    # external index in [j,j+1] in units of .001
    caplist = [
        (107, "1.59"),
        (130, "1.48"),
        (145, "1.38"),
        (150, "1.28"),
        (158, "1.28"),
        (166, "1.18"),
        (171, "1.11"),
        (174, "1.04"),
        (260, "1.032"),
        (2000, "1.032"),
    ]
    halo = a(".00370") if narrow else a(".010")
    halo_steps = 4 if narrow else 10
    kappa = (
        (a("1.25") - (a(".5") + a(j) / 1000 - halo) ** 2).sqrt() + a(".061")
        if j < 340
        else a("1.75")
    )
    wcost = a("1.282") / (1 - (a(".515") + a(j) / 1000) ** 2).sqrt() if j < 340 else a(1)
    lo = a(j) / 1000 - halo
    hi = a(j + 1) / 1000 + halo
    if j <= 179:
        hi = hi.min(a(".178") if narrow else a(".18234"))
    else:
        lo = lo.max(a(".23") if narrow else a(".22566"))
    x = lo.union(hi)
    c = x + a(".5")
    cr = hi + a(".5")
    opts = [
        a(w) * (a(".88") if 150 < end <= 260 else 1)
        for (end, w), prev in zip(caplist, [0] + [t[0] for t in caplist])
        if j <= end + halo_steps and j >= prev - 1 - halo_steps
    ]
    w = max(opts)
    vmin = (a(".5") + hi) * (1 + hi - e) / (a(".5") * (1 + 2 * hi) ** 2)
    minw = min(opts)
    up = (a(".55") + lo) * (1 + lo) / ((a(".55") * a(".45")).sqrt() * (1 + 2 * lo) ** 2) + 5 * e
    stay = b / 2 * (1 - 1 / (1 + 2 * hi) ** 2) + 5 * e
    edge = (hi * (1 + hi) / (1 + 2 * hi) ** 2 * (1 + b * b / 4) + 5 * e).sqrt()
    uu = maxbound(w * up, edge)
    vv = edge ** 2 / (vmin * minw)
    if mirror:
        uu, vv = vv, uu
    u = uu * (sgn * a(xi)).exp()
    v = vv * (-sgn * a(xi)).exp()
    D = 1 + 2 * lo - 5 * e
    ldict = {}
    tdict = {}
    ndict = {}
    H = 2 * c * c - 1
    rt = (a(1) / 2).sqrt()
    rlo = lo + a(".5")
    rhi = hi + a(".5")
    pole = rt - rhi if j <= 179 else rlo - rt
    for k in (1, -1, 2, -2):
        s = 1 if k > 0 else -1
        l = 1 / (2 * k * c * (1 if abs(k) == 1 else H))
        t = a(".5") - l * (H if abs(k) == 1 else 2 * H * H - 1)
        sig = 1 + (c * c - a(".25")) ** 2
        ndict[k] = (((4 * l * l + sig).sqrt() + sig.sqrt()) / 2 + a(".040")).upper()
        ldict[k] = abs(l).upper()
        tdict[k] = abs(t).upper()
    # Iteratively form an envelope for all iterated commutators.
    rho = (1 / max(maxbound(x, 1) for x in tdict.values())).sqrt()
    h = const(0)
    U = const(u)
    V = const(v)
    for it in range(T + 1):
        den = 1 / (D - 2 * h)
        G1 = den ** 3
        G = a(".25") * tail(den ** 2)
        g = edge * edge + G * a("1.011") + (a(".25") + G) * b * b * G
        gp = G1 * (a("1.011") + b * b * (a(".25") + 2 * G))
        B = stay + 2 * b * G
        Bp = 2 * b * G1
        f = g + B * B / 2
        fp = gp + B * Bp
        Fk = {1: U * B, 2: U * U / 2, -1: V * B, -2: V * V / 2}
        F = f + sum(Fk.values())
        X = U + V + B
        l1 = 1 / (2 * (rlo - h))
        l2 = l1 / 2 + (1 / (pole - h) + 1 / (rlo + rt - h)) / 8
        l2p = l1 ** 2 + (1 / (pole - h) ** 2 + 1 / (rlo + rt - h) ** 2) / 8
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
    assert X[0] < 4
    # Absolute multiplier for the first positive order of the transfer.
    def err(k, m):
        s = 1 if k > 0 else -1
        C = cr + h
        Y = (5 + d * F + m / kappa) / 2
        if tagged:
            Y *= 8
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
            J += (coeff(w) + 2 * Y * coeff(g)) * kappa ** bit
        return L[k] * (J + e * z1), L[k] * z1

    # Transfer at the top degree and the exact first correction at j=0.
    tr = {k: err(k, 2 * T)[0] for k in Fk}
    small = {k: err(k, 0) for k in Fk}
    Lhat = sum(ndict[k] * Fk[k][0] for k in Fk)
    Z = {k: kappa * d * abs(k) * fp for k in Fk}
    Y = d * F[0] + a(".061")
    assert Y < 11
    big = wcost * (d * (Q[0] + Lhat) + kappa * Y).exp()
    little = wcost * (kappa * d * f[0]).exp()
    # Error normalized by tau*e. Use the full exact height change for the first term.
    Rema = 28000 if X[0] < 3 else 105000
    extra = Rema * e * (1 + tail(X) / 3) ** 30
    E = a(".5") + b * X + a("4.22") * X ** 2 + a(".37") * X ** 3 + a("2.16") * X ** 4 + extra
    # The first commutator uses ad(F).
    W = X ** 2 * (2 * gp + 2 * Bp * X) * (max(maxbound(x, 1) for x in tdict.values()) + tail(t[2]))
    W += sum(abs(k) * Fk[k] for k in Fk) * sum(tp[k] * Fk[k] for k in Fk)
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

    trans = {2 * T: tr, 0: {k: small[k][0] for k in Fk}}
    for num in (1, 2, 3, 4, 5, 6, 7, 8):
        trans[num] = {k: err(k, num)[0] for k in Fk}
    # For a branch of grade q and shift length s the transfer sees at most 2*q+s-1 derivatives.
    acts = {}
    for q in range(T):
        for s in range(1, T - q + 1):
            der = 2 * q + s - 1
            acts[q, s] = action(s, der if der <= 8 else 2 * T, q + s == T)
    # initial pressure term, and precise errors of the zero time first correction
    B[1] += W * (d * kappa)
    for k in Fk:
        B[1] += Fk[k] * (Z[k] * (t[k] + kappa) + small[k][0])
        error += Fk[k][0] * e * little * small[k][1][0]
    for s in range(2, T + 1):
        B[s] += acts[0, s]
    H = [const(0)] + [E ** m * (d ** (m - 1) * kappa ** m / fact(m)) for m in range(1, T + 1)]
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
        tail_bound = little * sum(A[i][0] * e ** (i - 1) for i in (1, 2, 3)) / 8 ** 15
        assert tail_bound < a(".001")
        return tail_bound

    def acts_small(q, s):
        temp = const(0)
        der = 2 * q + s - 1
        for k in Fk:
            temp += Fk[k] * (
                Z[k] ** s * (t[k] + kappa) / fact(s) + trans[der][k] * Z[k] ** (s - 1) / fact(s - 1)
            )
        return temp, lag(W, s - 1) * (d * kappa) ** s * rho ** (s - 1) / s

    # Time powers in the pressure commutator are integrated on the simplex
    # t1 >= ... >= tn >= 0.  Keep partial integrals of the monomials.
    mmax = 3 if narrow else 4
    Hsmall = {(q, ()): E ** q * (d ** (q - 1) * kappa ** q / fact(q)) for q in range(1, mmax + 1)}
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
                    add(B, (s, (ind * s,)), sub)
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
    R2 = sum(Fk[k] * err(k, 2)[0] for k in Fk)
    J1 = sum(Fk[k] * small[k][1] * e for k in Fk)
    J2 = sum(Fk[k] * rem(k, 2) for k in Fk)
    rest = d * kappa ** 2 * extra * E + sum(Fk[k] * Z[k] * rem(k, 1) / 2 for k in Fk)
    rest += d * (kappa * extra.derivative() + (1 + kappa * rho) * J1.derivative() / 2)
    rest += d * ((kappa * extra + J1 / 2) * (ZB + R2) + (kappa * E + (ZB + R1) / 2) * J2)
    # Unsigned finite angular factors before the marker is restored.
    assert A[1][0] + e * A[2][0] < 10 ** 12
    A[2] = rest
    vals = [little * A[i][0] * e ** (i - 1) for i in range(2, T)]
    last = big * A[T][0] * e ** (T - 1)
    assert all(A[i].prec > T - i for i in range(1, T + 1))
    if not narrow and (125 <= j <= 179 or 228 <= j <= 245):
        return local(j, sgn, True, xi=xi) + [
            sum(vals[2:]) + last,
            local(j, sgn, tagged=True, xi=xi),
        ]
    fr = freeze(c, u, v, tdict, f[0], {k: small[k][0][0] for k in Fk}, kappa, little, Rema)

    def signedbin(jl, ju, b0):
        S = signed_second(jl - 8 * e, ju + 8 * e, e, b0)
        sec = (
            e
            * little
            * sum(
                abs(x) * (u ** k if k >= 0 else v ** (-k)) * kappa ** m * d ** j
                for (k, m, j), x in S.items()
            )
        )
        if j < 340:
            # Derivatives at one argument contracted before taking absolute sums.
            C = a(".5") + (jl - 8 * e).union(ju + 8 * e)
            X0 = C - a(".5")
            ee = a(0).union(e)
            R = 2 + a(".5").union(a("5.5")) * ee
            G = 4 * X0 * (1 + X0 - ee) - (2 - ee) * ee
            al = [(2 - ee) / R, -ee * (2 - ee) / R ** 2, 2 * ee * ee * (2 - ee) / R ** 3]
            br = [G / R ** 2 - 1, -2 * ee * G / R ** 3, 6 * ee * ee * G / R ** 4]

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
                return [v0, v1, v2, v3, v4]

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
                    (x * x + y * y).abs_upper().sqrt() * (u ** k if k >= 0 else v ** (-k)) * d ** n
                    for (k, n), (x, y) in out.items()
                )
            )
            sec = sec.min(tmp)
            if 125 <= j < 245:
                # Frozen radial rotations on the real segment
                omega = (1 - C * C).sqrt()
                fmin = X0 * (1 + X0 - 2 * ee) / (1 + 2 * X0) ** 2
                fi = fmin.union(f[0])
                shear = (2 - ee) / (2 + a(1).union(a(5)) * ee) - a(".5")
                h = 24 if j in (233, 234, 174) else 8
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
                        t[0] += x * dd ** n
                        t[1] += r * dd ** n
                    V0 = a(0)
                    for k, (x, r) in values.items():
                        t0 = x * alpha - r * beta
                        t1 = (x * beta + r * alpha) / omega
                        budget = (
                            (t0 + shear * t1) ** 2 + t1 ** 2
                        ).abs_upper().sqrt() + rad * wcost * (x * x + r * r).abs_upper().sqrt()
                        V0 += budget * (u ** k if k >= 0 else v ** (-k))
                    M = maxbound(M, e * V0 * (y / 2).exp())
                sec = sec.min(M)
        return sec.upper()

    steps = 4 if j in (233, 234, 174) else 2 if 140 <= j <= 240 else 1
    left = a(".23341") if j == 233 else a(j) / 1000
    right = a(".17459") if j == 174 else a(j + 1) / 1000
    sec = max(
        signedbin(
            left + (right - left) * i / steps,
            left + (right - left) * (i + 1) / steps,
            (b * m / steps).union(b * (m + 1) / steps),
        )
        for m in range(steps)
        for i in range(steps)
    )
    if j in (175, 176, 177, 178, 179, 228, 229, 230, 231, 232):
        sec = a(0)
    return [fr, error, vals[0], sec, vals[1]] + ([] if narrow else [sum(vals[2:]) + last])


def scalars():
    k = a("1.75")
    assert (1 + 25 * e) * (1 + 48 * e / k) ** 48 * k + a("1.001") * (1 + 96 * e / k) ** 48 < k * k
    assert (1 - a(".854") ** 2).sqrt() > a(".52")
    assert (a("1.25") - a(".854") ** 2).sqrt() > a(".721")
    assert 120 * e + 12 * ((1 - 48 * e / a(".721")) ** (-2) - 1) < a(".061")
    assert (18 - d * 8) / d * 500 < 1000 and 1000 * e * d < a(".061")
    for radius, H2, cap in [(3, 34000, 28000), (4, 170000, 105000)]:
        assert (H2 + a(".11") * (a(radius) / a("2.15")) ** 10) / d + 500000 * 500 * e < cap
    assert a(".17405") + 8 * e + a(".00468") + 100 * e < a(".18234")
    assert a(".23395") - 8 * e - a(".00468") - 100 * e > a(".22566")
    assert a(".00640") + 100 * e < a(".010")
    assert a(".17405") + (8 + 110) * e < a(".178")
    assert a(".23395") - (8 + 110) * e > a(".23")
    assert a(".17405") + 16 * e < a(".17459") and a(".23395") - 16 * e > a(".23341")
    print("Scalar tests passed.", flush=True)


def run(start, end):
    scalars()
    bins = [
        (0, 56, "6.2"),
        (43, 86, "9.0"),
        (73, 126, "21"),
        (113, 154, "23"),
        (141, 179, "43"),
        (228, 266, "42"),
        (253, 306, "25"),
        (293, 999, "5"),
    ]
    top = {}
    count = 0
    for j in range(start, end):
        if 179 < j < 228:
            continue
        for sgn in (1, -1):
            vals = local(j, sgn)
            total = sum(vals)
            for m, n, cap in bins:
                if m <= j <= n:
                    assert total.is_finite() and total < a(cap), (j, sgn, total, cap)
                    if (m, n) not in top or total.upper() > top[m, n][0]:
                        top[m, n] = (total.upper(), j, sgn)
            count += 1
        if j in (56, 126, 179, 266, 306, 499, 749, 999):
            print("Through", j, count, top, flush=True)
    print("End", start, end, count, top, flush=True)
    for m, n, cap in bins:
        if (m, n) in top:
            assert top[m, n][0] < a(cap)
    if (start, end) == (0, 1000):
        assert count == 1904


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(*(map(int, sys.argv[1:]) if len(sys.argv) > 1 else (0, 1000)))
