"""Berenstein pressure cancellation at p >= 30000.
The interval tests use python-flint with assertions enabled, no floating point decisions.
"""

from flint import arb as a, ctx

if not __debug__:
    raise RuntimeError("Use assertions")
ctx.prec = 100
one = a(1)
half = one / 2
e = one / 30000
delta = a("1.815")
h = e * delta
caps = [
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


def norm(x, y):
    return (a(x).abs_upper() ** 2 + a(y).abs_upper() ** 2).sqrt().upper()


def expand(x, y):
    return x + a(0, a(y).abs_upper())


def size(p):
    return (abs(a(p[0])) + delta * abs(a(p[1]))).upper()


def first(c, b, D):
    # Flat coefficients P, P', P'', P''' before pure shifts are restored.
    u = c**0
    half = u / 2
    c2 = c * c
    H = 2 * c2 - 1
    w = 1 - 1 / (4 * c2)
    wp = 1 / (2 * c * c2)
    B = b * w / 2
    Bp = b * wp / 2
    g = w * (1 + b * b * w / 4) / 4
    gp = wp * (1 + b * b * w / 2) / 4
    f = g + B * B / 2
    fp = gp + B * Bp
    phi = [f, B, half]
    der = [fp, Bp, 0]
    X = [B, 1, 0, 0, 0]
    X2 = [2 * f, 2 * B, 1, 0, 0]
    X3 = [B**3 + 6 * g * B, 3 * (g + B**2), 3 * B, 1, 0]
    X4 = [B**4 + 12 * B**2 * g + 6 * g**2, 4 * B**3 + 12 * g * B, 6 * B**2 + 4 * g, 4 * B, 1]
    # Each coefficient is affine in d. A includes the gradient.
    A = {k: [0, 0] for k in range(-4, 5)}
    A[0] = [f, 0]
    V = {k: [0, 0] for k in range(-4, 5)}
    J = {
        k: [
            -half * int(k == 0) - b * X[abs(k)] + (13 * u / 4 - 2 * b * b) * X2[abs(k)],
            -5 * X2[abs(k)] * u / 8 - b * X3[abs(k)] + 19 * X4[abs(k)] * u / 16,
        ]
        for k in range(-4, 5)
    }
    T = {k: [0, 0] for k in range(-4, 5)}
    for k in [-2, -1, 1, 2]:
        s = 1 if k > 0 else -1
        r = abs(k)
        ell = 1 / (2 * k * c * (H if r == 2 else 1))
        t = half - ell * (2 * H * H - 1 if r == 2 else H)
        tp = -s * (1 + 1 / (2 * c2)) - (ell * (1 / c + 4 * c / H) if r == 2 else 0)
        A[k][0] = (1 - c * s) * B if r == 1 else half - c * s
        T[k][1] = k * fp * phi[r] / 2
        J[k][1] -= t * T[k][1]
        for m, R in [(0, V), (1, J)]:
            o = 1 - m
            v = c - half * s if not m else s
            x, y = 0, -half * o
            q, g0 = 0, -half * (c - half * s) * o
            for j in range(1, 2 * r):
                x, y = y, 2 * c * y - x - (1 + s * j) * v
                q, g0 = g0, 2 * c * g0 - q - c * v
                o, v = v, 2 * c * v - o
            U = ell * y
            W = ell * g0
            R[k][0] -= phi[r] * (U + D * W)
            R[k][1] -= phi[r] * (1 + f / 2) * W
            (V if m else A)[k][0] -= phi[r] * W
            for l in range(-2, 3):
                j = k + l
                p = (r + abs(l) - abs(j)) // 2
                R[j][1] -= W * phi[r] * phi[abs(l)] * g**p / 2
        for l in range(-2, 3):
            z = abs(l)
            j = k + l
            p = (r + z - abs(j)) // 2
            Q = (l * tp * phi[r] * phi[z] + t * (l * der[r] * phi[z] - k * phi[r] * der[z])) * g**p
            if p:
                Q += t * (l * max(-k, 0) - k * max(-l, 0)) * phi[r] * phi[z] * gp * g ** (p - 1)
            J[j][1] += Q / 2
    return A, V, J, T, g, f


def transfers(c, s):
    T = [one, c]
    U = [a(0), one]
    for m in range(2, 17):
        r = (m + 1) // 2
        z = m - r
        T.append(2 * T[r] * T[z] - T[r - z])
        U.append(T[r] * U[z] + T[z] * U[r])
    R = [a(0), (1 + a("5.5") * abs(c - s * half)) / 2]
    ret = {}
    for m in range(2, 17):
        W = abs(U[m]) * R[1]
        for j in range(1, m):
            W += abs(U[m - j]) * (abs(1 + s * j) + a("5.5") * c) * (norm(T[j], U[j]) + e * R[j])
        R.append(W.upper())
        if m % 2:
            continue
        G = (
            (c + 15 * e) * R[m]
            + R[m - 1]
            + (abs(1 + s * m) * half + 11 * c / 4 + a("1.375")) * norm(T[m], U[m])
        )
        # Error in P' row in (P, P' - P/2) coordinates.
        err = e * (G + R[m] / 2)
        F = c * c * abs(U[m])
        N = (1 + 4 * e) * ((F + (4 + F * F).sqrt()) / 2 + e * norm(R[m], G))
        first = (expand(T[m], e * R[m]), expand(s * U[m], e * R[m]))
        second = (expand((c * c - 1) * s * U[m], e * G), expand(T[m], e * G))
        ret[m // 2] = (T[m], s * U[m], err.upper(), N.upper(), first + second)
    return ret


def cutoff(G):
    if abs(G) > a(".25"):
        return a(0), 1 / G
    if abs(G) < a(".25"):
        return (1 - 16 * G * G).max(0), 16 * G
    return (1 - 16 * G * G).max(0), (16 * G).union(1 / G)


def box(j, den=2000, halo=21):
    # Bins for endpoint indices. Width 20 includes all polynomial products.
    lo = (a(j) / den - halo * e).max(0)
    hi = a(j + 1) / den + halo * e
    if 5 * j < den:
        hi = hi.min(a(".183") + 12 * e)
    else:
        lo = lo.max(a(".231") - 12 * e)
    x = lo.union(hi)
    c = x + half
    b = a(".16").union(a(".284"))
    D = a("2.5") + a(0).union(e)
    A, V, J, T, g, f = first(c, b, D)
    H = 2 * c * c - 1
    G = 2 * H * H - 1
    u = c * c - a("1.25")
    # Physical angular steps
    wlist = []
    start = 0
    for end, w in caps:
        if not lo > a(end) / 1000 and not hi + e < a(start) / 1000:
            wlist.append(a(w))
        start = end
    up = (a(".57") + lo) * (1 + lo) / ((a(".57") * a(".43")).sqrt() * (1 + 2 * lo) ** 2) + 5 * e
    upmin = (a(".54") + hi) * (1 + hi - e) / (half * (1 + 2 * hi) ** 2)
    edge = (hi * (1 + hi) / (1 + 2 * hi) ** 2 * (1 + a(".284") ** 2 / 4) + 5 * e).sqrt()
    down = edge**2 / (min(wlist) * upmin)
    # Pair bound and true jet coefficients
    fp = a("1.12") / (1 + 2 * lo - 10 * e) ** 3
    P = (1 + 2 * e) * (((one + c * c) * half + 20 * e) * delta * (f + 10 * e)).exp()
    assert P < a("2.3") and f + 10 * e < a(".26")
    Z = a("1.12") * P
    ee = a(0).union(e)
    rr = 2 + ee * a(0).union(a("5.5"))
    ev = 4 * x * (1 + x - ee) - (2 - ee) * ee
    aa = (2 - ee) / rr
    bb = ev / rr**2 - 1
    abp = aa * bb - 2 * ee * ev / rr**3
    aap = aa**2 + bb - ee * aa / rr
    eb = hi + half + a("5.5") * hi * (1 + hi)
    if not lo > a(".51"):
        assert norm(bb + aa / 2, aa) < a("1.5")

    def active(left, right):
        return not hi < a(left) and not lo > a(right)

    def inside(left, right):
        return lo > a(left) and hi < a(right)

    def transfer(M, r):
        Tk, Uk, err, N, _ = M[r]
        wt = expand(u * Uk, a("1.12") * err)
        assert abs(wt) > a(".01"), (j, r, wt)
        return wt, expand(Tk + Uk / 2, err)

    data = {}
    aux = {}
    corrections = {}
    for s in (1, -1):
        if not lo > a(".51"):
            M = transfers(c, s)
        for r in range(5):
            k = s * r
            if r == 3:
                V[k][1] = (
                    s
                    * b
                    * (4 * c * c - 1)
                    * (6 * c**3 - 3 * s * c * c - 3 * c + s)
                    / (32 * c * c * H)
                )
                J[k][1] = (
                    b
                    * (4 * c * c - 1) ** 2
                    * (4 * c * c - 3)
                    * (10 * c * c - 3)
                    / (128 * c**4 * H**2)
                )
            if r == 4:
                beta = (5 * c * c - half) / (8 * c * c)
                V[k][1] = s * (8 * c**3 - 4 * s * c * c - 4 * c + s) / (16 * H)
                J[k][1] = beta + G / (4 * H**2)
            alpha = [A[k][i] + bb * J[k][i] + abp * T[k][i] for i in (0, 1)]
            B = [V[k][i] + aa * J[k][i] + aap * T[k][i] for i in (0, 1)]
            Y = [alpha[i] + B[i] / 2 for i in (0, 1)]
            raw = P * sum(delta**i * norm(Y[i], B[i]) for i in (0, 1))
            # For c>=1.01 the regular wave is increasing. Cancel by right division.
            high = size(B) + a("2.01") * size(alpha)
            if lo > a(".51"):
                data[k] = [raw, a(0), high, a(0)]
                continue
            if r == 0:
                l = a(0)
                q = size([B[i] + a(".4") * alpha[i] for i in (0, 1)])
                residual = P * a(".895") * size(alpha)
                if hi < a(".065"):
                    q = a(0)
                    residual = raw
                elif not lo > a(".065"):
                    residual = residual.max(raw)
            else:
                Tk, Uk, err, N, _ = M[r]
                # Default frozen transfer. At the singular shifts retain the
                # cancelled or regularized quotient in the leading term.
                rem = a(0)
                adjust = a(0)
                tr = err
                if r == 3:
                    ell = [a(0), s * b * (4 * c * c - 1) * (10 * c * c - 3) / (256 * c**5 * H**2)]
                    rem = e * eb * size(J[k])
                elif r == 4:
                    rho, chi = cutoff(G)
                    ell = [a(0), s * (1 / (4 * H**2) + beta * chi) / (8 * c * H)]
                    adjust = a(".4") * u * beta * rho
                    rem = a(".895") * delta * abs(u * beta * rho) + e * eb * size(J[k])
                else:
                    ell = [v / (u * Uk) for v in alpha]
                t = Tk + Uk / 2
                # On the central band divide by the exact transfer (common argument).
                if active(".065", ".31"):
                    wt, tt = transfer(M, r)
                    assert adjust == 0
                    exact = [v / wt for v in alpha]
                    if inside(".065", ".31"):
                        ell, t = exact, tt
                        tr = rem = a(0)
                    else:
                        ell = [a(i).union(j) for i, j in zip(ell, exact)]
                        t = tt
                l = size(ell) * N
                qpair = [B[i] - ell[i] * t for i in (0, 1)]
                qpair[1] += adjust
                q = size(qpair)
                residual = P * (rem + size(ell) * tr + l * e * a("1.5") * delta * r * fp)
                aux[k] = (ell, qpair, Y, B)
            if not hi < a(".51"):
                q = q.max(high)
            data[k] = [a(v).upper() for v in (raw, l, q, residual)]
        if s == 1 and active(".08", ".30"):
            assert inside(".065", ".31")
            for k in (2, 4):
                ell, q = aux[k][:2]
                N = M[k][3]
                t1, t2, t3, t4 = M[k][4]
                for l in (2, 4):
                    X, Y = aux[l][2:]
                    wt, tt = transfer(M, k + l)
                    F = G0 = R = a(0)
                    for i in (0, 1):
                        for z in (0, 1):
                            w = delta ** (i + z) / 2
                            p = ell[i] * (t1 * X[z] + t3 * Y[z]) + q[i] * X[z]
                            r = ell[i] * (t2 * X[z] + t4 * Y[z]) + q[i] * Y[z]
                            fl = (p - r / 2) / wt
                            F += w * abs(fl) * N * M[l][3]
                            G0 += w * abs(r - fl * tt)
                            R += w * a("1.76") * k * N * abs(ell[i]) * norm(X[z], Y[z])
                    R = e * P * delta * fp * (R + a("1.5") * (k + l) * F)
                    corrections[k, l] = (F, G0, R, inside(".08", ".30"))
    return data, (up * max(wlist), down, edge, up), Z, corrections


def assess(data, mode):
    row, (up, down, edge, unit), Z, corrections = data
    if mode == "plus":
        pos, neg = up * a(".44").exp(), down * a("-.44").exp()
    elif mode == "minus":
        pos, neg = edge * a("-.44").exp(), edge * a(".44").exp()
    elif mode == "hilbert":
        pos = neg = edge * a(".025").exp()
    elif mode == "hilbert60":
        pos = neg = edge * a(".060").exp()
    elif mode == "actual":
        pos, neg = unit * a("1.56"), edge
    elif mode == "cap":
        pos, neg = up * a(".16").exp(), edge
    elif mode == "cap20":
        pos, neg = up * a(".20").exp(), edge
    pos, neg = pos.upper(), neg.upper()

    def charge(m):
        return sum(row[k][m] * (pos if k > 0 else neg) ** abs(k) for k in row).upper()

    E, L, Q, B = [charge(i) for i in range(4)]
    F, G = a(0), a(0)
    pairs = (L + Q) * E / 2
    for (k, l), (f, g, r, certain) in corrections.items():
        w = pos ** (k + l)
        F += f * w
        G += g * w
        # Subtract the charged crude bound only as a scalar identity
        # in exact fixed upper envelopes.
        base = (row[k][1] + row[k][2]) * row[l][0] * w / 2
        if certain:
            pairs += r * w - base
        else:
            pairs += (r * w - base).max(0)
    X = h * L + h**2 * (L**2 / 2 + F)
    Y = h * Q + h**2 * (Q**2 / 2 + G)
    C = B + h * ((L + Q) * B / 2 + pairs) + h**2 * ((L + Q) ** 2 * E + L * Q * (E + B)) / 2
    C += h**2 * (F * (L * Z + B) + G * (Q * Z + B))
    C += h**3 * (
        L**2 * Q**2 * Z / 4
        + L * Q * E * (L + Q) / 2
        + F * (E * Q + Z * Q**2 / 2)
        + G * (E * L + Z * L**2 / 2)
        + F * G * Z
    )
    C += h**4 * E * ((L * Q) ** 2 / 4 + F * Q**2 / 2 + G * L**2 / 2 + F * G)
    return [
        C,
        (1 + X) * (1 + Y),
        E,
        L,
        Q,
        B,
        F,
        G,
        L + h * F,
        Q + h * G,
        row[2][2] * pos**2,
        row[3][2] * pos**3 + row[-3][2] * neg**3,
    ]


def scalar_checks():
    D = 1 - 3 * e
    b = a(".284")
    assert b * b > a(".14") ** 2 / (a(".43") * a(".57"))
    assert a(".16") ** 2 < a(".08") ** 2 / (a(".46") * a(".54"))
    assert D**-2 + D**-3 < a("2.1")
    assert b * (D**-2 + D**-3) < a(".57")
    assert a("2.1") * (1 + b * b / 4) + b * b / (4 * D**3) < a("2.2")
    assert b / 2 * (1 - (1 - 2 * e) / a("3.01") ** 2) < a(".128")
    assert 1 + b * b / 2 + 2 * b * a(".128") < a("1.12")
    assert a("2.2") + a("1.12") / D**3 + a(".128") * a(".57") < 10
    assert (1 + a("1.5") * e) ** 2 < 1 + 4 * e
    assert norm(13 + a("3.25") / 2, a("3.25")) < 20
    assert a("1.75") + 20 * e < a("1.76")
    assert a("8.5") + 11 * a("1.5") / 4 + a("1.375") < 15
    assert a("2.5") - delta * (1 + a(".26")) > 0
    assert a("2.5") + e + delta * (1 + a(".26")) < a("5.5")
    assert a("2.02") - a("1.5") * e > 2 + a("5.5") * e
    assert (2 + a("5.5") * e) / (1 - e / 2) < a("2.01")

    def cost(L, F):
        return 1 + h * L + h * h * (half * L * L + F)

    assert cost(850, 135000) * cost(795, 170000) < a("1.106")
    assert cost(2600, 0) < 2
    assert 20 * e < one / 1000 and 4 * e < one / 5000
    # Sufficient transport bounds, in the same six regions as below.
    for C, R, B in [
        ["1.67", 25, 35],
        ["3.55", 45, 65],
        ["6.6", 115, 180],
        ["6.7", 115, 180],
        ["1.45", 30, 40],
        ["2.6", 7.5, 11],
    ]:
        assert a(C) + a("1.106") * R < B


def sweep():
    regions = [
        (0, 100, "1.67"),
        (100, 150, "3.55"),
        (150, 183, "6.6"),
        (231, 265, "6.7"),
        (265, 320, "1.45"),
        (320, 996, "2.6"),
    ]
    maxima = {}

    def check(name, v, limit, j):
        assert a(v) < a(limit), (name, j, v, limit)
        # Floating values below are diagnostics only.
        value = float(a(v).upper())
        if value > maxima.get(name, (-1, None))[0]:
            maxima[name] = (value, j)

    for j in range(1995):
        if 368 < j < 459:
            continue
        data = box(j)
        for sign, mode in [(1, "plus"), (-1, "minus")]:
            C, prod, E, L, Q, B, F, G, Lp, Qp, _, _ = assess(data, mode)
            for start, stop, limit in regions:
                if start * 2 - 3 <= j <= stop * 2 + 2:
                    check("C at " + str(start), C, limit, j * sign)
            for label, x, limit in [
                ("L", L, 850),
                ("Q", Q, 795),
                ("E", E, 450),
                ("B", B, 3),
                ("F", F, 135000),
                ("G", G, 170000),
                ("L+hF", Lp, 855),
                ("Q+hG", Qp, 800),
            ]:
                check(label, x, limit, j * sign)
        for mode, U, V in [
            ("hilbert", 101, 100),
            ("hilbert60", 110, 108),
            ("actual", 2600, 2300),
            ("cap", 410, 400),
            ("cap20", 450, 440),
        ]:
            L, Q = assess(data, mode)[8:10]
            check(mode + " L", L, U, j)
            check(mode + " Q", Q, V, j)
    for j in range(22):
        data = box(j, 10000, 5)
        for mode in ("plus", "minus"):
            check("initial B", assess(data, mode)[5], ".65", j)
        L, Q, q2, q3 = assess(data, "actual")[8:]
        for label, x, limit in [
            ("L", L, "8.1"),
            ("Q", Q, "18.5"),
            ("Q2", q2, "17.7"),
            ("Q3", q3, ".0105"),
        ]:
            check("initial " + label, x, limit, j)
    for key in maxima:
        print(key, *maxima[key])


if __name__ == "__main__":
    scalar_checks()
    sweep()
