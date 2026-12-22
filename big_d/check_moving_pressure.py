"""Interval tests for the pressure correction at two radial arguments.

Usage: python check_moving_pressure.py [log] [30000]
An empty command line runs the logarithmic norm and the uniform sweep for p >= 30000.
Requires python-flint. Only the displayed diagnostics use binary floats.

A shift k connects row i to column i-k. The first pressure coefficient is
affine in d at fixed transfer data. Component index 0 or 1 refers to its
constant or linear coefficient respectively.
"""
import sys

from flint import arb as a, ctx

if not __debug__:
    raise RuntimeError("Enable assertions.")
ctx.prec = 100
one, half, delta = a(1), a(1) / 2, a("1.815")

# Initial affine coefficients, length ratios, and fourth-shift cutoff.
def first(c, b, e):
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
    X3 = [B ** 3 + 6 * g * B, 3 * (g + B ** 2), 3 * B, 1, 0]
    X4 = [
        B ** 4 + 12 * B ** 2 * g + 6 * g ** 2,
        4 * B ** 3 + 12 * g * B,
        6 * B ** 2 + 4 * g,
        4 * B,
        1,
    ]
    # Each polar coefficient represented as a constant and a linear part in d.
    A = {m: [0, 0] for m in range(-4, 5)}
    J = {
        m: [
            -half * int(m == 0) - b * X[abs(m)] + (3 - 2 * b * b) * X2[abs(m)],
            -5 * X2[abs(m)] * one / 8 - b * X3[abs(m)] + 19 * X4[abs(m)] * one / 16,
        ]
        for m in range(-4, 5)
    }
    for k in [-2, -1, 1, 2]:
        s = 1 if k > 0 else -1
        r = abs(k)
        ell = 1 / (2 * k * c * (H if r == 2 else 1))
        t = half - ell * (2 * H * H - 1 if r == 2 else H)
        tp = -s * (1 + 1 / (2 * c2)) - (ell * (1 / c + 4 * c / H) if r == 2 else 0)
        for m, R in [(0, A), (1, J)]:
            o = 1 - m
            w = c - half * s if not m else s
            x = 0
            y = -half * o
            u = 0
            v = -half * (c - half * s) * o
            for j in range(1, 2 * r):
                x, y = y, 2 * c * y - x - (1 + s * j) * w
                u, v = v, 2 * c * v - u - c * w
                o, w = w, 2 * c * w - o
            U = ell * y
            W = ell * v
            D = 3 + e * a(0, 1)
            R[k][0] -= phi[r] * (U + D * W)
            R[k][1] -= phi[r] * (
                (1 + f / 2) * W - (c2 - 5 * one / 4 if not m else 1 - t) * k * fp / 2
            )
            for l in range(-2, 3):
                z = abs(l)
                j = k + l
                h = (r + z - abs(j)) // 2
                R[j][1] -= W * phi[r] * phi[z] * g ** h / 2
        for l in range(-2, 3):
            z = abs(l)
            j = k + l
            h = (r + z - abs(j)) // 2
            Q = (
                l * tp * phi[r] * phi[z] + t * (l * der[r] * phi[z] - k * phi[r] * der[z])
            ) * g ** h
            if h:
                Q += t * (l * max(-k, 0) - k * max(-l, 0)) * phi[r] * phi[z] * gp * g ** (h - 1)
            J[j][1] += Q / 2
    return A, J, g, f


def length_ratios(c, eps, s):
    tau = a(".5", ".5") * eps
    xx = tau * a(3, 2)
    shift = (1 - tau) / (2 + xx)
    coeff = lambda j: (2 * c - (1 + s * j) * tau) / (2 + xx)
    old = (one, a(0))
    cur = (coeff(0) + s * shift, one * s)
    q = {}
    for l in range(1, 9):
        if l % 2 == 0:
            x, y = cur
            z, w = [(s * coeff(l) - shift) * cur[i] - s * old[i] for i in range(2)]
            val = abs(x - w).upper() ** 2 + abs(y + z).upper() ** 2
            q[l // 2] = (val.sqrt() + (val + 4).sqrt()) / 2
        old, cur = cur, tuple(2 * coeff(l) * cur[i] - old[i] for i in range(2))
    return q


def pos(x):
    return x.max(a(0))


def cut(G):
    q = pos(1 - 16 * G ** 2)
    if abs(G) < a(".25"):
        return q, 16 * G
    if abs(G) > a(".25"):
        return q, 1 / G
    if G > 0:
        return q, a(2, 2)
    if G < 0:
        return q, a(-2, 2)
    raise ArithmeticError("sign change")


def norm(x, y):
    return (abs(a(x)).upper() ** 2 + abs(a(y)).upper() ** 2).sqrt()


def expand(x, w):
    return x + a(0, abs(w).upper())


def cheb(c):
    T = [one, c]
    U = [a(0), one]  # U[j] denotes U_{j-1}
    for t in range(2, 17):
        r = (t + 1) // 2
        z = t - r
        T.append(2 * T[r] * T[z] - T[r - z])
        U.append(T[r] * U[z] + T[z] * U[r])
    return T, U


def transfer(c, T, U, s, e):
    # Neighbor pressure pair at common argument, e times row bounds.
    R = [0, (1 + a("5.5") * abs(c - s * half)) / 2]
    for m in range(2, 17):
        val = abs(U[m]) * R[1]
        for j in range(1, m):
            val += abs(U[m - j]) * (abs(1 + s * j) + a("5.5") * c) * (norm(T[j], U[j]) + e * R[j])
        R.append(val)
    return R


def path_rows(k, l, coeff):
    # The two occurrences of a shift may have different anchors. Interval
    # arithmetic uses independent values in the common box.
    _, _, ell, q, W, _ = coeff[k]
    x, y = coeff[l][:2]
    for u in range(2):
        for v in range(2):
            X = ell[u] * (x[v] * W[0] + y[v] * W[2]) + q[u] * x[v]
            Y = ell[u] * (x[v] * W[1] + y[v] * W[3]) + q[u] * y[v]
            yield delta ** (u + v) / 2, X, Y, ell[u], x[v], y[v]


def box(j, frac, nf, e):
    # A polynomial path has length at most 8+4+8. The masks also put each
    # endpoint of each step within twelve sites of an ordinary index.
    eps = e
    left = ((one * j + one * frac / nf) / 10000 - 20 * e).max(a(0))
    right = (one * j + one * (frac + 1) / nf) / 10000 + 20 * e
    if j < 2000:
        right = right.min(a(".17405") + 12 * e)
    else:
        left = left.max(a(".23395") - 12 * e)
    x = left.union(right)
    c = x + half
    b = a(".101", ".101")
    A, J, g, f = first(c, b, e)
    wlist = []
    start = 0
    for end, W in [
        (1070, "1.59"),
        (1300, "1.48"),
        (1450, "1.38"),
        (1500, "1.28"),
        (1580, "1.28"),
        (1660, "1.18"),
        (1710, "1.11"),
        (1740, "1.04"),
        (2600, "1.032"),
        (20000, "1.032"),
    ]:
        if not left > one * end / 10000 and not right + eps < one * start / 10000:
            wlist.append(a(W) * (a(".88") if 1500 <= start < 2600 else 1))
        start = end
    w = max(wlist)
    Ld = (a(".45") * a(".55")).sqrt()
    up = (x + a(".55")) * (1 + x) / (Ld * (1 + 2 * x) ** 2) + 10 * eps
    edge = (right * (1 + right) / (1 + 2 * right) ** 2 * (1 + a(".202") ** 2 / 4) + 10 * eps).sqrt()

    P = a("1.282") * (((one + c * c) * half + 20 * eps) * delta * (f + 10 * eps)).exp()
    assert P < a("2.6")
    Z = P.min(1 + a("1.12") * P * delta * (f + 10 * eps))
    fp = a("1.08") / (1 + 2 * left - 10 * eps) ** 3
    H = 2 * c * c - 1
    G = 2 * H * H - 1
    T, U = cheb(c)
    central = left > a(".065") and right < a(".30")
    change = (not right < a(".065")) and (not left > a(".30"))
    vmin = (half + right) * (1 + right - eps) / (half * (1 + 2 * right) ** 2)
    down = edge * edge / (min(wlist) * vmin)
    assert down < up * w
    assert edge < up * w
    Xres = {}
    ZZ = {}
    F2 = {}

    def proj(x, y):
        Y = delta * (f + 10 * eps)
        dx, dy = x * half + (c * c - 1) * y, x + y * half
        a1 = norm(x + y * half + Y * (dx + half * dy), y + Y * dy)
        a2 = norm(x + y * half - Y * (dx + half * dy), y - Y * dy)
        ddx, ddy = dx * half + (c * c - 1) * dy, dx + dy * half
        return (
            a1.max(a2)
            + 4 * eps * (abs(y) + Y * abs(dy))
            + 20 * eps * Y * P * norm(x, y)
            + Y * Y * P / 2 * (norm(ddx, ddy) + 20 * eps * norm(dx, dy))
        )

    for s in (1, -1):
        n = length_ratios(c, eps, s)
        R = transfer(c, T, U, s, e)
        W = {}
        for r in range(1, 9 if change else 5):
            m = 2 * r
            J2 = (
                (c + 15 * e) * R[m]
                + R[m - 1]
                + (abs(1 + s * m) * half + 11 * c / 4 + a("1.375")) * norm(T[m], U[m])
            )
            Tk = T[m]
            Uk = s * U[m]
            W[r] = (
                expand(Tk, e * R[m]),
                expand(Uk, e * R[m]),
                expand((c * c - 1) * Uk, e * J2),
                expand(Tk, e * J2),
            )
            # Enclose the exact two-radius transfer in the central region.
            if change:
                assert norm(norm(*W[r][:2]), norm(*W[r][2:])) < a("2.7")
                W[r] = tuple(expand(k, 5 * e * fp * delta * r) for k in W[r])
        for r in range(5):
            k = s * r
            A0, A1 = A[k]
            B0, B1 = J[k]
            if r == 3:
                B1 = (
                    b
                    * (4 * c * c - 1) ** 2
                    * (4 * c * c - 3)
                    * (10 * c * c - 3)
                    / (128 * c ** 4 * H ** 2)
                )
            if r == 4:
                rho, chi = cut(G)
                beta4 = (5 * c * c - half) / (8 * c * c)
                B1 = beta4 + G / (4 * H * H)
            x = (A0 + B0 / 2, A1 + B1 / 2)
            y = (B0, B1)

            def size(u):
                return abs(u[0]) + delta * abs(u[1])

            raw = P * norm(size(x), size(y))
            if not r:
                raw = raw.min(proj(x[0], B0) + delta * proj(x[1], B1))
                diag = proj(-B0 / 2, B0) + delta * proj(-B1 / 2, B1)
                prim = left > a(".065")
                alt = not right < a(".065")
                res = diag if prim else raw.max(diag) if alt else raw
                Q0 = size((x[0] + B0 / 2, x[1] + B1 / 2)) if alt else 0
                Xres[k] = [raw, 0, Q0, res, 0]
                continue
            l0 = l1 = Bres = 0
            if r in (1, 2):
                l0 = s * B0 / U[2 * r]
                l1 = s * B1 / U[2 * r]
            if r == 3:
                l1 = s * b * (4 * c * c - 1) * (10 * c * c - 3) / (256 * c ** 5 * H ** 2)
            if r == 4:
                l1 = s * (1 / (4 * H * H) + beta4 * chi) / (8 * c * H)
                Bres = delta * abs(beta4) * rho
            ell = (a(l0), a(l1))
            q = tuple(x[i] - ell[i] * T[2 * r] for i in (0, 1))
            if r == 4:
                q = (q[0], q[1] + beta4 * rho / 2)
            res = proj(-half, one) * Bres + e * P * size(ell) * R[2 * r]
            if change:
                assert abs(W[r][1]) > a(".01")
                exact = tuple(y[i] / W[r][1] for i in (0, 1))
                rightcol = tuple(x[i] - exact[i] * W[r][0] for i in (0, 1))
                if central:
                    ell, q = exact, rightcol
                    res = a(0)
                else:
                    ell = tuple(ell[i].union(exact[i]) for i in (0, 1))
                    q = tuple(q[i].union(rightcol[i]) for i in (0, 1))
            if not central:
                res += e * P * size(ell) * n[r] * delta * fp * r * a("1.12")
            second = (
                20
                * P
                * delta
                * r
                * fp
                / 2
                * ([0, b * (1 - 1 / (4 * c * c)) / 2, half][r] if r <= 2 else 0)
            )
            # The last slot is used only to charge argument motion. The
            # physical normalization in L and F uses n[r].
            ZZ[k] = (x, y, ell, q, W[r], n[r] if not central else a(0))
            Xres[k] = [raw, size(ell) * n[r], size(q), res, e * second]
        if change:
            for r in range(1, 5):
                for z in range(1, 5):
                    m = r + z
                    if m < 5 or (m % 2 and (left > a(".27") or right < a(".13"))):
                        continue
                    # A total shift of magnitude at least five requires two
                    # same-sign shifts. Divide the individual paths.
                    k, l = s * r, s * z
                    Tm, Wm = W[m][:2]
                    assert abs(Wm) > a(".01")
                    leftcost = rightcost = a(0)
                    for val, X, Y, *_ in path_rows(k, l, ZZ):
                        fx = Y / Wm
                        leftcost += val * abs(fx) * n[r] * n[z]
                        rightcost += val * abs(X - fx * Tm)
                    certain = central and (m % 2 == 0 or (left > a(".13") and right < a(".27")))
                    F2[k, l] = leftcost, rightcost, certain
    return Xres, up * w, down, Z, ZZ, P, edge, F2, fp


def assess(data, sign, e, xi):
    row, up, down, Z, ZZ, P, edge, F2, fp = data
    g = xi.exp()
    h = delta * e
    edges = {k: (up * g if sign * k > 0 else down / g) ** abs(k) for k in row}

    def charge(r):
        return sum(v[r] * edges[k] for k, v in row.items())

    def extra(r):
        return sum(v[r] * edges[k] * edges[l] for (k, l), v in F2.items())

    E, L, Q = charge(0) + charge(4), charge(1), charge(2)
    B = charge(3) + charge(4)
    F = extra(0)
    G = extra(1)
    X = h * L + ((h * L) ** 2) / 2 + h * h * F
    Y = h * Q + ((h * Q) ** 2) / 2 + h * h * G
    H = a(0)
    H += h ** 3 * (L * L * Q * Q * Z / 4 + L * Q * E * (L + Q) / 2) + h ** 4 * E * (L * Q) ** 2 / 4
    H += h * h * (F * (L * Z + B) + G * (Q * Z + B))
    H += h ** 3 * (F * (E * Q + Z * Q * Q / 2) + G * (E * L + Z * L * L / 2) + F * G * Z)
    H += h ** 4 * (F * Q * Q / 2 + G * L * L / 2 + F * G) * E

    def comp(k, l):
        naive = (row[k][1] + row[k][2]) * row[l][0] / 2
        if k * l <= 0:
            return naive
        motion = e * delta * fp * a("1.76") * abs(k) * ZZ[k][5]
        val = a(0)
        for weight, X, Y, ell, x, y in path_rows(k, l, ZZ):
            val += weight * P * (norm(X, Y) + motion * abs(ell) * norm(x, y))
        return naive.min(val)

    pairs = {(k, l): comp(k, l) for k in row for l in row}
    # A mixed bin retains the uncorrected comparison. A corrected pair
    # satisfies the covector identity exactly at the two physical radii.
    def fixed(k, l):
        if (k, l) in F2 and F2[k, l][2]:
            return a(0)
        return pairs[k, l]

    signed = h * (
        (L + Q) * (B + charge(4)) / 2
        + sum(edges[k] * edges[l] * fixed(k, l) for k in row for l in row)
    )
    aux = (L + Q) * charge(4) + 2 * sum(edges[k] * edges[l] * pairs[k, l] for k in row for l in row)
    H += h * h * ((L + Q) * aux + L * Q * (E + B)) / 2
    return B + signed + H, 1 + X, 1 + Y, E, L, Q, B, H, F, G, signed


# Symmetric-part comparison for the order generators, uniformly from 30000.
G = a("1.3")


def top(x, y):
    return x.max(y).upper()


def logarithmic_norm():
    e = one / 30000
    h = delta * e
    assert 4 * (a("1.8") * e).sqrt() < a(".031")
    costs = [(a(0), 0) for i in range(6)]
    for j in range(10001):
        if 1791 < j < 2289:
            continue
        # Inside a bin plus distance to either endpoint of an edge of length <=2.
        lo = (a(j) / 10000 - 3 * e).max(0)
        hi = a(j + 1) / 10000 + 3 * e
        c = (a(".5") + lo).union(a(".5") + hi)
        H = 2 * c * c - 1
        sig = 1 + (c * c - a(".25")) ** 2
        K0 = ((4 + c ** 4).sqrt() + c * c) / 2
        E = a("6.25") * e * (2 + (2 * c + a("6.25") * e) ** 2).sqrt()
        K = K0 + E
        # Bound sqrt(gamma_i), beta_i on all relevant steps.
        g = hi * (1 + hi) / (1 + 2 * hi) ** 2 * (1 + a(".202") ** 2 / 4) + 5 * e
        beta = a(".101") * (1 - 1 / (1 + 2 * hi) ** 2) + 5 * e
        s = a(".031")
        if j > 1:
            s = s.min(e / lo).upper()
        # Include neighbors across the cutoff.
        edge = 1739 <= j <= 1791 or 2289 <= j <= 2341 or j >= 9984
        full = [a(0)] * 6
        for k, F in [(1, beta * g.sqrt()), (2, g / 2)]:
            L = abs(1 / (2 * k * c * (H if k == 2 else 1)))
            t = a(".5") - (H if k == 1 else 2 * H * H - 1) / (2 * k * c * (H if k == 2 else 1))
            assert L > 0
            steps = 2 * k
            err = L * (G * G * steps * K ** (steps - 1) * E + 4 * e * G * K ** steps)
            r = (k * s).exp()
            S = (((4 * L * L + sig).sqrt() + sig.sqrt()) / 2 + err) * r
            A = S.upper()
            l2 = (A - L.lower() ** 2 / A) / 2
            l1 = A / 2
            q2 = (1 + (t.upper() - t.lower()) + (r - 1) * (abs(t) + abs(1 - t))) / 2
            q1 = r * abs(t).max(abs(1 - t)) / 2
            full[0] += F * (l2 + (top(l1, l2) if edge else l2))
            full[1] += F * (q2 + (top(q1, q2) if edge else q2))
            full[2] += F * 2 * A
            full[3] += F * r * (abs(t) + abs(1 - t))
            full[4] += F * 2 * l2
            full[5] += F * 2 * q2
        for i, y in enumerate(full):
            assert y.is_finite(), (j, i, y)
            if y.upper() > costs[i][0]:
                costs[i] = y.upper(), j
    for (x, j), limit in zip(costs, (".349", ".256", ".870", ".752", ".348", ".156")):
        print("logarithmic comparison", x, j, limit)
        assert x < a(limit)
    r = (8 * (a(".031") - a(".022"))).exp()

    def loss(y):
        return h * y + (h * y) ** 2 / 2

    M = (a(".605") * delta).exp() / (1 - loss(86 * r)) / (1 - loss(75 * r)) / a(".000074")
    print("Weighted cost", M)
    assert M < 42000


def margins(e):
    # Parameter and shift checks from the first coefficient proof.
    den = 1 - 3 * e
    assert den ** (-2) + den ** (-3) < a("2.1")
    assert a("1.03") / (1 - 10 * e) ** 3 < a("1.04")
    assert a("1.281") * (1 + a("1.375") * e) < a("1.282")
    assert a("1.75") + 20 * e < a("1.76")
    assert a("8.5") + 11 * a("1.5") / 4 + a("1.375") < 15
    assert 20 * e < a(".0007") and 4 * e < a(".0002")
    assert (
        a("2.7") * a("1.76") * (a("1.76") * 8 * delta * e * a("1.08") / (1 - 10 * e) ** 3).exp() < 5
    )


# Endpoints in units of 1/10000, transport bound, combined cost
# and bound for the pressure polynomial alone.
local = [
    (0, 500, "6.205", "8.5", "1.06"),
    (0, 800, "9.005", "12", "1.30"),
    (0, 1480, "23.005", "30", "2.52"),
    (3000, 9985, "5.005", "15", "4.22"),
    (0, 9985, "43.005", "60", "10"),
]


def sweep():
    pstar = 30000
    xi, main, kappa = ".44", "10", "1.157"
    lmax, qmax, lh, qh, total = 1320, 1070, 86, 75, 9694
    e = one / pstar
    h = delta * e
    margins(e)
    xi = a(xi)
    kappa = a(kappa)
    pad = (200000 + pstar - 1) // pstar
    bounds = {}

    def check(label, x, cap=None):
        x = a(x).upper()
        if cap is not None:
            assert x < a(cap), (label, pstar, j, frac, x, cap)
        if label not in bounds or x > bounds[label][0]:
            bounds[label] = (x, j, frac)

    count = 0
    for j in range(9986 + pad):
        if 1740 + pad < j < 2339 - pad:
            continue
        nf = 16 if 2332 <= j <= 2350 else 1
        for frac in range(nf):
            count += 1
            d = box(j, frac, nf, e)
            row, _, _, _, _, _, edge, F2, _ = d
            for sign in (1, -1):
                cost, A, B, E, L, Q, res, higher, F, G, signed = assess(d, sign, e, xi)
                check("main", cost, main)
                check("A", A)
                check("B", B)
                check("L+hF", L + h * F, lmax)
                check("Q+hG", Q + h * G, qmax)
                for name, val in zip(
                    ("E", "L", "Q", "residual", "higher", "F", "G", "second"),
                    (E, L, Q, res, higher, F, G, signed),
                ):
                    check(name, val)
                for lo, hi, trans, target, cap in local:
                    if lo - pad <= j <= hi + pad:
                        label = "%d-%d" % (lo, hi)
                        check("C " + label, cost, cap)
                        check("total " + label, cost + kappa * a(trans), target)
            v = edge * a(".022").exp()
            for k, cap in ((1, lh), (2, qh)):
                val = sum(g[k] * v ** abs(t) for t, g in row.items())
                val += h * sum(g[k - 1] * v ** abs(i + t) for (i, t), g in F2.items())
                check("Hilbert L" if k == 1 else "Hilbert Q", val, cap)
    assert count == total
    # Independent global bounds on the two polynomials, including paths
    # where the largest costs occur in different external bins.
    product = bounds["A"][0] * bounds["B"][0]
    assert product < kappa
    assert product < a("1.15474")
    assert (1 + h * lmax + (h * lmax) ** 2 / 2) * (1 + h * qmax + (h * qmax) ** 2 / 2) < kappa
    print("p >=", pstar, "boxes", count, "global product", product, flush=True)
    for label, (x, j, frac) in bounds.items():
        print(label, x.str(12), "bin", j, "part", frac)
    print("Pressure sweep passed.", flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:] or ("log", "30000"):
        if arg == "log":
            logarithmic_norm()
        elif arg == "30000":
            sweep()
        else:
            raise SystemExit("Use log, 30000 or no arguments.")
