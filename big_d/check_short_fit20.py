"""F1--F4. The first 160 transformed rows, the two balls and the high rows.

Run with python-flint and assertions enabled. A3 supplies the height bounds
and the residual coefficients through order 17 (see check_trial_jets.py).
The exact frozen-pair derivative calculation uses Q[i,b,d] and truncated
series in epsilon. All bounds below use Arb.
"""
from math import factorial
from flint import arb as a, ctx, fmpq, fmpq_mpoly_ctx

import trial_core as st


if not __debug__:
    raise RuntimeError("Enable assertions")

ctx.prec = 160
D, X, Y, L = map(a, ("1.815", "1.46", "1.758", "2.8"))
P, N, K = 30000, 159, 9
s0 = a(1) / P
eY, eL = a("9.3e-12"), a("3.25e-10")
HY, HL = a("2.81"), a("7.13")
DY, DL = a(1400), a(8000000)
algebra = fmpq_mpoly_ctx.get(["i", "b", "d"])
index, b, d = algebra.gens()
one, zero = index ** 0, 0 * index
ONE = [one] + [zero] * K
ZERO = [zero] * (K + 1)


def add(u, v):
    return [x + y for x, y in zip(u, v)]


def scale(u, c):
    return [x * c for x in u]


def shift(u, k):
    return [zero] * k + u[: K + 1 - k]


def mul(u, v):
    return [sum((u[i] * v[k - i] for i in range(k + 1)), zero) for k in range(K + 1)]


def reciprocal(u):
    assert u[0] == one
    v = [one]
    for k in range(1, K + 1):
        v.append(-sum(u[i] * v[k - i] for i in range(1, k + 1)))
    return v


def line(c):
    return [one, c] + [zero] * (K - 1)


def inverse_radius():
    # R/p = 2 sqrt((1+epsilon)(1+2 epsilon)) + d epsilon.
    radius = [2 * one, 3 * one]
    for j in range(2, K + 1):
        radius.append(
            ((8 if j == 2 else 0) - sum(radius[i] * radius[j - i] for i in range(1, j))) / 4
        )
    radius[1] += d
    half = fmpq(1, 2)
    return scale(reciprocal(scale(radius, half)), half)


INV = inverse_radius()
INV2 = mul(INV, INV)


def pressure(j, q0, q1):
    # Derivative values at zero. Differentiate the A3 pressure equation
    # after multiplying it by the squared radial denominator.
    h = 2 * j
    jet = [q0, add(mul([2 * one, h - 1] + [zero] * (K - 1), mul(INV, q0)), scale(q1, -1))]
    for k in range(4 * K + 2):
        u1 = mul(INV, jet[k + 1])
        u2 = mul(INV2, jet[k])
        u3 = mul(INV, jet[k - 1]) if k else ZERO
        u4 = mul(INV2, jet[k - 2]) if k > 1 else ZERO
        jet.append(
            [
                -jet[k][t]
                + 2 * u1[t]
                - (
                    (2 * k + 1) * u1[t - 1] + 2 * (1 - k - h) * u2[t - 1] + 2 * k * u3[t - 1]
                    if t
                    else zero
                )
                - (
                    (k * k - 1 - h * (h - 2)) * u2[t - 2] + k * (k - 1) * u4[t - 2]
                    if t >= 2
                    else zero
                )
                for t in range(K + 1)
            ]
        )
    return jet


def angular(j):
    # Monic matrix for multiplication by the angular variable.
    den = mul(reciprocal(line(2 * j - 2)), reciprocal(line(2 * j)))
    diagonal = scale(shift(mul(line(j - 1), den), 1), 2 * b * j)
    den = mul(reciprocal(line(2 * j - 3)), reciprocal(line(2 * j - 1)))
    arg = reciprocal(line(2 * j - 2))
    corr = add(ONE, scale(shift(mul(line(j - 1), mul(arg, arg)), 1), b ** 2 * (j - 1)))
    lower = scale(shift(mul(mul(line(j - 2), den), corr), 1), j)
    return diagonal, lower


def angular_table():
    # Entry [m][j] is the series [P_{i+j}] x^m P_i.
    steps = {j: angular(index + j) for j in range(-2 * K, 6 * K + 1)}
    table = [{0: ONE}]
    for m in range(6 * K):
        nxt = {}
        for j, row in table[-1].items():
            delta, gamma = steps[j]
            for r, term in ((j + 1, row), (j, mul(row, delta)), (j - 1, mul(row, gamma))):
                if any(term):
                    nxt[r] = add(nxt.get(r, ZERO), term)
        table.append(nxt)
    return table


def by_degree(poly):
    # Extract the ordinary x-powers, mapping their coefficients into Q[i,b,d].
    coeff = st.byx(poly)
    return [
        algebra.from_dict({(0, i, j): val for (i, j, _), val in coeff.get(k, st.z).terms()})
        for k in range(st.deg(poly) + 1)
    ]


def convolve(u, v):
    out = [zero] * (len(u) + len(v) - 1)
    for j, x in enumerate(u):
        for k, y in enumerate(v):
            out[j + k] += x * y
    return out


def divided_power(poly, k):
    out = [one]
    for j in range(1, k + 1):
        out = [x / j for x in convolve(out, poly)]
    return out


def heights():
    # Through order five the exact substitution of A3 gives the trial.
    h, den = st.solve_exact()
    H = [st.dlim(h[i] * sum((1 - den ** i) ** k for k in range(11)), 10) for i in range(6)]
    assert h[1] == H[1] * den
    jets = [by_degree(H[i]) for i in (1, 2, 3)]
    assert all(len(jet) <= 4 * (i + 1) + 1 for i, jet in enumerate(jets))
    div = a(den(0, -fmpq(1815, 1000), 0))
    assert div > 0

    def mass(poly, B):
        return sum(
            a(abs(v)) * a(".202") ** int(i) * D ** int(j) * B ** int(k)
            for (i, j, k), v in poly.terms()
        )

    for B, caps in ((a("3.2"), (540, 60000, 6000000)), (a(4), (1200, 170000, 32000000))):
        assert all(mass(H[i + 1], B) < cap for i, cap in enumerate(caps))
    assert 13 - D * a("3.2") ** 2 / 2 < 4
    for B, limit, Hmax in ((Y, eY, HY), (L, eL, HL)):
        rem = 4 * (s0 / a(".00385")) ** 6
        for i in range(1, 6):
            rem += s0 ** i * mass(h[i] - H[i] * den ** i, B) / div ** i
            if i > 3:
                rem += s0 ** i * mass(H[i], B)
        print("Height discrepancy", B.str(5), rem.str(12), flush=True)
        assert rem < limit
        assert (
            D * B ** 2 / 2 + sum(mass(H[i], B) * s0 ** i for i in (1, 2, 3)) + limit + a("1e-10")
            < Hmax
        )

    # Multipliers of each pressure derivative in the Taylor expansion.
    tables = [[] for _ in range(K + 1)]
    for k in range(K + 1):
        for r in range(k // 3 + 1):
            for l in range((k - 3 * r) // 2 + 1):
                term = divided_power(jets[0], k - 2 * l - 3 * r)
                term = convolve(term, divided_power(jets[1], l))
                term = convolve(term, divided_power(jets[2], r))
                tables[k].append((k - l - 2 * r, term))
    return tables


def column(table, heights, A, B):
    # Freeze the two starting values. Advance the Bessel order in both
    # directions without expanding the starting values in epsilon.
    q = {-1: scale(ONE, A), 0: scale(ONE, B)}

    def step(j, u, v):
        top = [2 * one, 2 * (2 * index + j)] + [zero] * (K - 1)
        return add(mul(mul(top, INV), u), scale(v, -1))

    for r in range(8 * K):
        q[r + 1] = step(r, q[r], q[r - 1])
    for r in range(1, 4 * K + 1):
        q[-r - 1] = step(-r, q[-r], q[1 - r])
    out = {}
    for j in range(-2 * K, 4 * K + 1):
        jet = pressure(index + j, q[2 * j - 1], q[2 * j])
        raw = ZERO
        for k in range(K + 1):
            for m in range(max(0, j), min(6 * K, j + 2 * (K - k)) + 1):
                coeff = table[m].get(j)
                if coeff is None:
                    continue
                for n, pol in heights[k]:
                    for l, v in enumerate(pol):
                        if l > m:
                            break
                        if (m - l) % 2:
                            continue
                        t = (m - l) // 2
                        deriv = mul(coeff, jet[n + t])
                        raw = add(raw, scale(shift(deriv, k), v * (d / 2) ** t / factorial(t)))
        for t in range((4 * K - j) // 2 + 1):
            r = j + 2 * t
            out[r] = add(out.get(r, ZERO), scale(raw, (d / 2) ** t / factorial(t)))
    assert out[0][0] == A and out[0][1] == index * d * (A - B)
    for j, terms in out.items():
        for k, poly in enumerate(terms):
            assert not poly or -2 * k <= j <= 4 * k
            if k:
                assert all(powers[2] > 0 for powers, _ in poly.terms())
    return out


def majorant(poly):
    coeff = {}
    for (i, j, k), v in poly.terms():
        coeff[int(i)] = coeff.get(int(i), a(0)) + a(abs(v)) * a(".202") ** int(j) * D ** int(k)
    return coeff


def radial_boxes():
    # Interval recurrence for q_j = s_j + epsilon*w_j with s periodic.
    s = [0, -1, -1, 0, 1, 1]
    h = a(3, a("1.816"))
    for ix in range(64):
        ep = a(2 * ix + 1, 1) / (128 * P)
        den = 1 + ep * h / 2
        w = {-1: a(0), 0: a(0)}
        g = {-1: a(0), 0: a(0)}
        for j in range(1, 2 * N + 1):
            w[j] = -w.get(j - 3, 0) + g[j - 1] + g[j - 2]
            g[j] = (j - h / 2) / den * (s[j % 6] + ep * w[j])
        for i in range(N + 1):
            yield i, s[(2 * i - 1) % 6] + ep * w[2 * i - 1], s[2 * i % 6] + ep * w[2 * i], w[
                2 * i - 1
            ]


def rbase(i):
    if i >= 45 or (i % 3 == 2 and i >= 11):
        return a(".10")
    if i % 3 == 2:
        return a(i + 1) / 450
    return a(1)


def columns(heights):
    # Conversion costs and row divisors in F1.
    assert (1 + a(".202") ** 2 * N * s0) / (1 - 3 * s0) ** 2 < a("1.003")
    assert (a(".76") * N * N * s0 / 2).exp() < a("1.5")
    assert (a(".404") + a("1.003") / (X * (1 - a(".76") * N * s0))) / X < a(".76")
    assert 1 - a(".76") * N * (N - 1) * s0 / 2 > 1 / a("1.5")
    assert (a(5) / 2 + D / 4) * s0 < a(".0001")
    assert 1 - 2 * a(".0005") - a(".0001") > a(".99")
    aa = [a(0)] * (N + 1)
    bb = aa.copy()
    lam = [a(3)] * (N + 1)
    for i, u, v, w in radial_boxes():
        aa[i] = aa[i].max(abs(u).upper())
        bb[i] = bb[i].max(abs(v).upper())
        if i % 3 != 2:
            lam[i] = lam[i].min(abs(u).lower())
        elif i == 2:
            assert abs(v - 1) < a(".0005")
            lam[i] = D * a(".99") * s0
        else:
            lam[i] = lam[i].min((-w - D * i * abs(v)).lower() * s0)
    assert all(t < a("1.4") for t in aa + bb)
    assert all(t > 0 for t in lam)
    print("All 64 radial bins passed.", flush=True)
    table = angular_table()
    A = column(table, heights, 1, 0)
    B = column(table, heights, 0, 1)
    data = [
        (j, k, majorant(A[j][k]), majorant(B[j][k]))
        for j in A
        for k in range(1, K + 1)
        if A[j][k] or B[j][k]
    ]
    matrix = [{} for _ in range(N + 1)]
    for i, col in enumerate(matrix):
        for j, k, U, V in data:
            row = i + j
            if not 0 <= row <= N:
                continue
            term = aa[i] * sum(c * i ** l for l, c in U.items())
            if not (j == 0 and k == 1 and i % 3 == 2):
                term += bb[i] * sum(c * i ** l for l, c in V.items())
            col[row] = col.get(row, a(0)) + term * s0 ** k / lam[row] * (L if j >= 0 else X) ** j

    rr = [rbase(i) for i in range(N + 1)]

    def cols(weights, Z):
        return [
            sum(weights[j] * v * (Z / L if j >= i else a(1)) ** (j - i) for j, v in col.items())
            for i, col in enumerate(matrix)
        ]

    for _ in range(25):
        rr = [(x.max(y / a(".58")) + a("1e-25")).upper() for x, y in zip(rr, cols(rr, L))]
    for i, u in enumerate(rr):
        assert u >= rbase(i) and u <= a("1.001")
        if i < 2:
            assert u >= 1
        else:
            assert 150 * u >= 1
        if i > 8:
            assert 10 * u >= 1
        f = u / lam[i] * D / P
        for start, limit in ((0, ".007"), (11, ".002"), (21, ".00035"), (45, ".00007")):
            if i >= start:
                assert f < a(limit)
    for Z, limit in ((Y, ".304"), (L, ".581")):
        bounds = [t / rr[i] for i, t in enumerate(cols(rr, Z))]
        assert all(t < a(limit) for t in bounds)
        print(
            "Nine-order column bound", Z.str(5), max(t.upper() for t in bounds).str(12), flush=True
        )


def angular_cost(B, c):
    g = c * (1 + c) / (1 - 2 * c) ** 2
    return B + a(".404") * g + g * (1 + a(".202") ** 2 * g) / B


def factors(H, s, c):
    # Denominator majorants for eps <= s and j*eps <= c.
    r = 2 - (5 + H) * s
    assert r > 0
    A = a("1.155") * ((6 + H) * s / r + ((2 + s) * s + 4 * c * (1 + c)) / r ** 2)
    U = 1 + a("1.155") * (2 * c + 6 * s) / (2 - 5 * s)
    return A, U


def derivative_tail():
    # F2. At each input i the product of the radial and height majorants
    # is common to the entire monomial group.
    bounds = [a(0)] * (N + 1)
    groups = ((0, 25, a("3.2"), (540, 60000, 6000000)), (26, 900, a(4), (1200, 170000, 32000000)))
    for lo, hi, Z, caps in groups:
        for i in range(N + 1):
            rho = a("1" if i < 120 else ".93" if i < 130 else ".80" if i < 140 else ".72")
            c = a(".055" if i < 40 else ".07" if i < 90 else ".085" if i < 125 else ".09")
            s = c / (i + lo + 16)
            assert s < a(".0035") and (i + hi + 16) * s0 / c < a(".7")
            t = angular_cost(L * rho, c)
            unit = t * (a("2.35") * c).exp() / Z
            H = D * Z ** 2 / 2 + sum(mu * s ** (j + 1) for j, mu in enumerate(caps))
            A, U = factors(H, s, c)
            pref = (
                a("1.155")
                * a("2.43")
                * U
                * (D * (L * rho) ** 2 / 2 + (1 + A) * H).exp()
                * rho ** (i - N)
            )
            val = a(0)
            power = unit ** lo
            for m in range(lo, hi + 1):
                f = a(".00007" if i - m >= 45 else ".002" if i - m >= 11 else ".007")
                u = (i + m + 16) * s0 / c
                val = val.max(f * power * u ** 10 / (1 - u))
                power *= unit
            bounds[i] += val * P * pref / (D * rbase(i))
    print("Cauchy derivative bound", max(t.upper() for t in bounds).str(12), flush=True)
    assert all(t < a(".136") for t in bounds)
    assert a("1.4") * a(3).sqrt() < a("2.43")
    assert a("2.31") / (1 - 5 * a(".0035") / 2) < a("2.35")
    # For m > 900 the true low rows suffice.
    assert L + a(".101") + a(11) / (9 * L) < a("3.35")
    assert a(".404") + a("1.02") / X < a("1.6")
    assert (1 + a(".202") ** 2 / 4) / (1 - 3 * s0) ** 2 < a("1.02")
    m = 901
    assert m - 2 * K > N
    assert (D * L ** 2 / 2).exp() * a("1e9") * a("1.6") * m * (N + m) * a("3.35") ** (
        m - 1
    ) / 4 ** m / D / a(".15") < a("1e-45")
    assert (a("3.35") / 4) * (a(m + 1) / m) ** 2 < a(".85")
    assert D * 4 ** 2 / 2 + 1200 * s0 + 170000 * s0 ** 2 + 32000000 * s0 ** 3 < 15
    A, U = factors(a(24), s0, N * s0)
    assert A < a(".02") and U * a("1.155") * a("2.43") < 3
    assert 3 * (a("1.02") * 15).exp() < 10 ** 9
    assert a(".136") + 150 * a(".007") * a("1e-45") < a(".137")
    assert a(".304") + a(".137") < a(".45")
    assert a(".581") + a(".137") < a(".72")
    for B, H, limit in ((Y, HY, DY), (L, HL, DL)):
        assert a("4.5") * (D * B ** 2 / 2 + a("1.02") * H).exp() < limit


def large_powers():
    # F3. One ordinary angular radius, 5, for the two tails.
    m = 160
    s = a("1.5") / m ** 2
    assert s > s0 and s < a(".00035")
    assert D * 25 / 2 + (32 - D * a("5.5") ** 2 / 2) * s / a(".00035") < 24
    assert m * (angular_cost(Y, m * s) - Y) < 2
    assert (2 / Y).exp() < 4
    growth = (a(".5775") * (2 * m * m + 4 * m) * s / (1 - 5 * s / 2)).exp()
    assert growth < 10
    A, U = factors(a(24), s, m * s)
    assert A < a(".04") and U < a("1.05")
    assert 4 * a("1.155") * 24 * 10 * a("1.05") * (a("1.04") * 24).exp() < 10 ** 20
    assert a("1.5") * 24 * (a("1.7") * 24).exp() < 10 ** 20
    assert a("1.5") * 24 * 3 * (a("1.02") * 24).exp() < 10 ** 20
    # Reciprocal normalization on j^2 * epsilon <= 1.5 and j >= 160.
    assert a("1.5").sqrt() * (1 + m * s) * 10 < 100
    # When evaluating beyond .9 of the circle, subtract six orders.
    assert sum(a(".9") ** (-k) for k in range(1, 7)) < 10
    assert Y / 5 * (a(m + 1) / m) ** 12 < a(".5")
    first = 10 ** 20 / D ** 2 * (Y / 5) ** m * (a(m * m) / (a("1.5") * P)) ** 6
    omitted = 2 * first * (1000 + a(".9") ** -6)
    assert omitted < a("1e-50")
    print("Trial high rows", omitted.str(12), flush=True)


def residual_tail():
    # F3. No row beyond N is needed in the initial transformed residual.
    circles = (
        (0, 41, 38, "3.2"),
        (42, 56, 20, "4"),
        (57, 66, 16, "4"),
        (67, 76, 13, "4"),
        (77, 88, 11, "4"),
        (89, 199, 3, "5.5"),
    )
    for B, cap, jets, target in (
        (Y, "4e-27", "5.5e-26", "6.5e-26"),
        (L, "1.36e-19", "1e-21", "1.5e-19"),
    ):
        mult = 210 * (D * B ** 2 / 2).exp() / D ** 2
        subtotal = a(0)
        for lo, hi, b0, radius in circles:
            s, Z = a(b0) / 10000, a(radius)
            H = a(13) if b0 == 38 else a(32) if b0 == 3 else a("14.52") + a("3.48") * b0 / 20
            assert hi * s < a(".25") and s0 < s
            for m in range(lo, hi + 1):
                j = min(m, N)
                C = a(".5775") * (2 * j * j + 4 * j) * s / (1 - 5 * s / 2)
                A, U = factors(H, s, j * s)
                z = s0 / s
                subtotal += (
                    a("1.155")
                    * H
                    * U
                    * (C + (1 + A) * H).exp()
                    * (angular_cost(B, m * s) / Z) ** m
                    * z ** 18
                    / (1 - z)
                )
        m = 200
        assert m - 2 * 17 > N
        assert B / 5 * (a(m + 1) / m) ** 36 < a(".7")
        tail = 10 ** 20 * (B / 5) ** m * (s0 * m * m / a("1.5")) ** 18
        total = mult * (subtotal + 4 * tail)
        print("Cauchy residual", B.str(5), total.str(12), flush=True)
        assert total < a(cap)
        assert a(jets) + a(cap) < a(target)


def newton():
    # F4. Two simultaneous balls, centered at the trial.
    gy, gl = a("1.3e-25"), a("1.2e-18")
    vy = 225 * gy
    vl = a("1.5") * (150 * (L / Y) ** 8 * gy + 10 * gl)
    assert vl * D < a("1e-10") and vy < vl
    assert vy < a("2.93e-23") and vl < a("1.801e-17")
    assert a("1.007") * (a(11) / 9).sqrt() < a("1.12")
    assert 150 * (a("1.12") / Y) ** 2 < 62
    ky = P * DY * (eY / D + vy)
    kl = P * DL * (eL / D + vl)
    qy = a(".45") + a(".007") * ky * vy / gy
    ql = a(".72") + (a(".007") * (L / Y) ** 44 * ky * vy + a(".00007") * kl * vl) / gl
    assert qy + a("6.5e-26") / gy < a(".951")
    assert ql + a("1.5e-19") / gl < a(".920")
    print("Two balls", (qy + a("6.5e-26") / gy).str(12), (ql + a("1.5e-19") / gl).str(12))

    # Change on the high rows, omitting the constant pressure.
    z = HL / (2 * P)
    gamma = (1 / (2 * a(P)) + a(".0101")) / (1 - z) ** 2
    beta = a(3) / P + z / (1 - z)
    assert a("1.155") * (gamma + beta) < a(".013")
    assert a("1.155") * a("1.5").sqrt() < a("1.43")
    assert (1 + a(5).sqrt()) / 2 + z / (1 - z) + 2 * ((1 - z) ** -2 - 1) < a("1.63")
    assert a("1.43") * (a("1.013") * HL).exp() / (a("1.013") * D) < 1200
    assert (a("1.63") * HL).exp() / D < 100000
    E = P ** 5 * (a("1e-50") + vl * (1200 * (Y / L) ** 160 + 100000 * (Y / L) ** 300))
    print("Residual after the first 160 rows", E.str(12))
    assert E < a("2.4e-24")


def main():
    derivative_tail()
    large_powers()
    residual_tail()
    newton()
    columns(heights())
    print("The 160-row estimates passed.")


if __name__ == "__main__":
    main()
