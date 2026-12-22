"""Rational interpolation of the first four centered heights."""

from math import comb, factorial
from flint import fmpq as Q, fmpq_poly as Poly

M = 5
MAX_ROW = 14
DEG = MAX_ROW + 2 * M
MAX_POWER = DEG // 2 + M
X = Poly([0, 1])
one = Poly([1])
zero = Poly()


def product(a, b, k):
    return [
        sum((a[i] * b[j - i] for i in range(j + 1)), zero).truncate(DEG + 1) for j in range(k + 1)
    ]


def surface(h, b, C, k):
    # B^2 = 1 + 4(1+b*x-x^2) H'^2 eps^2 / (2+eps(C+H))^2
    reciprocal = [one / 2]
    for j in range(1, k + 1):
        block = sum(((C[i] + h[i]) * reciprocal[j - 1 - i] for i in range(j)), zero)
        reciprocal.append((-block / 2).truncate(DEG + 1))
    slope = product([u.derivative() for u in h[: k + 1]], reciprocal, k)
    square = product(slope, slope, k)
    geom = 4 * (one + b * X - X**2)
    B = [one]
    for j in range(1, k + 1):
        previous = sum((B[i] * B[j - i] for i in range(1, j)), zero)
        source = geom * square[j - 2] if j >= 2 else zero
        B.append(((source - previous) / 2).truncate(DEG + 1))
    return B


def radical_square_root(f):
    g = [Q(1 if f[0] == 1 else 2)]
    for i in range(1, M + 1):
        g.append((f[i] - sum(g[l] * g[i - l] for l in range(1, i))) / (2 * g[0]))
    return Poly(g)


rstar = radical_square_root(
    2 * (1 + X) * (1 + 3 * X) + 2 * radical_square_root(Poly([1, 2, 4, 12, 9]))
)


def precompute(C, b):
    # Here the univariate variable is epsilon.
    Z = [Q(1)]
    for i in range(1, M + 1):
        Z.append(-sum(C[j] * Z[i - 1 - j] for j in range(i)) / 2)
    two_over = Poly(Z)
    invR = (X * two_over / 2).truncate(M + 1)
    data = {0: zero, 1: one}
    for i in range(1, 2 * MAX_ROW + 1):
        data[i + 1] = ((one + (i - 1) * X) * two_over * data[i] - data[i - 1]).truncate(M + 1)
    for i in range(0, -MAX_POWER - 1, -1):
        data[i - 1] = ((one + (i - 1) * X) * two_over * data[i] - data[i + 1]).truncate(M + 1)
    # Coefficients in y from (R+y) V_i'=(R+y) V_(i-1)+(1-i)V_i.
    jets = [data]
    for m in range(MAX_POWER):
        prev = jets[-1]
        new = {}
        for i in prev:
            if i - 1 not in prev:
                continue
            old = jets[-2][i - 1] if m else zero
            new[i] = ((prev[i - 1] + invR * (old + (1 - i - m) * prev[i])) / (m + 1)).truncate(
                M + 1
            )
        jets.append(new)
    ang = []
    for j in range(MAX_ROW + 1):
        moments = [one]
        for l in range(1, 2 * M + 1):
            inv = Poly([(-2 * j - l + 1) ** i for i in range(M + 1)])
            v = b * (l + j - 1) * moments[l - 1] + ((l - 1) * moments[l - 2] if l >= 2 else zero)
            moments.append((X * v * inv).truncate(M + 1))
        ang.append([comb(j + l, j) * v for l, v in enumerate(moments)])
    # Store nonzero coefficients of each projected functional,
    # sorted by epsilon order. Power m contributes at degree l only
    # if at least m-floor(l/2) factors came from positive epsilon orders.
    table = [[] for _ in range(M + 1)]
    for j in range(MAX_ROW + 1):
        for l in range(j, j + 2 * M + 1):
            for m in range(l // 2 + M + 1):
                p = ang[j][l - j] * jets[m][2 * j]
                for k in range((l - j + 1) // 2, M - max(0, m - l // 2) + 1):
                    if p[k]:
                        table[k].append((j, l, m, p[k]))
    return table


def solve(C, b):
    d = C - Q(5, 2)
    C = [C] + [rstar[i] for i in range(2, M + 1)]
    s = d / 2
    expo = Poly(
        [s ** (j // 2) / factorial(j // 2) if j % 2 == 0 else 0 for j in range(MAX_ROW + 1)]
    )
    h = [s * X**2] + [zero] * M
    table = precompute(C, b)

    def residual(k):
        terms = [surface(h, b, C, k)]
        for i in range(MAX_POWER):
            terms.append(product(terms[-1], h, k))
        y = [Q(0)] * (MAX_ROW + 1)
        for step in range(k + 1):
            for j, l, m, w in table[step]:
                c = terms[m][k - step][l]
                if c:
                    y[j] += w * c
        return (Poly(y) * expo).truncate(MAX_ROW + 1)

    def resonant(p):
        return Poly([p[i] if i % 3 == 2 else 0 for i in range(MAX_ROW + 1)])

    assert residual(0) == zero
    h[1] = Poly(
        [-s, -2 * b * s, d * (Q(13, 4) - 2 * b * b - Q(5, 8) * d), -4 * b * s * s, Q(19, 4) * s * s]
    )
    assert residual(1) == zero
    for k in range(2, M + 1):
        w = residual(k)
        if k > 2:
            h[k - 1] += Poly(
                [
                    -3 * w[j] / (2 * (2 * j - 1) * (j - 2) + (j + 1) * d) if j % 3 == 2 else 0
                    for j in range(3 * k)
                ]
            )
            if k == M:
                break
            w = residual(k)
        assert resonant(w) == zero
        h[k] = Poly([w[j] * [1, -1, 0][j % 3] for j in range(min(MAX_ROW + 1, 3 * k + 2))])
        assert residual(k) == zero
    assert h[2][0] == d * (Q(3, 8) * d - Q(11, 4) + 2 * b * b)
    assert h[2][1] == d * b * (Q(17, 4) * d - Q(9, 2) + 4 * b * b)
    assert h[2][2] == d * (
        Q(17, 16) * d * d - Q(529, 32) * d + Q(41, 8) + (16 * d - Q(5, 2)) * b * b + 8 * b**4
    )
    return h[1:M]


def interpolate(ys, start=0):
    f = zero
    for j, y in enumerate(ys, start):
        p = one
        for m in range(start, start + len(ys)):
            if m != j:
                p *= (X - m) / (j - m)
        f += p * y
    return f


def denom(k):
    p = one
    for a in range(1, k + 1):
        j = 3 * a + 2
        p *= (1 + X * Q(j + 1, 2 * (2 * j - 1) * (j - 2))) ** (k - max(2, a) + 1)
    return p


def bounds():
    if not __debug__:
        raise RuntimeError("Assertions required")
    rad = Q(1815, 1000)
    n = denom(M - 1).degree() + M - 1 + MAX_ROW // 2
    m = 2 * M
    rows = [[solve(Q(5, 2) + d, Q(b)) for b in range(m + 1)] for d in range(1, n + 2)]
    result = []
    for k in range(1, M):
        D = denom(k)
        bottom = D(-rad)
        assert bottom > 0
        caps = []
        for j in range(3 * k + 3):
            B = [interpolate([v[k - 1][j] for v in row]) * D(d) for d, row in enumerate(rows, 1)]
            mass = Q(0)
            for i in range(m + 1):
                pol = interpolate([v[i] for v in B], 1)
                assert pol.degree() <= D.degree() + k + j // 2
                if i > 2 * k:
                    assert not pol
                G = D.gcd(pol)
                p = pol // G
                Q0 = D // G
                mass += (
                    sum(abs(c) * rad**l for l, c in enumerate(p.coeffs()))
                    * Q(53, 100) ** i
                    / abs(Q0(-rad))
                )
            caps.append(int(mass.ceil()))
        result.append(caps)
    return result


if __name__ == "__main__":
    print(bounds())
