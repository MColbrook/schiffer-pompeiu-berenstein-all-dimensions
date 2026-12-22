"""Exact identities for the first pressure coefficient. Run with SymPy."""

from sympy import QQ
from sympy.polys.fields import field
from pressure import first

if not __debug__:
    raise RuntimeError("Use assertions")

K, c, b, D = field("c,b,D", QQ)
o = c**0
h = o / 2
H = 2 * c * c - 1
G = 2 * H * H - 1
w = 1 - 1 / (4 * c * c)
gamma = w * (1 + b * b * w / 4) / 4
beta = b * w / 2
X = {1: o, 0: beta, -1: gamma}


def add(*args):
    u = {}
    for v in args:
        for k, x in v.items():
            u[k] = u.get(k, 0) + x
    return u


def scale(u, y):
    return {k: y * x for k, x in u.items()}


def mul(u, v):
    return add(*({i + j: x * y} for i, x in u.items() for j, y in v.items()))


def dc(u):
    return {k: x.diff(c) for k, x in u.items()}


def dz(u):
    return {k: k * x for k, x in u.items()}


F = scale(mul(X, X), h)
f = F[0]
Q = {}
gradient = mul(X, {i: (h - i * c) * x for i, x in X.items()})


def pressure(d):
    height = add(
        {0: -h},
        scale(X, -b),
        scale(F, 13 * h - 4 * b * b - 5 * h * d / 2),
        scale(mul(X, F), -2 * b * d),
        scale(mul(F, F), 19 * h * d / 2),
    )
    rows = [gradient, {}, height, {}]
    for k in (-2, -1, 1, 2):
        s = 1 if k > 0 else -1
        m = 2 * abs(k)
        ell = 1 / (2 * k * c * (H if m == 4 else 1))
        t = h - ell * (G if m == 4 else H)
        Q[k] = t * F[k]
        # The average of the endpoints of the displacement term.
        z = k * F[k] * f.diff(c) * h * d
        rows[3] = add(rows[3], {k: z})
        rows[2] = add(rows[2], {k: -t * z})
        for bit in (0, 1):
            # Transfer coordinates and their first variations at fixed C+y.
            prev, cur = (o, c - s * h) if bit == 0 else (0, s * o)
            u, v = 0, -h * (1 - bit)
            x, y = 0, -h * (1 - bit) * cur
            for j in range(1, m):
                u, v = v, 2 * c * v - u - (1 + s * j) * cur
                x, y = y, 2 * c * y - x - c * cur
                prev, cur = cur, 2 * c * cur - prev
            a = -ell * F[k] * v
            b0 = -ell * F[k] * y
            rows[bit] = add(rows[bit], {k: b0})
            rows[bit + 1] = add(
                rows[bit + 1], {k: a + b0 * (D + d + d * f / 2)}, mul({k: d * b0 / 2}, F)
            )
    bracket = add(mul(dc(Q), dz(F)), scale(mul(dz(Q), dc(F)), -1))
    rows[2] = add(rows[2], scale(bracket, h * d))
    return rows


def check():
    coeff = first(c, b, D)[:4]
    # Both expressions are affine in d.
    for d in (0, 1):
        for m, A in enumerate(pressure(d)):
            assert set(A).issubset(set(range(-4, 5)))
            for k in range(-4, 5):
                u, v = coeff[m][k]
                assert (u + d * v) * gamma ** max(-k, 0) == A.get(k, 0), (m, k, d)
    for s in (1, -1):
        V, J = coeff[1:3]
        assert V[3 * s][1] == s * b * (4 * c * c - 1) * (6 * c**3 - 3 * s * c * c - 3 * c + s) / (
            32 * c * c * H
        )
        assert J[3 * s][1] == b * (4 * c * c - 1) ** 2 * (4 * c * c - 3) * (10 * c * c - 3) / (
            128 * c**4 * H**2
        )
        assert V[4 * s][1] == s * (8 * c**3 - 4 * s * c * c - 4 * c + s) / (16 * H)
        assert J[4 * s][1] == (5 * c * c - h) / (8 * c * c) + G / (4 * H**2)
        for k in (3 * s, 4 * s):
            assert coeff[0][k] == [0, 0] and coeff[3][k] == [0, 0]
            assert V[k][0] == 0 and J[k][0] == 0
    print("First coefficient and third and fourth shift identities verified")


if __name__ == "__main__":
    check()
