"""Integer polynomial certificate for the weighted Jacobi product bound."""

from collections import defaultdict


class Poly(dict):
    def __init__(self, v):
        super().__init__({(0, 0, 0, 0): v} if isinstance(v, int) else v)

    def __add__(self, other):
        out = defaultdict(int, self)
        for p, c in Poly(other).items():
            out[p] += c
        return Poly(out)

    __radd__ = __add__

    def __neg__(self):
        return Poly({p: -c for p, c in self.items()})

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return other + -self

    def __mul__(self, other):
        out = defaultdict(int)
        for (x, y, z, w), d in Poly(other).items():
            for (i, j, k, l), c in self.items():
                out[(x + i, y + j, z + k, w + l)] += d * c
        return Poly(out)

    __rmul__ = __mul__

    def __pow__(self, n):
        if n == 0:
            return Poly(1)
        return self * (self ** (n - 1))


X, Y, T, S = [Poly({p: 1}) for p in ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))]


def polynomials(c0, k, h, factor=1):
    c = c0 + X
    a = 2 * c
    m = c + Y
    D = h * (1 + T)
    t = k + (k + 1) * T
    j = m * t
    B = factor * 8 * D**2 * m * c - 6 * D * (5 * D - 2 * t) * (m + c)
    C = 3 * (2 * D - t) * (3 * D - t)
    W = 8 * D**2 - C
    U = (
        (j + (a - 1) * D) ** 2
        * ((2 * m + 1) * D - j)
        * ((2 * m + 2 * a - 1) * D + j)
        * (2 * j + a * D)
    )
    V = (j + D) ** 2 * ((2 * m + a - 1) * D - j) * ((2 * m + a + 1) * D + j) * (2 * j + (a - 1) * D)
    Y1 = 2 * (a - 2) * (j - m * D) * D
    Y2 = (j + (a - 1) * D) * ((2 * m + 1) * D - j)
    return B, B * U - (m + c) * m * W * (U - V), B * Y2 - (m + c) * m * C * Y1


def ratio(m, s, j, c):
    a = 2 * c
    d = 2 * (s + j + c)
    P = (
        (j + a - 1)
        * (2 * m - j + 1)
        * (2 * s + j + a - 1)
        * (2 * m + 2 * s + j + 2 * a - 1)
        * (2 * d - 1)
        * (d + 1)
    )
    Q = (
        (j + 1)
        * (2 * m - j + a - 1)
        * (2 * s + j + 1)
        * (2 * m + 2 * s + j + a + 1)
        * (d - 1)
        * (2 * d + 1)
    )
    return P, Q


def local():
    m = X + Y + 2
    k = m + X
    c = m + T
    s = S
    x = k + s + c
    P, Q = ratio(m, s, k - 1, c)
    f = (c * x - (m + c) * (m + s + c)) * P + c * (x - 2) * Q
    A, B = ratio(m, s, k + 1, c)
    return f * B + c * (x + 2) * P * A


def check():
    if not __debug__:
        raise ValueError("Assertions must be enabled.")
    for p in (local(), *polynomials(13, 1, 1), *polynomials(8, 1, 1, 3)):
        assert min(p.values()) >= 0
        print("Positive coefficients", sum(v > 0 for v in p.values()))


if __name__ == "__main__":
    check()
