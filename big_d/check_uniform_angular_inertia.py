"""Integer and rational estimates for the inertia count in Supplement B2.

Run python big_d/check_current_selection.py to check both reciprocal-radius bins.
"""
import numba as nb
from fractions import Fraction as F
from math import isqrt
import numpy as np

Q = 10 ** 6


def divup(a, b):
    return -((-a) // b)


def mul(a, b):
    x = a[0] * b[0]
    y = a[0] * b[1]
    z = a[1] * b[0]
    t = a[1] * b[1]
    return np.minimum(np.minimum(x, y), np.minimum(z, t)) // Q, divup(
        np.maximum(np.maximum(x, y), np.maximum(z, t)), Q
    )


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def neg(a):
    return -a[1], -a[0]


def g(x):
    return np.maximum(0, Q // 4 - divup(Q ** 3, 16 * x * x))


def gu(x):
    return np.maximum(0, Q // 4 - Q ** 3 // (16 * x * x))


def coeff(x):
    # Use the upper bound x on c_j for the squared edge and Jacobi diagonal.
    y = np.maximum(Q // 2, divup(10052 * x, 10000) + 500)
    gl = 250000 - (Q ** 3 // 1000 * 991) // (16 * y * y)
    return divup(100 * gl, 99), divup(101 * (Q - (Q ** 3 // 1000 * 996) // (4 * y * y)), 1000)


def offdiag(x):
    gl, b = coeff(x + 4000)
    root = np.array([isqrt(int(t)) for t in (gl * Q).ravel()], dtype=np.int64).reshape(gl.shape)
    assert np.all((root + 1) ** 2 > gl * Q)
    return divup(divup((root + 1) * b, Q) * 1815, 1000), divup(gl * 1815, 2000)


def danger(x1, x2, db=181500, step=5000):
    # c interval, signed d interval, x=abs(A), then reciprocal chart for large x
    c = x1[:, None, None], x2[:, None, None]
    near = (c[0] - 4000, c[1] + 4000)
    delta = np.arange(-1815000, 1815000, db, dtype=np.int64)[None, :, None]
    d = (delta, delta + db)
    h = mul(d, (200000 - gu(c[1]), 200000 - g(c[0])))
    hh = mul(d, (200000 - gu(near[1]), 200000 - g(near[0])))
    k = (Q - divup(near[1] ** 2, Q), Q - near[0] ** 2 // Q)
    b1, b2 = offdiag(c[1])
    t = np.where(c[0] < 880000, 270000, 390000)
    tn = np.where(c[1] + 4000 < 880000, 270000, 390000)
    a = np.arange(65000, 500000, step, dtype=np.int64)
    z = np.arange(0, 2000000, step * 4, dtype=np.int64)
    y0 = (
        np.r_[a, np.full_like(z, Q)][None, None, :],
        np.r_[a + step, np.full_like(z, Q)][None, None, :],
    )
    v0 = (
        np.r_[np.full_like(a, Q), z][None, None, :],
        np.r_[np.full_like(a, Q), z + step * 4][None, None, :],
    )
    y0 = add(y0, mul(v0, h))
    cost = 0
    for sign in (-1, 1):
        y, v = y0, v0
        for l in range(1, 5):
            # M if sign=1 and M inverse if sign=-1
            y, v = add(mul(near, y), neg(v) if sign > 0 else v), add(
                mul(near, v), mul(k, y if sign > 0 else neg(y))
            )
            if l % 2:
                continue
            A = add(y, neg(mul(hh, v)))
            # R is a lower bound on |A|, B bounds the same-sign denominator.
            R = np.maximum(A[0], -A[1])
            B = np.maximum(0, np.where(A[0] > 0, v[1], -v[0]))
            assert np.all(B <= 20000000)
            x = Q * R - 65000 * B
            f = np.where(x <= 0, Q, np.minimum(Q, divup(tn * Q * B, np.maximum(1, x))))
            cost = cost + divup((b1 if l == 2 else b2) * f, Q)
    lhs = np.minimum(t, np.r_[a - 65000, np.full_like(z, 400000)])
    bad = cost >= lhs
    return np.max(np.where(bad, np.r_[a + step, np.full_like(z, 999999)], 65000), axis=(1, 2))


def getbounds():
    c = np.arange(496000, 1008000, 1000, dtype=np.int64)
    w = []
    for i in range(0, len(c), 50):
        s = c[i : i + 50]
        w.extend(danger(s, s + 1000))
    return c, np.array(w)


def scalar_checks():
    # All decimals in rational comparisons below are parsed as strings.
    def f(x):
        return F(str(x))

    def v(z):
        B, d = f(0.202), f(1.815)
        return (
            d
            * (
                F(1, 2)
                + B * z
                + (3 + 2 * B * B + 5 * d / 8) * z ** 2
                + B * d * z ** 3
                + 19 * d * z ** 4 / 16
            )
            / 500
        )

    assert f(1.155) - f(1.815) * f(1.11) ** 2 / 2 - v(f(1.11)) < f(0.0017)
    # Columnwise bounds on G - H and errors in the quadratic diagonal
    grid = list(range(496000, 1900000, 1000))
    pure = []
    pot = []
    diag = []
    cor = []
    for low in grid:
        top = low + 1000
        # Extract native Python ints before using unbounded rational operations
        s, b = map(int, coeff(top))
        grad = int(g(low))
        diag.append(f(1.815) * (F(s - grad, Q) + F(b, Q) ** 2 / 2))
        b1, b2 = (int(x[0]) for x in offdiag(np.array([top], dtype=np.int64)))
        pure.append(
            f(1.815) * max(f(0.20) - F(grad, Q), F(s, Q) + F(b, Q) ** 2 / 2 - f(0.20))
            + F(2 * (b1 + b2), Q)
        )
        pot.append(max(1 - F(low * low - 1000 * low, Q * Q), F(top * top, Q * Q) - 1))
        sw, bw = map(int, coeff(top + 6000))
        z = min(f(1.11), F(2 * (1 + isqrt(sw * Q)) + bw, Q))
        cor.append(f(0.0017) + v(z))

    def apply(x):
        return [
            a * max(x[max(0, i - 4) : i + 5]) + f(0.037) * max(x[max(0, i - 60) : i + 61])
            for i, a in enumerate(pure)
        ]

    # Up to nine H factors reach at most 1.36 + 9 * .06.
    one = [F(1)] * len(grid)
    two = apply(apply(one))
    four = apply(apply(two))
    inv = [
        min(f(1.75), 1 + f(1.75) * (k * e / 2 + k * k * g4 / 24 + f(0.003)))
        for e, g4, k in zip(two, four, pot)
    ]
    three = apply(apply(apply(inv)))
    five = apply(apply(three))

    def err(i):
        k = pot[i]
        return diag[i] + cor[i] + f(0.012) + k * three[i] / 3 + k * k * five[i] / 30 + f(0.0001)

    for end, bound in [(1012000, 0.065), (1360000, 0.21)]:
        m = max(err(i) for i, lo in enumerate(grid) if lo < end)
        print("Column error through", end, "<", divup(m * Q, 1), "millionths")
        assert m < f(bound)


R = 10 ** 8


@nb.njit
def transfer(x, y, A, s, out):
    # s=1 advances one step and s=-1 reverses it.
    u = (A * x) // Q - s * y
    v = s * (x - (A * u) // Q)
    n = abs(u) + abs(v)
    assert R // 4 <= n <= 6 * R
    a = u * R // n
    b = v * R // n
    # outward sign out=-1 at the lower endpoint, +1 at the upper
    return a + out * (40 if b >= 0 else -40), b - out * (40 if a >= 0 else -40)


@nb.njit
def overlap(u0, u1, c0, c1, d0, d1, w, L):
    points = np.empty(4 * L + 2, np.int64)
    total = 0
    p = 0
    for i in range(-L, L + 1):
        x0 = c0 + 2 * i * (u0 if i > 0 else u1)
        x1 = c1 + 2 * i * (u1 if i > 0 else u0)
        if x1 < 496000 or x0 >= 1008000:
            continue
        wj = 0
        for j in range(max(0, (x0 - 496000) // 1000), min(len(w), (x1 - 496000) // 1000 + 1)):
            wj = max(wj, w[j])
        ah = 200000 - max(0, Q // 4 - ((Q ** 3 + 16 * x0 * x0 - 1) // (16 * x0 * x0)))
        al = 200000 - max(0, Q // 4 - (Q ** 3 // (16 * x1 * x1)))
        lo = min(d0 * al, d0 * ah, d1 * al, d1 * ah) // Q - wj
        hi = max(d0 * al, d0 * ah, d1 * al, d1 * ah) // Q + wj + 1
        a, b = lo * (R // Q), R
        f, g = hi * (R // Q), R
        full = False
        s = -1 if i > 0 else 1
        for step in range(2 * abs(i)):
            k = 2 * i + step * s + (0 if s == 1 else -1)
            A = c0 + k * (u0 if k >= 0 else u1)
            B = c1 + k * (u1 if k >= 0 else u0)
            a, b = transfer(a, b, A if s == 1 else B, s, -1)
            f, g = transfer(f, g, B if s == 1 else A, s, 1)
            if b * f - a * g <= 0:
                full = True
                break
        if full:
            total += 1
            continue
        if b < 0 or (b == 0 and a > 0):
            a, b = -a, -b
        if g < 0 or (g == 0 and f > 0):
            f, g = -f, -g
        if a * g >= b * f:
            total += 1
        # order diamond slope coordinates modulo pi, rounding to favor overlaps
        points[p] = 2 * ((a * Q) // (abs(a) + b))
        points[p + 1] = 2 * ((f * Q) // (abs(f) + g)) + 1
        p += 2
    ans = total
    for mark in np.sort(points[:p]):
        total += 1 - 2 * (mark % 2)
        ans = max(ans, total)
    return ans


@nb.njit
def count(u0, u1, d0, d1, w, L, step):
    pad = (u1 + step - 1) // step
    start = 496000 - 2 * L * u1
    arr = np.zeros(((1008000 + 2 * L * u1 - start) // step) + 1, np.int64)
    for j in range(len(arr)):
        c0 = start + j * step
        arr[j] = overlap(u0, u1, c0, c0 + step, d0, d1, w, L)
    mt = 0
    for j in range(-pad, len(arr) + pad):
        mt += np.max(arr[max(j - pad, 0) : min(j + pad + 1, len(arr))]) * step
    return mt
