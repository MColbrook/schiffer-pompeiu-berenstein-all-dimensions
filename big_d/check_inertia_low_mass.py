"""Bounds on the first 17 angular indices in Supplement B3. Run with python-flint."""
from flint import arb, ctx
from math import factorial, isqrt

if not __debug__:
    raise RuntimeError("Enable assertions.")

ctx.prec = 128
Q = 10 ** 16


def up(x, y):
    return -((-x) // y)


def prod(x, y):
    return up(x * y, Q)


def root(x):
    return isqrt(x * Q) + 1


N = 48
inv = [
    10100,
    10100,
    10300,
    10100,
    10200,
    720,
    10100,
    10600,
    190,
    10100,
    11500,
    85,
    10100,
    13400,
    49,
    10100,
    17600,
]


def check_pairs():
    n = 32
    for i in range(n):
        d = arb(i * 2 + 1 - n, 1) * 1815 / (n * 1000)
        c = 3 + d - arb(1, 1) / 2000
        for l in range(n):
            u = arb(l * 2 + 1, 1) / (2000 * n)
            sm, s = 1, 0
            wm, w = arb(0), arb(0)
            ws = [0, 0, 0]
            gs = [0, 0]
            for k in range(34):
                gs.append((2 * k - c) * (s + u * w))
                sp, wp = s - sm, -ws[-3] + gs[-2] + gs[-1]
                ws.append(wp)
                if k % 2 == 0:
                    j = k // 2
                    t = (1 + (2 * k - 1 - c) * u) / 2 * (sm + u * wm) - (s + u * w)
                    assert abs(sm + u * wm) * 5 < 6 and abs(t) * 100 < 101
                    if j == 2:
                        val = abs((1 - c * u) * (1 - d * u / 2) + 2 * t)
                    elif j % 3 == 2:
                        val = abs(wm * (1 - c * u) / 2 + t * d * j)
                    else:
                        val = abs(sm + u * wm)
                    assert val * inv[j] > 10000, (j, val)
                sm, s = s, sp
                wm, w = w, wp
    print("1024 radial boxes passed.")


# All following estimates are integers scaled by Q. A vector has indices 0,...,47.
edge = [up(101 * root(up(Q * (j + 1), 500)), 100) for j in range(N)]
diag = [up(404 * j * Q, 500000) for j in range(N)]


def Z(v):
    return [
        up(
            diag[i] * v[i]
            + (edge[i - 1] * v[i - 1] if i else 0)
            + (edge[i] * v[i + 1] if i + 1 < N else 0),
            Q,
        )
        for i in range(N)
    ]


def S(j, v, sub):
    ans = (
        prod(edge[j], edge[j])
        + (prod(edge[j - 1], edge[j - 1]) if j else 0)
        + prod(diag[j], diag[j])
    )
    ans = 250 * ans
    if sub:
        center = (2 * j + 1) * (Q // 2)
        low = (2 * j + 1) * Q * 498 * 500 // (2 * (500 + 2 * j) ** 2)
        ans = max(ans - center, center - low)
    tmp = prod(ans, v[j])
    # Off diagonal of 250 Z^2. The diagonal is already in tmp.
    tmp += 250 * sum(
        [
            prod(prod(edge[j], diag[j] + diag[j + 1]), v[j + 1]),
            prod(prod(edge[j], edge[j + 1]), v[j + 2]),
            prod(prod(edge[j - 1], diag[j] + diag[j - 1]), v[j - 1]) if j else 0,
            prod(prod(edge[j - 1], edge[j - 2]), v[j - 2]) if j >= 2 else 0,
        ]
    )
    return tmp


def V(v):
    res = [0] * 17
    r = v[:17]
    w = v
    a = [202, 4220, 368, 2160]
    for k in range(1, 31):
        w = Z(w)
        for j in range(17):
            if k <= 4:
                res[j] += up(a[k - 1] * w[j], 1000)
            r[j] = max(r[j], up(w[j] * 100 ** k, 111 ** k))
    return [res[j] + up(47 * r[j], 100) for j in range(17)]


def H(v, k):
    t = V(v)
    return [up((t[j] + up(v[j], 2) + S(j, v, False)) * 1815, 500000) for j in range(17)] + [
        up(Q * 1155 ** k, 1000 ** k)
    ] * (N - 17)


def run():
    check_pairs()
    v = [Q] * N
    for turn in range(50):
        w = v
        tail = [
            up(12 * Q * 1155 ** 17 * 18000, 10 * 1000 ** 17 * factorial(17) * (18000 - 1155))
        ] * 17
        for k in range(1, 17):
            w = H(w, k)
            if k >= 2:
                for j in range(17):
                    tail[j] += up(12 * w[j], 10 * factorial(k))
        t = V(v)
        for j in range(17):
            base = t[j] + S(j, v, True) + (j * v[j] if j % 3 != 2 else 0)
            vfac = up(101 * base, 100)
            if j == 2:
                tot = vfac + up(tail[j] * 500000, 1815)
            elif j % 3 == 2:
                tot = up(vfac * 1815, 1000) + 500 * tail[j]
            else:
                tot = up(vfac * 1815, 500000) + tail[j]
            # The residual allowance in B3 is 5e-8.
            v[j] = min(v[j], up(tot * inv[j], 10000) + Q // 20000000)
    print("Upper bounds in billionths:", [up(x * 10 ** 9, Q) for x in v[:17]])
    assert sum(x * x for x in v[:8]) * 10 ** 12 < (2 * Q) ** 2
    assert sum(x * x for x in v[:17]) * 100 < (2 * Q) ** 2


if __name__ == "__main__":
    run()
