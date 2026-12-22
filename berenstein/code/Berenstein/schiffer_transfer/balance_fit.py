"""Enclose the radial zero, the surface pairs and the projected moment matrix."""

import math
import sys
from pathlib import Path

from flint import arb as A
from flint import arb_mat as Mat
from flint import ctx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "balanced"))
import fit
import gap

if not __debug__:
    raise RuntimeError("Enable assertions")
ctx.prec = 304


def radius(n):
    assert type(n) is int and 140 <= n <= 900 and ctx.prec >= 100
    prec = ctx.prec
    x = n + 2.5
    v = (n - 2) * 0.5
    phase = math.sqrt(x * x - v * v) - v * math.acos(v / x) - 3 * math.pi / 4
    a = A(x + (round(phase / math.pi) * math.pi - phase) / math.sqrt(1 - (v / x) ** 2))
    try:
        ctx.prec = prec + 2 * n
        nu = A(n - 2) / 2
        for _ in range(7):
            a = (a + a.bessel_j(nu) / a.bessel_j(nu + 1)).mid()
        e = A(2) ** (-prec + 8)
        assert (a - e).bessel_j(nu) * (a + e).bessel_j(nu) < 0
        R = a + A(0, e)
    finally:
        ctx.prec = prec
    R = R + 0
    assert n < R < n + 5
    star = (
        (A((n + 2) * (n + 6)) + A(n**4 + 4 * n**3 + 16 * n**2 + 96 * n + 144).sqrt()) / 2
    ).sqrt()
    d = R - star
    assert 0 < abs(d) < A("1.83")
    return R, d


def pairs(n, R, J):
    assert n < R < n + 5 and J > 0
    nu = A(n - 2) / 2
    inv = 1 / R
    turn = int((R - nu).ceil().unique_fmpz())
    assert nu + turn - 1 < R < nu + turn
    q = [A(-1), A(0), A(1)]
    err = A(0)
    for i in range(1, turn):
        z = (n - 2 + 2 * i) * inv * q[-1] - q[-2]
        err += z.rad()
        q.append(z.mid())
    ball = A(0, 200 * err)
    ratios = {}
    if 2 * J > turn:
        z = A(".5", ".5")
        # Enclose the true ratio by [0,1], then descend in the monotone region.
        for i in range(max(turn + ctx.prec + 200, 2 * J + ctx.prec), turn - 1, -1):
            denominator = (n - 2 + 2 * i) * inv - z
            assert denominator > 0
            z = 1 / denominator
            if i < 2 * J and i % 2 == 0:
                ratios[i] = z
    pairs = []
    for j in range(J):
        k = 2 * j
        if k < turn:
            a = q[k + 1] + (ball if k else 0)
            b = q[k] + (ball if k else 0)
        else:
            a, b = ratios[k], A(1)
        b += (1 - k) * inv * a
        norm = (a * a + b * b).sqrt()
        assert norm > 0
        pairs.append((a / norm, b / norm))
    return pairs


class Trial(fit.Fit):
    def __init__(self, n, K=140, Q=58, prec=304, base="1.10"):
        ctx.prec = prec
        ctx.cap = K
        self.n, self.K, self.Q, self.prec = n, K, Q, prec
        self.step = 2 - n % 2
        self.R, self.d = radius(n)
        self.b = gap.angular_b(n)
        self.pairs = pairs(n, self.R, K)
        cols, self.G, _, _ = fit.basis(n, K)
        self.idx = list(range(0, K, self.step))
        self.proj = [[cols[k][i] for k in self.idx] for i in self.idx]
        self.base = A(base)
        self.scales = [self.base**i for i in self.idx]
        self.grad = Mat([fit.row(n, self.R, self.pairs[i], i, Q) for i in self.idx])
