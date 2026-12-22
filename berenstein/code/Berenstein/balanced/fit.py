"""Real balanced trial by a short Newton fit and one rigorous positive tail bound."""

from math import ceil, sqrt
import time
import numpy as np
from flint import arb as A, arb_poly as Pol, arb_series as Series, arb_mat as Mat, ctx
import gap

if not __debug__:
    raise RuntimeError("Assertions are required")

SBASE = "1.45"
PBASE = "1.46"


def refine(n):
    # Miller in the angular norm only through the oscillatory descent.
    rad, _, Rf, _, _ = gap.radial(n)
    p = A(n) / 2
    nu = p - 1
    X = rad.mid()
    assert X.is_exact() and n < X < n + 5
    i = ceil(float(X - nu))
    while nu + i < X:
        i += 1
    while nu + i - 1 >= X:
        i -= 1
    assert nu + i - 1 < X <= nu + i
    top = i + 2400 + (n + 5) // 25 + 1
    r = A(0)
    a = 2 / X
    for k in range(top, i - 1, -1):
        r = 1 / ((nu + k) * a - r)
    assert r > 0 and r < 1 and r.rad() < A("1e-69")
    u, v = A(1), r.mid()
    err = r.rad() + A("1e-120")
    for k in range(i - 1, -1, -1):
        z = (nu + k) * a * u - v
        err += z.rad()
        u, v = z.mid(), u
    ball = A(0, 850 * err)
    ratio = (v + ball) / (u + ball)
    assert abs(ratio) < A("1e-18") and ratio.rad() < A("1e-68")
    aa, bb = [A(1)], [ratio]
    m = p - 2
    for k in range(4):
        aa.append(((m - k) * aa[k] - X * bb[k] - (bb[k - 1] if k else 0)) / (X * (k + 1)))
        bb.append((X * aa[k] + (aa[k - 1] if k else 0) - (m + 1 + k) * bb[k]) / (X * (k + 1)))
    a, b = Pol(aa), Pol(bb)
    t = -ratio.mid()
    t = (t - b(t) / a(t)).mid()
    e = A("1e-65")
    assert abs(t) + e < A("1e-18")
    assert b(t - e) < -A("1e-84") and b(t + e) > A("1e-84")
    R = X + t + A(0, e)
    assert n < R < n + 5
    Rstar = (
        (A((n + 2) * (n + 6)) + A(n**4 + 4 * n**3 + 16 * n**2 + 96 * n + 144).sqrt()) / 2
    ).sqrt()
    return R, R - Rstar, Rf


def normalized(n, R, K):
    # Raw q_{-1},q_0,q_1. Midpoints with a backward residual.
    p = A(n) / 2
    assert p - 1 + 2 * K < A(".92") * R
    q = [A(-1), A(0), A(1)]
    err = A(0)
    for k in range(1, 2 * K):
        z = 2 * (p - 1 + k) / R * q[-1] - q[-2]
        err += z.rad()
        q.append(z.mid())
    ball = A(0, 6 * err)
    answers = []
    for i in range(K):
        a = q[2 * i + 1] + (ball if i else 0)
        b = q[2 * i] + (ball if i else 0) + (1 - 2 * i) * a / R
        r = (a * a + b * b).sqrt()
        assert r > 0
        answers.append((a / r, b / r))
    return answers


def basis(n, K):
    l = n // 2
    h = n - l
    t = (A(h) / l).sqrt()
    b = gap.angular_b(n)
    up = []
    center = []
    down = [A(0)]
    for i in range(K):
        a = n + 4 * i
        up.append(t * (n * (h + 2 * i) * (n + 2 * i - 2)) / (h * a * (a - 2)))
        down.append(t * (2 * (i + 1) * n * (l + 2 * i)) / (h * a * (a + 2)))
        center.append(b * (4 * i * (n + 2 * i - 2)) / (a * (a - 4)))
    # express x^k in the pole basis, and the G_j as polynomials
    cols = [[A(1)] + [A(0)] * (K - 1)]
    G = [Pol([1])]
    x = Pol([0, 1])
    for k in range(K - 1):
        col = cols[-1]
        nxt = [A(0)] * K
        for j in range(k + 1):
            a = col[j]
            if j:
                nxt[j - 1] += down[j] * a
            nxt[j] += center[j] * a
            nxt[j + 1] += up[j] * a
        cols.append(nxt)
        G.append(((x - center[k]) * G[k] - (down[k] * G[k - 1] if k else 0)) * (1 / up[k]))
    return cols, G, up, down


def row(n, R, pair, j, Q):
    f = list(pair)
    eig = 2 * j * (n - 2 + 2 * j)
    r = 1 / R
    for k in range(Q - 1):
        z = (n - 1 - 2 * k) * r * (k + 1) * f[-1] + ((k * (n - k) + eig - n + 1) * r * r - 1) * f[
            -2
        ]
        if k >= 1:
            z -= 2 * r * f[-3]
        if k >= 2:
            z -= r * r * f[-4]
        f.append(z / ((k + 1) * (k + 2)))
    return f


class Fit:
    def __init__(self, n, *, K=122, Q=52, prec=296, refiner=refine):
        ctx.prec = prec
        ctx.cap = K
        assert prec >= 272 and 3 < K <= 240 and 2 <= Q <= 80
        self.n, self.K, self.Q, self.prec = n, K, Q, prec
        s = self.step = 2 - n % 2
        self.R, self.d, self.Rf = refiner(n)
        assert 0 < abs(self.d) < A("1.815")
        self.b = gap.angular_b(n)
        self.pairs = normalized(n, self.R, K)
        cols, self.G, up, dn = basis(n, K)
        self.idx = list(range(0, K, s))
        self.proj = [[cols[k][i] for k in self.idx] for i in self.idx]
        self.scales = [A(SBASE) ** i for i in self.idx]
        self.grad = Mat([row(n, self.R, self.pairs[i], i, Q) for i in self.idx])
        self.ratios = [1.45 * sqrt(float(up[i] / dn[i + 1])) for i in range(K - 1)]
        self.h = self.predict()

    def predict(self):
        d = self.d
        b = self.b
        e = A(2) / self.n
        h = gap.seed(self.n, d)
        h[2] += d * e * (A("3.25") - 2 * b * b - A(".625") * d)
        h += [-b * d * d * e, A(19) / 16 * d * d * e]
        return Pol([x.mid() for x in h])

    def evaluate(self, h, window=None):
        # Only degrees < K and orders through Q, with interval entries.
        if window is None:
            r, l, q, grad = len(self.idx), len(self.idx), self.Q, self.grad
        else:
            r, l, q, grad = window
        ctx.cap = l * self.step
        p = Series(h.coeffs())
        dp = Series(h.derivative().coeffs())
        x = Series([0, 1])
        B = (1 + 4 * (1 + self.b * x - x * x) * (dp / (self.R + p)) ** 2).sqrt()
        table = []
        v = B
        for k in range(q + 1):
            assert v.prec == ctx.cap
            table.append([v[j] for j in self.idx[:l]])
            if k < q:
                v = v * p
        f = grad * Mat(table)
        return [
            sum(x * y for x, y in zip(row[i:], self.proj[i][i:l])) * self.scales[i]
            for i, row in enumerate(f.tolist()[:r])
        ]

    def tail(self, h, base=SBASE, disk=PBASE):
        # A single common power majorant handles all uncomputed angular rows.
        ctx.cap = self.K
        H = [abs(a).upper() for a in h.coeffs()]
        P = Pol(H)
        x = Series([0, 1])
        z = Series(H)
        hp = Series(P.derivative().coeffs())
        B = gap.parts(x, z, hp, self.R, self.n, self.b, True)[0]
        L = A(disk)
        assert A(base) >= 1 and L < A("1.67")
        assert A(base) * ((A(self.n - self.n // 2) / (self.n // 2)).sqrt()) < L
        A0, A1 = P(L), P.derivative()(L)
        assert A0 < A("2.75") and A1 < 10
        large = gap.parts(L, A0, A1, self.R, self.n, self.b, True)[0]
        S = gap.radial_bound()
        mass = large * Pol(S)(A0)
        v = Series([S[self.Q]])
        for k in range(self.Q - 1, -1, -1):
            v = v * z + S[k]
        v = v * B
        assert v.prec == self.K
        kept = Pol([v[j] for j in range(self.K)])(L)
        return (mass - kept + A("1e-55") * (A0 / A("2.75")) ** 2).upper()

    def jacobian(self, M):
        # This binary64 preconditioner is not a proof input.
        n = self.n
        s = self.step
        ctx.prec = 80
        ctx.cap = 45
        p = Series(self.h.coeffs())
        hp = Series(self.h.derivative().coeffs())
        parts = gap.parts(Series([0, 1]), p, hp, self.R, n, self.b, False)
        U = np.zeros((25, 44 // s + 1))
        V = np.zeros_like(U)
        for k, (a, j) in enumerate(gap.polynomials(p, parts, 24)):
            for l in range(U.shape[1]):
                U[k, l] = float(a[s * l].mid())
                if l + 1 < U.shape[1]:
                    V[k, l] = float(j[s * l + s - 1].mid())
        ctx.prec = self.prec
        g1 = np.array([float(a) for a, b in self.pairs[:M]])
        g0 = np.array(
            [float(b) - (1 - 2 * i) / self.Rf * float(a) for i, (a, b) in enumerate(self.pairs[:M])]
        )
        band, _ = gap.synthesis(n, s, self.Rf, g0, g1, U, V)
        N = len(band)
        w = band.shape[1] // 2
        L = np.zeros((N, N))
        ratios = self.ratios[: M - 1]
        for i in range(N):
            L[i, i] = band[i, w] * 4
            p = 1.0
            for j in range(i + 1, min(i + w + 1, N)):
                for l in range(s * (j - 1), s * j):
                    p *= ratios[l]
                L[i, j] = band[i, w + j - i] * 4 / p
                L[j, i] = band[j, w + i - j] * 4 * p
        ctx.cap = self.K
        return L

    def update(self, r, L):
        rhs = np.array([float(z.mid()) for z in r[: len(L)]])
        a = np.linalg.solve(L, rhs)
        if not np.isfinite(a).all():
            raise ArithmeticError("Unusable trial update")
        u = Pol([])
        for i, t in enumerate(a):
            u += self.G[self.idx[i]] * (A(float(t)) / self.scales[i])
        p = self.h - u
        self.h = Pol([z.mid() for z in p.coeffs()])

    def certify(self, h):
        ctx.prec = self.prec
        assert h.degree() < self.K
        if self.step == 2:
            assert all(c == 0 for c in h.coeffs()[1::2])
        assert abs(h(A(1)) - h(A(0))) > A(".35") * abs(self.d)
        r = self.evaluate(h)
        self.moments = r
        self.tail_cost = (self.tail(h) / (self.d**2)).upper()
        self.rows_cost = (sum(abs(t) for t in r) / (self.d**2)).upper()
        return (self.rows_cost + self.tail_cost).upper()

    def additional_checks(self, h):
        # The stronger angular norm and smoothness tests are optional.
        ctx.prec = self.prec
        self.certify(h)
        t = abs(self.d)
        factor = A("1.65") / A(SBASE)
        row = sum(abs(v) * factor**i for i, v in zip(self.idx, self.moments))
        total = ((row + self.tail(h, "1.65", "1.66")) / t**2).upper()
        shape = [
            (sum(i**a * abs(v) * A("2.04") ** i for i, v in enumerate(h.coeffs())) / t).upper()
            for a in (0, 1, 2)
        ]
        osc = (abs(h(A(1)) - h(A(0))) / t).lower()
        return total, shape, osc

    def solve(self, M=68, steps=9, target="1e-36", verbose=False):
        assert 4 < M < self.K
        start = time.perf_counter()
        L = None
        rlen = (M + self.step - 1) // self.step
        llen = min(len(self.idx), rlen + 22 // self.step)
        order = min(35, self.Q)
        window = (rlen, llen, order, Mat([r[: order + 1] for r in self.grad.tolist()[:rlen]]))
        for k in range(steps + 1):
            ctx.prec = 176 if window else self.prec
            r = self.evaluate(self.h, window)
            mass = sum(abs(v) for v in r) / self.d**2
            ctx.prec = self.prec
            if verbose:
                print(
                    self.n,
                    k,
                    "working" if window else "full",
                    mass.str(6),
                    "seconds",
                    round(time.perf_counter() - start, 3),
                    flush=True,
                )
            if mass < A(target) or (window and k >= 6):
                cert = self.certify(self.h)
                if cert < A(target):
                    return self.h, cert
                if not window or self.tail_cost > A(target):
                    break
                window = None
                r = self.evaluate(self.h)
            if k == steps:
                break
            if k <= 2:
                L = self.jacobian(M)
            self.update(r, L)
        raise ArithmeticError("Insufficient residual reduction")


def record(f, h):
    # Store the exact candidate. No rounded coefficient is substituted in a proof.
    assert all(t.is_exact() for t in h.coeffs())
    return dict(
        n=f.n,
        K=f.K,
        Q=f.Q,
        prec=f.prec,
        dyadics=[[str(m), int(e)] for m, e in (t.man_exp() for t in h.coeffs())],
    )
