"""Uniform weighted bounds for the primary angular multiplier, physical n and N.

See the accompanying paper. The input degree threshold for the remote bound
is cut*N in physical units, in both block geometries.
"""
from flint import arb

if not __debug__:
    raise RuntimeError("Enable assertions")


def tilt(n, N, raw, lam):
    """Gaussian envelope at an arbitrary nonnegative slope, given E * max v."""
    s = arb(n - 2) / 2
    a = 2 * (s - 2) / (N + s) ** 2
    return raw * (a + arb(lam) ** 2 / (N * N * a)).exp()


def remote(n, N, cut=7, slope="0.5"):
    """Return (all l orthonormal bound, weighted E bound for l >= cut*P).

    Orthonormal bound is the entrywise maximum bound for multiplication by
    E_P in the orthonormal basis. Both bounds already include
    exp(sigma*(i-l)/P) for every |sigma| <= slope. Both are
    entrywise; multiply by the appropriate spectral window sum afterwards.
    """
    assert n >= 9 and N >= 2 and N % 2 == 0 and (n % 2 or N % 4 == 0)
    assert cut > 0 and arb(slope) >= 0
    m, s = N // 2, arb(n - 2) / 2
    delta = arb(n % 2) / 2
    alpha = (s + delta - 1) / 2
    E = N + s if n % 2 else (N + s) / 2
    # v_r is the Fourier coefficient of the pole-normalized Jacobi polynomial.
    # Propagate q_r = v_r exp(lambda*r/m), r = m,...,0.
    lam = alpha / cut + arb(slope)
    down = (-lam / m).exp()
    down2 = down * down
    q = (m + s).rising(m) / ((alpha + 1).rising(m) * arb(4) ** m) * lam.exp()
    nxt = arb(0)
    best = q
    for r in range(m, 0, -1):
        nxt, q = q, (
            (2 * delta * r * down) * q + (m * (m + s) - (r + 1) * (r + 1 - s)) * down2 * nxt
        ) / ((m - r + 1) * (m + r - 1 + s))
        best = best.max(q)
    # The undamped maximum is at r=0 or r=1 by the positive recurrence.
    return tilt(n, N, E * q.max(nxt * down), slope), E * best


def diagonal(n, N, cut=7):
    """Enclose [E_P E_i]_i as (lower, upper) for physical i >= cut*N.

    The integer cut is measured in primary degrees. The odd-dimensional
    lower bound uses only the increasing part of the Jacobi recurrence.
    """
    assert isinstance(cut, int) and cut >= 1
    assert n >= 9 and N >= 2 and N % 2 == 0 and (n % 2 or N % 4 == 0)
    T = n - 2
    s, m = arb(T) / 2, N // 2
    l = cut * m
    if n % 2 == 0:
        t = s / 2
        a = m // 2

        def H(j):
            return t.rising(j) / arb(1).rising(j)

        def K(j):
            return (2 * t).rising(j) / (t + 1).rising(j)

        hi = t * H(a) ** 2 / (H(m) * K(m))
        lo = hi * H(l - a) * K(l + a) / (H(l) * K(l))
        return lo, hi
    r = l - m
    Y = 2 * (m + l) + T
    S = m * (2 * m + T) + l * (2 * l + T)
    a, b = arb(T - 1) / 4, arb(T - 3) / 4

    def lead(j):
        return (j + s).rising(j) / (a + 1).rising(j)

    def norm(j):
        return (
            arb(1).rising(j)
            * (b + 1).rising(j)
            * s
            / ((a + 1).rising(j) * s.rising(j) * (2 * j + s))
        )

    old = arb(0)
    p = norm(l) / norm(r) * lead(m) * lead(r) / lead(l)
    # General lower-end recurrence with the same integer clearing as _odd
    # of check_sharp_scalar. Advance only to j=l. Also find v_0.
    nxt, v = arb(0), lead(m) / arb(4) ** m
    for j in range(r, l):
        x = 4 * j + T
        w = j * (2 * j + T)
        c = 3 * w * w + (T - 2 - 2 * S) * w - S * (T - 2) - Y ** 2 * r ** 2
        assert c < 0
        z = (2 * j - 2 + T) ** 2
        B = (x - 1) * (z - 4 * r * r) * (Y ** 2 - z) * (x + 2) * (x + 4)
        C = 8 * c * (x - 4) * (x + 4)
        D = 4 * (x + 1) * ((j + 1) ** 2 - r * r) * (Y ** 2 - (2 * j + 2) ** 2) * (x - 4) * (x - 2)
        old, p = p, (B * old - C * p) / D
        k = l - j
        nxt, v = v, (k * v + (m * (m + s) - (k + 1) * (k + 1 - s)) * nxt) / (
            (m - k + 1) * (m + k - 1 + s)
        )
    return (N + s) * p, (N + s) * v


def peaked_bounds(
    n,
    N,
    d,
    angular,
    Qo,
    near,
    Qp,
    F,
    remote,
    radius="0.1",
    slope="0.5",
    wcap="0.015",
    near_entry=None,
    depth=1,
):
    """Bounds for the separated rows with the moving diagonal (Sections 5.7 and 5.8).

    Qo and near bound the ordinary windows. Qp bounds windows of peak
    reciprocals divided by their margins f_i. F bounds one and all 1/f_i.
    Each margin must hold throughout the real interval. The ordinary
    mass within N of a peak is bounded by Qo. All peak degrees must exceed
    max(2*depth+2,cut+1)*N, with pairwise distances greater than N.
    The caller checks both contractions, the scalar margin and the height.
    """
    from check_sharp_scalar import sharp_return

    beta, total, seed, H, HU, hmax = angular
    step = 1 if n % 2 else 2
    P, t = N // step, arb(n - 2) / (2 * step)
    s, wcap, r = arb(slope), arb(wcap), arb(radius)
    assert s > arb(".4") and wcap > 0 and 0 < r < 1
    assert isinstance(depth, int) and depth >= 0
    rho = 2 + r
    u = abs(d) / beta
    C0 = t / (1 - (-2 * s / P).exp())
    Co, Cp = t * Qo / (1 - (-2 * s).exp()), t * Qp / (1 - (-2 * s).exp())
    M = (P + t) * s.exp()
    y = u * rho * M
    p = y + u * wcap * C0

    def block(go, gp, go_remote, G, seed):
        def row(g, C, f):
            return 12 * f * p ** 2 + u * (rho * g + wcap * C) * (1 + arb("9e-6") * p + 12 * p ** 2)

        a = row(go, Co, 1)
        b = 12 * p ** 2 + u * (rho * go_remote + wcap * Co)
        b += u * (rho * go + wcap * Co) * (arb("9e-6") * p + 12 * p ** 2)
        c = row(gp, Cp, F)
        e = 12 * F * p ** 2 + u * wcap * Cp
        e += u * (rho * gp + wcap * Cp) * (arb("9e-6") * p + 12 * p ** 2)
        L = (a + e + ((a - e) ** 2 + 4 * b * c).sqrt()) / 2
        det = (1 - a) * (1 - e) - b * c
        S = u * rho ** 2 * seed / 2

        def hi(g, f):
            return u ** 2 * rho ** 3 * G * (4 * f * M + (arb("3e-6") + 3 * y) * g)

        To, Tp = hi(go, 1), hi(gp, F)
        Jo, Jp = (1 - e + c) / det, (1 - a + b) / det
        # Sum the first depth linearized primary steps from the quadratic
        # source. Their squares and next primary step miss every peak.
        h = u * rho * go
        Y = arb(0)
        for _ in range(depth):
            Y = S + h * Y

        def higher(g, C, f):
            return 12 * f * p ** 2 + u * (rho * g + wcap * C) * (arb("9e-6") * p + 12 * p ** 2)

        Ro = To + h ** depth * S + Y * (u * wcap * Co / 2 + higher(go, Co, 1))
        Rp = Tp + Y * higher(gp, Cp, F)
        return L, Y + Jo * Ro + Jp * Rp, Jo.max(Jp)

    if near_entry is None:
        near_entry = t * near
    go = (arb(near_entry) * s.exp()).max(remote[1] * Qo)
    L, w0, J = block(go, remote[1] * Qp, remote[1] * Qo, total, seed)
    Lh, wh, _ = block(remote[0] * Qo, remote[0] * Qp, remote[0] * Qo, H, HU)
    w = arb("1.01") * w0
    scalar, _ = sharp_return(
        P, t, rho, u, beta, p, w, None, C0, None, (H, HU, hmax), slope=s, wh=wh
    )
    e = arb(1).exp()
    height = u * (rho * (P + t) * arb(".4").exp() + w * (t + P / ((s - arb(".4")) * e)))
    return dict(
        beta=beta,
        p=p,
        L=L,
        Lh=Lh,
        w=w,
        wh=wh,
        scalar=scalar,
        height=height,
        JQ=J * arb(Qo).max(Qp),
    )


def selftest():
    """Compare to exact primary products away from the diagonal origin."""
    from fractions import Fraction
    from flint import ctx
    from verify_positive_jacobi_recurrence import product, norms

    ctx.prec = 160

    def interval(x):
        return arb(x.numerator) / x.denominator

    for n in [147, 148, 198, 199]:
        t = Fraction(n - 2, 2 if n % 2 else 4)
        for N in [16, 40, 68] + ([18, 42] if n % 2 else []):
            m = N // 2
            for cut in [3, 11]:
                lo, hi = diagonal(n, N, cut)
                ortho, bound = remote(n, N, cut)
                l = cut * m
                if n % 2:
                    base, row = product(n, m, l, exact=True)
                    h = norms(n, l + m, exact=True)
                    entries = [
                        (
                            i,
                            (N + t) * (2 * l + t) * p / (2 * i + t),
                            (N + t) ** 2 * p * p * h[i] / h[l],
                        )
                        for i, p in enumerate(row, base)
                    ]
                else:
                    H, K = [Fraction(1)], [Fraction(1)]
                    for i in range(l + m):
                        H.append(H[-1] * (i + t) / (i + 1))
                        K.append(K[-1] * (i + 2 * t) / (i + t + 1))
                    W = [u * v for u, v in zip(H, K)]
                    entries = []
                    for j in range(m + 1):
                        i = l + m - 2 * j
                        p = t * H[j] * H[m - j] * H[l - j] * K[l + m - j] / (W[m] * W[l])
                        entries.append((i, p, p * p * W[l] / W[i]))
                for i, p, sq in entries:
                    exp = (arb(abs(i - l)) / N).exp()
                    assert interval(p) * exp < bound
                    assert interval(sq).sqrt() * exp < ortho
                    if i == l:
                        assert lo.overlaps(interval(p)) and lo < hi
    print("Exact product checks passed for both block geometries.")


if __name__ == "__main__":
    selftest()
