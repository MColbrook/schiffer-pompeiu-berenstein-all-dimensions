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
        nxt, q = (
            q,
            ((2 * delta * r * down) * q + (m * (m + s) - (r + 1) * (r + 1 - s)) * down2 * nxt)
            / ((m - r + 1) * (m + r - 1 + s)),
        )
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
    # below. Advance to j=l and compute v_0.
    nxt, v = arb(0), lead(m) / arb(4) ** m
    for j in range(r, l):
        x = 4 * j + T
        w = j * (2 * j + T)
        c = 3 * w * w + (T - 2 - 2 * S) * w - S * (T - 2) - Y**2 * r**2
        assert c < 0
        z = (2 * j - 2 + T) ** 2
        B = (x - 1) * (z - 4 * r * r) * (Y**2 - z) * (x + 2) * (x + 4)
        C = 8 * c * (x - 4) * (x + 4)
        D = 4 * (x + 1) * ((j + 1) ** 2 - r * r) * (Y**2 - (2 * j + 2) ** 2) * (x - 4) * (x - 2)
        old, p = p, (B * old - C * p) / D
        k = l - j
        nxt, v = (
            v,
            (k * v + (m * (m + s) - (k + 1) * (k + 1 - s)) * nxt) / ((m - k + 1) * (m + k - 1 + s)),
        )
    return (N + s) * p, (N + s) * v


def _odd(n, N):
    # Jacobi product of two pole polynomials of degree m. Clear denominators
    # in the positive recurrence by multiplying by 8 (x-4)(x-2)(x+2)(x+4).
    T = n - 2
    s, a, b = arb(T) / 2, arb(T - 1) / 4, arb(T - 3) / 4
    m = N // 2
    Y = 2 * N + T
    S = 2 * m * (2 * m + T)

    def norm(j):
        return (
            arb(1).rising(j)
            * (b + 1).rising(j)
            * s
            / ((a + 1).rising(j) * s.rising(j) * (2 * j + s))
        )

    def lead(j):
        return (j + s).rising(j) / (a + 1).rising(j)

    center = norm(m)
    for step in [1, -1]:
        if step == 1:
            j, h, q = 0, arb(1), center
        else:
            j, h, q = N, norm(N), lead(m) ** 2 / lead(N)
        old = arb(0)
        while True:
            assert q > 0
            yield j, (N + s) ** 2 * q / (2 * j + s), (2 * j + s) * q * h / center
            x = 4 * j + T
            w = j * (2 * j + T)
            c = 3 * w * w + (T - 2 - 2 * S) * w - S * (T - 2)
            if step == 1 and c > 0:
                last = j
                break
            if step == -1 and j == last + 1:
                break
            B = (x - 1) * (2 * j - 2 + T) ** 2 * (Y**2 - (2 * j - 2 + T) ** 2) * (x + 2) * (x + 4)
            C = 8 * c * (x - 4) * (x + 4)
            D = 4 * (x + 1) * (j + 1) ** 2 * (Y**2 - (2 * j + 2) ** 2) * (x - 4) * (x - 2)
            if step == 1:
                old, q = q, (B * old - C * q) / D
                h = h * (2 * (j + 1) * (x + 1) * x) / ((x + 3) * (2 * j + T) * (x + 4))
            else:
                assert c > 0
                old, q = q, (D * old + C * q) / B
                h = h * ((x - 1) * (2 * j - 2 + T) * x) / (2 * j * (x - 3) * (x - 4))
            j += step


def _even(n, N):
    # Gegenbauer product, with successive ratios for b and c.
    P = N // 2
    t = arb(n - 2) / 4
    b, c = (P + t) * arb(1).rising(P) / (2 * t).rising(P), t
    for j in range(P + 1):
        assert b > 0 and c > 0
        yield j, b, c
        if j != P:
            ratio = (
                (P - j)
                * (j + t) ** 2
                * (P + j + 2 * t)
                / ((P - j + t - 1) * (j + 1) ** 2 * (P + j + t + 1))
            )
            c *= (
                ratio
                * (2 * j + 1)
                * (2 * j + 2)
                * (2 * j + t + 2)
                / ((2 * j + 2 * t) * (2 * j + 2 * t + 1) * (2 * j + t))
            )
            b *= ratio


def check_products():
    from fractions import Fraction

    from products import primary

    def coeff(x):
        return arb(x.numerator) / x.denominator

    for n in [55, 147, 199]:
        for N in [8, 10, 40, 66, 150]:
            _, sq, back, _ = primary(n, N, exact=True)
            rows = sorted(_odd(n, N))
            assert len(rows) == N + 1
            for i, (j, b, c) in enumerate(rows):
                assert j == i and b.overlaps(coeff(sq[i])) and c.overlaps(coeff(back[i]))
    for n in [56, 148, 198]:
        for N in [8, 12, 40, 68, 152]:
            P = N // 2
            t = Fraction(n - 2, 4)
            H = [Fraction(1)]
            K = [Fraction(1)]
            for i in range(2 * P):
                H.append(H[-1] * (i + t) / (i + 1))
                K.append(K[-1] * (i + 2 * t) / (i + t + 1))
            W = [h * k for h, k in zip(H, K)]
            for j, b, c in _even(n, N):
                expected = t * H[P - j] * H[j] ** 2 * K[P + j] / W[P] ** 2
                assert b.overlaps(coeff(expected))
                assert c.overlaps(coeff(expected * W[P] / W[2 * j]))
    print("Streaming Jacobi and Gegenbauer coefficients agree with exact references.")


def check_bounds():
    """Compare to exact primary products away from the diagonal origin."""
    from fractions import Fraction

    from flint import ctx

    from products import norms, product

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
