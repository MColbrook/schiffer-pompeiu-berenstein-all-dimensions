"""Streaming Arb majorants for the two-block finite-label recovery argument.

The caller tests the spectral windows, the Taylor bound p < .02 and the
contraction estimates in Section 5. Section 4 gives the completion argument.
"""
from flint import arb

if not __debug__:
    raise RuntimeError("Enable assertions")


def _odd(n, N):
    # Square of the degree-m pole polynomial. The factors below clear
    # the denominators in the Jacobi recurrence of Appendix A (D1).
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
            B = (x - 1) * (2 * j - 2 + T) ** 2 * (Y ** 2 - (2 * j - 2 + T) ** 2) * (x + 2) * (x + 4)
            C = 8 * c * (x - 4) * (x + 4)
            D = 4 * (x + 1) * (j + 1) ** 2 * (Y ** 2 - (2 * j + 2) ** 2) * (x - 4) * (x - 2)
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


def stats(n, N, low, slope="0.5"):
    """Use the length N+1 even physical scan from make_low, without slicing."""
    assert n >= 55 and N >= 8 and N % 2 == 0 and (n % 2 or N % 4 == 0)
    assert len(low) == N + 1 and low[N // 2] == 0
    step = 1 if n % 2 else 2
    P = N // step
    total = seed = H = HU = hmax = arb(0)
    count = 0
    for j, b, c in (_odd if n % 2 else _even)(n, N):
        U = low[step * j]
        assert U >= 0
        e = (arb(slope) * (2 * j) / P).exp()
        h = (b * c).sqrt()
        total += e * b
        seed += e * b * U
        H += e * h
        HU += e * h * U
        hmax = hmax.max(h / e)
        if 2 * j == P:
            beta = b
            assert b.overlaps(c)
        count += 1
    assert count == P + 1 and beta > 0
    return beta, total, seed, H, HU, hmax


def sharp_return(
    P, t, rho, u, beta, p, w, L, C0, C1, stats, c3="1e-5", c4="3", slope="0.5", gamma=None, wh=None
):
    """Return (scalar error, auxiliary norm bound), with L valid in that norm."""
    H, HU, hmax = stats
    M = (P + t) * arb(slope).exp()
    if wh is None:
        if gamma is None:
            gamma = C1 * arb(slope).exp()
        y = u * rho * M
        price = u ** 2 * rho ** 3 * (4 * M + (arb("3e-6") + 3 * y) * gamma)
        wh = (u * rho ** 2 * HU / 2 + price * H) / (1 - L)
    B = rho ** 2 * H + (2 * rho * M + C0 * w) * wh
    e = rho * hmax * wh + (t * w * wh).min((P + t) * wh ** 2) / 2
    e += arb(c3) * u * (rho * hmax + t * w) * B
    e += arb(c4) * (u * t * (rho * arb(slope).exp() + w) * p * B).min(u ** 2 * (P + t) * B ** 2)
    return e / beta, wh


def near_entry(n, N, low, near):
    """Near-column bound before tilt. Use unsliced reciprocal |A_i| bounds."""
    step = 1 if n % 2 else 2
    t = arb(n - 2) / (2 * step)
    if not (147 <= n <= 199 and N >= 4000):
        return t * near
    assert N % (2 * step) == 0 and len(low) == N + 1 and low[N // 2] == 0
    close = sum(low[j] for j in range(N // 2 - 1999, N // 2 + 2000) if j % step == 0)
    return (t * near).min((t * close).max((26 // step) * near))


def tight_seed(angular, slope="0.5"):
    """Subtract the uniform make_low slack from both seed sums.

    Only for unmodified make_low with R > 1000 N and n/R <= 1.5e-5.
    Apply once, at the same slope as stats. Leave all window sums unchanged.
    """
    beta, G, GU, H, HU, hmax = angular
    e = arb(slope).exp()
    GU -= arb("1.998") * (G - e * beta)
    HU -= arb("1.998") * (H - e * beta)
    assert GU > 0 and HU > 0
    return beta, G, GU, H, HU, hmax


def verify_bounds(
    n,
    N,
    r,
    d,
    low,
    Q,
    near,
    remote,
    rho="2.5",
    slope="0.5",
    wcap="0.015",
    angular=None,
    near_cost=None,
):
    """Compute the single-block majorants used in the acceptance tests.

    Use physical n,N and unsliced low. Both remote entries include slope.
    Pass angular=stats(...) to reuse the sums with the same n,N,low,slope.
    wcap is a trial radius. Check 0 < w < wcap, p < .02, L < .85, Lh < .85,
    the radius-dependent scalar threshold, geometry and completion conditions.
    Supply near_cost=near_entry(n,N,low,near) to apply the short-window bound.
    """
    if angular is None:
        angular = stats(n, N, low, slope)
    beta, total, seed, H, HU, hmax = angular
    step = 1 if n % 2 else 2
    P, t = N // step, arb(n - 2) / (2 * step)
    rho, s, wcap = arb(rho), arb(slope), arb(wcap)
    assert s > arb(".4") and rho > 0 and wcap > 0
    u = abs(d) / beta
    C0 = t / (1 - (-2 * s / P).exp())
    C1 = t * Q / (1 - (-2 * s).exp())
    M = (P + t) * s.exp()
    if near_cost is None:
        near_cost = t * near
    gamma = (near_cost * s.exp()).max(remote[1] * Q)
    gh = remote[0] * Q
    y = u * rho * M
    p = y + u * wcap * C0

    def lip(G):
        return 12 * p ** 2 + u * (rho * G + wcap * C1) * (1 + arb("9e-6") * p + 12 * p ** 2)

    L, Lh = lip(gamma), lip(gh)
    S = u * rho ** 2 * seed / 2
    T = u ** 2 * rho ** 3 * total * (4 * M + (arb("3e-6") + 3 * y) * gamma)
    w = arb("1.01") * (S + T) / (1 - L)
    scalar, wh = sharp_return(
        P, t, rho, u, beta, p, w, Lh, C0, C1, (H, HU, hmax), slope=s, gamma=gh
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
    )


def selftest():
    from verify_positive_jacobi_recurrence import primary
    from fractions import Fraction
    from check_near_column import check as check_near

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
    check_near()

    # Check the signs in (J2), used in the proof of (M6), against exact products.
    from verify_positive_jacobi_recurrence import product

    count = 0
    for n in (147, 173, 199):
        a, b = Fraction(n - 2, 2), Fraction(1, 2)
        for m in (2, 7, 40):
            for shift in (0, 1, 31):
                _, p = product(n, m, m + shift, exact=True)

                def D(j):
                    return (
                        (2 * m - j + 1)
                        * (2 * m + 2 * shift + j + 2 * a - 1)
                        * (2 * shift + j)
                        * j
                        / (2 * shift + 2 * j + a - 1)
                    )

                def value(j):
                    return p[j] / (shift + j + a / 2)

                for j in range(1, 2 * m):
                    d = 2 * shift + 2 * j + a
                    K = (
                        (2 * m - j + 1)
                        * (2 * m + 2 * shift + j + 2 * a - 1)
                        * (2 * shift + j + a - 1)
                        * (j + a - 1)
                        * (1 + b / (d - 1))
                    )
                    T = (
                        (2 * m - j + a - 1)
                        * (2 * m + 2 * shift + j + a + 1)
                        * (2 * shift + j + 1)
                        * (j + 1)
                        * (1 - b / (d + 1))
                    )
                    G = b * d * (D(j + 1) - D(j)) / K
                    assert value(j + 1) == K / T * (value(j - 1) + G * value(j))
                    count += 1
    print(count, "signed Jacobi recurrence identities verified exactly.")


if __name__ == "__main__":
    selftest()
