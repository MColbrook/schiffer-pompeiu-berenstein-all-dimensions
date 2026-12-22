"""Surface moment inequalities for the zonal, Jacobi and Gegenbauer families."""

from math import isqrt

from disk import B, beta0, prim
from products import primary, remote_bound
from scan import fast, reference


def v0(n, s):
    return B(n - 2) / (2 * s)


def products(n, N, s, kind):
    P = N // s
    v = B(n - 2) / (2 * s)
    if kind == "J":
        assert n % 2 and n >= 35 and s == 1
        beta, b, c, _ = primary(n, N)
        g = remote_bound(n, N, 50 * N)
        t = v if n >= 55 else 3 * v
    elif n == 3:
        assert s == 1
        beta = beta0(n, N)
        t = g = B(1)
        H = [B(1)]
        for i in range(2 * P):
            H.append(H[-1] * (2 * i + 1) / (2 * i + 2))
        b = [
            (2 * P + 1)
            * B(4 * j + 1).sqrt()
            * H[P - j]
            * H[j] ** 2
            / ((2 * (P + j) + 1) * H[P + j])
            for j in range(P + 1)
        ]
        c = b
    else:
        assert s == 1 or (s == 2 and n % 2 == 0 and n >= 6)
        t = v
        beta = beta0(n, N, s)
        H, K = [B(1)], [B(1)]
        for i in range(2 * P):
            H.append(H[-1] * (i + v) / (i + 1))
            K.append(K[-1] * (i + 2 * v) / (i + v + 1))
        W = H[P] * K[P]
        b = [v * H[P - j] * H[j] ** 2 * K[P + j] / W**2 for j in range(P + 1)]
        c = [u * W / (H[2 * j] * K[2 * j]) for j, u in enumerate(b)]
        g = t * (H[P // 2] ** 2 / W * ((t - 1) / 50).exp()).min(B(1))
    assert len(b) == P + 1 and beta.overlaps(b[P // 2]) and beta > 0
    return beta, b, c, g, t


def low_bounds(n, N, C, s):
    a, b = 0, 1 << 166
    low = [3]
    for i in range(2, 2 * N + 1):
        a, b = b, ((n + 2 * i - 4) * C * b >> 181) - a
        assert abs(b) < 2**169
        if i % (2 * s) == 0:
            if i == N:
                low.append(0)
            else:
                z = abs(a - ((i - 1) * C * b >> 181)) - 2**44
                assert z > 0
                low.append(3 + (abs(b) + 2**41) // z)
    return low


def check(n, N, k, kind, ref=False):
    assert kind in ("Z", "D", "J")
    s = 2 if kind == "D" else 1
    P = N // s
    assert N % (2 * s) == 0
    R, d, last, C = prim(n, N, k)
    assert 2 ** (-100) < abs(d) < B("1e-6")
    beta, b, c, g, t = products(n, N, s, kind)
    assert B("1e-8") < beta < 100 and P >= 800 and t < 200
    low = low_bounds(n, N, C, s)
    ss = sh = G = B(0)
    tilt = (1 / B(P)).exp()
    v = B(1)
    assert len(low) == len(b) == len(c) == P + 1
    for u, x, y in zip(low, b, c):
        z = (x * y).sqrt()
        ss += v * u * x
        sh += v * u * z
        G = G.max(z)
        v *= tilt
    scan = reference if ref else fast
    _, qa = scan(n, N, 52 * N, C, s == 2)
    _, peak = scan(n, N, last, C, s == 2)
    Q = peak + 4 * (N + 1) + 4 * int(float(R) ** (1 / 3) + 2) + isqrt((int(float(R)) + 2) * N) + 1
    assert Q > peak + 4 * (N + 1) + 3 * R ** (B(1) / 3) + (R * N).sqrt()
    assert Q < 2**63
    Gamma = B("1.65") * (t * qa).max(g * Q)
    C0 = t * (P + 1)
    C1 = B("1.6") * t * Q
    u = abs(d) / beta
    A = B("4.14")
    r = B("2.5")
    V = B(".014")
    M = B("1.65") * C0 if n == 3 else B("1.65") * (P + v0(n, s))
    p = u * (M * r + C0 * V)
    F = u * (Gamma * r + C1 * V)
    if not p < B(".0003"):
        return (False, "size", float(p))
    L0 = u * B("1.01") * Gamma * r + 9 * F * p
    L2 = B("7.1") * u * C1
    S = u * B(".505") * r**2 * ss + 3 * F * A * p
    Sh = u * B(".505") * r**2 * sh + 3 * F * A * p
    W = B(0)
    for _ in range(14):
        W = S + L0 * W + L2 * W**2 / 2
        if not W < B(".015"):
            break
    W *= B("1.08")
    W = W.max(B("1e-22"))
    L = L0 + L2 * W
    if not L < B(".8") or not W < B(".014") or not S + L0 * W + L2 * W**2 / 2 < W:
        return (False, "contract", float(L), float(W), float(S), float(Gamma * u))
    Z = Sh / (1 - L)
    assert r + Z < A
    err = (
        r * G * Z
        + B("3.55") * t * W * Z
        + (B(".0001") + 40 * p) * (B("1.65") * G * r + t * V) * A * p
    ) / beta
    ht = (B(4 * P + 4).sqrt() if n == 3 else 2 * P + t + 2) * u * A
    assert 9 * N**2 * ht < R / 2
    ok = err < B(".35") and ht < B(".00027") and p < B(".0003")
    return (bool(ok), "bounds", *[float(y) for y in (L, W, Z, err, ht, p, beta, d, R)], qa, peak)
