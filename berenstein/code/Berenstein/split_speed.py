"""Quantitative Robin phase criterion. Run with assertions enabled and python-flint."""

from flint import arb as A, ctx
from fractions import Fraction as Q

ctx.prec = 112
if not __debug__:
    raise RuntimeError("Assertions required")


def check_insertion():
    # Check both affine coefficients in C=R-2p at the first resonances.
    # For arbitrary i = 3 mod 6 the count and sum follow by symmetry.
    wave = (0, 1, 1, 0, -1, -1)
    for j in range(5, 301, 3):
        i = 2 * j - 1
        w = [wave[(i - m) % 6] * wave[m % 6] for m in range(1, i)]
        assert sum(w) == 2 * i // 3 and wave[i % 6] == 0
        for c in (0, 1):
            insertion = sum((2 * m - 2 - c) * x for m, x in enumerate(w, 1))
            assert 3 * (insertion - i * wave[(i + 1) % 6]) == i * (2 * i - 1 - 2 * c)
    for j, c, bound in [(5, "4.316", ".50"), (5, "2.501", ".719"), (20, "4.316", "1.11")]:
        i = 2 * j - 1
        assert i * (i - Q(1, 2) - Q(c)) > 3 * j * j * (1 + Q(c) / 60000) * Q(bound)
    assert 2 * (2 * A(".43") ** 2).exp() < A("2.91")
    print("Resonant insertion and lower margins passed")


check_insertion()


class Jet:
    def __init__(self, u, v=0):
        self.u = A(u)
        self.v = A(v)

    def __add__(self, b):
        b = b if isinstance(b, Jet) else Jet(b)
        return Jet(self.u + b.u, self.v + b.v)

    __radd__ = __add__

    def __mul__(self, b):
        b = b if isinstance(b, Jet) else Jet(b)
        return Jet(self.u * b.u, self.u * b.v + self.v * b.u)

    __rmul__ = __mul__

    def __truediv__(self, b):
        return self * (A(1) / b)

    def __pow__(self, k):
        if k == 0:
            return Jet(1)
        return Jet(self.u**k, k * self.u ** (k - 1) * self.v)

    def geom(self):
        assert self.u < 1
        r = 1 / (1 - self.u)
        return Jet(r, r * r * self.v)


def arb(a):
    a = Q(a)
    return A(a.numerator) / a.denominator


def g(t):
    return t * (1 + t) / (1 + 2 * t) ** 2


tau = A("1.815")


def rates(tlo, thi, aa, bmax, eps, far=False):
    e = eps
    b = bmax
    a = aa
    u = ((1 + 8 * e) * a * (1 + b * b * a)).sqrt()
    v = (2 + 4 * e) * a
    x = Jet(2 * u + b * v, v + 2 * b * a * u)
    assert x.u < A("1.56")
    bjet = Jet(b, 1)
    angle = 1 + bjet * x + x**2
    c0 = Jet(20 * e, 20 * b * e)
    c1 = Jet(60 * e, 60 * e)
    c2 = Jet("4.5", A("4.1") * b)
    c3 = Jet(A("1.88") * b, "1.9")
    c4 = Jet("2.3", ".03")
    tail = Jet(250, 250) / A("1.56") ** 2
    corr = c0 + c1 * x + c2 * x**2 + c3 * x**3 + c4 * x**4 + tail * x**5 / 60
    cp = c1 + 2 * c2 * x + 3 * c3 * x**2 + 4 * c4 * x**3 + tail * x**4 / 12
    cpp = 2 * c2 + 6 * c3 * x + 12 * c4 * x**2 + tail * x**3 / 3
    H = (x**2 + e) / 2 + bjet * x * e + corr * e
    hp = x + bjet * e + cp * e
    hpp = 1 + cpp * e
    h = H.u
    f = H.v
    dx = Jet(2 * b * v + (4 + 8 * thi) * u, 2 * v + (4 + 8 * thi) * b * a * u)
    grad = hp * dx
    lap = 4 * (x * hp + angle * hpp * e)
    m = 4 * angle * hp**2
    anglep = bjet + 2 * x
    mp = 4 * (anglep * hp**2 + 2 * angle * hp * hpp)
    w = H * (tau * e / 2)
    r = w.geom()
    area = (m * r**2 * (tau**2 * e**2 / 4)).geom()
    jp = hp * (1 + w) * r**3
    jpp = hpp * (1 + w) * r**3 + (4 + 2 * w) * r**4 * hp**2 * (tau * e / 2)
    lj = 4 * (x * jp + angle * jpp * e)
    r11 = H * grad * r**2 * area * (tau / 4)
    r12 = H * m * r**2 * area * (tau**2 * e / 4)
    r21 = (
        H**2 * (1 + w / 2) * r**2 * (tau * (A(".5") + thi) ** 2)
        + lj / 8
        + H * grad**2 * r**4 * area * (tau**2 * e / 16)
    )
    re = r11 + r12 + r21
    k = (
        H * r / 4
        + lap * r**2 / 4
        + m * r**3 * (tau * e**2 / 8)
        + angle * hp * r**4 * area * (mp + m * r * hp * (tau * e)) * (tau**2 * e**3 / 8)
    )
    if far:
        qmax = A("1.26")
        cm = A("1.18")
    else:
        qmax = A(".751")
        cm = A(".59")
    dg = 1 / (1 + 2 * tlo) ** 3
    dv = A("2.002") * dg
    du2 = dg * (A("1.002") + 2 * b * b * a)
    dq = 1 + 2 * thi + 2 * e
    sig = v * (1 + b * b * a)
    df = dv * (1 + b * b * a) + v * b * b * dg
    de = df * cm + A("3.002") * sig
    f1 = 2 * sig * u
    ex = 2 * (cm * sig * du2 + 2 * u**2 * de + cm * sig * u * b * dv)
    fx = 2 * (u**2 * df + sig * u * b * dv)
    zx = 2 * (u * dv + u**2 * b * dg)
    qh = hp * Jet(2 * u * dq, 2 * u * b * a * dq)
    fr = qmax if far else A(1)
    bc0 = (
        qmax * hp.u * fx
        + (f1 * qh.u + h * f1 * dq) / 2
        + fr * hp.u * ex
        + h * cm * f1 * dq
        + 2 * fr * h * f1 * (A(".25") + e / 4)
        + 2 * (fr + cm + e) * f1 * re.u
    )
    bc1 = qmax * hp.u**2 * zx + (f * qh.u + h * qh.v) / 2 + 2 * fr * f * re.u
    loss0 = tau * bc0 + re.v
    loss1 = tau * bc1
    kdev = A("1.5") + tau * k.u
    final = (
        k.v
        + 2 * cm * f1 * tau * k.u
        + f1 * (A(".25") + e * kdev / 2 + e / 4)
        + corr.v * (qmax + A(".25"))
        + kdev * (1 + e * kdev) * (f + f1)
    )
    return final, loss0, loss1, H, hp, grad, k, re, x


def pieces(x, t, e):
    b = A(".43")
    c = 20 * e + 60 * e * x + A("4.5") * x**2 + A(".81") * x**3 + A("2.3") * x**4 + 2 * x**5
    cp = 60 * e + 9 * x + A("2.43") * x**2 + A("9.2") * x**3 + 9 * x**4
    cpp = 9 + A("4.86") * x + A("27.6") * x**2 + 35 * x**3
    H = (x * x + e) / 2 + b * e * x + e * c
    hp = x + b * e + e * cp
    hpp = 1 + e * cpp
    angle = 1 + b * x + x * x
    grad = hp * (4 + 8 * t) * x
    lap = 4 * (x * hp + angle * hpp * e)
    m = 4 * angle * hp**2
    mp = 4 * ((b + 2 * x) * hp**2 + 2 * angle * hp * hpp)
    w = H * (tau * e / 2)
    r = 1 / (1 - w)
    area = 1 / (1 - m * r**2 * (tau**2 * e**2 / 4))
    jp = hp * (1 + w) * r**3
    jpp = hpp * (1 + w) * r**3 + (4 + 2 * w) * r**4 * hp**2 * (tau * e / 2)
    lj = 4 * (x * jp + angle * jpp * e)
    r11 = H * grad * r**2 * area * (tau / 4)
    r12 = H * m * r**2 * area * (tau**2 * e / 4)
    r21 = (
        H**2 * (1 + w / 2) * r**2 * (tau * (A(".5") + t) ** 2)
        + lj / 8
        + H * grad**2 * r**4 * area * (tau**2 * e / 16)
    )
    re = r11 + r12 + r21
    k = (
        H * r / 4
        + lap * r**2 / 4
        + m * r**3 * (tau * e**2 / 8)
        + angle * hp * r**4 * area * (mp + m * r * hp * (tau * e)) * (tau**2 * e**3 / 8)
    )
    return H, k, re, hp, c


def lbound(j, t, e, far=False):
    Z = A("2.10") if j < 25 else A("3.95")
    t1 = t + 9 * e
    x = Z * A("1.002") * t1.sqrt() + A(".87") * t1
    if far:
        x = A("1.26")
        t1 = A("1.01")
    H, k, re, hp, c = pieces(x, t1, e)
    leading = A("1.26") if far else A(1)
    norm = leading * H + e * re
    error = e * ((re + c * leading) * A("1.5") + (1 + 2 * t1) * x * hp / 2)
    error += A("1.5") * (tau / 2) * norm**2 * (tau * norm).exp() + e * k * (tau * norm).exp()
    return x, 3 * error, norm


def check(p0=30000, low=".225"):
    emax = Q(1, p0)
    e = arb(emax)
    far = rates(A(0), A("1.01"), A(".25"), A(".43"), e, True)
    pts = [Q(129, 100000)]
    while pts[-1] < Q(".546"):
        pts.append(min(pts[-1] * Q("1.04"), pts[-1] + Q(".002"), Q(".546")))
    count = 0
    for lo, hi in zip([Q(0)] + pts, pts):
        aa = g(arb(lo if lo else hi))
        whi = e / aa if lo else arb(hi / Q(low) ** 2 * ((1 + 2 * hi) ** 2 / (1 + hi)))
        f_eps = e / aa**2 if lo else arb((1 + 2 * hi) ** 4 / (1 + hi) ** 2 / Q(low) ** 2)
        tmax = arb(hi)
        m = (
            8
            if hi < Q(".002")
            else 12
            if hi < Q(".01")
            else 24
            if hi < Q(".05")
            else 48
            if hi < Q(".16")
            else 110
        )
        t0 = arb(max(Q(0), lo - (m + 3) * emax))
        t1 = arb(hi + (m + 3) * emax)
        a = g(t1)
        rho2 = 4 * a
        diag = 4 * (1 - whi) ** 2 + 2 * (1 - 4 * e) * (1 - whi) ** 2 - A("4.01") * whi
        edge = 2 * (1 + 2 * whi) ** 2 * (1 + 10 * e)
        qp = A("1.25") - (A(".5") + tmax) ** 2
        for ib in range(16, 43):
            blo = A(ib) / 100
            bhi = A(ib + 1) / 100
            z = rates(t0, t1, a, bhi, e)
            F, Y, Z = [(k + l * rho2 ** ((m - 2) // 2)) * f_eps for k, l in zip(z[:3], far[:3])]
            W = f_eps * aa * aa.sqrt() * (1 + 5 * aa)
            margin = (qp * diag - (qp + A(".001")) * edge) * blo - F - 285 * W
            assert margin > A(".038") and Y < 85 * W and Z < 50 * W
            # The larger diagonal profile used in the two-sided inverse.
            pbound = (
                ((1 + 2 * tmax) ** 2 / (1 + tmax)) ** 2
                + f_eps
                + 300
                * (A("1.25") - (A(".5") + arb(lo)) ** 2) ** 2
                * tmax**2
                / (tmax**2 + A(".0001"))
            )
            assert margin > A(".0016") * pbound + A(".005")
            count += 1
    print("Core and commutator margins passed on", count, "boxes")


def bottom():
    eps = A(1) / 30000
    fx, fz, fn = lbound(0, A(0), eps, True)
    for j in range(26):
        t = (j + 1) * eps if j < 25 else A(".00253")
        x, z, n = lbound(j, t, t / (j + 1))
        assert z + fz * (x / fx) ** 8 < (3600 if j < 2 else 540) * t**2
    assert tau * fn < A("1.85")
    # Weighted low norm and two-step estimates
    assert A("2.85").log() * A(".205") * A(30000).sqrt() > A("3.5") * A(30000).log()
    assert (A("2.25") * 7 + 540 * A(".00253")) / A(".53") < 33
    assert (A("2.25") * 3 + 3600 * 25 * eps) / A(".53") < 19
    assert tau * (540 + A("2.25") * 7 * 33 * tau * 4 / 3) * A("1.44") * eps / A(".25") < A(".64")
    assert (540 + A("2.25") * 3 * 19 * tau * 5 / 3) * 9 * eps / A(".97") < A(".30")
    assert 100 * (A(".43") * A(30000).sqrt() + 12) / A(30000) ** 2 / A(30000).sqrt() < A("6e-8")
    # Whole-section and log-norm bounds
    hh, k, re, hp, c = pieces(A("1.30"), A("1.01"), eps)
    assert c < 28 and k < 2 and re < 14
    assert tau * (A(".57") * (A("1.046") ** 2 / 2 + A(".069")) + eps * (2 * 14 + 28 + 2)) < A(".66")
    w = A("1.32")
    assert A("1.27") * (85 * (w.exp() - 1) / w + 50 * (w.exp() - 1 - w) / w**2) < 285
    assert 10000 * A("1.1") ** (-596) < A("1e-15") / 30000
    print("Low-window and transfer margins passed")


if __name__ == "__main__":
    bottom()
    check()
