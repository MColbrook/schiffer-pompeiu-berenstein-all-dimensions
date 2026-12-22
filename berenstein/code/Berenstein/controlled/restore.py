"""Scalar and logarithmic norm inequalities for the two-stage Schur estimate."""

from flint import arb as A, ctx

if not __debug__:
    raise RuntimeError("Use assertions")
ctx.prec = 105
step = A(1) / 30000
tau = A("1.815")
caps = [
    (105, "1.54"),
    (135, "1.47"),
    (150, "1.31"),
    (160, "1.09"),
    (168, ".973"),
    (175, ".847"),
    (245, ".715"),
    (255, ".862"),
    (1001, "1.10"),
]


def estimate(j, actual):
    lo = max(A(0), A(j) / 10000 - 5 * step)
    hi = A(j + 1) / 10000 + 5 * step
    if lo > A(".1878") and hi < A(".2262"):
        return A(0), A(0)
    c = A(".5") + lo.union(hi)
    cr = A(".5") + hi
    H = 2 * c * c - 1
    b = A(".284")
    z = hi * (1 + hi) / (1 + 2 * hi) ** 2
    stay = 2 * b * z + 5 * step
    edge = ((1 + b * b / 4) * z + 5 * step).sqrt()
    if actual:
        start = 0
        cap = A(0)
        for n, w in caps:
            if not lo > A(n) / 1000 and not hi + step < A(start) / 1000:
                cap = max(cap, A(w) * (A(".20").exp() if 160 <= start < 255 else 1))
            start = n
        ratio = (A(".57") + lo) * (1 + lo) / (
            (A(".43") * A(".57")).sqrt() * (1 + 2 * lo) ** 2
        ) + 5 * step
        u = cap * ratio
        v = edge
    else:
        u = v = edge * A(".0072" if lo > A(".01") else ".059").exp()
    # The two entries of the symmetric part share the same pair of endpoints.
    ag = bg = A(0)
    for k in (1, 2):
        ell = 1 / (2 * k * c * (H if k == 2 else A(1)))
        phase = ell * (2 * H * H - 1 if k == 2 else H)
        rerr = 30 * step * (1 + 2 * cr) * (1 + cr**2 / 2 + cr**4 / 8 + A(".003")) ** 3
        normal = (((4 * ell**2 + c**4).sqrt() + c * c) / 2 + rerr * abs(ell)).upper()
        tplus = (A(".5") - phase).abs_upper()
        tminus = (A(".5") + phase).abs_upper()
        fp = u * stay if k == 1 else u * u / 2
        fm = v * stay if k == 1 else v * v / 2
        # Two neighbours, each with factor one half.
        ag += normal * max(fp.upper(), fm.upper())
        if abs(phase) > A(".5"):
            bg += max((tplus * fp).upper(), (tminus * fm).upper())
        else:
            bg += tplus * fp + tminus * fm
    return ag.upper(), bg.upper()


def generators():
    for actual in (False, True):
        data = [estimate(i, actual) for i in range(10000)]
        a, b = map(max, zip(*data))
        assert ((a + b) * tau).exp() < (8000 if actual else 6)
        print("actual" if actual else "scaled Hilbert", a, b, ((a + b) * tau).exp())


def check():
    h = tau * step
    assert A(".44").cosh() / (A(".44").cosh() - 1) < A("11.2")
    assert 1 / (A(".24").exp() - 1) + 1 / (A(".44").exp() - 1) < A("5.5")
    assert 2 * 30000 * A("11.2") * A("6.5") + 12 * 40000 < 5000000
    assert A(5000000) * 8000 * A("1.5") * 30000**2 * A(30000).sqrt() < 10**22
    g = A(".000004")
    assert ((A(30000) / (1 - 30000 * g) + 1) ** -1 - g) ** -1 < 40000
    assert 4500 * 6 * A("1.10") < 30000

    def pressure(a):
        return a * h + (a * h) ** 2 / 2

    assert (1 + pressure(2600)) * (1 + pressure(2300)) < A("1.5")
    assert (1 - pressure(101) * (8 * A(".034")).exp()) ** (-2) < A("1.1")
    assert pressure(855) < A(".06")
    assert 5 * A(101).sqrt() * (step + 301 * (101 * step) ** 2) < 1
    # Low-order phase deficit.
    s = A(".85")
    assert 1 / s**2 / 2 + A("2.4") / s + A("2.1") < A("5.63")
    assert A("1.001") * (A("1.23") * 35 * tau + 3) / (s * s + A(".25")).sqrt() < 83
    assert s * A.pi() / 6 > A(".445")
    assert A(".425") * 166 / 166 < A(".426")
    assert 1 + A(".425") * A("5.63") / 166 < A("1.015")
    assert A(".445") / 50 / (A("1.015") + A(50) / 332 + A(".426") / 50) > A(".0074")
    # Lower bounds for the squared profile.
    t = A(".0074")
    assert (1 + A(".012")) / (1 + 2 * A(".012")) ** 2 > A(".964")
    assert 300 * (A(".964") * A(".987")) ** 2 * t**4 / (t * t + A(".0001")) > A(70) / 14000
    w = A(".012")
    assert 300 * (A(".76") * A(".88")) ** 2 * w**4 / (w * w + A(".0001")) > A(70) / 14000
    assert 300 * (A(".076") * A(".56")) ** 2 * A(".99") > A(2000) / 14000
    assert A(".499") ** 2 > A(2000) / 14000
    assert A(".32") ** 2 > A(80) / 14000
    assert A("2e-6") < g
    assert 70 * 180000 * (-A(".44") * 111).exp() < A("2e-6")
    assert 70 * 180000 * (-A(".44") * (A(".4") * A(180000).sqrt() - 55)).exp() < A("2e-6")
    assert 2000 * 30000 * (-A(".24") * A(".09") * 30000).exp() < g
    assert (A(".24") * 2700 - 22) > 8 * (A(2700) / 50).log()
    assert 14000 * A(-22).exp() + A("1e-90") < g
    assert 10**20 * 30000**2 * (-A(".24") * A(".267") * 30000).exp() < A("1e-90")
    print("All restoration bounds passed.")


if __name__ == "__main__":
    generators()
    check()
