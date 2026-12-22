"""Sign bracket of the mean radius. All arithmetic uses Arb."""
from flint import arb, ctx

if not __debug__:
    raise ValueError("Assertions must be enabled")
ctx.prec = 256
PI = arb.pi()
S = 1 << 120
B = 210
ERR = 1 << 62


def floor(x):
    return int(x.floor().unique_fmpz())


def mean(n, k):
    mu = arb(n) / 2
    beta = PI * (k + (n - 1) / arb(4))
    assert beta > 1000 and mu ** 2 < beta - 1
    r = beta - (mu ** 2 - arb(1) / 4) / (2 * beta)
    for _ in range(5):
        f = r.bessel_j(mu)
        r = (r - f / (r.bessel_j(mu - 1) - mu * f / r)).mid()
    width = arb(2) ** -195
    a, b = r - width, r + width
    assert beta - 1 < a and b < beta
    assert a.bessel_j(mu) * b.bessel_j(mu) < 0
    return a.union(b)
