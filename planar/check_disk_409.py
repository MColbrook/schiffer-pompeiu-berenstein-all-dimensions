"""Integer certificate for the disk data in Section 2. Standard library only."""

from fractions import Fraction as Q
from math import factorial


N, K = 409, 11
CENTER = Q("2426.094772165334790")
RAD = Q(1, 10 ** 15)
R_LO, R_HI = CENTER - RAD, CENTER + RAD
SCALE = 10 ** 1200
TERMS = 4000


def bessel(m, r):
    """Enclose J_m(r) for one exact positive rational argument."""
    assert m >= 0 and r > 0 and TERMS % 2 == 0
    u, v = (r / 2).as_integer_ratio()
    # Positive term magnitudes. Integers lo and hi include the factor SCALE.
    lo = SCALE * u ** m // (v ** m * factorial(m))
    hi = lo + 1
    a, b = 0, 0
    for k in range(TERMS):
        if k % 2:
            a, b = a - hi, b - lo
        else:
            a, b = a + lo, b + hi
        w = v * v * (k + 1) * (m + k + 1)
        lo = lo * (u * u) // w
        hi = -((-hi * (u * u)) // w)
    # The next term is positive. All subsequent ratios decrease to zero.
    assert u * u < w
    b += hi
    assert 0 <= b - a < SCALE // 10 ** 40
    return Q(a, SCALE), Q(b, SCALE)


def at_root(m):
    # The integer-order Fourier integral gives |J_m'(x)| <= 1 for real x.
    a, b = bessel(m, CENTER)
    return a - RAD, b + RAD


def slope(j):
    """Enclose B_j/A_j for the first five nonconstant harmonics."""
    m = j * N
    denom, numer = at_root(m), at_root(m + 1)
    assert denom[0] * denom[1] > 0
    quot = [u / v for u in numer for v in denom]
    return (m + 1) / R_HI - max(quot), (m + 1) / R_LO - min(quot)


def verify():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert 2426 < R_LO < R_HI < 2427
    assert 5 * N < R_LO and R_HI < 6 * N
    assert K * N < 2 * R_LO and 2 * R_HI < (K + 1) * N
    assert bessel(1, R_LO)[1] < 0 < bessel(1, R_HI)[0]
    slopes = {j: slope(j) for j in range(1, 6)}
    a, b = slopes[1]
    assert a <= b < 0
    assert Q("9.25515e-6") < -1 / a <= -1 / b < Q("9.25516e-6")
    a, b = slopes[2]
    assert Q("-1.54831") < a <= b < Q("-1.54830")
    assert max(map(abs, slopes[3])) < Q("5.16")
    for j in range(2, 6):
        assert 1 + max(map(abs, slopes[j])) ** 2 < 36
    # At j=0 the slope is 1/R. For 6 <= j <= K use positivity and
    # monotonicity up to r=R, giving 0 < B_j/A_j <= (j*N+1)/R.
    assert 1 + ((K * N + 1) / R_LO) ** 2 < 36
    print("J_1 has opposite signs at 2426.094772165334789 and 2426.094772165334791.")
    print("N = 409, K = 11. Verified d, q, |B_3/A_3| < 5.16 and Q < 6.")


if __name__ == "__main__":
    verify()
