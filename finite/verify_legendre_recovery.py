"""Dimension three in the orthonormal Legendre basis."""
from bessel_integer_scan import arb, data, fast, reference, floor
import argparse


def verify(N, k, scan=fast):
    R, C, last, d = data(3, N, k, signed=True)
    q0, peak = scan(3, N, last, C)
    q = peak + 7 * (N + 1)
    J = floor(4 * R) + 1
    z = arb(J) / N
    assert J - 1 < 4 * R < J and z >= 4200
    assert d > arb("1e-30")

    def H(a):
        return arb(".5").rising(a) / arb(1).rising(a)

    m = N // 2
    beta = arb(2 * N + 1) ** arb("1.5") * H(m) ** 3 / ((3 * N + 1) * H(3 * m))
    assert 0 < beta < 1
    u = d / beta
    # Relative displacement at the pole for the approximation H = 2 D E.
    pole = 2 * u * arb(2 * N + 1).sqrt() / R
    assert arb("6.735e-15") < pole < arb("6.745e-15")
    rho = arb("2.5")
    A = arb("4.14")
    C0 = 1 / (1 - (-arb(1) / N).exp())
    C1 = q / (1 - arb(-1).exp())
    p = u * A * C0
    L = u * (q * rho * arb(".5").exp() + arb(".015") * C1)
    L += u * A * ((12 * C0 + arb("9e-6") * C1) * p + 9 * C1 * p ** 2)
    S = u * rho ** 2 * arb(1).exp() * q0 / 2
    T = u * A ** 2 * ((4 * C0 + arb("3e-6") * C1) * p + 3 * C1 * p ** 2)
    w = arb("1.01") * (S + T) / (1 - L)
    eps = (
        u * rho ** 3 * q0 / 2
        + rho * (L * w + T)
        + w ** 2 / 2
        + A ** 2 * (arb("1e-5") * p + 3 * p ** 2)
    ) / beta
    height = u * (rho * (N + 1) * arb(".4").exp() + w * (1 + 10 * N / arb(1).exp()))
    curvature = u * (
        rho * (N + 1) * N ** 2 + w * ((6 * N) ** 3 * arb(-3).exp() + (4 * N) ** 2 * arb(-2).exp())
    )
    print(N, k, q, q0, *[v.str(10) for v in (R, d, beta, p, L, w, eps, height, curvature, pole)])
    assert p < arb(".002") and L < arb(".8") and 0 < w < arb(".015")
    assert eps < arb(".6") and height < arb("6e-5") and curvature < R / 2
    assert p < arb(".00004576") and L < arb(".373") and w < arb(".001153")
    assert eps < arb(".224") and height < arb(".00004127") and curvature < 9036
    return q, q0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="use Python integers")
    args = parser.parse_args()
    scan = reference if args.reference else fast
    assert verify(18040, 10991985, scan) == (146569641, 137718)
    print("Legendre label verified.")
