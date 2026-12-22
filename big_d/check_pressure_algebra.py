"""Exact algebra in Supplement D6 and D7. Run with assertions enabled."""
from sympy import Rational, cancel, diff, expand, symbols

if not __debug__:
    raise RuntimeError("Enable assertions")


def polynomial_factors():
    """Compare the two sides word by word without commuting matrices."""
    t = symbols("t")
    X, Y, L, Q, F, G, Z, E = symbols("X Y L Q F G Z E", commutative=False)
    lhs = (1 - t * X / 2) * (Z + t * E) * (1 - t * Y / 2) - (1 + t * X / 2) * Z * (1 + t * Y / 2)
    rhs = t * ((1 - t * X / 2) * E * (1 - t * Y / 2) - X * Z - Z * Y)
    assert expand(lhs - rhs) == 0

    P, S = L ** 2 / 2 + F, Q ** 2 / 2 + G
    A, B = 1 - t * L + t ** 2 * P, 1 - t * Q + t ** 2 * S
    for polynomial, generator in ((A, L - t * F), (B, Q - t * G)):
        remainder = expand((1 + t * generator / 2) * polynomial - (1 - t * generator / 2))
        assert all(remainder.coeff(t, i) == 0 for i in range(3))

    def N(V):
        return L * V + V * Q

    D0 = E - N(Z)
    R2 = F * Z + Z * G - N(E + D0) / 2
    R3 = (N(N(E)) - L * (E - D0) * Q) / 2 + F * (L * Z + D0) + (Z * Q + D0) * G
    R4 = P * Z * S - P * E * Q - L * E * S
    R5 = P * E * S
    assert (
        expand(
            A * (Z + t * E) * B - Z - t * D0 - t ** 2 * R2 - t ** 3 * R3 - t ** 4 * R4 - t ** 5 * R5
        )
        == 0
    )
    print("Cayley identity and all five noncommutative coefficients verified.")


def outer_shifts():
    """Recompute the transverse covector directly from D1 (3) and D2 (2)."""
    c, b, z = symbols("c b z")
    H = 2 * c ** 2 - 1
    G = 2 * H ** 2 - 1
    beta = b * (1 - 1 / (4 * c ** 2)) / 2
    kappa = (5 * c ** 2 - Rational(1, 2)) / (8 * c ** 2)
    phi = {1: beta, 2: Rational(1, 2)}
    for s in (-1, 1):
        # At distance three and four both shifts have the same sign.
        # After stripping descending edges, use z for the step of sign s.
        t, w = {}, {}
        for r in (1, 2):
            k = s * r
            ell = 1 / (2 * k * c * (1 if r == 1 else H))
            t[r] = Rational(1, 2) - ell * (H if r == 1 else G)
            # Constant and epsilon*(Delta+y) coefficient on P_i' in D1.
            last, cur, dlast, dcur = 0, s, 0, 0
            for _ in range(1, 2 * r):
                last, cur, dlast, dcur = (
                    cur,
                    2 * c * cur - last,
                    dcur,
                    2 * c * dcur - dlast - c * cur,
                )
            w[r] = ell * dcur

        X = z + beta
        # The descending term cannot reach degrees three or four here.
        J = expand(-5 * X ** 2 / 8 - b * X ** 3 + 19 * X ** 4 / 16)
        for r in (1, 2):
            for l in (1, 2):
                bracket = s * l * diff(t[r] * phi[r], c) * phi[l] - s * r * t[r] * phi[r] * diff(
                    phi[l], c
                )
                J += z ** (r + l) * (bracket - phi[r] * phi[l] * w[r]) / 2
        j3 = (
            b
            * (4 * c ** 2 - 1) ** 2
            * (4 * c ** 2 - 3)
            * (10 * c ** 2 - 3)
            / (128 * c ** 4 * H ** 2)
        )
        j4 = kappa + G / (4 * H ** 2)
        assert cancel(J.coeff(z, 3) - j3) == 0
        assert cancel(J.coeff(z, 4) - j4) == 0
        U = [0, 1]
        for j in range(2, 9):
            U.append(2 * c * U[-1] - U[-2])
        ell3 = s * b * (4 * c ** 2 - 1) * (10 * c ** 2 - 3) / (256 * c ** 5 * H ** 2)
        assert cancel(j3 - s * U[6] * ell3) == 0
        chi = symbols("chi")
        ell4 = s * (1 / (4 * H ** 2) + kappa * chi) / (8 * c * H)
        assert cancel(j4 - s * U[8] * ell4 - kappa * (1 - G * chi)) == 0
    print("Both signs of shifts three and four and the regularization verified.")


if __name__ == "__main__":
    polynomial_factors()
    outer_shifts()
