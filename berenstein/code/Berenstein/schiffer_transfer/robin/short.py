"""Order-44 polynomial and first Newton correction for p >= 30000."""

import os
import sys
from pathlib import Path
import runpy

if not __debug__:
    raise RuntimeError("Assertions required")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for key in ("TMP", "TEMP", "NUMBA_CACHE_DIR"):
    os.environ[key] = str(HERE)
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from flint import arb as A, ctx

ctx.prec = 160
P = 30000
K = 44
D = A("1.815")
W = A("1.54")
Q = A("1.774")


def make_table():
    program = ROOT / "expansion" / "sharpen.py"
    before = sys.argv
    try:
        sys.argv = [str(program), str(K)]
        result = runpy.run_path(str(program), run_name="__main__")
    finally:
        sys.argv = before
    h = result["h"]
    assert h.shape == (K + 1, 5 * K + 8)
    assert np.all(np.isfinite(h)) and np.all(h >= 0)
    assert np.all(h[K, 2::3] == 0) and np.all(h[K, 3 * K + 2 :] == 0)
    assert all(np.all(row[3 * k + 3 :] == 0) for k, row in enumerate(h))
    return h


def shape_bounds(h):
    from shape import verify, masses

    verify(h)
    masses(h)
    masses(h, True)
    # controlled/height.py has fixed loops over 77 rows and 231 columns.
    padded = np.pad(h, ((0, 76 - K), (0, 231 - h.shape[1])))
    check = runpy.run_path(str(ROOT / "controlled" / "height.py"))["check"]
    check(padded)
    ctx.prec = 160
    # Check the degree-two entry of the first correction on the complex b tube.
    # |13/4-2b^2|^2 <= (13/4+2(Im b)^2)^2.
    assert -13 + 4 * A(".384") ** 2 + 8 * A(".1") ** 2 < 0
    assert D * (A("3.27") + 5 * D / 8) < 8
    # Exact seed at grade K and all later grades, at radius 2.5.
    seed = 12 * (A(1000) / P) ** K / (1 - A(1000) / P)
    assert P**2 * seed < A("1e-18")
    assert 12 / (1 - A(1000) / P) < 20
    assert 4 / (1 - A(8) / P) < 5

    def mass(r, a):
        return (
            sum(
                A(float(h[k, j])) * (A(2048) / P) ** k * r**j * j**a
                for k in range(1, K + 1)
                for j in range(3 * k + 3)
            )
            + seed * 2**a
        )

    r = A("2.5")
    L0, L1 = mass(r, 0), mass(r, 1)
    assert L0 * P < 250 * D and L1 * P < 550 * r * D
    assert D * r**2 / 2 + L0 < A("5.7") and D * r + L1 / r < 5
    assert A(".5") - 2 * L0 / D > A(".48")
    r = A("2.04")
    for a, cap in enumerate(("2.2", "4.5", "10")):
        value = 2**a * r**2 / 2 + mass(r, a) / D
        print("Shape", a, value.str(9))
        assert value < A(cap)


def residual(h):
    from saturation import estimate

    assert Q**2 * 43 > W**2 * 57
    # The returned bound includes the double sum and the tails with exponent ten.
    b = estimate(h, "1.774", "1.54", False)
    assert b < A("7.43924e-48")
    H = K + 1
    m = 800 - 2 * K
    assert m == 712 and H == 45
    # Both infinite tails allow the same t^{-45} as the double sum.
    z = Q / A("2.5") * (A(2004) / P).exp()
    r = z * (1 + A(1) / 800) ** H
    w = Q / A("2.5")
    s = w * (1 + A(1) / m) ** (H + 1)
    assert r < 1 and s < 1
    tail1 = 20 * A(7).exp() * z**800 / (1 - r)
    tail2 = 2 * A(24).exp() * w**m * (m + 1) / (1 - s)
    assert tail1 + tail2 < A("2e-91")
    assert b + tail1 + tail2 < A("7.45e-48")
    # Raw angular tails at radius 2.5.
    y = A("5.7")
    assert A("1.15") * y / (1 - A(".005") * y) < 7
    assert 1 + (2 * 800 / P + 1 / A(P)) / (2 - A(".004") * A("4.45")) < A("1.08")
    a = (1 + A(".284") * A("2.5") + A("2.5") ** 2) * (5 / (P - (5 + y) / 2)) ** 2
    assert a < A(".5")
    # f''=(2p-1)f'/rho + ((lambda-(2p-1))/rho^2-1) f.
    assert 2 * P / (2 * P - y) + 1 + (8 * P**2 + 2 * P) / (2 * P - y) ** 2 < A("4.1")
    assert A("4.1") * y < 24
    print("Weighted residual at t=1", b.str(13), "additional tails", tail1.str(5), tail2.str(5))


def inverse_bound():
    # (R1), (R3), and the scaled Schur estimate.
    shear = (A(17).sqrt() + 1) / 4
    assert shear < A("1.281")
    coeff = 12 * 40000 + A(1) / 4
    assert coeff < 480001
    b = A("1.281") * 8000 * A("1.5") * 480001 * P**2 * A(P).sqrt()
    print("V inverse constant", b.str(11))
    assert b < A("1.16e21")
    assert b * 39200 * A("1.5e-26") < A(".68208")
    assert A("1.281") * 4500 < 5765


def hessian():
    p = A(P)
    z = A("2.04")
    a = A("1.5e-26")
    assert 1 + (A(1) / A(".0069") / 2 / A(1).exp()).sqrt() < 7
    assert A(".0069").exp() < A("1.007")
    # Standard extension of V, with no loss factor in this calculation.
    assert (W + 1 / (4 * W)) * A("1.152") < z
    assert A("1.152") ** 2 * 43 > 57
    eps = A("1e-18")
    assert 7 * p * a < eps
    h = A("4.01")
    Dg = A(".00028")
    b = A(".284")
    poly = 1 + b * z + z**2
    assert D * (A("2.2") + eps / p) < h
    assert A("4.5") + poly * 10 / (p * z**2) + 2 * eps < A("4.6")
    assert A("4.6") * D / p < Dg
    S = poly * (A("4.5") / z) ** 2 + 2 * A("4.5") * 4 * eps + 8 * eps**2
    assert S < 30
    S = 30 * (D / p) ** 2
    rho = 2 * p - h
    C = A("1.00035")
    assert (1 - h / (2 * p)) ** -2 < C
    assert C * S < A("2e-7")
    B = A("1.001")
    assert (1 - C * S) ** -1 < B
    B1 = B * C * (2 * Dg + S / rho)
    B2 = B * (C * (2 + 8 * Dg / rho + 3 * S / rho**2) + B1**2)
    assert B1 < A(".001") and B2 < A("2.01")
    nu = A("1.13")
    assert A("1.25") + A("2.25") * ((1 - 6 / (2 * p)) ** -2 - 1) < A("1.26") < nu**2
    assert B * (h * p / rho).exp() < 8
    assert p / rho < A(".501") and (p / rho) ** 2 < A(".251")
    F = A("1.5") * 8 * (nu * h).exp()
    assert F < 1200 and F * (nu + A(".501")) < 1900
    assert F * (A("1.26") + 2 * nu * A(".501") + A(".251")) < 3100
    assert B * 3100 + 2 * A(".001") * 1900 + A("2.01") * 1200 < 5600
    print("Area derivatives", B1.str(10), B2.str(10), "Hessian", 7 * 5600)


def newton():
    inv = A("1.16e21")
    a = A("1.5e-26")
    f = A("7.45e-48")
    theta = inv * 39200 * a
    image = inv * f / a + theta / 2
    assert 116 * 39200 * 15 == 68208 * 1000
    assert image < A(".917174")
    assert inv / (1 - theta) < A("3.65e21")
    print("Newton derivative and image", theta.str(10), image.str(10))


if __name__ == "__main__":
    h = make_table()
    shape_bounds(h)
    residual(h)
    inverse_bound()
    hessian()
    newton()
    print("All order-44 reference checks passed.")
