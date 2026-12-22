"""Exact arithmetic for the 409-fold planar example. Standard library only."""
from fractions import Fraction as Q
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_disk_409 import N, K, R_LO, R_HI, verify as verify_disk
from strip_bounds import C, at_corner, check_kernels, exp_bounds

T = Q(".0073")
RHO = Q("1.5e-6")
TAIL = Q("5e-7")
S_WEAK = Q(".008")
LIP_WEAK = Q(".05")
ALPHA = Q(".00042")
D_LO, D_HI = Q("9.25515e-6"), Q("9.25516e-6")
Q_LO, Q_HI = Q("1.54830"), Q("1.54831")  # bounds on -q
T_LO, T_HI = Q(".006911"), Q(".006922")


def check_columns():
    """Linear estimates, extension and Taylor coefficient bounds."""
    check_kernels()
    assert exp_bounds(1)[1] ** 2 < 8
    assert 2 * R_LO > 4851
    # Bound the radial coefficient on the complex unit disk by variation.
    assert ((K * N) ** 2 + 1) / R_LO ** 2 < Q("3.5")
    assert Q("2.5") + Q("3.5") * ((R_LO / (R_LO - 1)) ** 2 - 1) < 3
    assert Q(3, 2) + 1 / (R_LO - 1) < 2
    assert (3 + 6 / R_LO) / 6 < 1
    assert Q(".00041") < 1 / R_HI < 1 / R_LO < ALPHA
    assert 3 * N < R_LO and 1 + 1 / R_LO ** 2 < Q("1.000001") and 2 / R_LO < Q(".001")
    assert 1 + Q_HI ** 2 < 4 and 1 + Q("5.16") ** 2 < 36
    assert 1 + D_HI ** 2 < Q("1.001") ** 2
    ell = Q("1.000001")
    assert (ell + 6 * ALPHA) / 6 < Q(".17")
    for slope, bound in [(Q("5.16"), Q(".22")), (Q("1.55"), Q(".066"))]:
        assert (Q(".001") + ell * (ALPHA + slope)) / 24 < bound
    assert (ALPHA + D_HI) / 6 < Q(".00008")
    assert (1 + D_HI * (Q(".001") + ALPHA)) / 24 < Q(".042")
    assert 8 * Q("1.001") / 5 < Q("1.61")
    print("Verified the strip columns and the moment coefficient bounds.")


def height_majorant(s):
    return 6 * (s * s / 2 + s ** 3 + 8 * s ** 4 / (1 - s))


def height_derivative(s):
    return 6 * (s + 3 * s ** 2 + 8 * s ** 3 * (4 - 3 * s) / (1 - s) ** 2)


def check_iteration():
    # The low height is determined by a contraction for each forcing.
    strong, weak = Q("1.05"), Q(".05")
    L1, v1, f1, k1 = Q(".045"), Q(".007"), Q(".073"), Q(0)
    L2, v2, f2, k2 = Q(".016"), Q(".002"), Q(".005"), Q(".0001")
    for slope, L, v, k, lip in [(strong, L1, v1, k1, Q(".15")), (weak, L2, v2, k2, LIP_WEAK)]:
        s = L / 2
        primary = T * exp_bounds(slope)[1]
        assert primary + height_majorant(s) + C * k / 2 < s
        assert primary * N / R_LO + 2 * height_majorant(s) < v
        assert height_derivative(s) < lip < 1
    assert S_WEAK == L2 / 2
    assert C * LIP_WEAK / (1 - LIP_WEAK) < Q(".062")

    # Strong projected forcing and full forcing in the weaker norm.
    b1, grad = at_corner(L1, v1, f1, k1)
    assert b1 < Q(".06602") < f1 and grad[2] < Q(".584")
    b2, (dL, dv, df, dk) = at_corner(L2, v2, f2, k2)
    assert b2 < Q(".00368") < f2
    assert df + dk + Q(".062") * (dL + dv) < Q(".710")
    assert Q(".00368") + RHO < f2 and RHO < k2
    assert Q(".06602") / exp_bounds((strong - weak) * (K + 1))[0] + Q(".710") * RHO < RHO
    assert C * RHO / 2 / exp_bounds(weak * (K + 1))[0] < TAIL
    print("Projected forcing < .06602. Full forcing < .00368.")
    print("Lipschitz bounds .584 and .710. High height < 5e-7.")


def check_sign():
    lip, tail = LIP_WEAK, TAIL
    V, h = Q(".000025"), Q(".00733")
    W, W3, delta = Q("2.6e-6"), Q("5e-7"), Q("4.3e-9")
    assert T ** 3 + 48 * T ** 4 / (1 - T) + lip * V + tail < W
    assert (ALPHA + Q_HI) * T ** 2 / 4 + W < V and T + V < h
    assert (
        Q("2.58") * (T * V + V ** 2)
        + Q(".17") * (T ** 3 / 4 + 3 * h ** 2 * V)
        + Q(".22") * h ** 4
        + 10 * h ** 5 / (1 - h)
    ) < W3
    assert (
        Q(".775") * (T * W3 + V ** 2)
        + Q(".17") * 3 * h ** 2 * V
        + Q(".066") * h ** 4
        + Q("3.2") * h ** 5 / (1 - h)
    ) < delta
    err = Q("8e-11")
    assert (
        T * delta
        + (V * W3 + W ** 2) / 2
        + Q(".00008") * 3 * h ** 2 * V
        + Q(".042") * 4 * h ** 3 * V
        + Q("1.61") * h ** 5 / (1 - h)
    ) < err
    assert 0 < T_LO < T_HI < T
    beta_lo = (Q_LO - ALPHA) / 8
    beta_hi = (Q_HI - Q(".00041") + D_HI) / 8
    left = -D_LO * T_LO + beta_hi * T_LO ** 3 + err
    right = -D_HI * T_HI + beta_lo * T_HI ** 3 - err
    assert left < -Q("1.5e-11") and right > Q("2.7e-11")
    print("Cubic remainder < 8e-11.")
    print("M1/B1 < -1.5e-11 at 0.006911 and > 2.7e-11 at 0.006922.")
    e, _ = exp_bounds(1)
    assert N ** 2 * (T + K ** 2 * V + 1600 / e ** 2 * C * RHO / 2) < 1760 < R_LO - 1
    assert Q("2.84e-6") < T_LO / R_HI < T_HI / R_LO < Q("2.86e-6")
    print("Verified curvature bound < 1760 and 2.84e-6 < t/R < 2.86e-6.")


if __name__ == "__main__":
    verify_disk()
    check_columns()
    check_iteration()
    check_sign()
    print("Planar arithmetic checks passed.")
