"""Rational estimates for the shared strip in dimensions 3 through 199."""
from fractions import Fraction as Q
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "planar"))
from strip_bounds import ANGULAR, C, at_corner, check_kernels


def verify():
    check_kernels()
    # R > 3450000, n/R < .000015 and A = ceil(4 R).
    assert 4 * 3450000 > 4851
    assert Q(".000015") / 4 < min(ANGULAR - 1, Q(1, 4851))
    assert 4 + Q(1, 3450000) < Q("4.001")
    L, f = Q(".00241"), Q(".0005")
    assert Q("4.001") * Q(".0006") < L
    value, (dL, dv, df, dk) = at_corner(L, L, f, f)
    assert value < Q(".000389") < f
    assert df + dk < Q(".156")
    assert C * f / 4 == Q(".000145")
    assert C * (dL + dv) / (1 - df - dk) < Q(".164")
    print("Forcing < .000389. Lipschitz bound .156.")
    print("High height at most .000145. Lipschitz bound .164.")


if __name__ == "__main__":
    verify()
