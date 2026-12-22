"""Common completion checks for n = 3,...,199. See Sections 3 to 5.

This script propagates all primary pairs and tests the CSV bounds.
Full window scans and validation of the entries are in the family programs.
"""
import csv
from fractions import Fraction as Q
from math import factorial
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions are required")

ROOT = Path(__file__).resolve().parent


def primary(n, N, k):
    from bessel_integer_scan import data, floor, arb
    from verify_more_schiffer_labels import scan
    from verify_finite_return import signed_data

    if 4 <= n <= 45:
        R, d, _, _ = scan(n, N, k, limit=2 * N)
    elif n >= 147:
        R, _, _, d = signed_data(n, N, k)
    else:
        R, _, _, d = data(n, N, k)
    J = floor(4 * R) + 1
    assert J - 1 < 4 * R < J and J >= 4200 * N
    assert 0 < 3 * k < R
    assert 3450000 < R < 2 ** 36 and n < arb("1.5e-5") * R
    assert 100 <= N < 2 ** 21 and J + n < 2 ** 39
    assert arb("1e-30") < abs(d) < arb("1e-7")


def inputs():
    from verify_two_sum_labels import TESTS

    N3, k3 = 18040, 10991985
    primary(3, N3, k3)
    covered = {3}
    tables = [("finite_recovery_labels.csv", range(4, 46))]
    tables += [(name, dims) for _, name, dims in TESTS]
    tables += [("finite_return_147_199.csv", range(147, 200))]
    heights = [Q(".00004127"), Q(0), Q(0)]
    # Physical degree N is the second column even for the equal split.
    ratios = [(heights[0] * N3 ** 2 / k3, 3)]
    margins = []
    for name, dims in tables:
        with (ROOT / name).open(encoding="ascii", newline="") as fp:
            rows = list(csv.reader(fp))[1:]
        assert [int(row[0]) for row in rows] == list(dims)
        for row in rows:
            n, N, k = map(int, row[:3])
            assert n not in covered
            covered.add(n)
            primary(n, N, k)
            if n < 147:
                assert int(row[-3]) <= 600000
                h = Q(int(row[-2]), 10 ** 7)
            else:
                r, cap = map(Q, row[7:9])
                assert 0 < r < 1 and cap >= Q(".0001")
                h = Q(int(row[-1]), 10 ** 8)
                margins.append(r * (1 - r / 2) - Q(int(row[-2]), 10 ** 8))
            assert 0 < h < Q(".00046")
            ratios.append((h * N ** 2 / k, n))
            idx = int(n >= 46) + int(n >= 147)
            heights[idx] = max(heights[idx], h)
    assert covered == set(range(3, 200))
    assert heights == list(map(Q, (".00004380", ".00004780", ".00045630")))
    top, which = max(ratios)
    assert top < Q(".79") and which == 199
    assert len(margins) == 53 and min(margins) == Q(".00198804")
    print("197 primary propagations verified. All |d| > 1e-30.")
    print("Height upper bounds 0.00004380, 0.00004780, 0.00045630.")
    print("Great-circle criterion verified. R > 3k and max N^2 h/k < 0.79, at n = 199.")
    print("Smallest certified endpoint margin in the final family 0.00198804.")


def constants():
    # e > 2. Use 2^floor(a*4200) as a lower bound for exp(a*z).
    def tail(a):
        return Q(1, 2 ** int(Q(a) * 4200))

    cap, gap = Q(".0001"), Q(".15")
    assert (1 - gap) / cap < 10 ** 4
    assert 1 + 3 * Q("1.65") / cap < 50000
    assert 50001 / gap ** 2 < 3 * 10 ** 6
    assert 2 ** 39 * 3 * 10 ** 40 * tail(".13") < 1
    assert tail(".13") < Q("1e-30")
    assert Q(".60") * Q(".4") ** 3 < Q(".04")
    assert Q(".625") - Q(".60") > Q(".0019")
    # Derivatives in the pole norm, using m |c_m| <= exp(5) < 149.
    e_upper = Q("2.719")
    assert sum(Q(1, factorial(i)) for i in range(9)) + Q(10, 9 * factorial(9)) < e_upper
    assert e_upper ** 5 < 149 and e_upper < Q("1.65") ** 2
    s = Q(".00046")
    assert s + 149 * s ** 2 / (1 - s) < Q(".001")
    assert 1 + 149 * ((1 - Q(".003")) ** (-2) - 1) < 2
    assert 1 + (4 + Q("1.5e-5") + Q(1, 3450000)) ** 2 < 25
    decay = Q(".405") / 2 - Q(".13")
    assert decay == Q(".0725")
    assert (tail(decay) + Q(".005")) / (1 - Q(".005")) < Q(".006")
    assert s + tail(".35") < Q(".0006")
    assert 1 + Q(".000145") + Q(".164") < Q("1.17")
    assert s + Q("1.17") * tail(".35") < Q(".003")
    assert Q(".006") * Q(".17") + Q("1.17") ** 2 * tail(".22") < Q(".002")
    assert Q(".006") * Q(".164") + 2 * Q("1.17") ** 2 * tail(".22") < Q(".002")
    assert (Q("1.001") * Q("1.17") + Q("1.17") ** 2 * tail(".35")) / Q(".999") < 2
    assert 2 * tail(".09") < Q(".0019")
    # Bernstein on great circles. The finite height and its correction
    # are estimated at slopes .4 and .005, respectively.
    e_lower = Q("2.718")
    assert sum(Q(1, factorial(i)) for i in range(8)) > e_lower
    assert (5 / e_lower) ** 2 * Q(".79") < 3 * Q(".90")
    assert Q("1.17") * (400 * 2 ** 21) ** 2 * tail(".35") < 1
    assert (1 - Q(".90")) * 3450000 > 2
    print("Complementary inverse, signed slopes, contraction and endpoint signs verified.")


if __name__ == "__main__":
    constants()
    inputs()
