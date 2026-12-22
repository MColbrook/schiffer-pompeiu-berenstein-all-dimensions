"""Check the planar example and the surface inequalities for labels.csv."""

import argparse
import csv
from pathlib import Path

import bounds
import plane
import products
import verify_weighted_jacobi_bound
from criteria import check
from disk import prim
from scan import fast, reference

if not __debug__:
    raise RuntimeError("Assertions required")


def common():
    verify_weighted_jacobi_bound.check()
    products.check()
    bounds.check()


def verify(row, slow=False):
    n, N, k = (int(row[key]) for key in ("n", "N", "k"))
    kind = row["family"]
    if not slow and n in (3, 6, 35):
        R, d, last, C = prim(n, N, k)
        assert reference(n, N, 4 * N, C, kind == "D") == fast(n, N, 4 * N, C, kind == "D")
    result = check(n, N, k, kind, ref=slow)
    assert result[0], (n, result)
    return result[2:8]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dimensions", type=int, nargs="*")
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    with Path(__file__).with_name("labels.csv").open(newline="") as fp:
        cases = list(csv.DictReader(fp))
    ns = [int(row["n"]) for row in cases]
    assert sorted(set(ns)) == ns and set(range(3, 102)) <= set(ns)
    assert set(args.dimensions) <= set(ns + [2])
    common()
    if not args.dimensions or 2 in args.dimensions:
        plane.check()
    for row in cases:
        n = int(row["n"])
        if not args.dimensions or n in args.dimensions:
            print(n, *(format(x, ".10g") for x in verify(row, args.reference)), flush=True)
