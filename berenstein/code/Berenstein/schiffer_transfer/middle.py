"""Replay the balanced certificates from dyadic trial data."""

import argparse
import csv
import json

from balance_fit import pairs
from balance_inverse import check
from balance_trial import HERE, ROOT, A, job, shape

if not __debug__:
    raise RuntimeError("Assertions required")


def verify(n, mode=0, band=60, order=48):
    assert type(n) is int and 180 <= n <= 899
    assert 0 <= mode <= 99
    path = ROOT / f"{n}_{mode}.json"
    data = json.loads(path.read_text(encoding="ascii"))
    K, Q, prec = [data[key] for key in ("K", "Q", "prec")]
    assert all(type(v) is int for v in (K, Q, prec))
    assert 64 < K <= 600 and 32 <= Q <= 200 and 256 <= prec <= 1500
    f, h, bounds, a = job(n, K, Q, prec, data)
    assert f.n == n and abs(f.d) > A("1e-8")
    caps = list(map(A, ["1.65", "3.8", "12", "2.60", "6", "24", "2.10", "4.50"]))
    vals = shape(a)
    assert all(0 <= x < c for x, c in zip(vals, caps)), "shape"
    stress = max((x / c).upper() for x, c in zip(vals, caps))
    assert all(x >= 0 for x in bounds)
    F = sum(bounds[1:])
    total = F + bounds[0]
    I = (n + 1) // 2
    J = I + 85
    assert J * 40 <= 39 * n
    cert = check(n, f.R, h, J, pairs(n, f.R, J), low=I, K=band, Q=order)
    L = cert.inverse.max(A(1))
    C = cert.leakage
    assert L > 0 and 0 <= C < 10, "leakage"
    first = 11 * L * total + 250 * (1 + 9 * C) * F
    price = first * L * A("2e14")
    assert price < 1, ("residual", float(price), float(L), float(C), float(total))
    return [float(x) for x in (price, total, L, C, cert.defect, stress, abs(f.d))]


def check_row(row):
    return verify(*(int(row[key]) for key in ("n", "mode", "band", "order")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", type=int, nargs="+")
    parser.add_argument("--csv", default="middle.csv")
    args = parser.parse_args()
    with (HERE / args.csv).open(newline="") as fp:
        cases = list(csv.DictReader(fp))
    ns = {int(row["n"]) for row in cases}
    assert cases and len(cases) == len(ns)
    assert not args.subset or set(args.subset) <= ns
    for row in cases:
        n = int(row["n"])
        if not args.subset or n in args.subset:
            print(n, *(format(x, ".10g") for x in check_row(row)), flush=True)
