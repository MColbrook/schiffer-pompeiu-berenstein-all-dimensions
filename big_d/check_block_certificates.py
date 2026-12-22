"""Recheck the 800 block fits and the common spectral and trace test.

Input columns contain integers only. Each row is a self-contained Arb fit.
Floating-point diagnostics in the output are never used for acceptance.
"""

import argparse
import csv
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

if not __debug__:
    raise RuntimeError("Enable assertions")
BASE = Path(__file__).resolve().parent
TABLE = BASE / "block_parameters.csv"
RECORD = BASE / "verification_small" / "transfer.jsonl"
COLUMNS = "n,endpoint,J,level,bi,K,L,q,m,gi,mi,bits".split(",")


def digests():
    return {
        name: hashlib.sha256((BASE / name).read_bytes()).hexdigest()
        for name in (
            TABLE.name,
            "block_monomial.py",
            "block_endpoint.py",
            "check_block_certificates.py",
        )
    }


def inputs():
    with TABLE.open(newline="", encoding="ascii") as f:
        read = csv.reader(f)
        assert next(read) == COLUMNS
        rows = [list(map(int, row)) for row in read]
    assert [r[0] for r in rows] == list(range(200, 1000))
    for n, endpoint, J, level, bi, K, L, q, m, gi, mi, bits in rows:
        assert endpoint in (0, 1) and J == (level * n + 19) // 20
        assert 10 <= level <= 15 and 120 <= bi <= 150 and gi >= bi
        assert 2 <= K < J and 2 <= m <= L and L >= K and bits >= 100
    return rows


def calculate(row):
    from block_endpoint import endpoint
    from block_monomial import cert

    n, second, J, level, bi, K, L, q, m, gi, mi, bits = row
    run = endpoint if second else cert
    return [n, *run(n, K=K, L=L, q=q, m=m, gi=gi, mi=mi, level=level, bi=bi, bits=bits)]


def records():
    import math

    with RECORD.open(encoding="ascii") as fp:
        meta, *data, end = map(json.loads, fp)
    assert meta == digests() and end == {"passed": 800}
    assert sorted(row[0] for row in data) == [r[0] for r in inputs()]
    for n, d, e, eb, zv, zh, move, cond, s, ratio in data:
        assert all(map(math.isfinite, [d, e, eb, zv, zh, move, cond, s, ratio]))
        assert 0 < abs(d) < 1.815 and 0 <= move < 0.00005 and s > 1e-9
        assert min(e, eb, zv, zh, cond, ratio) >= 0 and max(e, eb, cond) < 1 and ratio < 0.58
    print("Verified 800 records and program digests.")
    print("Largest reported common-test ratio", max((r[-1], r[0]) for r in data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--records", action="store_true")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    if args.records:
        records()
        sys.exit()
    rows = inputs()
    if args.sample:
        sample = {
            200,
            201,
            205,
            206,
            210,
            212,
            213,
            211,
            215,
            243,
            361,
            362,
            380,
            599,
            600,
            601,
            998,
            999,
        }
        rows = [r for r in rows if r[0] in sample]
        for r in rows:
            r[-1] += 64
    else:
        RECORD.parent.mkdir(exist_ok=True)
    with Pool(args.workers) as pool:
        if args.sample:
            for result in pool.imap_unordered(calculate, rows):
                print(result, flush=True)
        else:
            with RECORD.open("x", encoding="ascii") as out:
                print(json.dumps(digests()), file=out, flush=True)
                for count, result in enumerate(pool.imap_unordered(calculate, rows), 1):
                    print(json.dumps(result), file=out, flush=True)
                    if count % 25 == 0:
                        print(count, "certificates passed.", flush=True)
                print(json.dumps({"passed": count}), file=out)
            records()
    print(len(rows), "Arb fits and common tests passed.")
