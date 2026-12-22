"""Check the Berenstein tables against the inputs and the counts in Sections 37 and 38."""

import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

ROOT = Path(__file__).resolve().parent / "Berenstein"
DATA = ROOT / "bridge"
TABLES = ROOT / "evidence"
SUMMARY = json.loads((TABLES / "summary.json").read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_lower():
    summary = SUMMARY["lower"]
    lines = (TABLES / "lower.log").read_text(encoding="ascii").splitlines()
    assert lines[-1] == "Verified 900 through 999."
    rows = {}
    for n, entry, s in zip(
        range(900, 1000), lines[2:-2], (DATA / "extra.jsonl").read_bytes().splitlines(), strict=True
    ):
        label, *method, bound = entry.split()
        assert n == int(label) == json.loads(s)["n"]
        assert math.isfinite(float(bound)) and Decimal(bound) > Decimal("1e-9")
        rows[n] = (" ".join(method), float(bound))
    assert Counter(r[0] for r in rows.values()) == summary["methods"]
    assert minimum(rows, 1) == summary["minimum_gap_over_tau"]
    assert len(rows) == summary["count"] == 100


def minimum(rows, k):
    value, n = min((row[k], n) for n, row in rows.items())
    return dict(n=n, bound=value)


def verify_blocks():
    kernels = [ROOT / "balanced" / name for name in ("fast.py", "fast_lu.py", "gap.py")]
    kernels.append(ROOT.parent / "big_d" / "check_balanced_lattice.py")
    sources = {f.name: digest(f) for f in kernels}
    methods = ("first band", "second band", "inertia")
    rows = {}
    additional = []
    for first in range(1000, 60000, 1000):
        rec = json.loads((ROOT / "balanced/certificates" / f"{first:05d}.json").read_bytes())
        path = DATA / "data" / f"{first:05d}.jsonl"
        assert rec["first"] == first and rec["input"] == digest(path) and rec["source"] == sources
        expected = list(range(first, first + 1000))
        assert [json.loads(s)["n"] for s in path.read_bytes().splitlines()] == expected
        assert sorted([r[0] for r in rec["certificates"]] + rec["additional"]) == expected
        additional.extend(rec["additional"])
        for n, level, m, q, gap, column in rec["certificates"]:
            assert 0 <= level <= 2 and 2 <= m <= 54 and 1 <= q <= 32
            rows[n] = methods[level], gap, column
    with (TABLES / "additional.csv").open(encoding="ascii", newline="") as file:
        for n, entry in zip(additional, csv.DictReader(file), strict=True):
            assert int(entry["n"]) == n and entry["method"] in ("reversed", "product")
            rows[n] = (
                entry["method"],
                float(entry["gap_over_tau"]),
                float(entry["reciprocal_column_over_tau"]),
            )
    assert sorted(rows) == list(range(1000, 60000))
    for _, gap, column in rows.values():
        assert math.isfinite(gap) and Decimal(gap) > Decimal("3.5e-12")
        assert math.isfinite(column) and Decimal(column) > Decimal("2e-14")
    summary = SUMMARY["finite"]
    assert Counter(r[0] for r in rows.values()) == summary["methods"]
    assert minimum(rows, 1) == summary["minimum_gap_over_tau"]
    assert minimum(rows, 2) == summary["minimum_reciprocal_column_over_tau"]
    assert len(rows) == summary["count"] == 59000
    print(f"Checked 59 blocks, including all {len(additional)} supplementary bounds.")


if __name__ == "__main__":
    script = ROOT / "schiffer_transfer/replay_report.py"
    result = subprocess.check_output([sys.executable, "-B", str(script)])
    assert result.splitlines() == script.with_name("verification.txt").read_bytes().splitlines()
    verify_lower()
    verify_blocks()
    print("The tables agree with the inputs for dimensions 2 through 59,999.")
