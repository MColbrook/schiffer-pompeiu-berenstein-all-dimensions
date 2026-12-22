"""Match rounded verification tables to their input rows and report maxima."""

import argparse
import csv
import math
from pathlib import Path

from verify_range import FIELDS, HERE, NAMES, coverage


def records(folder, name, rows, fields):
    """Match every input row in order, including the numerical parameters."""
    path = folder / f"verify_{Path(name).stem}.log"
    with path.open(newline="", encoding="utf8") as f:
        data = csv.DictReader(f)
        assert data.fieldnames == [*rows[0], *fields], path
        results = {}
        for source, row in zip(rows, data, strict=True):
            assert None not in row and all(row[key] == value for key, value in source.items()), row
            n = int(row["n"])
            values = {key: float(row[key]) for key in fields}
            assert all(math.isfinite(x) and x >= 0 for x in values.values()), n
            assert n not in results, n
            results[n] = values
    return results


def maxima(title, data, columns):
    print()
    print(f"{title} ({len(data)} dimensions)")
    print(f"{'Quantity':<27} {'Maximum':>16} {'n':>5}")
    for key, name in columns:
        high, n = max((values[key], n) for n, values in data.items())
        print(f"{name:<27} {high:16.10g} {n:5d}")


def report(folder):
    groups = coverage()
    uniform = (folder / "uniform_checks.log").read_text(encoding="utf8").splitlines()
    assert uniform[-1] == "Uniform checks and dimension 2 passed."
    assert "504 exact Jacobi rows verified" in uniform
    assert any(line.startswith("plane beta, error, signs") for line in uniform)
    assert not any("Traceback" in line for line in uniform)
    tables = [records(folder, *args) for args in zip(NAMES, groups, FIELDS, strict=True)]
    surface = {n: row for data in tables[:3] for n, row in data.items()}
    pair, balanced = tables[3:]
    assert set(surface) == set(range(3, 149))
    print("Berenstein verification in dimensions 2 through 899")
    print("The uniform inequalities and the planar example passed.")
    print("All 897 remaining rows match their prescribed inputs.")
    print("The figures below are rounded. The interval tests use the unrounded bounds.")
    maxima(
        "Surface estimates",
        surface,
        [
            ("L", "L"),
            ("W", "W"),
            ("Z", "Z"),
            ("error", "Scalar error"),
            ("height", "Height"),
            ("size", "Size"),
        ],
    )
    maxima(
        "Primary harmonic",
        pair,
        [
            ("error", "Scalar error"),
            ("ordinary", "Ordinary spectral radius"),
            ("auxiliary", "Auxiliary spectral radius"),
            ("W", "W"),
            ("Z", "Z"),
            ("inverse", "Inverse"),
            ("size", "Size"),
            ("height", "Height"),
            ("curvature_ratio", "Curvature ratio"),
            ("Qo", "Ordinary window"),
            ("Qk", "Exceptional window"),
            ("F", "Diagonal correction"),
            ("selected", "Exceptional rows"),
        ],
    )
    marked = [str(n) for n in sorted(pair) if pair[n]["selected"]]
    print("Dimensions with exceptional rows")
    print(", ".join(marked))
    maxima(
        "Balanced polynomials",
        balanced,
        [
            ("scaled_error", "Scaled error"),
            ("data_error", "Combined data error"),
            ("inverse", "Inverse"),
            ("omitted_columns", "Omitted columns"),
            ("inverse_residual", "Inverse residual"),
            ("height_ratio", "Height ratio"),
            ("detuning", "Absolute detuning"),
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs",
        type=Path,
        default=HERE,
        help="directory produced by verify_range.py --verify --logs",
    )
    report(parser.parse_args().logs)
