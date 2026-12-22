"""Check the prescribed inputs or verify the Berenstein examples in dimensions 2–899."""

import argparse
import csv
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run Python with assertions enabled")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
NAMES = ("../labels.csv", "surface.csv", "transfer.csv", "pair_149_179.csv", "middle.csv")
SURFACE = ("L", "W", "Z", "error", "height", "size")
FIELDS = (
    SURFACE,
    SURFACE,
    SURFACE,
    (
        "error",
        "ordinary",
        "auxiliary",
        "W",
        "Z",
        "inverse",
        "size",
        "height",
        "curvature_ratio",
        "Qo",
        "Qk",
        "F",
        "selected",
    ),
    (
        "scaled_error",
        "data_error",
        "inverse",
        "omitted_columns",
        "inverse_residual",
        "height_ratio",
        "detuning",
    ),
)


def coverage():
    """Confirm that the five lists and the planar case partition 2 through 899."""
    groups = []
    seen = {2}
    for name, size in zip(NAMES, (111, 18, 17, 31, 720)):
        with (HERE / name).open(newline="") as f:
            rows = list(csv.DictReader(f))
        ns = [int(v["n"]) for v in rows]
        assert len(set(ns)) == len(ns) == size and not seen.intersection(ns), name
        groups.append(rows)
        seen.update(ns)
        if name == "middle.csv":
            expected = {f"{int(v['n'])}_{int(v['mode'])}.json" for v in rows}
            assert expected == {
                p.name for p in (HERE / "balanced_data").glob("*.json") if p.is_file()
            }
    assert {int(v["n"]) for v in groups[-2]} == set(range(149, 180))
    assert {int(v["n"]) for v in groups[-1]} == set(range(180, 900))
    assert seen == set(range(2, 900))
    return groups


def uniform():
    import angular
    import uniform_checks
    from flint import ctx

    import plane
    import verify

    ctx.prec = 160
    uniform_checks.small()
    uniform_checks.balanced()
    uniform_checks.recovery()
    angular.check_products()
    angular.check_bounds()
    ctx.prec = 288
    verify.common()
    plane.check()
    print("Uniform checks and dimension 2 passed.")


def evaluate(task):
    """Run one interval certificate in the worker's own FLINT context."""
    from flint import ctx

    group, row = task
    ctx.prec = 288
    if group == 0:
        from verify import verify
    elif group in (1, 2):
        from verify_transfer import verify
    elif group == 3:
        from pair import verify
    else:
        assert group == 4
        from middle import check_row as verify
    values = verify(row)
    assert len(values) == len(FIELDS[group])
    return [format(x, ".10g") for x in values]


def check(groups, jobs, logs):
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    text = io.StringIO()
    with redirect_stdout(text):
        uniform()
    print(text.getvalue(), end="", flush=True)
    tasks = [(i, row) for i, rows in enumerate(groups) for row in rows]
    tables = [io.StringIO() for _ in groups]
    writers = [csv.writer(t, lineterminator="\n") for t in tables]
    for writer, rows, fields in zip(writers, groups, FIELDS):
        writer.writerow([*rows[0], *fields])
    # FLINT precision is process-local. Keep the input order in the reports.
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for (i, row), values in zip(tasks, pool.map(evaluate, tasks), strict=True):
            writers[i].writerow([*row.values(), *values])
            print(row["n"], "passed", *values, flush=True)
    if logs:
        logs.mkdir(exist_ok=True, parents=True)
        (logs / "uniform_checks.log").write_text(text.getvalue(), encoding="utf8", newline="\n")
        for name, table in zip(NAMES, tables):
            path = logs / f"verify_{Path(name).stem}.log"
            path.write_text(table.getvalue(), encoding="utf8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true", help="run all interval certificates")
    group.add_argument("--smoke", action="store_true", help="check one sample from each list")
    parser.add_argument("--jobs", type=int, default=1, help="number of worker processes")
    parser.add_argument(
        "--logs", type=Path, help="write rounded tables for replay_report.py (full run only)"
    )
    args = parser.parse_args()
    if args.jobs < 1 or (args.logs and not args.verify):
        parser.error("Use a positive worker count and specify --verify when writing logs")
    groups = coverage()
    print(
        "The planar case and five input lists cover dimensions 2 through 899 exactly once.",
        flush=True,
    )
    if args.smoke:
        check([[rows[0]] for rows in groups], args.jobs, None)
        print("Sample checks passed.")
    elif args.verify:
        check(groups, args.jobs, args.logs)
        print("All 898 dimension checks passed.")


if __name__ == "__main__":
    main()
