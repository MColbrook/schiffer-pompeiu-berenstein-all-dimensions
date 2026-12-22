"""Check the finite phase scan, transport bin cover and radial agreement records."""
from pathlib import Path
from hashlib import sha256
import re
import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions")
base = Path(__file__).resolve().parent
log_dir = base.parent / "checks"
balanced = base / "verification_balanced"


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def record(name):
    path = log_dir / (name + ".log")
    lines = path.read_text("utf8").splitlines()
    assert lines[-1] == "Exit code 0", path
    return lines[:-1]


def header(name, options=""):
    return ["python big_d/" + name + ".py" + options, "SHA256 " + digest(base / (name + ".py"))]


def scan():
    lines = record("retained_scan")
    assert len(lines) == 134 * 5 + 1
    count = 0
    initial, total = [], []
    for k, a in enumerate(range(60000, 1400000, 10000)):
        b = a + 10000
        batch = lines[5 * k : 5 * k + 5]
        assert batch[:2] == header("check_retained_scan", f" --workers 1 --start {a} --stop {b}")
        prefix = f"n in [{a},{b}), 10000 labels, "
        assert batch[2].startswith(prefix)
        detunings = int(re.fullmatch(r"(\d+) detunings", batch[2][len(prefix) :])[1])
        assert 10000 <= detunings <= 20000
        count += detunings
        result = re.fullmatch(
            r"\s*initial <= (\d+)/10\^6 at n=(\d+), total <= (\d+)/10\^6 at n=(\d+)", batch[3]
        )
        i, n, t, m = map(int, result.groups())
        assert a <= n < b and a <= m < b and i < 10500 and i <= t < 12500
        # t bounds 10^6 S/p and every half-dimension is at least a/2.
        assert t * a + 120_000_000 <= 15_000 * a
        assert batch[4] == "All requested finite loss comparisons passed."
        initial.append((i, n))
        total.append((t, m))
    assert count == 1342361 and max(initial) == (8169, 60180) and max(total) == (9581, 66800)
    assert (
        lines[-1]
        == "Labels 1340000, detunings 1342361, max initial 8169 at 60180, max total 9581 at 66800"
    )
    print("Checked the 134 disjoint phase batches, 1340000 labels and", count, "detunings.")


def transport():
    lines = record("grades_30000") + ["Exit code 0"]
    cursor, count = 0, 0
    for a in range(0, 1000, 10):
        b = a + 10
        assert lines[cursor : cursor + 2] == header("check_grades_30000", f" {a} {b}")
        assert lines[cursor + 2] == "Scalar tests passed."
        cursor += 3
        while lines[cursor].startswith("Through "):
            cursor += 1
        assert lines[cursor].startswith("End ")
        u, v, c = map(int, lines[cursor].split()[1:4])
        assert (u, v) == (a, b) and c == 2 * sum(j <= 179 or j >= 228 for j in range(a, b))
        count += c
        assert lines[cursor + 1] == "Exit code 0"
        cursor += 2
    assert count == 1904 and cursor == len(lines) and not any("excess" in s for s in lines)
    paths = record("angular_paths_30000")
    assert paths[:2] == header("check_angular_paths_30000")
    assert paths[2] == "Pressure, localization and restoration tests passed"
    sweep = record("moving_pressure_30000")
    assert sweep[:2] == header("check_moving_pressure", " 30000")
    assert sweep[2].startswith("p >= 30000 boxes 9694 ") and sweep[-1] == "Pressure sweep passed."
    bounds = record("moving_pressure_log")
    assert bounds[:2] == header("check_moving_pressure", " log")
    assert bounds[-1].startswith("Weighted cost ")
    print("Checked", count, "directed transport bins and the 9694-box pressure transcript.")


scan()
transport()

# Check the exact-rational agreement with the primary radial inputs.
rows = {}
for path in balanced.glob("test_*.npz"):
    with np.load(path) as block:
        for j, item in enumerate(block["certificate"]):
            n = int(block["first"]) + j
            for side in (0, 1):
                if item[3 + side] < 0:
                    assert (n, side) not in rows
                    rows[n, side] = (float(item[1]).hex(), float(item[2]).hex())
start = 1000
size = len(rows)
for path in sorted(balanced.glob("agreement_*.txt")):
    first, end = map(int, path.stem.split("_")[1:])
    assert first == start and start < end <= 60000
    start = end
    ls = path.read_text(encoding="utf8").splitlines()
    for i, name in enumerate(
        ("check_balanced_agreement.py", "check_balanced_lattice.py", "check_balanced_columns.py")
    ):
        assert ls[i] == digest(base / name) + " " + name
    assert ls[3] == "inclusive %d %d" % (first, end - 1) and ls[-1] == "Passed"
    for row in ls[4:-1]:
        verb, n, side, d, z = row.split()
        assert verb == "match" and first <= int(n) < end
        assert (d, z) == rows.pop((int(n), int(side)))
assert size == 218 and not rows and start == 60000
print("Matched", size, "column replays and all primary threshold records.")
