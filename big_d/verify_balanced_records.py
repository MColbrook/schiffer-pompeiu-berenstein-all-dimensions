"""Check the two inverse certificates in Section 13 and write the coverage summary.

Rerun the solvers for independent arithmetic verification.
"""

import hashlib
import math
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
out = root / "verification_balanced"


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def check(stop=60000):
    assert 1000 < stop <= 60000
    lattice = digest(root / "check_balanced_lattice.py")
    cols = digest(root / "check_balanced_columns.py")
    table = hashlib.sha256(np.load(root / "balanced_coefficients.npy").tobytes()).hexdigest()
    assert table == "cb2dc5f02a1f0d3a3fac4a2387e47f7e3c443d0983be6ddbd3fa58636d9b2c39"
    source = [
        (f, digest(root / f))
        for f in (
            "check_balanced_lattice.py",
            "check_balanced_columns.py",
            "check_balanced_agreement.py",
            "check_witness_center.py",
            "check_balanced_witness.py",
            "check_geometric_plateaus_500.py",
        )
    ]
    lines = ["File checksums (SHA-256)"] + [d + "  " + f for f, d in source]
    accepted = np.zeros((stop - 1000, 2), dtype=np.int8)
    primary = np.full((stop - 1000, 7), np.nan)
    count = 0
    parts = []
    for f in sorted(out.glob("test_*.npz")):
        with np.load(f) as z:
            a, b = int(z["first"]), int(z["end"])
            assert f.name == "test_%05d_%05d.npz" % (a, b)
            if a >= stop:
                continue
            assert 1000 <= a < b <= 60000 and z["source"] == lattice and z["datahash"] == table
            assert z["certificate"].shape == (b - a, 7)
            aa = slice(a - 1000, min(b, stop) - 1000)
            assert np.isnan(primary[aa]).all()
            primary[aa] = z["certificate"][: min(b, stop) - a]
            count += 1
            parts.append((f.name, digest(f)))
    assert np.isfinite(primary).all(), "incomplete or nonfinite primary data"
    k, d, z, left, right, e, f = primary.T
    n = np.arange(1000, stop)
    N = ((n + 1) // 2 + 1 - n % 2) // (2 - n % 2)
    t = np.abs(d) * (1000.0 / n) ** 3
    assert ((1e-7 < np.abs(d)) & (np.abs(d) < 1.81499)).all() and np.abs(z).max() < 1e-19
    assert np.max(np.abs(e / (1.00001 * t * np.sqrt(N) / 2.4e8) - 1)) < 1e-12
    assert np.max(np.abs(f / (1.00001 * np.abs(d) * (1000.0 / n) ** 2 * 4e-9) - 1)) < 1e-12
    assert np.all((k >= 2) & (k <= 6) & (k == np.floor(k)))
    test = primary[:, 3:5]
    assert ((test > 1.00099) | (test < 0.0)).all()
    accepted[test > 0] = 1
    excluded = int((test < 0).sum())
    later = []
    for f in sorted(out.glob("columns_*.npz")):
        with np.load(f) as z:
            a, b = int(z["first"]), int(z["end"])
            if a >= stop:
                continue
            assert (
                1000 <= a < b <= 60000
                and z["source"] == cols
                and z["datahash"] == table
                and z["lattice"] == lattice
            )
            values = z["certificate"]
            assert np.isfinite(values).all() and values.shape[1] == 7
            for idx, side, v, r, j, w, c in values:
                assert a <= idx < b and idx == int(idx) and side in (0, 1)
                if idx >= stop:
                    continue
                i = int(idx) - 1000
                assert accepted[i, int(side)] == 0
                assert 0 <= j < N[i] and j == int(j) and w in (96, 256, 640, 1600, 4000)
                assert v > 0 and r >= 0 and 0 < c < 0.999
                tau = 1.00001 * t[i] * (1 / 2.4e8 if side == 0 else 4.0e-9 * math.sqrt(N[i]))
                assert abs(c - r - (tau + 8.4e-11) * v) < 1e-12
                accepted[i, int(side)] = 2
                later.append((float(c), int(idx), int(side), int(w)))
            parts.append((f.name, digest(f)))
    fails = np.where((accepted == 0).any(axis=1))[0] + 1000
    print("Tests missing:", len(fails), list(map(int, fails[:20])))
    assert not len(fails) and len(later) == excluded
    lines += [
        "",
        "Inclusive n = %d ... %d" % (1000, stop - 1),
        "Integers covered = %d" % (stop - 1000),
        "Primary batches = %d" % count,
        "Primary inverse tests passed = %d" % int((test > 0).sum()),
        "Supplementary inverse tests passed = %d" % excluded,
        "Supplementary V and H counts = %d, %d" % tuple((accepted == 2).sum(axis=0)),
        "Uncovered = 0",
        "Primary minimum accepted ratio = %.15g" % test[test > 0].min(),
        "Min and max absolute computed d = %.15g, %.15g" % (np.abs(d).min(), np.abs(d).max()),
        "Largest computed Miller ratio = %.15g" % np.abs(primary[:, 2]).max(),
    ]
    if later:
        lines += [
            "Largest supplementary cost = %.15g at n = %d on side %d with width %d" % max(later),
            "Largest accepted width = %d" % max(x[3] for x in later),
        ]
    print("\n".join(lines))
    lines += ["", "Batch checksums (SHA-256)"] + [d + "  " + f for f, d in parts]
    dest = out / ("complete.txt" if stop == 60000 else "partial_%05d.txt" % stop)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check(*map(int, sys.argv[1:]))
