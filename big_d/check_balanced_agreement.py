"""Exact threshold comparisons and replay of every supplementary column test.
Run after the corresponding primary and supplementary batches with assertions enabled.
"""

import sys
from fractions import Fraction as Q
from hashlib import sha256
from math import isqrt
from pathlib import Path

import check_balanced_columns as columns
import check_balanced_lattice as lattice
import numpy as np

root = Path(__file__).resolve().parent
out = root / "verification_balanced"


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def rational(x):
    return Q.from_float(float(x))


def check(first=1000, end=60000):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert 1000 <= first < end <= 60000
    data = np.load(root / "balanced_coefficients.npy")
    table = sha256(data.tobytes()).hexdigest()
    assert table == "cb2dc5f02a1f0d3a3fac4a2387e47f7e3c443d0983be6ddbd3fa58636d9b2c39"
    files = [Path(__file__), Path(lattice.__file__), Path(columns.__file__)]
    hashes = [digest(f) for f in files]
    records = [" ".join([s, f.name]) for s, f in zip(hashes, files)]
    records.append("inclusive %d %d" % (first, end - 1))
    targets = {}
    inputs = {}
    for f in sorted(out.glob("test_*.npz")):
        a, b = map(int, f.stem.split("_")[1:])
        if b <= first or a >= end:
            continue
        with np.load(f) as z:
            assert int(z["first"]) == a and int(z["end"]) == b
            assert str(z["source"]) == hashes[1] and str(z["datahash"]) == table
            values = z["certificate"]
            assert values.shape == (b - a, 7) and np.isfinite(values).all()
        for n in range(max(first, a), min(end, b)):
            k, d, ratio, left, right, e, h = values[n - a]
            assert n not in inputs and 2 <= k <= 6
            assert abs(ratio) < 1.0e-19 and 1.0e-7 < abs(d) < 1.81499
            inputs[n] = (d, ratio)
            step = 2 - n % 2
            N = ((n + 1) // 2 + step - 1) // step
            sqrtN = Q(isqrt(N * 10**24) + 1, 10**12)
            tau = abs(rational(d)) + Q(3, 10**16)
            t = tau * Q(1000, n) ** 3
            assert rational(e) > t * sqrtN / 240000000
            assert rational(h) > t * 4 / 10**9
            for side, result in enumerate((left, right)):
                if result < 0:
                    targets[n, side] = t / 240000000 if side == 0 else t * sqrtN * 4 / 10**9
                else:
                    assert result > 1.00099
    assert len(inputs) == end - first
    print("Thresholds verified for", len(inputs), "centers, replaying", len(targets), flush=True)
    old = lattice.radial
    seen = []

    def checked(n, g0, g1):
        R, d, ratio = old(n, g0, g1)
        assert (d, ratio) == inputs[n]
        seen.append(n)
        return R, d, ratio

    # Compare the radial inputs used by each column test with its inertia record.
    assert columns.c is lattice
    lattice.radial = checked
    try:
        for f in sorted(out.glob("columns_*.npz")):
            with np.load(f) as z:
                assert str(z["source"]) == hashes[2] and str(z["lattice"]) == hashes[1]
                assert str(z["datahash"]) == table
                values = z["certificate"]
            for idx, which, v, r, j, w, test in values:
                if not first <= idx < end:
                    continue
                n, side = int(idx), int(which)
                assert n == idx and side == which and which in (0, 1)
                t = targets.pop((n, side))
                seen.clear()
                got = columns.verify(n, side, data)
                assert seen == [n] and tuple(got) == (v, r, j, w, test)
                assert v > 0 and r >= 0 and w > 0 and test < 0.999
                # These are exact comparisons on the stored binary numbers.
                cost = rational(r) + (t + Q(84, 10**12)) * rational(v)
                assert cost < Q(999, 1000)
                d, ratio = inputs[n]
                records.append("match %d %d %s %s" % (n, side, float(d).hex(), float(ratio).hex()))
                print("Matched", n, side, "with exact cost check", flush=True)
    finally:
        lattice.radial = old
    assert not targets and hashes == [digest(f) for f in files]
    records.append("Passed")
    target = out / ("agreement_%05d_%05d.txt" % (first, end))
    target.write_text("\n".join(records) + "\n", encoding="utf8")
    print("Saved", target, flush=True)


if __name__ == "__main__":
    check(*map(int, sys.argv[1:]))
