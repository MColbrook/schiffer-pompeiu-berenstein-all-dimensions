"""Batch verifier for dyadic Berenstein bridge records (Python, NumPy, Numba and python-flint)."""

import os

for key in (
    "NUMBA_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"
import sys, math, json, hashlib, platform, re
from pathlib import Path
import numpy as np
from flint import arb as A, ctx
import gap
import fast_lu as lu


if not __debug__:
    raise RuntimeError("Enable assertions")
root = Path(__file__).resolve().parent

ctx.prec = 112
ctx.cap = gap.MMAX + 1
DEFAULT = "3.5e-12"


def polynomial(n, record):
    assert n == record["n"] and type(n) is int
    values = record["dyadics"]
    assert 1 <= len(values) <= 256
    assert all(type(m) is str and type(e) is int for m, e in values)
    poly = [A(int(m)) * A(2) ** e for m, e in values]
    if n % 2 == 0:
        assert all(x == 0 for x in poly[1::2])
    return poly


def lower(v):
    v = A(v)
    x = math.nextafter(float(v.lower()), 0.0)
    assert 0 < A(x) < v
    return x


def checked(n, record, target=DEFAULT):
    ctx.cap = gap.MMAX + 1
    ctx.prec = 112
    height = polynomial(n, record)
    radius, d, R, g0, g1 = gap.radial(n)
    tau = abs(d)
    assert 0 < tau < A("1.815")
    required = A(target)
    assert required > 0
    s = 2 - n % 2
    N = (len(g0) + s - 1) // s
    rt = A(N).sqrt()
    for level, tolerance in enumerate((tau * A(".0009") / n, tau * A("1e-11"))):
        U, V, error, m, q = gap.tables(n, height, radius, s, True, tolerance)
        assert U.shape == V.shape == (q + 1, m // s + 1) and 2 <= m <= 54 and q <= 32
        band, ratios = lu.kernel(n, s, R, g0, g1, U, V)
        assert band.shape == (N, 2 * (m // s) + 8) and len(ratios) == N
        if level == 1:
            backup = band[:, :-7].copy()
        if lu.factor(band):
            depth = (56 if level == 0 else 96) // s
            bound, back = lu.columns(band, ratios, N // 4, depth)
            if 0.0 < bound < 1e32 and 0.0 < back < 1.0:
                c = 4 * (1 / A(bound) - A(back)) - error
                gap_ratio = c / (rt * tau)
                if gap_ratio > required:
                    return [n, level, m, q, lower(gap_ratio), lower(c / tau)]
    # If the column bounds are insufficient, test inertia in both norms.
    best = []
    for scale in (ratios, np.ones(N)):
        for coef in ("2e-8", "2e-9", "2e-10", "2e-11", "2e-12"):
            shift = float((tau * A(coef) + (error + required * tau) * A(".26")).upper())
            assert 0 < shift < 1.0
            err = gap.sch.inertia(backup, scale, shift)
            if not 0 <= err < 1.0:
                continue
            val = (4 * (A(shift) - A(err)) - error) / tau
            if val > required:
                best.append(val.lower())
                break
    if len(best) == 2:
        return [n, 2, m, q, lower(min(best)), lower(min(best) / rt)]
    raise ArithmeticError("No certified derivative bound for " + str(n))


def hashes():
    paths = (root / "fast.py", root / "fast_lu.py", root / "gap.py", Path(gap.sch.__file__))
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


@lu.njit
def arithmetic_probe(x, y, z, w):
    return x * 0.5, 1.0 + y, z * w - 1.0, math.sqrt(2.0)


def check_machine():
    import numba, llvmlite

    assert numba.get_num_threads() == 1 and sys.maxsize == 2**63 - 1
    assert sys.float_info.rounds == 1 and sys.float_info.mant_dig == 53
    probe = arithmetic_probe(2.0**-1022, 2.0**-53, 1.0 + 2.0**-27, 1.0 - 2.0**-27)
    assert probe == (2.0**-1023, 1.0, 0.0, math.sqrt(2.0))
    for n in (1000, 1001):
        radius, d, R, g0, g1 = gap.radial(n)
        s = 2 - n % 2
        U, V, err, m, q = gap.tables(n, gap.seed(n, d), radius, s, True, "1e-9")
        band, tilt = lu.kernel(n, s, R, g0, g1, U, V)
        ref, t = gap.synthesis(n, s, R, g0, g1, U, V)
        assert np.array_equal(band[:, :-7], ref) and np.array_equal(tilt, t)
        assert not band[:, -7:].any()
        assert gap.sch.inertia(ref, t, 1.0e-8) >= 0
        assert lu.factor(band)
        y, r = lu.columns(band, tilt, len(t) // 4, 56 // s)
        assert 0 < y < 1.0e14 and 0 < r < 1.0e-9
    for method in (
        lu.factor,
        lu.columns,
        lu.kernel,
        gap.lines,
        gap.sch.edges,
        gap.sch.miller,
        gap.sch.inertia,
    ):
        assert method.signatures, method
        for s in method.signatures:
            asm = method.inspect_asm(s)
            code = method.inspect_llvm(s)
            assert asm and code
            bad = [
                r
                for r in code.splitlines()
                if re.search(
                    r"\b(?:fadd|fsub|fmul|fdiv|frem|fcmp)\s+(?:fast|reassoc|contract|arcp|nnan|ninf|afn)\b",
                    r,
                )
            ]
            assert not bad, (method, bad[:2])
            assert not re.search(r"\bv?fn?m(?:add|sub)\d*(?:sd|pd|ss|ps)\b", asm, re.I), method
    return [
        sys.version.split()[0],
        platform.machine(),
        numba.__version__,
        llvmlite.__version__,
        np.__version__,
    ]


def audit(x, start, digest, source):
    assert x["first"] == start and x["input"] == digest and x["source"] == source and x["runtime"]
    fail = x["additional"]
    seen = set()
    for n, level, m, q, z, c in x["certificates"]:
        assert n not in seen and 0 <= level <= 2 and 2 <= m <= 54 and 1 <= q <= 32
        seen.add(n)
        assert math.isfinite(z) and math.isfinite(c)
        assert A(z) > A(DEFAULT) and A(c) > A("2e-14")
    for n in fail:
        assert n not in seen
        seen.add(n)
    assert seen == set(range(start, start + 1000))
    return fail


def worker(job):
    starts, source = job
    metadata = check_machine()
    out = root / "certificates"
    out.mkdir(exist_ok=True)
    additional = []
    for start in starts:
        path = root.parent / "bridge" / "data" / ("%05d.jsonl" % start)
        result = out / ("%05d.json" % start)
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        rows = data.splitlines()
        assert len(rows) == 1000
        cert = []
        fail = []
        for j, row in enumerate(rows):
            n = start + j
            try:
                cert.append(checked(n, json.loads(row)))
            except ArithmeticError:
                # Reverse the order or enclose the inverse product in reverse.finish.
                fail.append(n)
        assert source == hashes() and path.read_bytes() == data
        x = dict(
            first=start,
            input=digest,
            source=source,
            runtime=metadata,
            certificates=cert,
            additional=fail,
        )
        audit(x, start, digest, source)
        work = result.with_suffix(".partial")
        work.write_text(json.dumps(x, separators=(",", ":")) + "\n", encoding="ascii")
        work.replace(result)
        additional.extend(fail)
        print(
            "Derivative",
            start,
            start + 1000,
            "levels",
            [sum(r[1] == i for r in cert) for i in (0, 1, 2)],
            "min gap/tau %.6g" % min((r[4] for r in cert), default=0.0),
            "min reciprocal column/tau %.6g" % min((r[5] for r in cert), default=0.0),
            "additional",
            len(fail),
            flush=True,
        )
    return additional
