"""Test rounding and inspect the compiled binary64 routines used in Appendix C."""

import math
import platform
import re
import sys
from pathlib import Path

import check_balanced_columns as d
import check_balanced_lattice as c
import llvmlite
import numba
import numpy as np
from numba import njit, prange


@njit(parallel=True)
def probe(v, a, b, x, y):
    o = np.zeros((512, 5))
    for i in prange(512):
        o[i, 0] = v * 0.5
        o[i, 1] = a + b
        o[i, 2] = x * y - a
        o[i, 3] = b * 3 + a
        o[i, 4] = math.sqrt(2.0 + i)
    return o


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    numba.set_num_threads(min(7, numba.get_num_threads()))
    print(
        sys.version,
        platform.machine(),
        numba.__version__,
        llvmlite.__version__,
        np.__version__,
        flush=True,
    )
    assert sys.float_info.rounds == 1 and sys.float_info.mant_dig == 53
    p = probe(2.0**-1022, 1.0, 2.0**-53, 1.0 + 2.0**-27, 1.0 - 2.0**-27)
    assert (p[:, 0] == 2.0**-1023).all() and (p[:, 1] == 1.0).all()
    assert (p[:, 2] == 0.0).all() and (p[:, 3] == 1.0 + 2.0**-51).all()
    data = np.load(Path(__file__).resolve().parent / "balanced_coefficients.npy")
    print("Preflight", c.batch(1000, 1002, data), flush=True)
    assert d.verify(1023, 0, data)[3] > 0
    for f in (
        c.miller,
        c.radial,
        c.height,
        c.edges,
        c.matrix,
        c.inertia,
        c.certify,
        c.batch,
        d.scaled_band,
        d.factor,
        d.product,
    ):
        assert f.signatures, f
        for s in f.signatures:
            a = f.inspect_asm(s)
            t = f.inspect_llvm(s)
            bad = [
                v
                for v in t.splitlines()
                if re.search(
                    r"\b(?:fadd|fsub|fmul|fdiv|frem|fcmp)\s+(?:fast|reassoc|contract|arcp|nnan|ninf|afn)\b",
                    v,
                )
            ]
            assert not bad, (f, bad[:2])
            assert not re.search(r"\bv?fn?m(?:add|sub)\d*(?:sd|pd|ss|ps)\b", a, re.I), f
            print(f.py_func.__name__, s, "checked", flush=True)
    print("Rounding probes and compiled signatures passed.")
