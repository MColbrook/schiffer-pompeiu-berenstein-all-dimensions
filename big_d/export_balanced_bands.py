"""Export two small test bands for an independent interval comparison."""

import math
from pathlib import Path

import check_balanced_lattice as c
import numpy as np
from check_balanced_columns import clipped, scaled_band

if not __debug__:
    raise RuntimeError("Enable assertions")

base = Path(__file__).resolve().parent
data = np.load(base / "balanced_coefficients.npy")
out = base / "verification_balanced"
out.mkdir(exist_ok=True)
for n in (1000, 1023):
    p = n / 2
    step = 2 - n % 2
    J = (n + 1) // 2
    g0 = np.empty(J)
    g1 = np.empty(J)
    R, d, z = c.radial(n, g0, g1)
    assert 1.0e-7 < abs(d) < 1.81499 and abs(z) < 1.0e-19 and n + 0.5 < R < n + 5
    b = 2 * (n % 2) / math.sqrt(n * n - n % 2)
    h = c.height(1 / p, d, b, data)
    diag, edge, t = c.edges(n, step, b)
    A = c.matrix(n, step, R, g0, g1, h, diag, edge, 25, 54)
    C = scaled_band(A, t)
    D = scaled_band(A, clipped(n, t))
    np.savez(out / ("cross_%d.npz" % n), d=d, g0=g0, g1=g1, H=A, V=C, W=D)
    print(n, d, z, A.shape)
