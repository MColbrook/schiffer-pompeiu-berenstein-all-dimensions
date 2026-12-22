"""Balanced witnesses in dimensions 1000 through 59999.

All mathematical tests use Arb. Floating point orders the terms retained
for the predictor and guesses two truncations. All choices are checked.
For a parallel run use --workers, or --prepare once, --batch for each
index 0..235 separately and --collect after all tasks have succeeded.
The latter commands use --folder for the exchange directory.
"""

import argparse
import hashlib
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from flint import arb as A
from flint import arb_mat, arb_poly, ctx

if not __debug__:
    raise RuntimeError("Enable assertions.")
ctx.prec = 272
BASE = Path(__file__).resolve().parent
INPUT = BASE / "verification_balanced"
TABLE = BASE / "balanced_coefficients.npy"
TABLE_HASH = "cb2dc5f02a1f0d3a3fac4a2387e47f7e3c443d0983be6ddbd3fa58636d9b2c39"
FIRST, END, WIDTH = 1000, 60000, 250
COUNT = (END - FIRST) // WIDTH
assert COUNT * WIDTH == END - FIRST
D, L = A("1.815"), A("1.46")
B = A(1) / 499
THRESHOLD = A(1) / 500
DEG = 36
_CACHE = None


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def inputs():
    values = np.full(END - FIRST, np.nan)
    source = digest((BASE / "check_balanced_lattice.py").read_bytes())
    for path in sorted(INPUT.glob("test_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            lo, hi = int(data["first"]), int(data["end"])
            cert = data["certificate"]
            assert path.name == f"test_{lo:05d}_{hi:05d}.npz"
            assert FIRST <= lo < hi <= END and cert.shape == (hi - lo, 7)
            assert data["source"] == source and data["datahash"] == TABLE_HASH
            cut = slice(lo - FIRST, hi - FIRST)
            assert np.isnan(values[cut]).all() and np.isfinite(cert[:, 1]).all()
            values[cut] = cert[:, 1]
    assert np.all((np.abs(values) > 1e-7) & (np.abs(values) < 1.81499))
    return values


def setup():
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    rows = np.load(TABLE, allow_pickle=False)
    assert rows.dtype == np.float64 and digest(rows.tobytes()) == TABLE_HASH
    assert np.isfinite(rows).all() and np.equal(rows[:, :5], np.floor(rows[:, :5])).all()
    # Rank the predictor terms, then bound the discarded terms in Arb.
    i, j, k, l, m, c = rows.T
    q0 = math.prod(1 - (r + 1) * 1.815 / (2 * (2 * r - 1) * (r - 2)) for r in (5, 8, 11, 14)) ** 2
    order = np.argsort(
        -np.abs(c)
        * (0.002 / q0**i) ** j
        * (1 / 499) ** k
        * 1.815 ** (l - 1)
        * 1.46**m
        * 60 ** np.maximum(0, 3 - j),
        kind="stable",
    )
    q = A(1)
    for r in (5, 8, 11, 14):
        q *= (1 - (r + 1) * D / (2 * (2 * r - 1) * (r - 2))) ** 2
    assert q > 0 and L**2 + A(".002") * (1 + 2 * B * L) < A("1.01") * L**2
    omitted = A(0)
    keep = []
    for idx in order:
        row = rows[idx]
        i, j, k, l, m = map(int, row[:5])
        coefficient = A(float(row[5]))
        assert i in (0, 1) and 0 <= j <= (5 if i else 13)
        assert 0 <= m <= 30 and 1 <= l <= 66 and 0 <= k <= 40
        assert l != 1 or m == 2
        if len(keep) < 1600:
            keep.append((i, j, k, l, m, coefficient))
        else:
            omitted += (
                abs(coefficient)
                * (THRESHOLD / q**i) ** j
                * B**k
                * D ** (l - 1)
                * L**m
                * A("1.01")
                * 60 ** max(0, 3 - j)
            )
    assert omitted < A("1e-14")
    _CACHE = keep, omitted
    return _CACHE


def ratio(n, R0):
    """Enclose J_p(R0)/J_{p+1}(R0) by fixed-point order recurrence."""
    shift = 248
    unit = 1 << shift
    alpha = A(n % 2) / 2
    high = n // 2
    assert n < R0

    def rounded(x):
        y = x * unit
        v = int(y.mid().floor().unique_fmpz())
        assert abs(y - v) < 2
        return v

    u, v = rounded(R0.bessel_j(alpha)), rounded(R0.bessel_j(alpha + 1))
    kR = rounded(1 / R0)
    assert max(abs(u), abs(v)) <= unit
    for k in range(1, high + 1):
        u, v = v, (((2 * k + n % 2) * v * kR) >> shift) - u
        assert abs(v) <= unit
    err = 4 * (high + 1) * (2 * n + 5)
    assert abs(v) > 2 * err
    return A(u, err) / A(v, err)


def detuning(n, dhat):
    """Refine the radial lemma's enclosure. The map is t -> t+U(t)."""
    p = A(n) / 2
    d0 = A(float(dhat))
    assert A("1e-7") < abs(d0) < A("1.81499")
    R0 = 2 * ((p + 1) * (p + 2)).sqrt() + d0
    g = ratio(n, R0)
    assert g.rad() < A("1e-58") and abs(g) < A("2.99e-16")
    cs = [g, g * p / R0 - 1]
    for k in range(9):
        z = R0 * (k + 1) * (2 * k + 1) * cs[k + 1] + (k * k + R0 * R0 - p * p) * cs[k]
        if k:
            z += 2 * R0 * cs[k - 1]
        if k > 1:
            z += cs[k - 2]
        cs.append(-z / (R0 * R0 * (k + 1) * (k + 2)))
    cs[1] += 1
    correction = arb_poly(cs)
    y = A(0, A("3.01e-16"))
    for _ in range(10):
        y = correction(y) + A(0, A("1e-152"))
        assert abs(y) < A("3.01e-16")
    d = d0 + y
    assert d.rad() < A("1e-57") and 0 < abs(d) < D
    return d


def monic(e, b, R):
    mat = arb_mat(R + 1, R + 1)
    for j in range(R + 1):
        v, w = A(0), A(1)
        mat[j, j] = 1
        for i in range(1, R + 1 - j):
            v, w = w, e * ((i - 1) * v + (i + j - 1) * b * w) / (1 + (2 * j + i - 1) * e)
            mat[j, j + i] = w * math.comb(j + i, j)
    return mat


def integrated_pressure(e, d, R, K):
    inv = 1 / (2 * ((1 + e) * (1 + 2 * e)).sqrt() + d * e)
    c = inv * e
    b0, b1 = A(1), A(0)
    rows = []
    for j in range(R + 1):
        l = 2 * j
        psi = [b0, (2 + (l - 1) * e) * inv * b0 - b1]
        for k in range(K - 2):
            a = psi[-1] * (2 - (2 * k + 1) * e) * inv * (k + 1)
            a -= psi[-2] * (1 + e * inv * inv * (2 * (1 - k - l) + (k * k - 1 - l * (l - 2)) * e))
            if k:
                a -= 2 * c * psi[-3]
            if k > 1:
                a -= c * c * psi[-4]
            psi.append(a / ((k + 2) * (k + 1)))
        rows.append([v / (i + 1) for i, v in enumerate(psi)])
        for m in (l, l + 1):
            b0, b1 = b1, 2 * (1 + m * e) * inv * b1 - b0
    return arb_mat(rows)


def predictor(e, d, b, table):
    den = A(1)
    for j in (5, 8, 11, 14):
        den *= (1 + (j + 1) * d / (2 * (2 * j - 1) * (j - 2))) ** 2
    ep, bp, dp, qp = (
        [x**j for j in range(m)] for x, m in [(e, 14), (b, 41), (d, 67), (1 / den, 6)]
    )
    vals = [A(0)] * 31
    for i, j, k, l, m, c in table:
        if k and b.is_zero():
            continue
        term = c * ep[j] * bp[k] * dp[l] * (qp[j] if i else 1)
        vals[m] += term
        if l == 1:
            vals[0] -= term * e / (1 + e)
            vals[1] -= term * 2 * b * e / (1 + 2 * e)
    return arb_poly(vals)


def norm(poly, weight):
    return sum(abs(v) * weight**i for i, v in enumerate(poly.coeffs()))


def powers(h, R, K):
    row = arb_poly([1])
    tab = []
    for _ in range(K + 1):
        tab.append(row.coeffs() + [0] * (R + 1 - row.length()))
        row = (row * h).truncate(R + 1)
    return tab


def newton(h, R, K, pr, mat):
    """A predictor only. The rounded polynomial is tested independently."""
    tab = powers(h, R, K)
    sub = arb_mat([[mat[j, i] for i in range(R + 1)] for j in range(DEG + 1)])
    out = sub * arb_mat(tab[1:]).transpose()
    residual = arb_mat([[sum(out[j, k] * pr[j, k] for k in range(K))] for j in range(DEG + 1)])
    pressure = arb_mat([[pr[j, k] * (k + 1) for k in range(K)] for j in range(DEG + 1)])
    C = pressure * arb_mat(tab[:-1])
    rows = []
    for j in range(DEG + 1):
        f = arb_poly([mat[j, R - i] for i in range(R + 1)])
        w = arb_poly([C[j, i] for i in range(R + 1)])
        row = (f * w).truncate(R + 1)
        rows.append([row[R - i] for i in range(DEG + 1)])
    step = arb_mat(rows).solve(residual)
    return arb_poly([(h[i] - step[i, 0]).mid() for i in range(DEG + 1)])


def rounded_up(value, scale):
    return int((value * scale).upper().ceil().unique_fmpz())


def solve(n, dhat):
    table, omitted = setup()
    tau = abs(float(dhat))
    # Choose tentative cutoffs. The Arb tail bound below checks them.
    ratio0 = 5e-22 * tau**2 * (1000 / n) ** 6 / (27 * math.exp(30.6))
    R = max(44, math.ceil(math.log(ratio0) / math.log(1.46 / 4)))
    K = max(12, math.ceil(math.log(ratio0) / math.log(min(2.10, 1.2 * tau) / 18)))
    assert 44 <= R <= 140 and 12 <= K <= 160
    e = A(2) / n
    d = detuning(n, dhat)
    b = e / (1 - e * e / 4).sqrt() if n % 2 else A(0)
    assert abs(b) < B and n >= FIRST
    pr = integrated_pressure(e, d, R, K)
    mat = monic(e, b, R)
    H = predictor(e, d, b, table)
    w = newton(H.truncate(21), R, K, pr, mat)
    assert w.degree() <= DEG and all(x.is_exact() and x.is_finite() for x in w.coeffs())
    if n % 2 == 0:
        assert all(w[i].is_zero() for i in range(1, DEG + 1, 2))
    size = norm(w, L)
    assert norm(w, A(4)) < 18 and size < A("2.10")
    theta = A(1000) / n
    dist = norm(w - H, L) / (abs(d) * theta**3) + omitted
    assert dist < A("1e-12"), (n, dist)
    out = mat * arb_mat(powers(w, R, K)[1:]).transpose()
    raw = sum(abs(sum(out[j, k] * pr[j, k] for k in range(K))) * L**j for j in range(R + 1))
    tail = 27 * A("30.6").exp() * ((L / 4) ** (R + 1) + (size / 18) ** (K + 1))
    residual = (3 * raw + tail) / (d * d * theta**6)
    assert residual < A("1e-20"), (n, residual)
    return (n, R, K, rounded_up(dist, 10**20), rounded_up(residual, 10**28))


def batch(arg):
    folder, i = arg
    assert 0 <= i < COUNT
    values = np.load(folder / "detuning.npy", allow_pickle=False)
    assert values.shape == (END - FIRST,) and values.dtype == np.float64
    start = FIRST + i * WIDTH
    data = []
    for n in range(start, start + WIDTH):
        try:
            data.append(solve(n, values[n - FIRST]))
        except Exception as exc:
            raise RuntimeError(f"Witness failed at n={n}") from exc
    partial = folder / f"part_{i:03d}.tmp.npz"
    np.savez_compressed(
        partial,
        data=np.array(data, dtype=np.int64),
        inputs=digest(values.tobytes()),
        code=digest(Path(__file__).read_bytes()),
    )
    partial.replace(folder / f"part_{i:03d}.npz")
    return i


def summarize(data):
    assert data.shape == (END - FIRST, 5) and data.dtype == np.int64
    assert np.array_equal(data[:, 0], np.arange(FIRST, END))
    assert np.all((44 <= data[:, 1]) & (data[:, 1] <= 140))
    assert np.all((12 <= data[:, 2]) & (data[:, 2] <= 160))
    assert np.all((0 <= data[:, 3:]) & (data[:, 3:] <= 10**8))
    print("Dimensions", FIRST, "through", END - 1, "count", len(data))
    for j, label in enumerate(["R", "K", "scaled distance x 10^20", "scaled residual x 10^28"], 1):
        k = data[:, j].argmax()
        print(label, "max", data[k, j], "at n", data[k, 0])
    print("Record digest", digest(data.tobytes()))


def collect(folder):
    values = inputs()
    code = digest(Path(__file__).read_bytes())
    rows = []
    for i in range(COUNT):
        with np.load(folder / f"part_{i:03d}.npz", allow_pickle=False) as file:
            assert file["inputs"] == digest(values.tobytes()) and file["code"] == code
            assert file["data"].shape == (WIDTH, 5)
            rows.append(file["data"])
    data = np.concatenate(rows)
    summarize(data)
    np.savez_compressed(
        folder / "witnesses.npz", data=data, inputs=digest(values.tobytes()), code=code
    )
    print("Collected all batches.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=BASE / "witnesses")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--batch", type=int)
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--records", action="store_true")
    mode.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    folder = args.folder
    if args.records:
        with np.load(folder / "witnesses.npz", allow_pickle=False) as file:
            assert file["inputs"] == digest(inputs().tobytes())
            assert file["code"] == digest(Path(__file__).read_bytes())
            summarize(file["data"])
        return
    if args.batch is not None:
        print("Completed batch", batch((folder, args.batch)))
        return
    if not args.collect:
        assert args.workers >= 1
        values = inputs()
        folder.mkdir(exist_ok=False, parents=True)
        np.save(folder / "detuning.npy", values)
        print("Input digest", digest(values.tobytes()), flush=True)
        if args.prepare:
            return
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i in pool.map(batch, ((folder, i) for i in range(COUNT))):
                print("Completed batch", i, flush=True)
    collect(folder)


if __name__ == "__main__":
    main()
