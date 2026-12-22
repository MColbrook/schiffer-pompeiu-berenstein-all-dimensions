"""Check the dyadic polynomials and derivative bounds for dimensions 900 to 999."""

from pathlib import Path
import sys, os, json

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[name] = "1"
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent / "balanced")]
import fast, fit, gap, reverse
from flint import arb as A, arb_poly as Pol, ctx

if not __debug__:
    raise RuntimeError("Use assertions.")


def radius(n):
    assert type(n) is int and 900 <= n < 1000 and ctx.prec >= 100
    star = (
        (A((n + 2) * (n + 6)) + A(n**4 + 4 * n**3 + 16 * n**2 + 96 * n + 144).sqrt()) / 2
    ).sqrt()
    R, r, z, v, w = gap.lines(n, float(star.mid()))
    assert n + 0.5 < R < n + 5 and abs(r) <= 2.0**-53 * R and abs(z) < 1.0e-19
    assert gap.np.isfinite(v).all() and gap.np.isfinite(w).all()
    rad = A(R) + A(r) + A(0, A("1e-18"))
    assert n < rad < n + 5
    return rad, rad - star, R, v, w


def radial_bound():
    S = [A(1), A(1)]
    for k in range(79):
        z = (k + 1) * S[-1] + A("1.1") * S[-2]
        if k >= 1:
            z += A(".0023") * S[-3]
        if k >= 2:
            z += A("1.3e-6") * S[-4]
        S.append(z / ((k + 1) * (k + 2)))
    return S


def trial(n, data):
    if data is None:
        for M, K, Q in [(68, 120, 52), (104, 148, 64), (145, 180, 76)]:
            f = fit.Fit(n, K=K, Q=Q, prec=272)
            try:
                h, cost = f.solve(M=M, target="1e-31")
            except ArithmeticError:
                continue
            data = fit.record(f, h)
            break
        if data is None:
            raise ArithmeticError(("no trial", n))
    else:
        assert data["n"] == n and data["prec"] == 272
        f = fit.Fit(n, K=data["K"], Q=data["Q"], prec=data["prec"])
        h = Pol([A(int(m)) * A(2) ** e for m, e in data["dyadics"]])
        assert fit.record(f, h) == data
        cost = f.certify(h)
    assert cost < A("1e-31") and h.degree() <= 255 and 40 * h.degree() < 13 * n
    assert reverse.center(n, 112) == reverse.center(n, 272)
    t = abs(f.d)
    shape = [
        (sum(i**a * abs(v) * A(z) ** i for i, v in enumerate(h.coeffs())) / t).upper()
        for z in ("1.68", "2.04")
        for a in range(3)
    ]
    assert 0 < t < A("1.8")
    limits = ("1.49", "3.05", "6.46", "2.22", "4.63", "10.1")
    assert all(v < A(z) for v, z in zip(shape, limits))
    return data, [t.upper(), cost] + shape


def main(generate):
    fast.check_machine()
    # The reciprocal radii are larger for dimensions 900 to 999.
    gap.radial = radius
    gap.radial_bound = radial_bound
    path = here / "extra.jsonl"
    raw = None if generate else path.read_text(encoding="ascii").splitlines()
    if raw is not None:
        assert len(raw) == 100
    stats = [A(0)] * 8
    result = []
    for n in range(900, 1000):
        data, x = trial(n, None if raw is None else json.loads(raw[n - 900]))
        stats = [max(v, w) for v, w in zip(stats, x)]
        result.append(data)
        try:
            cert = fast.checked(n, data, "1e-9")
            bound = cert[4]
            method = ("first band", "second band", "inertia")[cert[1]]
        except ArithmeticError:
            cert = reverse.reverse_test(n, data)
            bound = cert[3]
            method = "product" if len(cert) > 5 else "reversed"
        assert A(bound) > A("1e-9")
        print(n, method, bound, flush=True)
    print("Max values", *[v.str(8) for v in stats], flush=True)
    print("Verified 900 through 999.", flush=True)
    if generate:
        path.write_text(
            "".join(json.dumps(d, separators=(",", ":")) + "\n" for d in result), encoding="ascii"
        )


if __name__ == "__main__":
    main("--create" in sys.argv)
