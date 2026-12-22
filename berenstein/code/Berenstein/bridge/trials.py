"""Verified trial polynomials for the finite range. Each dyadic polynomial is checked by direct substitution."""

from pathlib import Path
import sys, json, argparse, os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "balanced"))
import fit, gap
from flint import arb as A, arb_poly as Pol
import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions.")


def miller(n, X):
    """Enclose J_(p-1)(X)/J_(p-2)(X) using integer fixed point."""
    assert X.is_exact() and n < X < n + 5 and 1000 <= n <= 60000
    i = n // 2 + 8
    while n - 2 + 2 * (i - 1) >= 2 * X:
        i -= 1
    assert n - 2 + 2 * (i - 1) < 2 * X <= n - 2 + 2 * i
    top = i + 2401 + (n + 5) // 25
    m, e = X.man_exp()
    m, e = int(m), int(e)
    b = 320
    S = 1 << b
    assert b >= e
    inv = (1 << (b - e)) // m
    z = 0
    for k in range(top, i - 1, -1):
        # ceil coefficient allows an integer lower bound on each denominator
        z = (S * S) // ((n - 2 + 2 * k) * (inv + 1) - z)
    assert 0 < z < S
    u, v = S, z
    err = (top - i + 1) * (n - 2 + 2 * top + 1) + 1
    for k in range(i - 1, -1, -1):
        a = n - 2 + 2 * k
        err += a * ((abs(u) >> b) + 1) + 1
        u, v = ((a * inv * u) >> b) - v, u
    ball = A(0, 850 * err)
    ratio = (A(v) + ball) / (A(u) + ball)
    assert abs(ratio) < A("1e-18") and ratio.rad() < A("1e-68")
    return ratio


def refine(n):
    rad, _, R, _, _ = gap.radial(n)
    p = A(n) / 2
    X = rad.mid()
    ratio = miller(n, X)
    aa, bb = [A(1)], [ratio]
    m = p - 2
    for k in range(4):
        aa.append(((m - k) * aa[k] - X * bb[k] - (bb[k - 1] if k else 0)) / (X * (k + 1)))
        bb.append((X * aa[k] + (aa[k - 1] if k else 0) - (m + 1 + k) * bb[k]) / (X * (k + 1)))
    a, b = Pol(aa), Pol(bb)
    t = -ratio.mid()
    t = (t - b(t) / a(t)).mid()
    e = A("1e-65")
    assert abs(t) + e < A("1e-18")
    assert b(t - e) < -A("1e-84") and b(t + e) > A("1e-84")
    radius = X + t + A(0, e)
    assert n < radius < n + 5
    star = (
        (A((n + 2) * (n + 6)) + A(n**4 + 4 * n**3 + 16 * n**2 + 96 * n + 144).sqrt()) / 2
    ).sqrt()
    return radius, radius - star, R


def guards(f, h, cost):
    t = abs(f.d)
    assert cost < A("1e-36")
    assert h.degree() * 40 < 13 * f.n and h.degree() <= 255
    assert abs(h(A(1)) - h(A(0))) > A(".35") * t
    worst = A(0)
    for rho, limits in [("2.04", ("2.2", "4.5", "10")), ("1.68", ("1.55", "3.15", "7"))]:
        v = [abs(a) * A(rho) ** i for i, a in enumerate(h.coeffs())]
        for k, c in enumerate(limits):
            fraction = (sum(v) / (A(c) * t)).upper()
            assert fraction < A("1.04")
            worst = max(worst, fraction)
            v = [x * i for i, x in enumerate(v)]
    return [cost.upper(), f.tail_cost.upper(), t.lower(), worst, h.degree()]


def candidate(n):
    for M, K, Q in ([(44, 96, 46)] if n >= 4500 else []) + [
        (68, 120, 52),
        (104, 148, 64),
        (146, 196, 76),
    ]:
        f = fit.Fit(n, K=K, Q=Q, prec=272, refiner=refine)
        try:
            h, cost = f.solve(M=M, target="1e-36")
        except (ArithmeticError, np.linalg.LinAlgError):
            continue
        return fit.record(f, h), guards(f, h, cost)
    raise ArithmeticError("Failed fit")


def replay(n, data):
    assert n == data["n"]
    f = fit.Fit(n, K=data["K"], Q=data["Q"], prec=data["prec"], refiner=refine)
    h = Pol([A(int(m)) * A(2) ** e for m, e in data["dyadics"]])
    assert fit.record(f, h) == data
    return guards(f, h, f.certify(h))


def verify_batch(job):
    start, mode, step, size = job
    end = min(start + size, 60000)
    path = root / "data" / ("%05d.jsonl" % start)

    generate = mode == "create"
    stats = [A(0), A(0), A(10), A(0), 0]
    work = path.with_suffix(".partial")
    with work.open("w", encoding="ascii") if generate else path.open(encoding="ascii") as file:
        for n in range(start, end, step):
            try:
                if generate:
                    data, x = candidate(n)
                    file.write(json.dumps(data, separators=(",", ":")) + "\n")
                else:
                    x = replay(n, json.loads(file.readline()))
                stats = [
                    max(a, b) if j != 2 else min(a, b) for j, (a, b) in enumerate(zip(stats, x))
                ]
            except Exception:
                print("Failure at", n, flush=True)
                raise
        if not generate:
            assert not file.read()
    if generate:
        work.replace(path)
    print(
        "Trials",
        start,
        end,
        step,
        "cost tail min_tau shape degree",
        *(v.str(6) for v in stats[:4]),
        stats[4],
        flush=True,
    )
    return start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["create", "verify"])
    p.add_argument("first", type=int, nargs="?", default=1000)
    p.add_argument("end", type=int, nargs="?", default=60000)
    p.add_argument("-j", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    assert 1000 <= a.first < a.end <= 60000 and a.first % 1000 == a.end % 1000 == 0
    assert a.mode == "create" or not a.resume
    (root / "data").mkdir(exist_ok=True)
    jobs = [
        (i, a.mode, 1, 1000)
        for i in range(a.first, a.end, 1000)
        if not a.resume or not (root / "data" / ("%05d.jsonl" % i)).is_file()
    ]
    if a.j == 1:
        results = list(map(verify_batch, jobs))
    else:
        import multiprocessing

        with multiprocessing.Pool(a.j) as pool:
            results = list(pool.imap_unordered(verify_batch, jobs))
    assert sorted(results) == [job[0] for job in jobs]
    print(a.mode, "batches passed", len(jobs), flush=True)


if __name__ == "__main__":
    main()
