"""Check any remaining finite derivatives by reverse elimination."""

import fast
import gap
import fast_lu as lu
import product
from flint import arb as A, ctx
import sys, json, hashlib
import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions.")


def reverse_test(n, record):
    ctx.cap = gap.MMAX + 1
    ctx.prec = 112
    h = fast.polynomial(n, record)
    rad, d, R, g0, g1 = gap.radial(n)
    tau = abs(d)
    assert 0 < tau < A("1.815")
    step = 2 - n % 2
    for tolerance in (tau * A("1e-11"), A("1e-13")):
        U, V, err, m, q = gap.tables(n, h, rad, step, True, tolerance)
        band, ratios = lu.kernel(n, step, R, g0, g1, U, V)
        M = m // step
        N = len(band)
        assert band.shape == (N, 2 * M + 8) and 2 <= m <= 54 and q <= 32
        assert len(ratios) == N and (ratios[:-1] > 0).all()
        # J A^t J with J the index reversal. No rounding in either permutation.
        B = np.zeros((N, 2 * M + 1))
        for d0 in range(-M, M + 1):
            lo, hi = max(-d0, 0), min(N - d0, N)
            B[lo:hi, M + d0] = band[N - hi - d0 : N - lo - d0, M + d0][::-1]
        rt = A(N).sqrt()
        best = []
        for v in (np.ones(N), np.r_[ratios[:-1][::-1], 1.0]):
            for shift in (1.0e-6, 2.0e-7, 4.0e-8, 8.0e-9, 1.6e-9, 3.2e-10, 6.4e-11, 1.28e-11):
                back = gap.sch.inertia(B, v, shift)
                if 0 <= back < shift:
                    bound = (4 * (A(shift) - A(back)) - err) / tau
                    if bound > A(fast.DEFAULT) and bound / rt > A("2e-14"):
                        best.append(bound.lower())
                        break
        if len(best) == 2:
            return [n, m, q, fast.lower(min(best)), fast.lower(min(best) / rt)]
        direct = []
        for v in (np.ones(N), ratios):
            value = (product.direct(band[:, :-7].copy(), v) - err) / tau
            if value > A(fast.DEFAULT) and value / rt > A("2e-14"):
                direct.append(value.lower())
        if len(direct) == 2:
            return [n, m, q, fast.lower(min(direct)), fast.lower(min(direct) / rt), "product"]
    raise ArithmeticError(n)


def center(n, bits):
    ctx.prec = bits
    disc = A(n**4 + 4 * n**3 + 16 * n**2 + 96 * n + 144).sqrt()
    return float(((A((n + 2) * (n + 6)) + disc) / 2).sqrt().mid())


def finish(start, end):
    fast.check_machine()
    source = fast.hashes()
    passed = 0

    for first in range(start, end, 1000):
        path = fast.root.parent / "bridge" / "data" / ("%05d.jsonl" % first)
        log = fast.root / "certificates" / ("%05d.json" % first)
        x = json.loads(log.read_bytes())
        witness = path.read_bytes()
        fail = fast.audit(x, first, hashlib.sha256(witness).hexdigest(), source)
        records = witness.splitlines()
        assert len(records) == 1000
        for i, line in enumerate(records):
            record = json.loads(line)
            n = first + i
            assert record["n"] == n and record["prec"] == 272
            assert center(n, 112) == center(n, 272)
        for n in fail:
            print("extra test", reverse_test(n, json.loads(records[n - first])), flush=True)
        passed += len(fail) + len(x["certificates"])
    assert passed == end - start
    print("All derivatives checked for", start, "through", end - 1, flush=True)


if __name__ == "__main__":
    a, b = map(int, sys.argv[1:]) if len(sys.argv) > 1 else (1000, 60000)
    assert a % 1000 == b % 1000 == 0 and 1000 <= a < b <= 60000
    finish(a, b)
