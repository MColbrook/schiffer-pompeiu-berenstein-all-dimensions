"""Direct Arb phase cross-check at selected labels, including an odd endpoint."""
from flint import arb as a, ctx
import check_retained_scan as fs
import numpy as np
import types
from math import isqrt

ctx.prec = 128
constants, top, data, charge = fs.tables()
pi = a.pi()
u = a(3).sqrt() / 2
alpha = (u - pi / 6) / pi
beta = 3 * u / pi + a(1) / 4
seen = set()


def observe(n, j, k, table):
    seen.add(k)
    return int(fs.cost(n, j, k, table))


def examine(n):
    assert fs.FIRST <= n < fs.STOP
    p = a(n) / 2
    j0 = isqrt(879 * 879 * n // 2000000)
    idx = (alpha * n + beta).floor().unique_fmpz()
    runs = 0
    for k in (int(idx), int(idx) + 1):
        d = (k - alpha * n - beta) * pi / u
        if abs(d) > a("1.817"):
            continue
        seen.clear()
        # Record each accepted site in a separate Python copy of the
        # recurrence, then compare both sums with the compiled routine.
        # Every site (including the first) calls cost in the scan.
        f = fs.scan.py_func
        scan = types.FunctionType(f.__code__, dict(f.__globals__, cost=observe))
        dd = (k - (constants[1] * n + constants[2])) * constants[3]
        args = n, dd, constants[0], top, data, charge
        with np.errstate(over="ignore"):
            s = scan(*args)
        assert s == fs.scan(*args)
        cnt = tests = 0
        for j in range(j0, n // 4 - 5):
            if 17405 * n < 200000 * j < 23395 * n:
                continue
            A = (
                20
                if 2000 * j <= 80 * n or 2000 * j >= 300 * n
                else 40
                if 2000 * j <= 148 * n
                else 85
            )
            v = a(j) / p
            w = 1 - (1 + 2 * v) ** (-2)
            X0 = n + 3 + d * (1 + w / 4 + a(".00383") * w * w)
            delta = 17 / p + a(".0071") * w * w
            X = X0 + a(0, delta.upper())
            nu = p - 1 + 2 * j
            c = nu / X
            q = (1 - c * c).sqrt()
            # dS/dX = q. Use the full interval for the derivative and
            # evaluate the phase itself directly at the midpoint.
            S = (X0 * X0 - nu * nu).sqrt() - nu * (nu / X0).acos() + a(0, (q * delta).upper())
            z = c / q
            E = (z + 5 * z ** 3 / 3) / (4 * nu)
            Y = (S + pi / 4 - E / 2 + a(0, (E / 2 + a("2.6") * A * q / p).upper())) / pi
            tests += 1
            if Y.contains_integer():
                cnt += 1
                assert j in seen, (n, k, j, Y)
        runs += 1
        print(
            n,
            k,
            tests,
            "orders tested,",
            cnt,
            "direct interval candidates,",
            len(seen),
            "scan candidates, sums in integer units",
            s,
            flush=True,
        )
    assert runs


if __name__ == "__main__":
    for n in (60180, 66800, 111272, 1399999):
        examine(n)
    print("All direct candidates included.")
