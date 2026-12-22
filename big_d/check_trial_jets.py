"""Finite Taylor estimates for the 160-row fit (A3, F3).

Signed nominal orders 6 to 11 are evaluated in the rational polynomial
ring. The correction terms through order 11 and all terms at orders
12 to 17 are bounded via positive convolutions, with Arb throughout.
"""
from functools import lru_cache
from flint import arb, arb_poly, ctx
import trial_core as T
from check_trial20 import init, replace_linear, x, z, byx

if not __debug__:
    raise RuntimeError("Enable assertions")

ctx.prec = 160
D, bmax = arb("1.815"), arb(".202")
P = arb(30000)
K, signed = 17, 11
radii = (arb("1.758"), arb("2.8"))


def factor(j):
    return arb(".007" if j <= 10 else ".002" if j <= 20 else ".00035" if j <= 44 else ".00007")


@lru_cache(None)
def monomial(j, k):
    return bmax ** j * D ** k


def by_degree(F):
    """Absolute sum evaluated in b,d at fixed x degrees."""
    out = {}
    for (j, k, l), c in F.terms():
        l = int(l)
        out[l] = out.get(l, 0) + abs(arb(c)) * monomial(int(j), int(k))
    return out


def mass(F, k):
    """Output weighted by f_i, divided by D^2 and scaled by P^(1-k)."""
    values = by_degree(F)
    assert all(i <= 4 * K for i in values)
    return [
        P ** (1 - k) / D ** 2 * sum((v * factor(i) * B ** i for i, v in values.items()), arb(0))
        for B in radii
    ]


def nominal_jets(h):
    T.prep(signed, 4 * signed)
    sums = [arb(0), arb(0)]
    for k in range(1, signed + 1):
        # eval_jet omits the leading linear action on h[k].
        F = T.eval_jet(h, k) + sum(
            (v * (1 if i % 3 == 0 else -1) * x ** i for i, v in byx(h[k]).items() if i % 3 != 2), z
        )
        assert all(t >= 2 and r <= 4 * k for (_, t, r), _ in F.terms())
        if k >= 6:
            costs = mass(F, k)
            sums = [s + v for s, v in zip(sums, costs)]
            print("Signed nominal order", k, *[v.str(10) for v in costs], flush=True)
    return sums


def absolute_rows(h, delta, den):
    def scaled(F, i, div):
        by = by_degree(F)
        assert all(j <= 4 * i for j in by)
        return arb_poly([by.get(j, 0) for j in range(4 * i + 1)]) * (P * div) ** (-i)

    nom = [arb_poly([])] + [scaled(h[i], i, arb(1)) for i in range(1, K + 1)]
    err = [arb_poly([])] + [
        scaled(delta[i], i, den) if i < len(delta) else arb_poly([]) for i in range(1, K + 1)
    ]
    return nom, err


def absolute_jets(h, delta, den):
    T.prep(K, 4 * K)
    A, E = absolute_rows(h, delta, den)
    M = [arb_poly([1])] + [arb_poly([]) for _ in range(K)]
    R = [arb_poly([]) for _ in range(K + 1)]
    sums = [arb(0), arb(0)]
    for m in range(K + 1):
        # M_l is the majorant for powers using nominal factors only.
        # R_l collects all products using at least one correction.
        @lru_cache(None)
        def cost(a, k):
            W = T.tr(a, k, m)
            assert all(a - 2 * k <= j <= a + 4 * k for (_, _, j), c in W.terms())
            return mass(W, k)

        for l in range(m, K + 1):
            assert max(M[l].length(), R[l].length()) <= 4 * l + 1
            for a in range(4 * l + 1):
                for k in range(max(0, 6 - l), K - l + 1):
                    v = R[l][a] if l + k <= signed else R[l][a] + M[l][a]
                    if v.is_zero():
                        continue
                    for i, c in enumerate(cost(a, k)):
                        sums[i] += c * v
        T.tr.cache_clear()
        cost.cache_clear()
        print("Absolute contributions through power", m, *[v.str(10) for v in sums], flush=True)
        if m == K:
            break
        MM = [arb_poly([]) for _ in range(K + 1)]
        RR = [arb_poly([]) for _ in range(K + 1)]
        for l in range(m, K):
            for i in range(1, K - l + 1):
                MM[l + i] += M[l] * A[i]
                RR[l + i] += M[l] * E[i] + R[l] * (A[i] + E[i])
        M = [v * (arb(1) / (m + 1)) for v in MM]
        R = [v * (arb(1) / (m + 1)) for v in RR]
    return sums


def check():
    nominal, delta, Q = init()
    den = arb(Q(0, -T.fmpq(1815, 1000), 0))
    assert den > 0
    h = replace_linear(nominal, K)
    main = nominal_jets(h)
    extra = absolute_jets(h, delta, den)
    for B, u, v, limit in zip(radii, main, extra, ("5.5e-26", "1e-21")):
        print("Radius", B.str(8), "scaled sum", (u + v).str(12), flush=True)
        assert u + v < arb(limit)
    print("A3 transformed finite Taylor estimates passed.")


if __name__ == "__main__":
    check()
