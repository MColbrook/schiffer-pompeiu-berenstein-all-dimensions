"""Degree-20 split trial in A3. Run with assertions and python-flint.

The polynomial arithmetic uses Q[b,d,x]. Shape comparisons use Arb.
The exact recurrence and transfer routines are in trial_core.
"""
from flint import arb, ctx
import trial_core as T
from trial_core import A, b, d, x, z, byx, soft, capx, dlim

if not __debug__:
    raise RuntimeError("Enable assertions")


def init():
    """Return nominal rows, exact corrections and denominator before P2."""
    exact, Q = T.solve_exact()
    assert (
        Q
        == (T.o + d / 9) ** 2
        * (T.o + d / 20) ** 2
        * (T.o + 2 * d / 63) ** 2
        * (T.o + 5 * d / 216) ** 2
    )
    T.prep(9, 36)
    h = [T.S] + [z] * 9
    for k in range(1, 10):
        F = T.eval_jet(h, k)
        if k > 1:
            for i, c in byx(soft(F)).items():
                if i > 20:
                    continue
                if i == 2:
                    q = c / d
                    assert q * d == c
                else:
                    t = 2 * (2 * i - 1) * (i - 2)
                    q = 3 * c / t * sum((-(i + 1) * d / t) ** l for l in range(31))
                h[k - 1] += dlim(q, 30) * x ** i
            F = T.eval_jet(h, k)
        hard = sum(
            (c * (-1 if i % 3 == 0 else 1) * x ** i for i, c in byx(F).items() if i % 3 != 2), z
        )
        h[k] = capx(dlim(hard, 30), 20)
    print("Nominal degrees", [T.deg(a) for a in h], flush=True)
    assert [T.deg(a) for a in h] == [2, 4, 8, 10, 14, 16, 20, 20, 20, 19]
    delta = [exact[i] - h[i] * Q ** i for i in range(6)]
    for row in (h, delta):
        for i, F in enumerate(row):
            assert not F or T.deg(F) <= min(20, max(2, 4 * i))
            for (j, k, l), _ in F.terms():
                assert k >= 1 and (l + j) % 2 == 0
                assert k != 1 or l <= 2
                assert k >= 31 if row is delta else k <= 30
    assert replace_linear(h, 5) == h[:6]
    return h, delta, Q


def replace_linear(h, order):
    """Taylor coefficients through order of the nominal rows after P2."""
    heights = (h + [z] * (order + 1))[: order + 1]
    a = [
        sum((v * b ** int(j) for (j, k, l), v in F.terms() if k == 1 and l == 2), z)
        for F in heights
    ]
    rows = []
    for k, F in enumerate(heights):
        rest = A.from_dict({ijk: c for ijk, c in F.terms() if ijk[1] != 1})
        linear = a[k] * x ** 2 + sum(
            (((-1) ** (k - i) + (-2) ** (k - i) * b * x) * a[i] for i in range(k)), z
        )
        rows.append(rest + d * linear)
    return rows


def shape(h, delta, Q):
    ctx.prec = 160

    def majorants(L, s, B):
        L, s, B = map(arb, (L, s, B))
        D = arb("1.815")
        den = Q(0, -T.fmpq(1815, 1000), 0)
        assert den > 0
        sums = [arb(0) for _ in range(4)]

        def add(amount, l):
            for k, factor in enumerate((1, l, l * l, (l + 1) ** 4)):
                sums[k] += amount * factor

        for row, step in ((h, s), (delta, s / den)):
            for i, F in enumerate(row):
                for (j, k, l), v in F.terms():
                    j, k, l = map(int, (j, k, l))
                    if k == 1 and l < 2:
                        continue
                    c = abs(arb(v)) * step ** i * B ** j * D ** k
                    add(c * L ** l, l)
                    if k == 1:
                        add(c * 2 * B * L * s / (1 - 2 * s), 1)
                        add(c * s / (1 - s), 0)
        return sums

    # True first and second coefficients used by the angular transport.
    denom = arb(Q(0, -T.fmpq(1815, 1000), 0))
    for L, cap in ((3, 34000), (4, 170000)):

        def mass(poly):
            return sum(
                (
                    abs(arb(v)) * arb(".202") ** int(j) * arb("1.815") ** int(k) * arb(L) ** int(l)
                    for (j, k, l), v in poly.terms()
                ),
                arb(0),
            )

        cost = mass(h[2]) + mass(delta[2]) / denom ** 2
        print("Second coefficient", L, cost.str(14), flush=True)
        assert cost < arb(cap)

    for radius, bounds in [
        ("1.11", ("1.155", "2.333", "4.778", "101.15")),
        ("1.84", ("3.238", "6.693", "14.326", "331.55")),
    ]:
        values = majorants(radius, ".002", ".202")
        print("Shape", radius, *[x.str(12) for x in values], flush=True)
        assert all(v < arb(cap) for v, cap in zip(values, bounds))
    for L, s, B, cap in [
        ("4", ".002", ".202", "18"),
        ("3.2", ".00385", ".202", "13"),
        ("2.75", ".002", "1.2", "8"),
        ("1.85", ".0001", ".202", "3.12"),
        ("5.5", ".00035", ".202", "32"),
    ]:
        v = majorants(L, s, B)[0]
        print("Height", L, s, B, v.str(12), flush=True)
        assert v < arb(cap)


if __name__ == "__main__":
    shape(*init())
    print("A3 nominal trial, exact correction and shape passed.")
