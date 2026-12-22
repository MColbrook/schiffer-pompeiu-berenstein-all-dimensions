"""Sections 12 and 13. The fixed dyadic matrix centre for 1000 <= n < 60000.

Read the dyadic entries used for the two band matrices. The 59,000
individual residual tests are in check_balanced_witness.py.
"""

import ast
import hashlib
from pathlib import Path

import numpy as np
from flint import arb as A
from flint import arb_poly, ctx


def majorant(root):
    data = np.load(root / "balanced_coefficients.npy", allow_pickle=False)
    assert data.shape == (16548, 6) and data.dtype == np.float64
    assert np.isfinite(data).all()
    digest = hashlib.sha256(data.tobytes()).hexdigest()
    assert digest == "cb2dc5f02a1f0d3a3fac4a2387e47f7e3c443d0983be6ddbd3fa58636d9b2c39"
    print("Coefficient data", digest)
    beta, eps, D = A(1) / 499, A(1) / 500, A("1.815")
    Q = A(1)
    for k in (5, 8, 11, 14):
        factor = 1 - (k + 1) * D / (2 * (2 * k - 1) * (k - 2))
        assert factor > A(".79")
        Q *= factor**2
    assert Q**-5 < 10**6

    coefs = [A(0)] * 31
    leading = 0
    for row in data:
        i, j, m, k, l = map(int, row[:5])
        assert (i, j, m, k, l) == tuple(row[:5])
        assert i in (0, 1) and 0 <= j <= (5 if i else 13)
        assert 0 <= m <= 40 and 1 <= k <= 66 and 0 <= l <= 30
        assert (m + l) % 2 == 0 and (k > 1 or l == 2)
        # Exact binary64 values in the input, including subnormal values.
        num, den = float(row[5]).as_integer_ratio()
        c = A(num) / den
        assert abs(c) < 10**40
        if (i, j, m, k, l) == (0, 0, 0, 1, 2):
            assert c == A(1) / 2
            leading += 1
        w = abs(c) * (eps / (Q if i else 1)) ** j * beta**m * D**k
        coefs[l] += w
        if k == 1:  # monic term P_2
            coefs[0] += w * eps
            coefs[1] += w * 2 * beta * eps
    assert leading == 1

    for base, caps in [
        ("1.11", ("1.155", "2.333", "4.778", "101.15")),
        ("1.84", ("3.238", "6.693", "14.326", "331.55")),
    ]:
        vals = [A(0)] * 4
        for l, w in enumerate(coefs):
            value = w * A(base) ** l
            for i, charge in enumerate((1, l, l * l, (l + 1) ** 4)):
                vals[i] += value * charge
        print("Shape sums at", base, *[v.str(12) for v in vals])
        assert all(v < A(u) for v, u in zip(vals, caps))
    H = arb_poly(coefs)
    assert H(A("1.11")) - D * A("1.11") ** 2 / 2 < A(".024") * D
    assert H(A("1.46")) < A("2.01")
    return H


def bands(root, H):
    """Truncation and rounding constants in the two derivative matrices."""
    L = A("1.46")
    s, err = [A(1), A("1.42")], [A(96), A(160)]
    for k in range(35):
        v = (k + 1) * s[k + 1] + A("1.08") * s[k]
        w = (k + 1) * (err[k + 1] + 40 * s[k + 1]) + A("1.08") * err[k] + 90 * s[k]
        if k:
            v += s[k - 1] / 500
            w += (err[k - 1] + 40 * s[k - 1]) / 500
        if k > 1:
            v += s[k - 2] / 10**6
            w += (err[k - 2] + 40 * s[k - 2]) / 10**6
        s.append(v / ((k + 1) * (k + 2)))
        err.append(w / ((k + 1) * (k + 2)))
    K = arb_poly(s)
    y = H(L)
    assert (A("1.71") * 18).exp() * (y / 18) ** 37 < A("1e-20")
    print(
        "Band bounds",
        y.str(12),
        K(y).str(12),
        arb_poly(err)(y).str(12),
        (K.derivative()(y) * y).str(12),
    )
    assert K(y) < 25 and arb_poly(err)(y) < 5400 and K.derivative()(y) * y < 83

    # Verify the 60 actual pairs of truncations without choosing new ones.
    tree = ast.parse((root / "check_balanced_lattice.py").read_text(encoding="utf8"))
    (table,) = [
        ast.literal_eval(t.value.args[0])
        for t in tree.body
        if isinstance(t, ast.Assign) and t.targets[0].id == "bounds"
    ]
    assert len(table) == 3
    for tier, tol in zip(table, ("5e-9", "1e-10", "5e-13")):
        assert len(tier) == 20
        for i, (q, m) in enumerate(tier, 1):
            assert 2 <= q <= 25 and 2 <= m <= 54 and m % 2 == 0
            G = H * (A(i) / 20)
            P = arb_poly([s[q]])
            for v in reversed(s[:q]):
                P = (P * G).truncate(m + 1) + v
            assert 2 * (K(G(L)) - P(L)) < A(tol)
        print("Twenty bins passed at", tol)


def witness_bounds():
    """Constants in the residual and fixed point arguments."""
    # The pair for each raw row has a lower bound before the last shear.
    assert A(1000) / 1005 > A(".995")
    assert 1 + A(2 * 279) / 1000 < A("1.56")
    assert (A(".44") / (A("1.005") * A("1.78"))).sqrt() / A("1.28") > A(1) / 3
    assert A("1.45") * (A(1001) / 999).sqrt() < A("1.46")
    # Pressure and flux in the Euclidean norm.
    for radius, cap in [("18", "1.71"), ("2.11", "1.636")]:
        t = A(radius) / 1000
        assert (1 + A(5).sqrt()) / 2 + A(5).sqrt() * ((1 - t) ** -2 - 1) < A(cap)
    assert 18 * (18 * A("1.71")).exp() < 27 * A("30.6").exp()
    assert A(2).sqrt() + A("2.11") / (1000 - A("2.11")) < A("1.42")
    assert A("1.42") * (A("1.636") * A("2.11")).exp() < 46
    # Cauchy bound in the radial refinement.
    assert 2 * A(3).exp() * (A("3.01e-16") ** 11) / (1 - A("3.01e-16")) < A("1e-152")
    # Weighted Newton map and transfer.
    assert A("2.01") + 2 * 5 * A("1e-12") * A("1.815") < A("2.11")
    assert 184 * 240000000 * A("5e-12") < A(".221")
    assert 240000000 * A("1e-20") / (4 * A("1e-12")) < A(".601")
    assert A(".221") + A(".601") < 1
    print("Normalization, tails and contraction passed.")


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    ctx.prec = 192
    root = Path(__file__).resolve().parent
    H = majorant(root)
    bands(root, H)
    witness_bounds()


if __name__ == "__main__":
    main()
