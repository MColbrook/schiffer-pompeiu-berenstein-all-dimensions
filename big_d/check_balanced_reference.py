"""Check the derivative matrix in dimensions 1,000 and 1,023.

Use Arb to propagate endpoint columns independently of the band assembly.
"""

from pathlib import Path

import numpy as np
from flint import arb, arb_mat, arb_poly, ctx

base = Path(__file__).resolve().parent
folder = base / "verification_balanced"
a = arb


def data(n, anchor):
    ctx.prec = 6144
    p = a(n) / 2
    C = a((n + 2) * (n + 4)).sqrt()
    x = C + anchor
    for _ in range(7):
        x = (x - x.bessel_j(p) / x.bessel_j(p - 1)).mid()
    h = a("1e-825")
    assert (x - h).bessel_j(p) * (x + h).bessel_j(p) < 0
    assert abs(x - C - anchor) < a("3e-16")
    X = x + a(0, h)
    q = [a(1), a(0)]
    for k in range(n):
        q.append((n + 2 * k) * q[-1] / X - q[-2])
    return X, X - C, q


def solve(n):
    arr = np.load(folder / ("cross_%d.npz" % n))
    R, d, rad = data(n, float(arr["d"]))
    ctx.prec = 192
    R = R + 0
    d = d + 0
    p = a(n) / 2
    l = n // 2
    T = (a(n - l) / l).sqrt()
    b = T - 1 / T
    J = (n + 1) // 2
    step = 2 - n % 2
    N = (J + step - 1) // step
    q = 25
    m = 54
    # Taylor data in y via the two first-order pressure/flux identities
    P = []
    for j in range(J):
        k = 2 * j
        u = rad[k] + 0
        v = rad[k + 1] + 0
        dot = u * float(arr["g0"][j]) + v * float(arr["g1"][j])
        assert dot > 0 or dot < 0
        flux = k * u / R - v
        norm = (u * u + flux * flux).sqrt() * (1 if dot > 0 else -1)
        y = [u / norm]
        z = [flux / norm]
        c = k * (k + n - 2) / (R * R)
        coeff = [(-1 / R) ** t for t in range(q)]
        for t in range(q):
            y.append(
                (z[t] + (n - 1) / R * sum(coeff[t - i] * y[i] for i in range(t + 1))) / (t + 1)
            )
            z.append(
                (c * sum((t - i + 1) * coeff[t - i] * y[i] for i in range(t + 1)) - y[t]) / (t + 1)
            )
        assert all(term.rad() < a("1e-30") for term in y)
        P.append(y)
    # Enclose the exact coefficient table, including binary64 conversion
    h = [a(0)] * 31
    e = 1 / p
    Q = a(1)
    for j in (5, 8, 11, 14):
        Q *= (1 + (j + 1) * d / (2 * (2 * j - 1) * (j - 2))) ** 2
    for kind, t, m1, k, j, val in np.load(base / "balanced_coefficients.npy"):
        j = int(j)
        v = (
            (e / (Q if kind else 1)) ** int(t)
            * b ** int(m1)
            * d ** int(k)
            * a(float(val))
            * (1 + a(0, 2**-51))
        )
        h[j] += v
        if k == 1:
            h[0] -= v * e / (1 + e)
            h[1] -= v * 2 * b * e / (1 + 2 * e)
    hs = arb_poly(h)
    power = arb_poly([1])
    powers = []
    for _ in range(q + 1):
        powers.append([power[i] for i in range(m + 1)])
        power = (power * hs).truncate(m + 1)
    W = (arb_mat(P) * arb_mat(powers)).tolist()
    # Multiplication by X in the endpoint basis G_i.
    up = []
    stay = []
    down = []
    eta = [a(1)]
    r = a(l) / n
    for j in range(J + m + 1):
        x = j / p
        U = T * (1 - r + x) * (1 + x - e) / ((1 - r) * (1 + 2 * x) * (1 + 2 * x - e))
        D = T * x * (r + x - e) / ((1 - r) * (1 + 2 * x - 2 * e) * (1 + 2 * x - e))
        up.append(U)
        stay.append(T - U - D)
        down.append(D)
        if j:
            eta.append(eta[-1] * (D / up[j - 1]).sqrt())
    g = a(145) / 100
    lam = a(5) / 4
    start = 196 * n // 2000
    end = (218 * n + 1999) // 2000
    V = [
        g**i
        if i <= start
        else g**start * eta[i] / eta[start]
        if i <= end
        else g**start * eta[end] / eta[start] * lam ** (i - end)
        for i in range(J)
    ]
    lower = [(g**i).min(lam**end * eta[i] / eta[end]) if i < end else lam**i for i in range(J)]
    matrices = [arr[x] for x in ("H", "V", "W")]
    weights = [eta, V, lower]
    rows = [[a(0)] * N for _ in matrices]
    cols = [[a(0)] * N for _ in matrices]
    for j in range(0, J, step):
        v = {j: a(1)}
        total = {i: a(0) for i in range(max(0, j - m), min(J, j + m + 1), step)}
        for k in range(m + 1):
            w = {}
            for i, f in v.items():
                if i in total:
                    total[i] += W[i][k] * f
                if i:
                    w[i - 1] = w.get(i - 1, 0) + f * down[i]
                w[i] = w.get(i, 0) + f * stay[i]
                w[i + 1] = w.get(i + 1, 0) + f * up[i]
            v = w
        for i, f in total.items():
            for t, (A, wt) in enumerate(zip(matrices, weights)):
                diff = abs(f * wt[i] / wt[j] - float(A[i // step, (m + j - i) // step]))
                rows[t][i // step] += diff
                cols[t][j // step] += diff
    print("n", n, "verified root displacement", d, "active", N)
    for name, v, w in zip(("H", "V", "W"), rows, cols):
        assert all(y < a("1e-12") for y in v + w)
        print(
            name,
            "max row and col upper bounds",
            max(float(x.upper()) for x in v),
            max(float(x.upper()) for x in w),
            flush=True,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for n in (1000, 1023):
        solve(n)
