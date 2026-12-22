"""Weighted pole-coordinate derivative and leakage certificate.

All indices, including J, refer to the full angular basis. Even dimensions
use only even modes. Arb and integer arithmetic bound the residual of the
approximate inverse.
"""

from dataclasses import dataclass
from math import ceil, log2

import numpy as np
from flint import arb as A
from flint import arb_mat as Mat
from flint import arb_poly as Pol
from flint import arb_series as Series
from flint import ctx
from numba import njit

if not __debug__:
    raise RuntimeError("Assertions required")

S = 1 << 54
X_LIMIT = 1 << 55
H_LIMIT = 1 << 60
G_LIMIT = 1 << 59
C_LIMIT = 1 << 56
D_LIMIT = 1 << 61
L_LIMIT = 1 << 59


@dataclass(frozen=True)
class Certificate:
    inverse: A
    leakage: A
    defect: A
    error: A  # complete column norm of the matrix error
    tail: A  # analytic truncation cost before rounding
    remote_leakage: A  # j >= J+K+1
    inverse_columns: tuple
    leakage_columns: tuple  # active columns J <= j < J+K+1
    indices: tuple
    tail_indices: tuple
    low: int  # exclusive cutoff
    low_leakage: A  # low rows of the leakage operator
    K: int
    Q: int


def _parts(x, h, hp, n, R, b, positive):
    if positive:
        G = 4 * (1 + b * x + x * x) * hp**2
        r = 1 / (R - h)
        w = (1 - G * r**2).sqrt()
        return 2 - w, G * r**3 / w, n * hp * r**2 / w
    G = 4 * (1 + b * x - x * x) * hp**2
    r = 1 / (R + h)
    w = (1 + G * r**2).sqrt()
    return w, -G * r**3 / w, n * hp * r**2 / w


def _powers(h, parts, Q):
    B, c, j = parts
    power, old = 1, 0
    for k in range(Q + 1):
        yield k * old * B + power * c, power * j
        old, power = power, power * h


def _round(x):
    y = x * S
    k = int(y.mid().floor().unique_fmpz())
    assert abs(y - k) < 2
    return k


def _xmat(n, width, base, b):
    l, h = n // 2, (n + 1) // 2
    T = (A(h) / l).sqrt()
    X, G = [], []
    for j in range(width):
        a = n + 4 * j
        up = T * base * n * (h + 2 * j) * (n + 2 * j - 2) / (h * a * (a - 2))
        center = b * (4 * j * (n + 2 * j - 2)) / (a * (a - 4))
        down = T * (2 * j * n * (l + 2 * j - 2)) / (base * h * (a - 4) * (a - 2))
        X.append([_round(up), _round(center), _round(down)])
        G.append(
            [_round(up * (-4 * j) / n), _round(center), _round(down * (2 * (n + 2 * j - 2)) / n)]
        )
    return np.array(X, dtype=np.int64), np.array(G, dtype=np.int64)


def _table(n, R, h, J, pairs, base, K, Q, indices):
    """Round the analytic coefficient table to the signed grid 2^-54."""
    assert ctx.cap == K + 1
    b = 2 * (n % 2) / A(n * n - n % 2).sqrt()
    t = (A(n - n // 2) / (n // 2)).sqrt() * base
    radius = t * (1 + A(1) / n)
    G = t * (2 + A(4) * J / n).max(A(4))
    # Common positive mass bound, including the differentiated multiplier.
    major = Pol([abs(a).upper() for a in h.coeffs()])
    H = major(radius)
    Hp = major.derivative()(radius)
    assert H < 8 and 4 * (1 + b * radius + radius**2) * Hp**2 < (R - H) ** 2
    parts = _parts(radius, H, Hp, n, R, b, True)
    # For the discarded radial orders use the component norm (f,f'/4).
    trans = (n - 1) / (R - 8) + (1 + (4 * J * (A(n) / 2 + J) + n) / (R - 8) ** 2) / 4
    assert trans < 4
    radial_tail = (
        2 * A(32).exp() * (H / 8) ** Q * (4 * parts[0] + H / 8 * (parts[1] + G * parts[2]))
    )
    # Coefficient enclosures for the ODE after clearing (R+y)^2.
    inv = 1 / R
    c1 = [(n - 1 - 2 * k) * (k + 1) * inv for k in range(Q - 1)]
    c2 = [(k * (n - k) - n + 1) * inv**2 - 1 for k in range(Q - 1)]
    c3, c4 = 2 * inv, inv**2
    radial = []
    for i in indices:
        f = [A(x) for x in pairs[i]]
        assert len(f) == 2 and abs(f[0]) < 2 and abs(f[1]) < 2
        eig = (2 * i * (n - 2 + 2 * i)) * c4
        for k in range(Q - 1):
            z = c1[k] * f[k + 1] + (eig + c2[k]) * f[k]
            if k:
                z -= c3 * f[k - 1]
            if k >= 2:
                z -= c4 * f[k - 2]
            f.append(z / ((k + 1) * (k + 2)))
        radial.append(f)
    maxima = [max(abs(z).upper() for z in col) for col in zip(*radial)]
    total = sum((m * (a + G * c) for m, (a, c) in zip(maxima, _powers(H, parts, Q))), A(0))
    x = Series([0, 1])
    p = Series(major.coeffs())
    pm = _parts(x, p, Series(major.derivative().coeffs()), n, R, b, True)
    kept = sum((m * (a + G * c) for m, (a, c) in zip(maxima, _powers(p, pm, Q))), Series([0]))
    assert kept.prec == ctx.cap
    angular_tail = total - Pol([kept[k] for k in range(K + 1)])(radius)
    tail = (angular_tail + radial_tail).upper()
    assert tail >= 0
    y = Series(h.coeffs())
    actual = _parts(x, y, Series(h.derivative().coeffs()), n, R, b, False)
    coeff = []
    for a, c in _powers(y, actual, Q):
        assert a.prec == c.prec == ctx.cap
        coeff.append([a[k] for k in range(K + 1)] + [c[k] for k in range(K + 1)])
    table = Mat(radial) * Mat(coeff)
    tab = np.array([[_round(z) for z in row] for row in table.tolist()], dtype=np.int64)
    # In the k-th Horner step each of the two tables has at most 2K+1
    # active entries in any column, with at most three products per entry.
    eta = A(0)
    for _ in range(K + 1):
        eta = (t + A(6) / S) * eta + (6 * total + 2 + 3 * (2 * K + 1)) / S
    g = t * (2 + A(4) * (J + K) / n)
    rounding = eta * (1 + g) + (6 * (total + eta) + 3 * (2 * K + 3)) / S
    X, gradient = _xmat(n, J + K + 1, base, b)
    return tab, X, gradient, tail, (tail + rounding).upper()


@njit(inline="always")
def _mul(a, b, bits):
    # Exact floor of a*b / 2^(2*bits), including the low-product carry.
    mask = (1 << bits) - 1
    ah, al = a >> bits, a & mask
    bh, bl = b >> bits, b & mask
    return ah * bh + ((ah * bl + al * bh + ((al * bl) >> bits)) >> bits)


@njit(inline="always")
def _step(y, x, j):
    z = _mul(y[j], x[j, 1], 27)
    if j + 1 < len(y):
        z += _mul(y[j + 1], x[j, 0], 27)
    if j:
        z += _mul(y[j - 1], x[j, 2], 27)
    return z


@njit
def _assemble(tab, x, g, step, K):
    rows = len(tab)
    width = len(x)
    columns = (width + step - 1) // step
    out = np.zeros((rows, columns), dtype=np.int64)
    for i in range(rows):
        center = i * step
        a, c = np.zeros(width, dtype=np.int64), np.zeros(width, dtype=np.int64)
        w, z = np.zeros(width, dtype=np.int64), np.zeros(width, dtype=np.int64)
        for k in range(K, -1, -1):
            for j in range(max(0, center - K + k), center + K - k + 1):
                val = _step(a, x, j)
                val2 = _step(c, x, j)
                if j == center:
                    val += tab[i, k]
                    val2 += tab[i, k + K + 1]
                assert -H_LIMIT < val < H_LIMIT and -H_LIMIT < val2 < H_LIMIT
                w[j], z[j] = val, val2
            w, a = a, w
            z, c = c, z
        for j in range(max(0, center - K), center + K + 1):
            assert -C_LIMIT < c[j] < C_LIMIT
        for j in range(max(0, center - K - 1), center + K + 2):
            if j % step == 0:
                out[i, j // step] = a[j] + _step(c, g, j)
    return out


def _columns(m, limit):
    assert m.min() > -limit and m.max() < limit and m.shape[0] < 4096
    mag = np.abs(m)
    # First establish room for the unshifted signed sums.
    assert ((mag >> 16) + 1).sum(axis=0).max() < 1 << 46
    sums = mag.sum(axis=0)
    assert sums.max() < limit
    return sums


@njit
def _products(Lt, D, one, low):
    """Column upper bounds for I-LD and L D_tail. Inputs are scaled integers."""
    rows = D.shape[0]
    out = np.zeros((2, D.shape[1]), dtype=np.int64)
    for j in range(D.shape[1]):
        v = np.zeros(rows, dtype=np.int64)
        count = 0
        for k in range(rows):
            if D[k, j] != 0:
                count += 1
                b = D[k, j]
                for i in range(rows):
                    v[i] += _mul(Lt[k, i], b, 30)
        if j < rows:
            v[j] -= one
        val = np.int64(0)
        small = np.int64(0)
        for i in range(rows):
            val += abs(v[i]) + count
            if i < low:
                small += abs(v[i]) + count
        out[0, j] = val
        out[1, j] = small
    return out


def check(n, R, h, J, pairs, base="1.005", *, low=None, K=60, Q=44):
    """Verify the two weighted absolute column bounds for the supplied trial.

    R encloses the radial zero, h is a real arb_poly and pairs contains
    enclosures of unit surface data for each angular index below J.
    Supplied inputs are assumed independently certified. low is an
    exclusive cutoff for the optional low-output part of the leakage.
    K and Q are the angular and radial truncation degrees.
    """
    assert type(n) is int and 149 <= n <= 899
    assert type(J) is int and 3 <= J <= n + 100 and len(pairs) >= J
    assert type(K) is int and 2 <= K <= 512 and type(Q) is int and 2 <= Q <= 256
    assert ctx.prec >= 96
    if low is None:
        low = (13 * n + 39) // 40
    assert type(low) is int and 0 <= low <= J
    R, base = A(R), A(base)
    assert n < R < n + 5 and base >= 1
    step = 2 - n % 2
    if step == 2:
        assert all(z == 0 for z in h.coeffs()[1::2])
    idx = tuple(range(0, J, step))
    nrows = len(idx)
    tail_idx = tuple(range(nrows * step, J + K + 1, step))
    nlow = (low + step - 1) // step
    old_prec, old_cap = ctx.prec, ctx.cap
    try:
        ctx.prec = min(ctx.prec, 160)
        ctx.cap = K + 1
        tab, x, g, analytic, error = _table(n, R, h, J, pairs, base, K, Q, idx)
    finally:
        ctx.cap = old_cap
        ctx.prec = old_prec
    for a, bound in [(tab, H_LIMIT), (x, X_LIMIT), (g, G_LIMIT)]:
        assert a.min() > -bound and a.max() < bound
    D = _assemble(tab, x, g, step, K)
    _columns(D, D_LIMIT)
    # Obtain an arbitrary dyadic approximate inverse with a checked scale.
    V = np.linalg.inv(D[:, :nrows].astype(np.float64) / S)
    assert np.all(np.isfinite(V))
    exponent = 58 - ceil(log2(max(1, float(np.linalg.norm(V, 1)))))
    assert 7 <= exponent <= 58
    scale = 1 << exponent
    guess = np.rint(V * scale)
    assert np.abs(guess).max() < L_LIMIT
    L = guess.astype(np.int64)
    lc = _columns(L, L_LIMIT)
    bound = A(int(lc.max())) / scale
    one = scale >> 6
    prod = _products(np.ascontiguousarray(L.T), D, one, nlow)
    defect = (A(int(prod[0, :nrows].max())) / one + bound * error).upper()
    if not defect < 1:
        raise ArithmeticError("inverse residual >= 1, increase K or Q")
    inv_cols = tuple((A(int(v)) / scale / (1 - defect)).upper() for v in lc)
    leak_cols = tuple(
        ((A(int(v)) / one + bound * error) / (1 - defect)).upper() for v in prod[0, nrows:]
    )
    # Beyond the band there is no represented term in D.
    remote = (bound * error / (1 - defect)).upper()
    leakage = max((*leak_cols, remote))
    low_defect = A(int(prod[1, :nrows].max())) / one + bound * error
    low_direct = A(int(prod[1, nrows:].max())) / one + bound * error
    low_leakage = (low_direct + low_defect * leakage).upper()
    return Certificate(
        max(inv_cols),
        leakage,
        defect,
        error,
        analytic,
        remote,
        inv_cols,
        leak_cols,
        idx,
        tail_idx,
        low,
        low_leakage,
        K,
        Q,
    )
