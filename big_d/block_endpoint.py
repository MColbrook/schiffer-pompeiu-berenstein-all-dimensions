"""Endpoint-coordinate fits for the block certificates."""

from block_monomial import (
    ONE,
    A,
    M,
    Poly,
    Z,
    bands,
    ctx,
    inverse,
    jac,
    mv,
    norm,
    physical_tests,
    projection,
    radial,
    trial,
)


def multiplier(H, L, u, v, z, step):
    # Column j is projection of G_j h. Preserve all upward excursions.
    K = (len(H) - 1) * step
    D = L + K + 2
    assert len(u) > D
    prev = [Z] * D
    x = [Z] * D
    x[: K + 1 : step] = H
    cols = []
    for j in range(L + 1):
        if j % step == 0:
            cols.append(x[: L + 1 : step])
        if j == L:
            break
        y = [Z] * D
        a = 1 / u[j]
        for i in range(max((j + 1) % step, j + 1 - K), K + j + 2, step):
            y[i] = (
                (x[i - 1] * u[i - 1] if i else Z)
                + x[i + 1] * v[i + 1]
                + x[i] * (z[i] - z[j])
                - prev[i] * v[j]
            ) * a
        prev, x = x, y
    return M(cols).transpose()


def sequence(H, q, L, u, v, z, step, bits):
    P = multiplier(H, L, u, v, z, step)
    orig = ctx.prec
    ctx.prec = bits
    d = L // step + 1
    X = [[ONE] + [Z] * (d - 1)]
    f = M(d, 1, X[0])
    for i in range(q + 1):
        f = P * f
        X.append(f.entries())
    ctx.prec = orig
    return X


def to_mono(m, step, u, v, z):
    prev = Poly([0])
    x = Poly([1])
    rows = []
    for i in range(m + 1):
        if i % step == 0:
            rows.append([x[k] for k in range(0, m + 1, step)])
        prev, x = x, ((Poly([-z[i], ONE]) * x - v[i] * prev) * (1 / u[i]))
    return M(rows)


def fit(H, P, u, v, z, step, K, iters):
    # Fit a dyadic candidate. The interval tests follow in endpoint().
    D = K // step + 1
    H = [x.mid() for x in H] + [Z] * (D - len(H))
    q = 46
    m = 36
    W = M([row[: q + 1] for row in P[:D]])
    W1 = M([[a / (i + 1) for i, a in enumerate(row[: q + 1])] for row in P[:D]])
    for i in range(iters):
        X = sequence(H, q, K + 14, u, v, z, step, 150)
        if i == 0:
            M0 = m // step + 1
            Y = W * M([x[:M0] for x in X[:-1]]) * to_mono(m, step, u, v, z)
            Q = M(bands(Y.tolist(), step, u, v, z, m)).mid()
            U = Q.inv().mid()
        C = W1 * M([x[:D] for x in X[1:]])
        delta = U * M(D, 1, [C[j, j].mid() for j in range(D)])
        H = [(a - b).mid() for a, b in zip(H, delta.entries())]
    return H


def data(H, P, u, v, z, V, step, B, Cmax, q, L, m, bits):
    X = sequence(H, q, L, u, v, z, step, bits)
    D = L // step + 1
    orig = ctx.prec
    ctx.prec = bits
    U = [max(v.abs_upper() for v in col) for col in zip(*P)]
    hh = norm(H, B**step)
    assert hh < 20
    f = [abs(x) * B ** (i * step) for i, x in enumerate(H)]
    cost = [sum(f[D - i :]) * (B ** (i * step)) for i in range(D)]
    loss = [Z]
    for row in X[:-1]:
        loss.append(loss[-1] * hh + sum(t * a.abs_upper() for t, a in zip(cost, row)))
    W = (M(P) * M(X[:-1])).tolist()
    C = M(P[:D]) * M([[a / (k + 1) for a in row] for k, row in enumerate(X[1:])])
    r = [C[i, i].abs_upper() * V[i * step] for i in range(min(len(P), D))]
    Dtail = sum(
        max(a.abs_upper() for a in col) * V[j * step]
        for j, col in enumerate(zip(*W))
        if j * step > m
    )
    dloss = Cmax * sum(a * b for a, b in zip(U, loss))
    rloss = Cmax * sum(a * b / (k + 1) for k, (a, b) in enumerate(zip(U, loss[1:])))
    e = A(90).exp() * (hh / 30) ** (q + 1) / (1 - hh / 30)
    ctx.prec = orig
    Y = M([row[: m // step + 1] for row in W]) * to_mono(m, step, u, v, z)
    return Y.tolist(), r, rloss + Cmax * e * hh / (q + 2), 2 * (Dtail + dloss + Cmax * e), U


def endpoint(
    n, K=84, L=144, q=96, m=64, gi=165, mi=224, level=15, bi=140, bits=224, cut=1e-25, iters=5
):
    step = 2 - n % 2
    J = (level * n + 19) // 20
    assert 200 <= n < 1000 and 10 <= level <= 15 and 120 <= bi <= min(150, gi)
    assert 2 <= K < J and K <= L and 2 <= m <= L and L >= 92 and 40 <= q
    assert L % step == m % step == K % step == 0
    assert K >= 40 and L >= K and L >= m and q >= 46
    high = bits + 3 * L
    R, d, P = radial(n, J, q, high)
    tau = abs(d)
    T, u, v, z, eta = jac(n, max(L + K + 4, J + m + 4))
    B = A(bi) / 100
    G = A(gi) / 100
    g = projection(92, step, u, v, z)
    h = trial(d, P, g, step, 18)
    H = mv([f[: len(h)] for f in g[: len(h)]], h)
    H = fit(H, P, u, v, z, step, K, iters)
    mid = (mi * n + 1999) // 2000
    assert 1 <= mid < J
    V = [(G**i).min(B**mid * eta[i] / eta[mid]) if i < mid else B**i for i in range(max(J, L + 1))]
    assert all(V[i] ** 2 > i for i in range(len(V))) and B**2 > 1 + ONE / len(V)
    Cmax = max((V[i] / B**i).abs_upper() for i in range(mid + 1))
    W, r, rerr, Derr, U = data(H, P, u, v, z, V, step, B, Cmax, q, L, m, bits)
    ctx.prec = bits
    Hnorm = norm(H, G**step) + A("1e-4")
    assert Hnorm < 20
    t = Hnorm / 30
    Hess = 4 * (
        sum(k * x * Hnorm ** (k - 1) for k, x in enumerate(U) if k)
        + A(90).exp() / 30 * t**q * (q + 1 - q * t) / (1 - t) ** 2
    )
    ctx.prec = 132
    Q = bands([row[: m // step + 1] for row in W], step, u, v, z, m)
    E, ZB, c = inverse(Q, V[:J:step], m // step, Derr, False, cut)
    Eb, Zb, _ = inverse(Q, eta[:J:step], m // step, Derr, True, cut)
    A1 = ZB / (1 - E)
    y = (sum(a * b for a, b in zip(r, c)) + ZB * rerr) / (1 - E)
    size = 2 * y
    cond = Hess * A1 * size
    s = ((1 - Eb) / Zb - Hess * size) / tau

    if not (E < 1 and Eb < 1):
        raise ArithmeticError("inverse", float(E), float(Eb))
    if not (size < A("0.00005") and cond < 1 and s > A("1e-9")):
        raise ArithmeticError("contraction", float(size), float(cond), float(s))
    ratio = physical_tests(n, J, bi, H, step, size, tau, s)
    return [float(x) for x in (d, E, Eb, ZB, Zb, size, cond, s, ratio)]
