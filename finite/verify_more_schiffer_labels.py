"""Interval recovery checks for dimensions 4 through 45.

The low-order reciprocal bounds and the largest moving sum on windows of
length 2*N include degree zero and exclude the primary. See Sections 3 and 5.
"""
import argparse
from collections import deque
from radius import arb, mean, floor, B, ERR, S

if not __debug__:
    raise ValueError("Assertions must be enabled")


def scan(n, N, k, limit=None):
    assert 4 <= n <= 45 and 3300 <= N <= 13000 and N % 2 == 0
    r = mean(n, k)
    J = floor(r * 4) + 1
    assert 3450000 < r < 2 ** 26 and J - 1 < 4 * r < J
    assert 4200 * N < J < 16600 * N
    last = floor(r - arb(n - 2) / 2)
    assert last + arb(n - 2) / 2 < r and last > 2 * N
    C = floor(2 ** B / r)
    assert 0 < 2 ** B / r - C < 1
    left, right = S, 0
    low = [3]
    window = deque(low)
    total = largest = 3
    lim = S << 40
    mul = n * C
    step = 2 * C
    for i in range(2, 1 + (limit if limit else last)):
        left, right = right, ((mul * right) >> B) - left
        mul += step
        assert -lim < right < lim
        if i & 1:
            continue
        if i == N:
            current = arb(right, ERR)
            previous = arb(left, ERR)
            d = -current / (previous + (1 - N) * current / r)
            bound = 0
        else:
            den = abs(right) - ERR
            assert den > 0
            bound = 3 + (abs(left) + ERR) // den
        if i <= 2 * N:
            low.append(bound)
        window.append(bound)
        total += bound
        if len(window) > N + 1:
            total -= window.popleft()
        if total > largest:
            largest = total
    return r, d, low, largest + 7 * (N + 1)


def estimates(n, N, r, d, low, Q):
    t = arb(n - 2) / 2
    H, K = [arb(1)], [arb(1)]
    for i in range(2 * N):
        H.append(H[-1] * (i + t) / (i + 1))
        K.append(K[-1] * (i + 2 * t) / (i + t + 1))
    W = H[N] * K[N]
    factor = arb(1)
    if n in (39, 41):
        factor = arb(".30")
        assert H[N // 2] ** 2 / W * ((t - 1) / 200).exp() < factor
    seed = feedback = arb(0)
    for j, P in enumerate(low):
        b = t * H[N - j] * H[j] ** 2 * K[N + j] / W ** 2
        c = b * W / (H[2 * j] * K[2 * j])
        if 2 * j == N:
            beta = b
        seed += P * b * (arb(j) / N).exp()
        feedback += P * b * c
    D = abs(d) / beta
    C0 = t / (1 - (-arb(1) / N).exp())
    C1 = t * Q / (1 - (-arb(1)).exp())
    R0 = arb("2.5")
    A = arb("4.14")
    p = C0 * D * A
    L = D * (factor * t * Q * R0 * arb(".5").exp() + C1 * arb(".015"))
    L += D * A * ((12 * C0 + arb("9e-6") * C1) * p + 9 * C1 * p ** 2)
    seed *= D * R0 ** 2 / 2
    higher = D * A ** 2 * ((4 * C0 + arb("3e-6") * C1) * p + 3 * C1 * p ** 2)
    v = arb("1.01") * (seed + higher) / (1 - L)
    scalar = D * R0 ** 3 * feedback / (2 * beta)
    scalar += (
        t / beta * (R0 * (L * v + higher) + v ** 2 / 2 + A ** 2 * (arb("1e-5") * p + 3 * p ** 2))
    )
    height = D * (R0 * (N + t) * arb(".4").exp() + v * (t + 10 * N / arb(1).exp()))
    curvature = D * (
        R0 * (N + t) * N ** 2
        + v * ((6 * N) ** 3 * arb(-3).exp() + t * (4 * N) ** 2 * arb(-2).exp())
    )
    return beta, D, p, L, v, scalar, height, curvature


HEADER = [
    "n",
    "N",
    "k",
    "Q",
    "d_lower_e16",
    "p_upper_e6",
    "L_upper_e3",
    "v_upper_e6",
    "scalar_upper_e6",
    "height_upper_e7",
    "hessian_upper",
]
DIMS = list(range(4, 46))


def check(n, N, k, Q):
    r, d, low, measured = scan(n, N, k)
    assert measured == Q
    if n in (39, 41):
        assert scan(n, N, k, limit=203 * N)[3] * 10 <= 3 * Q
    assert 0 < Q < 10 ** 9
    assert arb("1e-16") < abs(d) < arb("1e-7")
    beta, D, p, L, v, scalar, height, curvature = estimates(n, N, r, d, low, Q)
    assert n < arb("1.5e-5") * r
    assert beta > 0
    assert p < arb(".002")
    assert L < arb(".8")
    assert 0 < v < arb(".015")
    assert scalar < arb(".60")
    assert height < arb("6e-5")
    assert curvature < r / 2

    def upper(x):
        return floor(x.upper()) + 1

    return [
        floor((abs(d) * 10 ** 16).lower()),
        upper(p * 10 ** 6),
        upper(L * 1000),
        upper(v * 10 ** 6),
        upper(scalar * 10 ** 6),
        upper(height * 10 ** 7),
        upper(curvature),
    ]


def main():
    import csv
    from pathlib import Path

    file = Path(__file__).with_name("finite_recovery_labels.csv")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n", type=int, nargs="+", choices=DIMS, help="check only the specified dimensions"
    )
    args = parser.parse_args()
    with file.open(encoding="ascii", newline="") as f:
        data = csv.reader(f)
        assert next(data) == HEADER
        rows = [list(map(int, row)) for row in data]
    assert [row[0] for row in rows] == DIMS
    selected = set(args.n or DIMS)
    for n, N, k, Q, *rest in rows:
        if n in selected:
            assert rest == check(n, N, k, Q), n
            print("checked", n, N, k, Q, flush=True)
    print("Verified", len(selected), "labels with full window scans.")


if __name__ == "__main__":
    main()
