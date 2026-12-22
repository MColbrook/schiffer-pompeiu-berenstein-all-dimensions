"""Interval recovery checks for dimensions 46 through 146.

The default scan uses llvmlite. Select --mode reference for a direct
comparison using Python integers. Both scans cover the full window range.
"""
import argparse
import csv
from pathlib import Path
from bessel_integer_scan import arb, floor, data, check_scale, reference, fast, SCALE, LIMIT

if not __debug__:
    raise ValueError("Assertions must be enabled")


def make_low(n, N, C, quarter=False):
    low = [3]
    last = 2 * N
    left, right = SCALE, 0
    for i in range(2, last + 1):
        x = ((n + 2 * i - 4) * C) >> 55
        a, b = divmod(x, 1 << 64)
        h, l = divmod(right, 1 << 64)
        left, right = right, 4 * (a * h + ((a * l) >> 64) + ((b * h) >> 64)) - left
        assert abs(right) < LIMIT
        if i % 2 == 0:
            if i == N or (quarter and i % 4 != 0):
                bound = 0
            else:
                assert abs(right) >> 64 > 1
                bound = 3 + ((abs(left) >> 64) + 2) // ((abs(right) >> 64) - 1)
            low.append(bound)
    return low


def estimates(n, N, r, d, low, Q, near, odd=False):
    t = arb(n - 2) / 2
    if odd:
        from verify_positive_jacobi_recurrence import primary, remote_bound

        assert n % 2 and n >= 55
        beta, sq, back, _ = primary(n, N)
        factor = remote_bound(n, N, 200 * N) / t
        Hq = arb(near).max(factor * Q) * arb(".5").exp()
    else:
        H, K = [arb(1)], [arb(1)]
        for i in range(2 * N):
            H.append(H[-1] * (i + t) / (i + 1))
            K.append(K[-1] * (i + 2 * t) / (i + t + 1))
        W = H[N] * K[N]
        # Simultaneously dominate the two extreme exponential slopes.
        half = N // 2
        e = (arb(1) / N).exp()
        # Maximum over 0 <= a <= half of H(a)H(N-a) exp(1/2-a/N).
        a = 0
        while a < half and (a + t) * (N - a) > e * (a + 1) * (N - a + t - 1):
            a += 1
        if a < half:
            assert (a + t) * (N - a) < e * (a + 1) * (N - a + t - 1)
        factor = H[a] * H[N - a] / W * ((t - 1) / 200 + arb(".5") - arb(a) / N).exp()
        Hq = factor * Q
        if Hq < near * arb(".5").exp():
            Hq = arb(near) * arb(".5").exp()
        else:
            assert Hq >= near * arb(".5").exp()
    seed = feedback = qc = nc = arb(0)
    for j, P in enumerate(low):
        if odd:
            b, c = sq[j], back[j]
            assert b > 0 and c > 0
        else:
            b = t * H[N - j] * H[j] ** 2 * K[N + j] / W ** 2
            c = b * W / (H[2 * j] * K[2 * j])
            if 2 * j == N:
                beta = b
        seed += P * b * (arb(j) / N).exp()
        feedback += P * b * c
        qc += P * c
        nc += c
    D = abs(d) / beta
    C0 = t / (1 - (-arb(1) / N).exp())
    C1 = t * Q / (1 - (-arb(1)).exp())
    R0 = arb("2.5")
    A = arb("4.14")
    p = D * (R0 * (N + t) * arb(".5").exp() + C0 * arb(".015"))
    L = D * (t * Hq * R0 + C1 * arb(".015"))
    L += D * A * ((12 * C0 + arb("9e-6") * C1) * p + 9 * C1 * p ** 2)
    seed *= D * R0 ** 2 / 2
    higher = D * A ** 2 * ((4 * C0 + arb("3e-6") * C1) * p + 3 * C1 * p ** 2)
    v = arb("1.01") * (seed + higher) / (1 - L)
    c2 = qc
    small_L = D * c2 * A + D * A * ((12 * nc + arb("9e-6") * c2) * p + 9 * c2 * p ** 2)
    small_T = D * A ** 2 * ((4 * nc + arb("3e-6") * c2) * p + 3 * c2 * p ** 2)
    scalar = D * R0 ** 3 * feedback / (2 * beta)
    scalar += (
        t
        / beta
        * (R0 * (small_L * v + small_T) + v ** 2 / 2 + A ** 2 * (arb("1e-5") * p + 3 * p ** 2))
    )
    height = D * (R0 * (N + t) * arb(".4").exp() + v * (t + 10 * N / arb(1).exp()))
    curvature = D * (
        R0 * (N + t) * N ** 2
        + v * ((6 * N) ** 3 * arb(-3).exp() + t * (4 * N) ** 2 * arb(-2).exp())
    )
    return beta, D, p, L, v, scalar, height, curvature


def upper(x):
    return floor(x.upper()) + 1


def verify(n, N, k, q, kind, mode="fast"):
    assert mode in ("fast", "reference")
    r, C, last, d = data(n, N, k)
    scan = reference if mode == "reference" else fast
    quarter = kind == "C"
    first, peak = scan(n, N, last, C, quarter=quarter)
    assert q == peak + 7 * (N + 1)
    check_scale(n, N, r, d, q)
    low = make_low(n, N, C, quarter)
    assert sum(low) == first
    assert kind in ("A", "B", "C", "O") and last > 203 * N
    near = scan(n, N, 203 * N, C, quarter=quarter)[1]
    assert near >= sum(low)
    if kind in ("B", "C"):
        assert n % 2 == 0 and N % 4 == 0
        beta, u, p, L, w, err, h, curv = estimates(n // 2 + 1, N // 2, r, d, low[::2], q, near)
        curv *= 4
    else:
        beta, u, p, L, w, err, h, curv = estimates(n, N, r, d, low, q, near, kind == "O")
    assert beta > 0 and p < arb(".002") and L < arb(".85") and 0 < w < arb(".015")
    assert err < arb(".60") and h < arb("6e-5") and curv < r / 2
    return [
        near,
        upper(p * 10 ** 8),
        upper(L * 10 ** 4),
        upper(w * 10 ** 6),
        upper(err * 10 ** 6),
        upper(h * 10 ** 7),
        upper(curv),
    ]


TESTS = [
    [
        "A",
        "axial_return.csv",
        [
            46,
            47,
            48,
            49,
            50,
            51,
            52,
            53,
            54,
            55,
            56,
            57,
            58,
            59,
            60,
            61,
            62,
            63,
            64,
            65,
            66,
            67,
            68,
            69,
            70,
            71,
            72,
            73,
            74,
            75,
            76,
            77,
            78,
            86,
            92,
        ],
    ],
    [
        "B",
        "balanced_return.csv",
        [
            80,
            82,
            84,
            88,
            90,
            94,
            96,
            98,
            100,
            102,
            104,
            106,
            108,
            110,
            112,
            114,
            116,
            120,
            122,
            124,
            126,
            132,
            138,
            140,
            146,
        ],
    ],
    ["C", "balanced_quarter_return.csv", [118, 128, 130, 134, 136, 142, 144]],
    [
        "O",
        "odd_block_return.csv",
        [
            79,
            81,
            83,
            85,
            87,
            89,
            91,
            93,
            95,
            97,
            99,
            101,
            103,
            105,
            107,
            109,
            111,
            113,
            115,
            117,
            119,
            121,
            123,
            125,
            127,
            129,
            131,
            133,
            135,
            137,
            139,
            141,
            143,
            145,
        ],
    ],
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fast", "reference"), default="fast")
    parser.add_argument("--n", type=int, nargs="+", help="check only the specified dimensions")
    args = parser.parse_args()
    if args.n and not set(args.n) <= set(range(46, 147)):
        parser.error("--n must contain only dimensions 46 through 146")
    checked = set()
    for kind, name, dims in TESTS:
        with Path(__file__).with_name(name).open(encoding="ascii", newline="") as f:
            rows = list(csv.reader(f))[1:]
        assert [int(row[0]) for row in rows] == dims
        for row in rows:
            n, N, k, q, *details = map(int, row)
            if args.n and n not in args.n:
                continue
            assert verify(n, N, k, q, kind, args.mode) == details
            print(kind, n, N, k, "OK", flush=True)
            assert n not in checked
            checked.add(n)
    assert checked == set(args.n or range(46, 147))
    print(len(checked), "rows verified in", args.mode, "mode")


if __name__ == "__main__":
    main()
