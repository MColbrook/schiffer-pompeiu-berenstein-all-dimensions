"""Interval tests for finite-label recovery in dimensions 147 through 199."""
import argparse
import csv
from pathlib import Path
from bessel_integer_scan import arb, ctx, floor, mean, fast, reference
from verify_two_sum_labels import make_low
import separated_reciprocals as peaks
from check_sharp_scalar import stats, verify_bounds, near_entry, tight_seed
from check_sharp_complement import remote, diagonal, peaked_bounds

if not __debug__:
    raise ValueError("Assertions required")


def signed_data(n, N, k):
    assert 147 <= n <= 199 and n <= N < 2 ** 21 and N % 2 == 0 and k > 0
    assert n % 2 or N % 4 == 0
    r = mean(n, k)
    v = arb(n - 2) / 2
    assert r > 3450000 and n < arb("1.5e-5") * r and r < 2 ** 36
    C = floor(2 ** 181 / r)
    last = 2 * floor((r - v) / 2)
    assert 0 < 2 ** 181 / r - C < 1 and last + v < r < last + v + 2 and last > 12 * N
    c = floor(2 ** 218 / r)
    assert 0 < 2 ** 218 / r - c < 1
    a, b = 1 << 170, 0
    for i in range(2, N + 1):
        a, b = b, ((n + 2 * i - 4) * c * b >> 218) - a
        assert abs(b) < 2 ** 180
    x, y = arb(a, 2 ** 25), arb(b, 2 ** 25)
    d = -y / (x + (1 - N) * y / r)
    assert 0 < abs(d) < arb("1e-7")
    return r, C, last, d


def rectangle(n, N, k, cut=11, mode="fast"):
    assert isinstance(cut, int) and 3 <= cut <= 200
    r, C, last, d = signed_data(n, N, k)
    low = make_low(n, N, C, quarter=n % 2 == 0)
    angular = stats(n, N, low)
    far = remote(n, N, cut)
    scan = reference if mode == "reference" else fast
    low0, near = scan(n, N, (cut + 1) * N, C, quarter=n % 2 == 0)
    assert low0 == sum(low) and near >= low0 and (cut + 1) * N <= last
    return (r, C, last, d, angular, far, near), near_entry(n, N, low, near)


def verify_interval(n, N, r, d, B, radius):
    rr = arb(radius)
    z = arb(floor(4 * r) + 1) / N
    assert z * N - 1 < 4 * r < z * N and z >= 4200
    assert 0 < rr < 1 and B["beta"] > 0
    assert B["height"] < arb(".00046")
    # Bernstein's inequality on great circles, as in Section 4.
    assert (5 * N / arb(1).exp()) ** 2 * B["height"] < arb(".90") * r
    assert B["p"] < arb(".02") and 0 < B["w"] and B["wh"] > 0
    margin = rr * (1 - rr / 2) - B["scalar"]
    assert margin > arb(".0019") and 0 < B["scalar"]
    assert abs(d) > arb("1e-30")
    # Direct complementary inverse comparison, also bounded uniformly in Section 5.9.
    assert 0 < B["JQ"] and (floor(4 * r) + 1 + n) * B["JQ"] < (arb(".13") * z).exp()


def windows(items, N):
    start = 0
    value = peak = 0
    for end, (i, U) in enumerate(items):
        while start < end and i - items[start][0] > 2 * N:
            value -= items[start][1]
            start += 1
        value += U
        peak = max(peak, value)
    return peak


def split(N, r, d, angular, base, items, m, cut, diagcut, diag, radius):
    # The m largest selected reciprocals, ties broken by physical index.
    def weight(row):
        i, num, den, sign = row
        return 3 + (num + 2) // (den - 1)

    assert 0 < m <= len(items) and diagcut >= cut >= 3
    chosen = sorted(sorted(items, key=lambda row: -weight(row))[:m])
    assert chosen[0][0] > (cut + 1) * N and chosen[0][0] >= diagcut * N
    assert all(b[0] - a[0] > N for a, b in zip(chosen, chosen[1:]))
    other = [(row[0], weight(row)) for row in items if row not in chosen]
    Qo = base + windows(other, N) + 7 * (N + 1)
    lo, hi = diag
    assert 0 < lo <= hi
    D = d / angular[0]
    F = arb(1)
    rec = []
    for i, num, den, sign in chosen:
        # The signs are exact here because the two integer parts exceed 1.
        assert den > 1 and num > 1
        ratio = (arb(num) + arb(".5", "1.5")) / (arb(den) + arb(".5", "1.5"))
        q = (-ratio if sign else ratio) + (1 - i) / r
        t = D * q * lo.union(hi)
        margin = abs(1 + 2 * t) - arb(radius) * abs(t)
        assert margin > 0
        F = F.max((1 / margin).upper())
        rec.append((i, floor((weight((i, num, den, sign)) / margin).upper()) + 1))
    return Qo, windows(rec, N), F


def trial(n, N, rect, q, rad, cap, details=None, near_cost=None):
    r, C, last, d, angular, far, near = rect
    if details is None:
        assert q >= near and q >= N
        B = verify_bounds(
            n,
            N,
            r,
            d,
            None,
            q,
            near,
            far,
            rho=2 + arb(rad),
            wcap=cap,
            angular=angular,
            near_cost=near_cost,
        )
        assert B["L"] < arb(".85") and B["Lh"] < arb(".85")
        B["JQ"] = q / (1 - B["L"])
    else:
        base, items, m, cut, diagcut, diag = details
        Qo, Qp, F = split(N, r, d, angular, base, items, m, cut, diagcut, diag, rad)
        assert Qo >= near
        B = peaked_bounds(
            n,
            N,
            d,
            angular,
            Qo,
            near,
            Qp,
            F,
            far,
            radius=rad,
            wcap=cap,
            near_entry=near_cost,
            depth=(cut - 1) // 2,
        )
        assert 0 < B["L"] < arb(".85") and 0 < B["Lh"] < arb(".85")
    assert B["w"] < arb(cap)
    verify_interval(n, N, r, d, B, rad)
    return B


def checked_row(row, mode="fast"):
    n, N, k, q, m, cut, dc = map(int, row[:7])
    rad, cap = row[7:9]
    assert 0 < arb(cap) and mode in ("fast", "reference")
    (r, C, last, d, ang, far, near), cost = rectangle(n, N, k, cut, mode)
    assert r > 1000 * N
    rect = r, C, last, d, tight_seed(ang), far, near
    if m:
        assert m > 0 and q == 0 and dc >= cut
        scan = peaks.reference if mode == "reference" else peaks.fast
        tau = max(5000, floor(r / 4000))
        base, items = scan(n, N, last, C, tau)
        diag = diagonal(n, N, dc)
        return trial(n, N, rect, q, rad, cap, (base, items, m, cut, dc, diag), cost)
    assert dc == 0 and q > 0
    scan = reference if mode == "reference" else fast
    _, peak = scan(n, N, last, C, quarter=n % 2 == 0)
    assert peak + 7 * (N + 1) <= q
    return trial(n, N, rect, q, rad, cap, near_cost=cost)


def summary(B):
    return [floor((B[x] * 10 ** 8).upper()) + 1 for x in ("p", "L", "Lh", "w", "scalar", "height")]


def selftest():
    import check_sharp_scalar as angular
    import check_sharp_complement as complement

    angular.selftest()
    complement.selftest()
    ctx.prec = 288
    for n, N, k in [(197, 39712, 160572404), (198, 100940, 344784714)]:
        r, C, last, d = signed_data(n, N, k)
        for tau in (15, 500, 5000):
            assert peaks.fast(n, N, 5 * N, C, tau) == peaks.reference(n, N, 5 * N, C, tau)
    print("Separated scans agree with the integer reference at six cutoffs.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("fast", "reference"), default="fast")
    ap.add_argument("--n", type=int, nargs="+")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest and (args.n or args.mode == "reference"):
        ap.error("--selftest takes no dimension or mode options")
    if args.n and not set(args.n) <= set(range(147, 200)):
        ap.error("--n must contain only dimensions 147 through 199")
    if args.selftest:
        selftest()
        return
    table = Path(__file__).with_name("finite_return_147_199.csv")
    with table.open(encoding="ascii", newline="") as fp:
        rows = list(csv.reader(fp))[1:]
    assert [int(row[0]) for row in rows] == list(range(147, 200))
    count = 0
    for row in rows:
        n = int(row[0])
        if args.n and n not in args.n:
            continue
        assert len(row) == 15
        upper = summary(checked_row(row, args.mode))
        assert all(a <= int(b) for a, b in zip(upper, row[9:]))
        print(n, "OK", *upper, flush=True)
        count += 1
    assert count == len(set(args.n or range(147, 200)))
    print(count, "finite labels verified in", args.mode, "mode")


if __name__ == "__main__":
    main()
