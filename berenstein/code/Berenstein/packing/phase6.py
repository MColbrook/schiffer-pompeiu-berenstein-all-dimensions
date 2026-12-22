"""Mean phase sieve for the Robin packing, six bands, half-dimension at least 180000."""

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

from flint import arb as A, ctx
import numpy as np
from math import gcd, floor, ceil
from numba import njit, prange, set_num_threads

ctx.prec = 128
pi = A.pi()
u = A(3).sqrt() / 2
P = 180000
end = 970000


def up(a):
    x = float(a) + 1.0e-9
    assert A(x) > a
    return x


def approx(a):
    x = float(a)
    assert abs(a - A(x)) < A("1e-13") if abs(a) < 140 else abs(a - A(x)) < A("1e-8")
    return x


def make_table():
    data = []
    for h in range(1, 92):
        for m in range(1, (2 * h + 2) // 3):
            theta = m * pi / (2 * h)
            k = theta.sin()
            a = theta.cos()
            t = a - A(".5")
            if k + A(".014") < A(".044"):
                continue
            l = max(k - A(".015"), A(".044"))
            r = k + A(".015")
            T = 180
            for _ in range(3):
                W = (
                    2 * (A("2.24") * T + A("3.1")) / (l * l + A(".25")).sqrt()
                    + (1 / (2 * l * l) + A("2.4") / l + A("2.1")) * h
                )
                C = r * (A("1.001") * W / h + h * h / (12 * P * l**3))
                x = t - (C + h + 6) / (2 * P)
                y = t + (C + h + 6) / (2 * P)
                T = (
                    35
                    if y < A(".10")
                    else 65
                    if y < A(".15")
                    else 15
                    if x > A(".32")
                    else 40
                    if x > A(".265")
                    else 180
                )
            rate = A(".24") if y > A(".15999") and x < A(".25501") else A(".399")
            if h * rate >= 22:
                continue
            if x > A(".499") or (x > A(".183") and y < A(".231")):
                continue
            assert x > A(".005")
            count = 1 + floor(up(A("1.001") * r * W / (h * h)))
            cap = A("1.54") if x < A(".15001") else A("1.20")
            chi = (
                cap.log()
                + (A("1.0001") * (A(".605") + x) * (1 + x) / ((A(".395") + x) * x)).log() / 2
            )
            price = (
                min(h * chi, 22 - rate * h)
                * max(A(1), A(".15") / x)
                * min(A(1), A(".255") / x)
                * count
            )
            charge = ceil(1000 * up(price))
            l = min(k, l)
            Y = A("1.815") * (A("1.2") + A(".55") * (C + h + 6)) / P
            Y0 = A("1.815") * (A("1.2") + A(".55") * (C + 6) + A("1.5") * (C + h + 6) ** 2 / P) / P
            B = C + A(".4")
            D = B + h + Y
            e1 = ((2 * D + Y) * Y + 3 * D**2 / P) / (4 * P * k) + D**3 / (24 * P**2 * l**3)
            e2 = (B + Y) / (P * l) + (1 / l**3 + 4 / l**2) * D**2 / (4 * P**2)
            e3 = (A("2.75") * T + A("1.5") + A(".26") / l**2) / (l * l + A(".25")).sqrt()
            e4 = A(".17") / l**3
            assert D**2 / (4 * P * l) + D / (P * l) + k * Y + (e3 + 2 * e4) / P < pi / 2
            H = (h * h + B * B / 2) / (4 * k) - e4
            err = (e1 + e2 + k * Y0) * P + e3 + e4 + B**2 / (8 * k) + 6
            z = h // gcd(m, h)
            g = t * (1 + t) / (1 + 2 * t) ** 2
            row = [
                z * (k - theta / 2) / pi,
                z * (theta + pi / 4 + (2 * k).atan()) / pi,
                z * k / pi,
                z * k * g / pi,
                3 * z * k * g * g / pi,
                z * H / pi,
                z * err / pi,
            ]
            data.append([approx(a) for a in row] + [charge])
    data = np.array(data, dtype=float)
    data = data[np.argsort(data[:, 7])[::-1]].copy()
    assert (abs(data[:, :5]) < 130).all()
    assert (abs(data[:, 5:7]) < 1.0e6).all()
    assert data[:, 7].sum() + 4 * 22000 < 9490 * end / 1000
    return data


@njit
def one(n, delta, table, centers):
    p = n / 2
    d = delta - 2.5
    fee = np.full(centers, 88000)
    rad = 0.028 / centers
    for i in range(len(table)):
        row = table[i]
        x = row[0] * n + row[1] + row[2] * delta + (row[3] + row[4] * 0.053) * d + row[5] / p
        e = row[6] / p + 5.0e-5
        if abs(x - round(x)) > e + 0.028 * abs(row[4] * d):
            continue
        for b in range(centers):
            y = x + (2 * b + 1 - centers) * rad * row[4] * d
            if abs(y - round(y)) <= e + rad * abs(row[4] * d):
                fee[b] += int(row[7])
    return fee.max()


@njit(parallel=True)
def check(st, en, data):
    chunks = (en - st + 10000) // 10000
    res = np.zeros((chunks, 4))
    for i in prange(chunks):
        for n in range(st + 10000 * i, min(en + 1, st + 10000 * (i + 1))):
            p = n / 2
            root = (
                0.8660254037844386 * n - 1.0471975511965976 * (p - 1)
            ) / 3.141592653589793 + 0.25
            for j in range(3):
                delta = (int(root) + j - root) * 3.6275987284684357
                if delta < 0.68 or delta > 4.32:
                    continue
                fee = one(n, delta, data, 4)
                if fee >= 9.489 * p:
                    res[i, 2] += 1
                    fee = one(n, delta, data, 32)
                if fee >= 9.489 * p:
                    res[i, 3] += 1
                if fee / p > res[i, 0]:
                    res[i, 0] = fee / p
                    res[i, 1] = n
    return res


if __name__ == "__main__":
    from sys import argv
    from numba import get_num_threads

    set_num_threads(min(3, get_num_threads()))
    data = make_table()
    print("Table", len(data), data[:, 7].sum(), flush=True)
    args = [int(argv[1]), int(argv[2])] if len(argv) > 1 else [2 * P, 2 * end]
    res = check(*args, data)
    print(args, res[res[:, 0].argmax(), :2], res[:, 2:].sum(axis=0))
    assert res[:, 3].sum() == 0
