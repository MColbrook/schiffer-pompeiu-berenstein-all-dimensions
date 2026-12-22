"""Planar Berenstein label. No floating point acceptance decisions."""

from disk import B, floor, root


def check():
    assert __debug__
    R = root(2, 733684)
    N = 62472
    assert B("2304935.47") < R < B("2304935.49")
    assert 73 * N < 2 * R < 74 * N and 36 * N < R < 37 * N
    C = floor(2**181 / R)
    assert C < 2**181 / R < C + 1
    a, b = 0, 1 << 166
    for i in range(2, 36 * N + 1):
        a, b = b, ((2 * i - 2) * C * b >> 181) - a
        assert abs(b) < 2**173
        if i % N:
            continue
        # Energy propagation up to 36*N. Use radius 2^60 in integer units.
        x, y = B(a, 2**60), B(b, 2**60)
        z = x + (1 - i) * y / R
        if i == N:
            d = z / y
        else:
            assert abs(y / z) < 31
            if i == 2 * N:
                q = z / y
    print("plane R, d, q", R.str(21), d.str(14), q.str(14))
    assert B("4.4054e-11") < d < B("4.4055e-11")
    assert B("1.39099") < q < B("1.39100")
    assert 1 / ((37 * N / R) ** 2 - 1).sqrt() < 14
    t, T = B(".000016"), B(".000026")
    lam = N / R
    assert lam < B(".028")
    alpha = 1 / R
    a = (1 - 3 * lam**2 + alpha**2) / q - alpha
    b1 = lam**2 - alpha**2 - 1 + alpha * d
    beta = -b1 * alpha / 4 + (b1 + 2 * lam**2) * a / 8
    assert -B(".090") < beta < -B(".089")
    s = B(".00006")
    assert T * B(".8").exp() + B(".000001") < s
    assert 32 * (B("3.55") * s * s + 3 * s**3) < B("1e-6")
    assert 32 * (B("7.1") * s + 9 * s * s) < B(".014")
    tail = B(".00055") * (-B(".8") * 74).exp()
    assert tail < B("2e-29")
    assert (1 + B(".16")) * B(".014") < B(".02")
    h = B(".00002601")
    V = B("1.31e-10")
    assert T + V < h
    assert 32 * (B("7.1") * B("2.701e-5") + 9 * B("2.701e-5") ** 2) < B(".0062")
    assert (abs(a) + alpha) * T * T / 4 + 96 * T**3 + B(".0062") * V + B("1e-23") < V
    delta = B("7.1") * h * V + 3 * h**3 + B("1e-23")
    err = B("1.1") * T * delta + B("3.55") * V**2 + B(".0001") * h**3 + 40 * h**4
    print(
        "plane beta, error, signs",
        beta.str(12),
        err.str(7),
        (d * t + beta * t**3 - err).str(7),
        (d * T + beta * T**3 + err).str(7),
    )
    assert err < B("3e-17") and d * t + beta * t**3 - err > 0 > d * T + beta * T**3 + err
    assert (N**2 * B(".85") * s + (2 * R) ** 2 * B("1e-23")) < R / 2
    assert (B("2.5") / B(1).exp()) ** 2 < B(".85")


if __name__ == "__main__":
    check()
