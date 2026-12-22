"""B7. Scalar majorants for the one-edge current (python-flint)."""
from flint import arb as A, ctx

if not __debug__:
    raise RuntimeError("Enable assertions")


def main():
    ctx.prec = 160
    p = A(30000)
    e = 1 / p
    tau = A("1.815")
    b = A(".060")
    xmax = 2 + A("5.18") * e
    assert 1 / xmax > A(".497")
    # Edge multipliers at zero, both orientations.
    lo, hi = A(".497"), A("1.36")
    assert 1 / (2 * lo) - lo + e / 4 < 1
    assert hi - 1 / (2 * hi) + e / 4 < 1
    assert hi ** 2 - 1 < 1 and 1 - lo ** 2 + e ** 2 / 16 < 1
    edge = A("2.10") / 4 * A(".031").exp()
    weighted_G = A("2.25") + A("4.5") * (1 / (A(".229").exp() - 1) - 1 / (A(".26").exp() - 1))
    assert edge < A(".55") and weighted_G < 5
    assert 4 * (A("1.8") * e).sqrt() < A(".031")
    lam = A(".0018") * tau * e
    assert A(".55") * (2 + 2 * 5 + lam * A("1.8")) < 19

    # Localization. On the clamped half-line the potential's constant
    # coefficient has modulus <= 1. Positive powers use the largest order.
    xi = A(".26")
    ratio = A("1.22")
    assert 1 + ratio ** 2 * ((1 - A("2.64") * e / 2) ** -2 - 1) < 2
    r = 1 - A(".88") * e / 2
    assert 1 / r < 3 and 1 / (2 * lo) + (ratio + e / 4) / r ** 2 < 3
    finite = A("3.4") * A("1.54") + A("2.9") * A("1.04")
    finite += A(".55") * (A("1.54") + A("1.04")) ** 2
    extended = A("8.2") * (A("1.76") * A(2).sqrt()).cosh()
    assert finite < 100 and finite + extended < 10 ** 4
    decay = A(".0048")
    assert xi * (A(".04") * p - 1) > decay * p > 1
    # At most two first-order replacement errors per term in the
    # current, remaining factors below ten, plus derivative and cutoffs.
    assert (1 + 4 * 2 * 10 ** 2) * 10 ** 8 + 2 * 100 * 200 + 10 ** 4 < 10 ** 12
    assert 4 * A(".202") / 16 * 200 ** 2 < 10 ** 12
    assert A("1.8") * 200 ** 2 < 10 ** 12
    assert 2 * 10 ** 12 * (-decay * p).exp() < A(".001") * A(".35") * e

    # Volterra errors. Both e and e/sqrt(g) decrease with p.
    g = A(".65") * e.sqrt()
    u = e / g.sqrt()
    L = A("1.64")
    q = A(".77")
    C = (L * q.sqrt()).cosh()
    U = (L * q.sqrt()).sinh() / q.sqrt()
    assert 1 + A(".42") * e < A("1.001")
    assert A("1.001") * A("2.10") < A("2.11")
    derivative = (U - L) / L ** 2 * 23 * u * tau
    derivative += U / 2 * A("2.6") * 13 * e * tau
    current = A(".42") * A("4.2") * u
    current += ((C - 1) * A("1.001") * 12 + U * 41) / L * u * tau
    current += (U / 2 * A("2.11") + (L * C - U) / (2 * q * L) * A("1.74")) * 13 * e * tau
    assert derivative < A(".009") and current < A(".071")

    assert A(".68") + e < 1 / A(2).sqrt()
    speed = 2 * (4 - A("1.30") * (A(".82") + A(".101") / b))
    speed /= A("1.5") ** 2 * (A("7.201") + 1 / (16 * A(".35")))
    speed -= 2 / b * 19 * lam
    assert speed > A(".08")
    print(
        "B7 derivative",
        derivative.str(12),
        "current",
        current.str(12),
        "speed lower bound",
        speed.str(12),
    )


if __name__ == "__main__":
    main()
