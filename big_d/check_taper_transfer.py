"""Scalar comparisons for B9. Run with python-flint and assertions on."""

from flint import arb, ctx


def main():
    if not __debug__:
        raise RuntimeError("This proof requires assertions.")
    ctx.prec = 128
    a = arb
    p = a(30000)
    xi, delta, c = map(a, (".26", "1.815", ".000074"))
    B = 4 * p.sqrt()
    sigma_max = delta / p
    w_over_sigma = p / delta
    k = a("1.28").sqrt()
    height = a(".79")
    ell = a(".031")
    assert 4 * (a("1.8") / p).sqrt() < ell
    assert a("1.8").sqrt() * (p + 1) / (2 * p + 1) < a(".68")
    assert (1 + a(".52")) / (a("1.8").sqrt() * a(".52")) < a("2.2")

    # Auxiliary system of B1 with H bounded by .79 in ordinary norm.
    def integral(b):
        def exp_integral(x):
            return ((height * x).exp() - 1) / x

        return (exp_integral(a(".60") + b) - exp_integral(a(".60") - b)) / (2 * b)

    lo, hi = a(".450"), a(".463")
    assert integral(a(".76").sqrt()) < lo and integral(a("1.14")) < hi
    assert (1 + a("1.12") * lo) / (1 - a(".003") * lo) - 1 < a(".507")
    assert (a(".54") * height).exp() / (1 - a(".015") * hi) - 1 < a(".544")
    assert a(".507") ** 2 + a(".544") ** 2 < a(".75") ** 2
    assert p / (2 * p - a("1.153")) < a(".502")
    assert (a(".502") * a("1.153") + a(".60") * height).exp() < 4
    assert (a("1.102") * a("1.20") / 2).cosh() < a("1.23")
    den = 1 - a("1.23") * a(".75")
    assert 4 / den < 53 and a("1.23") / den < 16 and 16 * 54 < 1000
    assert 9 * (1 + a(".60") ** 2) < 16
    # Divide by sigma before inserting the smallest p.
    def decay(exponent):
        assert exponent * p > 2
        return (-exponent * p).exp()

    e48, e04 = [decay(t * xi) for t in (a(".48"), a(".04"))]
    localized = 5 * (53 * a(".68") * c + 4 * B * w_over_sigma * (1000 * e48 + 26 * e04))
    assert localized < 181 * c

    # Unsheared density. Both conjugations are treated at the same radius.
    assert ((a(".02") * 30).exp() - 1) / 30 < ell
    assert delta * (2 * a(".101") * a(".253").sqrt() + 2 * a(".253")) + a(".097") < a("1.30")
    diff = ell * a("1.30")  # .0403
    r = a(".831")
    assert height + diff < r and (k * r).cosh() - 1 < a(".48")
    L = a(".501")
    assert p / (2 * p - r) < L and height * L < a(".396")
    assert diff * L * (r * L).exp() < a(".031")
    assert 1 / ((-a(".396")).exp() - a(".031")) < a("1.56")
    assert a(".396").sinh() + a(".031") < a(".438")
    assert 1 + (a("1.56") * a(".438")) ** 2 < a("1.215") ** 2
    assert (a(".363") * L).exp() < a("1.20")
    den = 1 - a("1.215") * a(".48")
    cinv = a("1.20") * a("1.56") / den
    assert cinv < a("4.5") and a("1.215") / den < 3

    # Absolute row and column sums and the gradual cutoff.
    def gamma(x):
        return (k * x).sinh() / (k * (2 - (k * x).cosh()))

    assert gamma(a(".88")) < a("2.25")
    assert (k * height).sinh() / k + (k * height).cosh() * gamma(height) < 5
    assert 2 * delta * (a(".101") * a(".253").sqrt() + a(".253") / 2) < a(".65")
    for t in (a("1.012"), a("1.36")):
        assert delta * abs(a(".20") - (a(".25") - 1 / (16 * t ** 2))) < a(".091")
    assert 650 + 65 + 363 < 1080 and 650 + 210 + 91 < 1080
    moment = a("4.5") / (xi * a(1).exp())
    assert a("1.08") + moment * ell < a("1.31")
    comm = a("2.2") * 3 * 181 * 4 * moment / p
    assert comm < a("1.1")
    residual = (
        3
        * B ** 2
        * w_over_sigma
        * (a("4.5") * e04 + 15 * decay(a(".003")) + 3600 * decay(a(".28") * xi))
    )
    assert residual < a(".1") * c
    assert (a("4.25").sqrt() + a(".5")) / 2 < a("1.281")
    assert 1 / (a("1.281") * (a("1.28") * a(".363")).exp()) > a(".48")
    mass = (a(".48") * (1 - a(".68") * 181 * c * sigma_max) - a(".68") ** 2 * 6 * c * sigma_max) / (
        1 + a("1.31") ** 2
    ).sqrt()
    assert mass > a(".27") and 6 * c < a(".27") * a(".0018")
    print("B9 passed. Upper bounds for density inverse, commutator/(c sigma),")
    print("exponential error/(c sigma), and lower bound for weighted mass")
    print(*(x.str(10) for x in (cinv, comm, residual / c, mass)))


if __name__ == "__main__":
    main()
