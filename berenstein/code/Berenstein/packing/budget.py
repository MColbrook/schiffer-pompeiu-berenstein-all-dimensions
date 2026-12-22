"""Bounds for the Bessel recurrence and phase counts."""

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

from flint import arb as A, ctx

ctx.prec = 128
P = 30000
Q = 180000


def cost(r, t):
    return (A("1.0001") * (1 - r + t) * (1 + t) / ((r + t) * t)).log() / 2


C = lambda t: cost(A(".395"), t)
L = lambda s: A(str(s)).log()
for r, first, left in ((".395", "1.089", ".04962"), (".43", "1.037", ".04720")):
    b = A(r)
    assert cost(b, A(".183")) < A(first)
    assert sum(cost(b, A(i) / 1000) for i in range(183, 231)) / 1000 < A(left)
assert C(A(".499")) < A(".66") and C(A(".996")) < A(".42")
assert L(1.10) < A(".09532")
assert L(1.44) - L(1.10) < A(".27")
assert L(1.50) - L(1.10) < A(".311")
assert L(1.50) - L(1.44) < A(".041")
assert L(1.54) - L(1.44) < A(".068")
assert A(".973").log() + A(".20") < A(".173")
assert A(".862").log() + A(".20") > A(".051")
assert A(".973") * A(".2").exp() < A("1.20")
assert A(".862") * A(".2").exp() < A("1.10")
assert A(".105") * L(1.54) + A(".030") * L(1.47) + A(".015") * L(1.31) > A(".0608")
g = (
    A(".105") * L(1.54)
    + A(".030") * L(1.47)
    + A(".015") * L(1.31)
    + A(".010") * L(1.09)
    + A(".008") * (L(0.973) + A(".2"))
    + A(".007") * (L(0.847) + A(".2"))
    + A(".022") * (L(0.715) + A(".2"))
)
assert g > A(".06044")
for b, toll, end in (
    (".231", ".00083", "999"),
    (".231", ".00118", "996"),
    (".245", ".00125", "996"),
):
    tail = A(b) * (2 * A(".75532") / 499 + (1000 - int(end)) * A(".51532") / int(end))
    assert tail < A(toll)
assert A(".15") * L(1.44) + A(".033") * L(1.10) - A("1.359") / P - A(".04962") - A(".00083") - A(
    ".00561"
) > A(".231") * L(1.007)
assert A(".15") * L(1.50) + A(".033") * L(1.10) - A("1.348") / P - A(".04720") - A(".00118") - A(
    ".0137"
) > A(".231") * L(1.007)
assert A(".06044") - A("4.037") / P - A(".04720") - A(".00125") - A(".0095") > A(".245") * L(1.007)
assert A(".245") * A(".051") - A(".00125") - A(".0095") > A(".245") * L(1.007)
for t, u in [
    (".23", "1.20"),
    (".15", "1.55"),
    (".10", "1.80"),
    (".05", "2.15"),
    (".02", "2.60"),
    (".01", "2.95"),
    (".005", "3.30"),
    (".002", "3.75"),
    (".000305", "5"),
]:
    assert C(A(t)) + L(1.10 if float(t) >= 0.15 else 1.44) < A(u)
    if t == ".15":
        assert C(A(t)) + L(1.20) < A("1.37")
for h0, T, ang in [(49, 30, ".009"), (91, 180, ".014")]:
    q = A(".044")
    top = 300 if T == 30 else 2 * (A("2.24") * T + A("3.1")) / (q * q + A(".25")).sqrt()
    for h in (1, h0):
        w = top + (1 / (2 * q * q) + A("2.4") / q + A("2.1")) * h
        assert h / (q * Q) + w / (2 * h * Q) < A(ang)
        assert w / Q < A(".088") * h and w / Q < A(".17" if T == 180 else ".09")
l = A(".86")
assert (A("2.75") * 35 + A("1.5") + A(".26") / l**2) / (l * l + A(".25")).sqrt() + A(
    ".34"
) / l**3 < 100
assert A("1.001") * A("1.23") * A("1.815") * A(".2").exp() / (1 - 1 / (4 * Q * A(".044") ** 2)) < A(
    "2.75"
)
assert 2 * A(-22).exp() < A("5.58e-10")
print("Both Robin profiles: scalar bounds passed")
