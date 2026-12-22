"""A single loss budget in Supplement C2. No input files are needed.

Run with assertions enabled. C4 and C5 estimate the same weighted sum S.
The proof uses the total over both intervals.
"""
from flint import arb, ctx

if not __debug__:
    raise RuntimeError("Enable assertions.")

ctx.prec = 128
P = 30000
TAIL = 700000


def a(s):
    return arb(str(s))


def length(x):
    """Length comparison before the additive 2/p."""
    return ((1 + x) * (a(".55") + x) / (x * (a(".45") + x))).log() / 2


def log_budget(p):
    return arb(144_000_000 * 16 * p).log()


def gaps():
    # Monotonicity of G+D.
    assert a(".44") + (a(".88") * a("1.032")).log() > a(".34")
    assert 4 * (a("1.8") / P).sqrt() < a(".031")
    assert a(".34") > 2 * a(".031")
    # The second lift interval ends before the drop starts.
    assert (a("1.59") / a("1.48")).log() < a(".073")
    assert (a("1.59") / a("1.38")).log() < a(".143")
    assert -a(".88").log() < a(".128")
    assert a(".134") + a(".128") < a(".270")
    assert arb(1) / P < a(".0001")
    assert a("1.59").log() + arb(2) / P < a(".4651")
    # Cutoffs and boundary gaps.
    assert log_budget(P) > 1
    assert log_budget(P) / a(".17") + 1 < a(".0063") * P
    assert log_budget(TAIL) / a(".17") < 207
    assert arb(57) / P + a(".0063") + arb(1) / P < a(".107")
    assert a(".44") * (a(".879") * arb(P).sqrt() - 58) > log_budget(P)
    assert a(".44") * a(".879") * arb(P).sqrt() / 2 > 1
    assert a(".17405") - a(".0063") > a(".166")
    assert (80_000_000 * (1 + 1 / a(".166")) ** 2).log() < 25
    assert a(".23395") - a(".17405") > a(".0063")
    assert a(".9975") - a(".5") > a(".0063")
    print("First-gap and boundary inequalities passed.")


def budget():
    """Check S + 60 <= .015 p is sufficient, uniformly down to p = P."""
    rate = a(".015")
    assert a(".0125") + arb(60) / P < rate  # finite scan
    assert 2 * 25 + 10 == 60  # central strip and rounding
    top, first = a("1.59").log(), a(".36")
    # Lower the first cap after j0 in the comparison only.
    assert first < a("1.28").log() + a(".134")
    cap = [
        top,
        first,
        a("1.18").log() + a(".134"),
        a("1.11").log(),
        a("1.04").log(),
        a("1.032").log(),
    ]
    assert all(x > y for x, y in zip(cap, cap[1:]))
    assert cap[-1] > a(".0084")
    j0 = a(".145") - arb(1) / P  # lower bound for j0/p
    assert j0 * (top - first) > rate
    assert top - rate / j0 > a(".36026")
    print("Initial slope lower bound", top - rate / j0)

    widths = [145, 13, 8, 5, 3]
    assert sum(widths) == 174
    B = sum(c * d for c, d in zip(cap[:5], widths)) / 1000
    Z = sum(length(arb(i) / 1000) for i in range(174, 234)) / 1000
    # Cap floors, first two steps, per-step length error and rounding j2.
    assert length(a(".174") - arb(1) / P) < a("1.1")
    assert top + 2 * a("1.1") + 2 * (a(".060") + arb(2) / P) + a(".0084") < 10
    available = B - Z - a(".234") * a(".0084")
    assert available > a(".01529126") > rate
    print("Cap growth less length and target", available)
    assert length(a(".9975") - arb(1) / P) + arb(2) / P < a(".5")
    terminal = (a(".9975") - arb(2) / P) * a(".0084") - a(".5") * (a(".0025") + arb(2) / P)
    assert a(".0084") > terminal > a("1.007").log()
    print("Final slope lower bound", terminal)


if __name__ == "__main__":
    gaps()
    budget()
    print("Retained weight inequalities passed.")
