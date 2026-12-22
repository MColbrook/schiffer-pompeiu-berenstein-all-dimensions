"""Check the angular coefficient envelope for the transport estimates."""

from pathlib import Path
from flint import arb as a, ctx
import numpy as np

ctx.prec = 128
if not __debug__:
    raise RuntimeError("Assertions required")


def check(h):
    p = a(30000)
    d = a("1.815")
    assert len(h) == 77 and np.all(np.isfinite(h)) and np.all(h >= 0)
    w = [
        (
            sum(a(float(h[k, j])) * (2048 / p) ** k * p * p for k in range(2, 77))
            + (a("1e-18") if j <= 2 else 0)
        )
        / d
        for j in range(231)
    ]
    assert all(v < u for v, u in zip(w, [5, 8, 49, 24, 58, 19, 18, 1, 1]))
    assert sum(w[j] * 4**j for j in range(9, len(w))) < 300
    for r in (a("4.4"), a("3.01")):
        r0 = sum(w[j] * r**j for j in range(len(w)))
        r1 = sum(j * w[j] * r ** (j - 1) for j in range(1, len(w)))
        K = [a(x) for x in (".5", ".284", "4.39", ".516", "2.16")]
        k0 = sum(z * r**j for j, z in enumerate(K))
        k1 = sum(j * z * r ** (j - 1) for j, z in enumerate(K))
        print(*[v.str(7) for v in (r, r0, r1, k0, k1)])
        assert k0 < 941 and k1 < 820 and r0 < 10**6 and r1 < 10**6
        assert (k0 + r0 / p) / p < (a(".04") if r > 4 else a(".012"))
        assert (k1 + r1 / p) / p + r < 5


if __name__ == "__main__":
    check(
        np.load(
            Path(__file__).resolve().parents[1] / "expansion" / "height76.npy", allow_pickle=False
        )
    )
