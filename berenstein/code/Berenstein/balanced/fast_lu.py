"""Strict binary64 assembly and common column bound for the balanced tests."""

import numpy as np
from numba import njit
import math
import gap

B = 8
from numba import types as nt
from numba.extending import intrinsic
from llvmlite import ir


def ptr(builder, arr, j):
    out = builder.gep(arr.data, [j])
    return builder.bitcast(out, ir.VectorType(ir.DoubleType(), 8).as_pointer())


def off(builder, val, k):
    if k == 0:
        return val
    return builder.add(val, ir.Constant(ir.IntType(64), k))


def row(builder, j):
    return builder.mul(j, ir.Constant(ir.IntType(64), B))


@intrinsic
def product(typingctx, aa, cc, f, r, s, u, v):
    sig = nt.void(aa, cc, f, r, s, u, v)

    def codegen(context, builder, signature, args):
        a, c, g = [
            context.make_array(t)(context, builder, value=z)
            for t, z in zip(signature.args, args[:3])
        ]
        i, j = map(lambda x: row(builder, x), args[3:5])

        def broadcast(y):
            vec = ir.VectorType(ir.DoubleType(), 8)
            x = builder.insert_element(
                ir.Constant(vec, ir.Undefined), y, ir.Constant(ir.IntType(32), 0)
            )
            return builder.shuffle_vector(
                x, x, ir.Constant(ir.VectorType(ir.IntType(32), 8), [0] * 8)
            )

        U, V = broadcast(args[5]), broadcast(args[6])
        for z in range(0, B, 8):
            ii = off(builder, i, z)
            ff = builder.load(ptr(builder, g, off(builder, j, z)), align=8)
            for w, t in ((a, U), (c, V)):
                p = ptr(builder, w, ii)
                d = builder.load(p, align=8)
                builder.store(builder.fadd(d, builder.fmul(ff, t)), p, align=8)
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def apply(typingctx, ya, yc, xa, xc, diag, edge, l, k):
    sig = nt.void(ya, yc, xa, xc, diag, edge, l, k)

    def codegen(context, builder, signature, args):
        y, t, x, w, d, e = [
            context.make_array(tp)(context, builder, value=z)
            for tp, z in zip(signature.args, args[:6])
        ]
        i, j = row(builder, args[6]), args[7]

        def grab(A, o):
            return builder.load(ptr(builder, A, o), align=8)

        for z in range(0, B, 8):
            pm = grab(e, off(builder, j, z - 1))
            pc = grab(d, off(builder, j, z))
            pp = grab(e, off(builder, j, z))
            for y0, x0 in ((y, x), (t, w)):
                u = builder.fmul(pc, grab(x0, off(builder, i, z)))
                v = builder.fmul(pp, grab(x0, off(builder, i, z + B)))
                a = builder.fmul(pm, grab(x0, off(builder, i, z - B)))
                val = builder.fadd(builder.fadd(u, v), a)
                builder.store(val, ptr(builder, y0, off(builder, i, z)), align=8)
        return context.get_dummy_value()

    return sig, codegen


@njit
def kernel(n, step, R, g0, g1, U, V):
    b = 2 * (n % 2) / math.sqrt(n * n - n % 2)
    diag, edge, tilt = gap.sch.edges(n, step, b)
    diag1, edge1, _ = gap.sch.edges(n, 1, b)
    J = len(g0)
    N = (J + step - 1) // step
    q, M = U.shape[0] - 1, U.shape[1] - 1
    f = np.zeros((q + 3, B))
    aa, cc = np.empty((M + 1, B)), np.empty((M + 1, B))
    mid = M + 2
    xa, xc = np.zeros((2 * M + 8, B)), np.zeros((2 * M + 8, B))
    ya, yc = xa.copy(), xc.copy()
    tm, t0, tp = np.empty(N), np.empty(N), np.empty(N)
    for i in range(N):
        j = i * step
        l = 2.0 * (n + 2 * j - 2) / n
        r = -4.0 * j / n
        if step == 1:
            tm[i] = l * edge[i + 79]
            tp[i] = r * edge[i + 80]
            t0[i] = diag[i + 80]
        else:
            tm[i] = l * edge[i + 79]
            tp[i] = r * edge[i + 80]
            t0[i] = l * edge1[j + 79] ** 2 + r * edge1[j + 80] ** 2
    band = np.zeros((N, 2 * M + 8))
    for top in range(0, N, B):
        # Recompute one harmless block when the last step is partial.
        start = min(top, N - B)
        for z in range(B):
            j = step * (start + z)
            u, v = g0[j], g1[j]
            w = u + ((1 - 2 * j) / R) * v
            fac = math.sqrt(v * v + w * w)
            f[0, z], f[1, z] = v / fac, w / fac
            eig = (2 * j) * (n - 2 + 2 * j)
            for k in range(q - 1):
                f[k + 2, z] = (
                    ((n - 1 - 2 * k) / R) * (k + 1) * f[k + 1, z]
                    + ((k * (n - k) + eig - n + 1) / (R * R) - 1.0) * f[k, z]
                    - (2.0 / R) * f[k - 1, z]
                    - (1.0 / (R * R)) * f[k - 2, z]
                ) / ((k + 1) * (k + 2))
        for t in range(M + 1):
            for z in range(B):
                aa[t, z], cc[t, z] = 0.0, 0.0
            for k in range(q + 1):
                a, c = U[k, t], V[k, t]
                product(aa, cc, f, t, k, a, c)
        xa.fill(0.0)
        ya.fill(0.0)
        xc.fill(0.0)
        yc.fill(0.0)
        for z in range(B):
            xa[mid, z], xc[mid, z] = aa[M, z], cc[M, z]
        for t in range(1, M + 1):
            for l in range(mid - t, mid + t + 1):
                i = start + 80 - mid + l
                apply(ya, yc, xa, xc, diag, edge, l, i)
            for z in range(B):
                ya[mid, z] += aa[M - t, z]
                yc[mid, z] += cc[M - t, z]
            xa, ya = ya, xa
            xc, yc = yc, xc
        for z in range(B):
            i = start + z
            for l in range(max(0, i - M), min(N, i + M + 1)):
                k = mid + l - i
                band[i, l + M - i] = (
                    xa[k, z] + xc[k - 1, z] * tm[l] + xc[k, z] * t0[l] + xc[k + 1, z] * tp[l]
                ) * 0.25
    return band, tilt[:N]


@intrinsic
def sub8(typingctx, array, dest, src, a):
    sig = nt.void(array, dest, src, a)

    def codegen(context, builder, signature, args):
        A = context.make_array(signature.args[0])(context, builder, value=args[0])
        dst = ptr(builder, A, args[1])
        target = builder.load(dst, align=8)
        v = builder.load(ptr(builder, A, args[2]), align=8)
        vt = ir.VectorType(ir.DoubleType(), 8)
        x = builder.insert_element(
            ir.Constant(vt, ir.Undefined), args[3], ir.Constant(ir.IntType(32), 0)
        )
        q = builder.shuffle_vector(x, x, ir.Constant(ir.VectorType(ir.IntType(32), 8), [0] * 8))
        builder.store(builder.fsub(target, builder.fmul(v, q)), dst, align=8)
        return context.get_dummy_value()

    return sig, codegen


@njit
def factor(A):
    # Store L below the centre, U on and above.
    n = len(A)
    m = (A.shape[1] - 8) // 2
    for k in range(n):
        if not 1e-30 < abs(A[k, m]) < 1e30:
            return False
        t = min(n - k, m + 1)
        d = 1.0 / A[k, m]
        for j in range(1, t):
            z = A[k + j, m - j] * d
            A[k + j, m - j] = z
            src = k * A.shape[1] + m
            dest = (k + j) * A.shape[1] + m - j
            for r in range(1, t, 8):
                sub8(A, dest + r, src + r, z)
    return True


@njit
def columns(A, tilt, count, depth):
    # Column norm by transposed solves. A has already been factored.
    # depth is a short triangular inverse reach on the initial count columns.
    n = len(A)
    m = (A.shape[1] - 8) // 2
    v = np.ones(n)
    z = np.zeros(n)
    norm = np.ones(n)
    fac = 1.0 + 1.0e-12
    R = depth + 1
    X = np.zeros((R, m + 1))
    tails = np.zeros((R, m + 2))
    b = np.zeros(R)
    for i in range(n):
        if not v[i] < 1e32:
            return -1.0, -1.0
        v[i] *= fac / abs(A[i, m])
        w = v[i]
        for j in range(1, min(m + 1, n - i)):
            v[i + j] += abs(A[i, m + j]) * w
    worst = 0.0
    for i in range(n - 1, -1, -1):
        k = i % R
        stop = min(m, n - i - 1)
        p = 1.0
        for j in range(1, stop + 1):
            p *= tilt[i + j - 1]
            X[k, j] = A[i + j, m - j] * p
            norm[i] += abs(X[k, j])
        for j in range(stop, 0, -1):
            tails[k, j] = tails[k, j + 1] + abs(X[k, j]) * z[i + j]
        r = min(depth, n - i - 1) if i < count else 0
        if r == 0:
            total = v[i] + tails[k, 1]
        else:
            b[0] = 1.0
            for j in range(1, r + 1):
                b[j] = 0.0
            total = 0.0
            for j in range(r + 1):
                idx = (i + j) % R
                total += abs(b[j]) * (
                    v[i + j] + tails[idx, min(r + 1 - j, m + 1)] + 1.0e-12 * tails[idx, 1]
                )
                for l in range(1, min(r - j, m) + 1):
                    b[j + l] -= b[j] * X[idx, l]
        z[i] = fac * total
        if not z[i] < 1.0e32 or not norm[i] < 1.0e32:
            return -1.0, -1.0
        worst = max(worst, z[i])
    product = np.zeros(n)
    for i in range(n):
        w = norm[i]
        product[i] += w * abs(A[i, m])
        for j in range(1, min(m + 1, n - i)):
            product[i + j] += abs(A[i, m + j]) * w
    return worst, (m + 5) * 1.12e-16 * product.max() + 1.0e-120
