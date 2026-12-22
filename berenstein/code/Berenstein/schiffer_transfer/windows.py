"""Certified surface Robin windows for the exceptional rows.

The integer recurrence and the complete-window weights are those of
../scan.py. For given n and N, disk.prim(n, N, k) supplies last and C.
All degrees and gaps here are physical.  Add turning bounds separately.
"""

from collections import deque
from ctypes import CFUNCTYPE, POINTER
from ctypes import c_uint64 as U
from dataclasses import dataclass
from functools import cache

from flint import arb

if not __debug__:
    raise RuntimeError("Assertions required")

MASK = (1 << 64) - 1
SCALE = 1 << 114
LIMIT = 1 << 125
CAP = 100_000
MAX_CUT = 51


@dataclass(frozen=True)
class Peak:
    degree: int
    bound: int
    ratio: arb  # signed enclosure of g_i(R) / g_i'(R)
    adjacent: int  # oscillatory regular mass at distance <= N
    numerator: int  # signed high limb of Y, rounded towards -infinity
    denominator: int  # signed integer before the five-unit allowance


@dataclass(frozen=True)
class Windows:
    n: int
    N: int
    last: int
    C: int
    regular: int
    near: int
    adjacent: int
    records: tuple


def _reference(n, N, last, C, tau, cap):
    """Pure Python specification. Flush the last centered windows with zeros."""
    left, right = 0, SCALE
    weights = deque([3])
    rows = []
    centers = []
    blocks = []
    total = high = 3
    for i in range(2, last + 1):
        x = (n + 2 * i - 4) * C >> 55
        a, b = divmod(x, 1 << 64)
        h, l = divmod(right, 1 << 64)
        left, right = right, 4 * (a * h + ((a * l) >> 64) + ((b * h) >> 64)) - left
        assert abs(right) < LIMIT
        if i % 2:
            continue
        u = 0
        if i != N and (n % 2 or not i % 4):
            f = (i - 1) * C >> 117
            numerator = right >> 64
            denominator = (left >> 64) - ((numerator * f) >> 64)
            assert abs(denominator) > 5
            u = 3 + ((abs(right) >> 64) + 2) // (abs(denominator) - 5)
            if u >= tau:
                if len(rows) == cap:
                    raise ArithmeticError("scan failed at capacity, increase cap or raise tau")
                rows.append((i, u, numerator, denominator))
        weights.append(u)
        old = weights.popleft() if len(weights) > N + 1 else 0
        if max(old, u) >= tau or (0 < i - 2 <= (MAX_CUT + 1) * N and (i - 2) % N == 0):
            blocks.append((i, high))
            high = 0
        total += u - old
        assert 0 <= total < 1 << 62
        high = max(high, total)
        if len(centers) < len(rows) and rows[len(centers)][0] + N == i:
            centers.append(total)
    blocks.append((last + 2, high))
    for i in range(last + 2, last + N + 1, 2):
        if len(centers) == len(rows):
            break
        total -= weights.popleft()
        if rows[len(centers)][0] + N == i:
            centers.append(total)
    assert len(rows) == len(centers)
    rows = [(*row, center) for row, center in zip(rows, centers)]
    return rows, blocks


def _signed(x):
    return x if x < 1 << 63 else x - (1 << 64)


def _native(n, N, last, C, tau, cap):
    ring = (U * (N + 1))()
    ring[0] = 3
    # data[0] is the count. A sentinel always follows the live records.
    data = (U * (4 * cap + 2))()
    data[1] = last + 2
    centers = (U * (cap + 1))()
    events = (U * (1 + 2 * (2 * cap + MAX_CUT + 2)))()
    _, fn = _kernel(n % 2 == 0)
    ok = fn(n, N, last, C & MASK, (C >> 64) & MASK, C >> 128, ring, tau, cap, data, centers, events)
    if not ok:
        if data[0] == cap:
            raise ArithmeticError("scan failed at capacity, increase cap or raise tau")
        raise ArithmeticError("range, denominator, or sum check failed in surface scan")
    assert centers[0] <= data[0] <= cap and 0 < events[0] <= 2 * data[0] + MAX_CUT + 2
    # For peaks less than N before the end, finish their clipped centered
    # windows by a single descending suffix pass over the final ring.
    i, tail = last, 0
    for k in range(data[0] - 1, centers[0] - 1, -1):
        degree = data[4 * k + 1]
        assert last < degree + N
        while i >= degree - N:
            tail += ring[(i // 2) % (N + 1)]
            i -= 2
        centers[k + 1] = tail
    rows = [
        (data[j], data[j + 1], _signed(data[j + 2]), _signed(data[j + 3]), centers[k + 1])
        for k in range(data[0])
        for j in (4 * k + 1,)
    ]
    blocks = [(events[2 * k + 1], events[2 * k + 2]) for k in range(events[0])]
    return rows, blocks


def scan(n, N, last, C, tau, cut=10, *, reference=False, cap=CAP):
    """Scan all oscillatory degrees. Mark every admissible U_i >= tau.

    near is the full window maximum through (cut+1)*N.
    regular excludes marked rows over the entire scan.
    Both implementations use O(N + cap) memory. All guards on prim
    are still required.
    """
    assert all(isinstance(v, int) for v in (n, N, last, C, tau, cut, cap))
    assert 55 <= n <= 400 and 2 <= N < 1 << 22
    assert N % (2 if n % 2 else 4) == last % 2 == 0
    assert 1 <= cut <= MAX_CUT and (cut + 1) * N <= last < 1 << 34
    assert C > 0 and (n + 2 * last - 4) * C < 1 << 182
    assert 4 <= tau <= 1 << 62 and 0 < cap < 1 << 31
    rows, blocks = (
        _reference(n, N, last, C, tau, cap) if reference else _native(n, N, last, C, tau, cap)
    )
    assert len(rows) <= cap
    assert blocks[-1][0] == last + 2
    # Entrances, exits, and every desired near-prefix boundary are mandatory.
    expected = set(range(N + 2, min((MAX_CUT + 1) * N + 2, last) + 1, N))
    prev = 0
    for i, u, hi, den, center in rows:
        assert prev < i <= last and i != N and i % (2 if n % 2 else 4) == 0
        assert tau <= u <= center < 1 << 62 and abs(den) > 5
        assert abs(hi) <= 1 << 61
        prev = i
        expected.add(i)
        if i + 2 * N + 2 <= last:
            expected.add(i + 2 * N + 2)
    assert [i for i, _ in blocks] == sorted(expected) + [last + 2]
    full = regular = near = 0
    start = lo = hi = selected = 0
    for end, maximum in blocks:
        while hi < len(rows) and rows[hi][0] <= start:
            selected += rows[hi][1]
            hi += 1
        while lo < hi and rows[lo][0] < start - 2 * N:
            selected -= rows[lo][1]
            lo += 1
        assert 0 <= selected <= maximum < 1 << 62
        full = max(full, maximum)
        regular = max(regular, maximum - selected)
        if start <= (cut + 1) * N:
            near = full
        start = end
    lo = hi = selected = 0
    records = []
    for i, u, a, b, center in rows:
        while hi < len(rows) and rows[hi][0] <= i + N:
            selected += rows[hi][1]
            hi += 1
        while lo < hi and rows[lo][0] < i - N:
            selected -= rows[lo][1]
            lo += 1
        assert 0 <= center - selected <= regular
        records.append(Peak(i, u, arb(a, 2) / arb(b, 5), center - selected, a, b))
    adjacent = max((row.adjacent for row in records), default=0)
    return Windows(n, N, last, C, regular, near, adjacent, tuple(records))


def weighted(result, margins):
    """Upper bound on the maximum sum of U_i/margin_i in a closed 2N window.

    Each positive margin must be a valid lower bound on the absolute
    diagonal throughout the chosen amplitude interval, in records order.
    """
    margins = tuple(arb(v) for v in margins)
    assert len(margins) == len(result.records) and all(v > 0 for v in margins)
    # Freeze each upper endpoint before the sliding subtractions.
    values = [(arb(row.bound) / v).upper() for row, v in zip(result.records, margins)]
    total = best = arb(0)
    left = 0
    for j, row in enumerate(result.records):
        total += values[j]
        while result.records[left].degree < row.degree - 2 * result.N:
            total -= values[left]
            left += 1
        best = best.max(total)
    return best.upper()


def diagonal_bounds(result, R, D, diag, xlo="1.9", xhi="2.1"):
    """Return signed diagonal multiplier balls in records order.

    D is signed d/beta. diag=(lo,hi) must bound [E_P E_l]_l for all
    the selected degrees. The off-diagonal terms are bounded separately.
    """
    n, N = result.n, result.N
    R, D = arb(R), arb(D)
    assert result.C < arb(1 << 181) / R < result.C + 1
    assert result.last + arb(n - 2) / 2 < R < result.last + 2 + arb(n - 2) / 2
    low, high = arb(diag[0]).lower(), arb(diag[1]).upper()
    x0, x1 = arb(xlo).lower(), arb(xhi).upper()
    assert low > 0 and high >= low and x1 >= x0
    factor = D * low.union(high) * x0.union(x1)
    r2 = R * R
    term = (n - 1) / R
    shift = N * (N + n - 2) // 2 - n + 1
    return tuple(
        1 + factor * (term + row.ratio * ((row.degree * (row.degree + n - 2) + shift) / r2 - 1))
        for row in result.records
    )


@cache
def _kernel(quarter):
    import llvmlite.binding as llvm

    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    # Ring begins at [3,0,...,0]. Last is even and >= 2*N.
    ir = """
define i64 @scan(i64 %n, i64 %N, i64 %last, i64 %c0, i64 %c1, i64 %c2, i64* %ring, i64 %tau, i64 %cap, i64* %data, i64* %centers, i64* %events) {
entry:
    %cl = zext i64 %c0 to i192
    %cm0 = zext i64 %c1 to i192
    %cm = shl i192 %cm0, 64
    %ch0 = zext i64 %c2 to i192
    %ch = shl i192 %ch0,128
    %clm = or i192 %cl,%cm
    %C = or i192 %clm,%ch
    %in = zext i64 %n to i192
    %start = mul i192 %C,%in
    %step = shl i192 %C,1
    %boundary = add i64 %N,2
    %lim0 = mul i64 %N,52
    %lim = add i64 %lim0,2
    %sentinel = add i64 %last,2
    br label %loop
loop:
    %i = phi i64 [2,%entry],[%i1,%back]
    %prod = phi i192 [%start,%entry],[%prod1,%back]
    %left = phi i128 [0,%entry],[%right,%back]
    %right = phi i128 [20769187434139310514121985316880384,%entry],[%next,%back]
    %edge = phi i64 [%boundary,%entry],[%ee,%back]
    %j = phi i64 [1,%entry],[%jj,%back]
    %total = phi i64 [3,%entry],[%tt,%back]
    %peak = phi i64 [3,%entry],[%pp,%back]
    %x = lshr i192 %prod,55
    %xx = trunc i192 %x to i128
    %a = lshr i128 %xx,64
    %b = and i128 %xx,18446744073709551615
    %h = ashr i128 %right,64
    %l = and i128 %right,18446744073709551615
    %ah = mul i128 %a,%h
    %al0 = mul i128 %a,%l
    %al = lshr i128 %al0,64
    %bh0 = mul i128 %b,%h
    %bh = ashr i128 %bh0,64
    %m0 = add i128 %ah,%al
    %m1 = add i128 %m0,%bh
    %m = shl i128 %m1,2
    %next = sub i128 %m,%left
    %neg = sub i128 0,%next
    %sign = icmp slt i128 %next,0
    %abs = select i1 %sign,i128 %neg,i128 %next
    %range = icmp ult i128 %abs,42535295865117307932921825928971026432
    br i1 %range,label %accept,label %fail
accept:
    %odd = trunc i64 %i to i1
    br i1 %odd,label %back,label %even
even:
    %pri = icmp eq i64 %i,%N
    br i1 %pri,label %update,label %quot
quot:
    %ii = sub i64 %i,1
    %iii = zext i64 %ii to i192
    %prod2 = mul i192 %iii,%C
    %freq = lshr i192 %prod2,117
    %f = trunc i192 %freq to i128
    %high = ashr i128 %next,64
    %term = mul i128 %high,%f
    %frac = ashr i128 %term,64
    %d = sub i128 %h,%frac
    %minus = sub i128 0,%d
    %isneg = icmp slt i128 %d,0
    %ab = select i1 %isneg,i128 %minus,i128 %d
    %y = trunc i128 %ab to i64
    %ok = icmp ugt i64 %y,5
    br i1 %ok,label %divide,label %fail
divide:
    %pr = lshr i128 %abs,64
    %num0 = trunc i128 %pr to i64
    %num = add i64 %num0,2
    %den = sub i64 %y,5
    %q = udiv i64 %num,%den
    %bnd = add i64 %q,3
    %mark = icmp uge i64 %bnd,%tau
    br i1 %mark,label %checkcap,label %update
checkcap:
    %k = load i64,i64* %data
    %room = icmp ult i64 %k,%cap
    br i1 %room,label %record,label %fail
record:
    %k1 = add i64 %k,1
    store i64 %k1,i64* %data
    %pos = shl i64 %k,2
    %p0 = getelementptr i64,i64* %data,i64 %pos
    %pi = getelementptr i64,i64* %p0,i64 1
    %pu = getelementptr i64,i64* %p0,i64 2
    %pa = getelementptr i64,i64* %p0,i64 3
    %pb = getelementptr i64,i64* %p0,i64 4
    %pn = getelementptr i64,i64* %p0,i64 5
    %shigh = trunc i128 %high to i64
    %sden = trunc i128 %d to i64
    store i64 %i,i64* %pi
    store i64 %bnd,i64* %pu
    store i64 %shigh,i64* %pa
    store i64 %sden,i64* %pb
    store i64 %sentinel,i64* %pn
    br label %update
update:
    %bound = phi i64 [0,%even],[%bnd,%divide],[%bnd,%record]
    %slot = getelementptr i64,i64* %ring,i64 %j
    %old = load i64,i64* %slot
    store i64 %bound,i64* %slot
    %t0 = sub i64 %total,%old
    %t1 = add i64 %t0,%bound
    %fits = icmp ult i64 %t1,4611686018427387904
    br i1 %fits,label %save,label %fail
save:
    ; The window ending at i has lost old and gained bound.
    %entered = icmp uge i64 %bound,%tau
    %leftwin = icmp uge i64 %old,%tau
    %changed = or i1 %entered,%leftwin
    %prefix = icmp eq i64 %i,%edge
    %split = or i1 %changed,%prefix
    br i1 %split,label %close,label %testcenter
close:
    %numblocks = load i64,i64* %events
    %startpos = shl i64 %numblocks,1
    %bk = getelementptr i64,i64* %events,i64 %startpos
    %be = getelementptr i64,i64* %bk,i64 1
    %bm = getelementptr i64,i64* %bk,i64 2
    store i64 %i,i64* %be
    store i64 %peak,i64* %bm
    %moreblocks = add i64 %numblocks,1
    store i64 %moreblocks,i64* %events
    %early = icmp ult i64 %i,%lim
    %advance = and i1 %prefix,%early
    %nextedge = add i64 %edge,%N
    %resume = select i1 %advance,i64 %nextedge,i64 %edge
    br label %testcenter
testcenter:
    %prior = phi i64 [%peak,%save],[0,%close]
    %edge1 = phi i64 [%edge,%save],[%resume,%close]
    %bigger = icmp ugt i64 %t1,%prior
    %p1 = select i1 %bigger,i64 %t1,i64 %prior
    ; First recorded degree whose centered mass is still missing,
    ; or a sentinel later than the final index.
    %donecenters = load i64,i64* %centers
    %poscenter = shl i64 %donecenters,2
    %indexcenter = add i64 %poscenter,1
    %peakptr = getelementptr i64,i64* %data,i64 %indexcenter
    %degree = load i64,i64* %peakptr
    %rightend = add i64 %degree,%N
    %hit = icmp eq i64 %i,%rightend
    br i1 %hit,label %center,label %decide
center:
    %done1 = add i64 %donecenters,1
    %cc = getelementptr i64,i64* %centers,i64 %done1
    store i64 %t1,i64* %cc
    store i64 %done1,i64* %centers
    br label %decide
decide:
    %inc = add i64 %j,1
    %end = icmp eq i64 %j,%N
    %j1 = select i1 %end,i64 0,i64 %inc
    %stop = icmp eq i64 %last,%i
    br i1 %stop,label %done,label %back
back:
    %jj = phi i64 [%j,%accept],[%j1,%decide]
    %tt = phi i64 [%total,%accept],[%t1,%decide]
    %pp = phi i64 [%peak,%accept],[%p1,%decide]
    %ee = phi i64 [%edge,%accept],[%edge1,%decide]
    %i1 = add i64 %i,1
    %prod1 = add i192 %prod,%step
    br label %loop
done:
    %finalcount = load i64,i64* %events
    %finalsum = shl i64 %finalcount,1
    %finalstart = getelementptr i64,i64* %events,i64 %finalsum
    %finale = getelementptr i64,i64* %finalstart,i64 1
    %finalm = getelementptr i64,i64* %finalstart,i64 2
    store i64 %sentinel,i64* %finale
    store i64 %p1,i64* %finalm
    %completed = add i64 %finalcount,1
    store i64 %completed,i64* %events
    ret i64 1
fail:
    ret i64 0
}
"""
    if quarter:
        ir = ir.replace(
            "    %pri = icmp eq i64 %i,%N",
            """    %isprimary = icmp eq i64 %i,%N
    %rem = and i64 %i,2
    %outside = icmp ne i64 %rem,0
    %pri = or i1 %outside,%isprimary""",
        )
    mod = llvm.parse_assembly(ir)
    mod.verify()
    target = llvm.Target.from_default_triple().create_target_machine(opt=3)
    engine = llvm.create_mcjit_compiler(mod, target)
    engine.finalize_object()
    ptr = engine.get_function_address("scan")
    assert ptr
    fn = CFUNCTYPE(U, U, U, U, U, U, U, POINTER(U), U, U, POINTER(U), POINTER(U), POINTER(U))(ptr)
    return engine, fn
