"""Reference and accelerated integer scans. See the accompanying paper."""
from functools import cache
from ctypes import CFUNCTYPE, c_uint64 as U, POINTER
from radius import arb, floor, mean, ctx

if not __debug__:
    raise ValueError("Run with assertions enabled")
ctx.prec = 288
SCALE = 1 << 114
MASK = (1 << 64) - 1
LIMIT = 1 << 125


def reference(n, N, last, C, quarter=False):
    ring = [0] * (N + 1)
    left, right = SCALE, 0
    ring[0] = peak = total = 3
    for i in range(2, last + 1):
        x = ((n + 2 * i - 4) * C) >> 55
        a, b = divmod(x, 1 << 64)
        h, l = divmod(right, 1 << 64)
        left, right = right, 4 * (a * h + ((a * l) >> 64) + ((b * h) >> 64)) - left
        assert abs(right) < LIMIT
        if i % 2 == 0:
            if i == N or (quarter and i % 4 != 0):
                bound = 0
            else:
                assert abs(right) >> 64 > 1
                bound = 3 + ((abs(left) >> 64) + 2) // ((abs(right) >> 64) - 1)
            j = (i // 2) % (N + 1)
            total += bound - ring[j]
            assert total < 2 ** 62
            ring[j] = bound
            peak = max(peak, total)
            if i == 2 * N:
                first = total
    return first, peak


@cache
def native(quarter=False):
    import llvmlite.binding as llvm

    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    # Ring begins at [3,0,...,0]. Last is even and >= 2*N.
    ir = """
define i64 @scan(i64 %n, i64 %N, i64 %last, i64 %c0, i64 %c1, i64 %c2, ptr %ring, ptr %first) {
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
    %twon = shl i64 %N,1
    br label %loop
loop:
    %i = phi i64 [2,%entry],[%i1,%back]
    %prod = phi i192 [%start,%entry],[%prod1,%back]
    %left = phi i128 [20769187434139310514121985316880384,%entry],[%right,%back]
    %right = phi i128 [0,%entry],[%next,%back]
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
    %y0 = lshr i128 %abs,64
    %y = trunc i128 %y0 to i64
    %ok = icmp ugt i64 %y,1
    br i1 %ok,label %divide,label %fail
divide:
    %sn = icmp slt i128 %right,0
    %ng = sub i128 0,%right
    %prev = select i1 %sn,i128 %ng,i128 %right
    %pr = lshr i128 %prev,64
    %num0 = trunc i128 %pr to i64
    %num = add i64 %num0,2
    %den = sub i64 %y,1
    %q = udiv i64 %num,%den
    %bnd = add i64 %q,3
    br label %update
update:
    %bound = phi i64 [0,%even],[%bnd,%divide]
    %slot = getelementptr i64, ptr %ring, i64 %j
    %old = load i64, ptr %slot
    store i64 %bound, ptr %slot
    %t0 = sub i64 %total,%old
    %t1 = add i64 %t0,%bound
    %fits = icmp ult i64 %t1,4611686018427387904
    br i1 %fits,label %save,label %fail
save:
    %bigger = icmp ugt i64 %t1,%peak
    %p1 = select i1 %bigger,i64 %t1,i64 %peak
    %inc = add i64 %j,1
    %end = icmp eq i64 %j,%N
    %j1 = select i1 %end,i64 0,i64 %inc
    %hit = icmp eq i64 %i,%twon
    br i1 %hit,label %output,label %decide
output:
    store i64 %t1,ptr %first
    br label %decide
decide:
    %stop = icmp eq i64 %last,%i
    br i1 %stop,label %done,label %back
back:
    %jj = phi i64 [%j,%accept],[%j1,%decide]
    %tt = phi i64 [%total,%accept],[%t1,%decide]
    %pp = phi i64 [%peak,%accept],[%p1,%decide]
    %i1 = add i64 %i,1
    %prod1 = add i192 %prod,%step
    br label %loop
done:
    ret i64 %p1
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
    fn = CFUNCTYPE(U, U, U, U, U, U, U, POINTER(U), POINTER(U))(ptr)
    return engine, fn


def fast(n, N, last, C, quarter=False):
    assert 0 < n < 2 ** 60 and 2 <= N <= 10 ** 7 and N % 2 == last % 2 == 0
    assert 2 * N <= last < 2 ** 36 and 0 < C and (n + 2 * last - 4) * C < 2 ** 182
    arr = (U * (N + 1))()
    arr[0] = 3
    low = U(0)
    engine, fn = native(quarter)
    peak = fn(n, N, last, C & MASK, (C >> 64) & MASK, C >> 128, arr, low)
    assert peak and low.value
    return low.value, peak


def data(n, N, k, *, signed=False):
    assert 3 <= n <= 500 and max(100, n) <= N < 2 ** 21 and N % 2 == 0 and k > 0
    v = arb(n - 2) / 2
    r = mean(n, k)
    assert r > 3450000 and n < arb("1.5e-5") * r and r < 2 ** 36
    C = floor(2 ** 181 / r)
    assert 0 < 2 ** 181 / r - C < 1
    last = 2 * floor((r - v) / 2)
    assert last + v < r < last + 2 + v and 2 * N < last
    # Independent high precision propagation for d at the primary.
    B = 218
    c = floor(2 ** B / r)
    assert 0 < 2 ** B / r - c < 1
    a, b = 1 << 170, 0
    assert N < 2 ** 21
    for i in range(2, N + 1):
        a, b = b, ((n + 2 * i - 4) * c * b >> B) - a
        assert abs(b) < 2 ** 180
    x, y = arb(a, 2 ** 25), arb(b, 2 ** 25)
    d = -y / (x + (1 - N) * y / r)
    assert 0 < abs(d) < arb("1e-7")
    return r, C, last, d if signed else abs(d)


def check_scale(n, N, r, d, Q):
    J = floor(4 * r) + 1
    assert J - 1 < 4 * r < J
    z = arb(J) / N
    assert z >= 4200 and Q >= N
    assert d > arb("1e-30")


def self_test():
    for n, N, k in [(19, 4568, 2122093), (22, 6020, 3684112), (39, 8804, 7886439)]:
        r, C, last, d = data(n, N, k)
        for stop in (2 * N, 10 * N, 100000, last):
            assert fast(n, N, stop, C) == reference(n, N, stop, C)
    r, C, last, d = data(100, 36184, 44339064)
    for stop in (72368, 150000, 400000):
        assert fast(100, 36184, stop, C, True) == reference(100, 36184, stop, C, True)
    print("Matched the Python reference at 15 cutoffs including three full scans.")


if __name__ == "__main__":
    self_test()
