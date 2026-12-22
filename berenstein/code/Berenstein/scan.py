"""Integer scan for the Berenstein Robin multiplier.

The Python and LLVM recurrences use the same signed shifts and integer scales."""

from ctypes import CFUNCTYPE, POINTER
from ctypes import c_uint64 as U
from functools import cache

if not __debug__:
    raise ValueError("Run with assertions enabled")
SCALE = 1 << 114
MASK = (1 << 64) - 1
LIMIT = 1 << 125


def reference(n, N, last, C, quarter=False):
    ring = [0] * (N + 1)
    left, right = 0, SCALE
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
                f = ((i - 1) * C) >> 117
                den = abs((left >> 64) - (((right >> 64) * f) >> 64)) - 5
                assert den > 0
                bound = 3 + ((abs(right) >> 64) + 2) // den
            j = (i // 2) % (N + 1)
            total += bound - ring[j]
            assert total < 2**62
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
define i64 @scan(i64 %n, i64 %N, i64 %last, i64 %c0, i64 %c1, i64 %c2, i64* %ring, i64* %first) {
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
    %left = phi i128 [0,%entry],[%right,%back]
    %right = phi i128 [20769187434139310514121985316880384,%entry],[%next,%back]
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
    br label %update
update:
    %bound = phi i64 [0,%even],[%bnd,%divide]
    %slot = getelementptr i64, i64* %ring, i64 %j
    %old = load i64, i64* %slot
    store i64 %bound, i64* %slot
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
    store i64 %t1,i64* %first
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
    assert 0 < n < 2**60 and 2 <= N <= 10**7 and N % 2 == last % 2 == 0
    assert 2 * N <= last < 2**36 and 0 < C and (n + 2 * last - 4) * C < 2**182
    arr = (U * (N + 1))()
    arr[0] = 3
    low = U(0)
    engine, fn = native(quarter)
    peak = fn(n, N, last, C & MASK, (C >> 64) & MASK, C >> 128, arr, low)
    assert peak and low.value
    return low.value, peak
