"""Generate all band records and handle exceptions by validated additional tests."""

import fast
import reverse
import argparse
import multiprocessing


def main():
    if not __debug__:
        raise RuntimeError("Use assertions.")
    p = argparse.ArgumentParser()
    p.add_argument("start", type=int, nargs="?", default=1000)
    p.add_argument("end", type=int, nargs="?", default=60000)
    p.add_argument("-j", type=int, default=2, choices=(1, 2))
    a = p.parse_args()
    assert 1000 <= a.start < a.end <= 60000 and a.start % 1000 == a.end % 1000 == 0
    source = fast.hashes()
    print("Band kernels", source, flush=True)
    blocks = list(range(a.start, a.end, 1000))
    count = min(a.j, len(blocks))
    jobs = [(blocks[i::count], source) for i in range(count)]
    if count == 1:
        extra = fast.worker(jobs[0])
    else:
        with multiprocessing.Pool(count) as pool:
            extra = sorted(n for group in pool.map(fast.worker, jobs) for n in group)
    assert fast.hashes() == source and len(extra) == len(set(extra))
    print("Additional derivative tests", len(extra), flush=True)
    reverse.finish(a.start, a.end)


if __name__ == "__main__":
    main()
