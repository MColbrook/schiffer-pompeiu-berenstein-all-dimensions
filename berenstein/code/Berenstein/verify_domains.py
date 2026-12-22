"""Verify the Berenstein construction from dimension 900 onwards."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

SOURCE = Path(__file__).resolve().parent
UNIFORM = [
    "uniform_trial/budget.py",
    "expansion/sharpen.py 76 --save",
    "controlled/height.py",
    "upper_end.py",
    "split_speed.py",
    "narrow_count.py",
    "controlled/paths.py",
    "controlled/grades.py",
    "controlled/pressure_identity.py",
    "controlled/pressure.py",
    "packing/budget.py",
    "packing/direct6.py",
    "packing/phase6.py",
    "controlled/initial.py",
    "controlled/restore.py",
]
ROBIN = [
    "schiffer_transfer/robin/short.py",
    "schiffer_transfer/robin/gap.py",
    "schiffer_transfer/robin/checks.py",
]


def commands(args):
    part = args.part
    if part in ("all", "lower"):
        yield "bridge/extend.py"
    span = f"{args.start} {args.end}"
    if part in ("all", "finite", "trials"):
        yield f"bridge/trials.py verify {span} -j {args.jobs}"
    if part in ("all", "finite", "gaps"):
        yield f"balanced/range_verify.py {span} -j {min(2, args.jobs)}"
    if part == "records":
        yield f"balanced/reverse.py {span}"
    if part in ("all", "uniform"):
        yield from UNIFORM
    if part in ("all", "robin"):
        yield from ROBIN


def run(root, steps):
    env = os.environ.copy()
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS"):
        env[k] = "1"
    env.setdefault("NUMBA_THREADING_LAYER", "workqueue")
    flags = ["-S"] if sys.flags.no_site else []
    for command in steps:
        print(f"python -B {command}", flush=True)
        subprocess.run(
            [sys.executable, "-B", "-u", *flags, *command.split()], cwd=root, env=env, check=True
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--part",
        choices=("all", "lower", "finite", "trials", "gaps", "records", "uniform", "robin"),
        default="all",
    )
    p.add_argument("--start", type=int, default=1000, help="first dimension of a finite block")
    p.add_argument("--end", type=int, default=60000, help="exclusive endpoint of a finite block")
    p.add_argument("-j", "--jobs", type=int, default=2, help="workers for the finite calculation")
    p.add_argument(
        "--work",
        type=Path,
        help="new directory in which to keep the recomputed certificates and arrays",
    )
    p.add_argument("--list", action="store_true", help="list the programs and exit")
    args = p.parse_args()
    if args.jobs < 1 or not (
        1000 <= args.start < args.end <= 60000 and args.start % 1000 == args.end % 1000 == 0
    ):
        p.error("Use a positive worker count and nonempty blocks of 1000 dimensions.")
    if (args.start, args.end) != (1000, 60000) and args.part not in (
        "finite",
        "trials",
        "gaps",
        "records",
    ):
        p.error("Block limits apply only to finite, trials, gaps and records.")
    if args.work and args.part == "records":
        p.error("The records check reads the supplied certificates.")
    steps = list(commands(args))
    if args.list:
        for command in steps:
            print(f"python -B {command}")
        return
    if args.part == "records" or (not args.work and args.part in ("trials", "lower", "robin")):
        run(SOURCE, steps)
    else:
        # The derivative tests and the polynomial expansion produce files.
        with tempfile.TemporaryDirectory(prefix="berenstein-") as tmp:
            base = (args.work or Path(tmp) / "checks").resolve()
            if base.exists() or SOURCE.parent in base.parents:
                p.error("Choose a new directory outside the verification tree.")
            base.mkdir(parents=True)
            root = base / "Berenstein"
            for folder in (
                "balanced",
                "bridge",
                "expansion",
                "controlled",
                "packing",
                "uniform_trial",
                "schiffer_transfer/robin",
            ):
                for src in (SOURCE / folder).glob("*.py"):
                    dest = root / src.relative_to(SOURCE)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
            for filename in ("upper_end.py", "split_speed.py", "narrow_count.py"):
                shutil.copyfile(SOURCE / filename, root / filename)
            shutil.copytree(
                SOURCE.parent / "big_d",
                base / "big_d",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            if args.part in ("lower", "all"):
                shutil.copyfile(SOURCE / "bridge/extra.jsonl", root / "bridge/extra.jsonl")
            if args.part in ("all", "finite", "trials", "gaps"):
                (root / "bridge/data").mkdir()
                for start in range(args.start, args.end, 1000):
                    path = Path("bridge/data") / f"{start:05d}.jsonl"
                    shutil.copyfile(SOURCE / path, root / path)
            run(root, steps)
    print(f"Completed {args.part} checks.")


if __name__ == "__main__":
    main()
