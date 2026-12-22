"""Check the repository files and reproduce the calculations for Theorem 1.1 of "Strictly convex counterexamples to the Schiffer and Berenstein conjectures in every dimension".

Run from any directory. The integrity check covers both theorems.
For Theorem 1.2 computations see berenstein/code/README.md.
"""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Enable assertions. Do not use -O or -OO.")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def integrity():
    pairs = (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    seen = set()
    for line in pairs:
        h, name = line.split("  ", 1)
        require(name not in seen, f"Duplicate entry {name}")
        seen.add(name)
        p = (ROOT / name).resolve()
        require(ROOT in p.parents and p.is_file() and digest(p) == h, name)
    # Ignore local builds and virtual environments. Include every program,
    # certificate and input in the computational directories.
    files = {
        "verify.py",
        "upper.txt",
        "requirements.txt",
        ".gitignore",
        ".gitattributes",
        "CITATION.cff",
        "INDEX.md",
        "LICENSE",
        "LICENSE-DATA",
        "README.md",
        "supplement/upper_supplement.tex",
        "supplement/upper_supplement.pdf",
        "berenstein/README.md",
        "berenstein/berenstein_supplement.tex",
        "berenstein/berenstein_supplement.pdf",
        "berenstein/code/.gitattributes",
        "berenstein/code/README.md",
    }
    for folder in ("planar", "finite", "big_d", "checks", "berenstein/code"):
        for path in (ROOT / folder).rglob("*"):
            if path == ROOT / "berenstein/code/Berenstein/expansion/height76.npy":
                continue
            if path.is_file() and path.suffix in {
                ".py",
                ".csv",
                ".npy",
                ".npz",
                ".txt",
                ".json",
                ".jsonl",
                ".log",
            }:
                files.add(path.relative_to(ROOT).as_posix())
    require(files == seen, f"Manifest mismatch: {sorted(files ^ seen)}")
    print(f"Manifest matched {len(seen)} files.", flush=True)


def coverage():
    used = {3}
    data = {}
    tables = {
        "finite_recovery_labels": (4, 45),
        "axial_return": (46, 146),
        "balanced_return": (46, 146),
        "balanced_quarter_return": (46, 146),
        "odd_block_return": (46, 146),
        "finite_return_147_199": (147, 199),
    }
    for stem, (a, b) in tables.items():
        with (ROOT / "finite" / (stem + ".csv")).open(newline="", encoding="ascii") as f:
            rows = csv.reader(f)
            next(rows)
            for row in rows:
                n = int(row[0])
                require(a <= n <= b and n not in used, f"Unexpected or repeated n={n}")
                used.add(n)
                data[n] = row
    require(used == set(range(3, 200)), "Incomplete finite-label coverage")
    source, *runs = (ROOT / "checks/finite.log").read_text(encoding="ascii").strip().split("\n\n")
    files = [p for p in (ROOT / "finite").iterdir() if p.suffix in {".py", ".csv"}]
    require(
        sorted(source.splitlines()) == sorted(f"{digest(p)}  finite/{p.name}" for p in files),
        "Finite computations used different source files or data",
    )
    require(len(runs) == 197, "Incomplete finite transcript")
    for n, run in enumerate(runs, 3):
        command, result, summary, status = run.splitlines()
        require(status == "Exit code 0", f"Incomplete run for n={n}")
        if n == 3:
            require(
                command == "python finite/verify_legendre_recovery.py"
                and summary == "Legendre label verified.",
                "Missing Legendre check",
            )
            continue
        row = data[n]
        fields = result.split()
        if n <= 45:
            script = "verify_more_schiffer_labels"
            ok = fields == ["checked", *row[:4]]
        elif n <= 146:
            script = "verify_two_sum_labels"
            ok = fields[0] in {"A", "B", "C", "O"} and fields[1:] == [*row[:3], "OK"]
        else:
            script = "verify_finite_return"
            ok = (
                fields[:2] == [str(n), "OK"]
                and len(fields) == 8
                and all(int(x) <= int(y) for x, y in zip(fields[2:], row[9:]))
            )
        require(command == f"python finite/{script}.py --n {n}" and ok, f"Wrong record for n={n}")
    print("Checked all 197 finite transcripts and the six input tables.")


def steps(group, jobs, reference):
    if group == "dirichlet":
        return ["big_d/check_dirichlet_iteration.py"]
    if group == "split":
        return [
            "big_d/check_centered_cauchy_unitary.py",
            "big_d/check_inertia_low_mass.py",
            "big_d/check_current_selection.py",
            "big_d/check_current_grades.py",
            "big_d/check_single_current.py",
            "big_d/check_taper_transfer.py",
        ]
    if group == "planar":
        return ["planar/verify_planar_schiffer.py"]
    if group == "records":
        return [
            "big_d/check_block_certificates.py --records",
            "big_d/verify_balanced_records.py",
            "big_d/verify_run_records.py",
            "big_d/check_balanced_witness.py --records",
        ]
    if group == "finite":
        mode = " --mode reference" if reference else ""
        return [
            "finite/verify_strip.py",
            "finite/check_near_column.py",
            "finite/verify_completion.py",
            "finite/verify_weighted_jacobi_bound.py",
            "finite/verify_positive_jacobi_recurrence.py",
            "finite/verify_legendre_recovery.py" + (" --reference" if reference else ""),
            "finite/verify_more_schiffer_labels.py",
            "finite/verify_two_sum_labels.py" + mode,
            "finite/verify_finite_return.py" + mode,
        ]
    if group == "sample":
        return [
            "finite/verify_strip.py",
            "finite/verify_completion.py",
            "big_d/check_dirichlet_iteration.py",
            "big_d/check_retained_inputs.py",
            "big_d/check_retained_weights.py",
            "big_d/check_retained_tail.py",
            "big_d/check_pressure_algebra.py",
            "big_d/check_moving_pressure.py log",
            "big_d/check_hilbert_fit.py",
            "finite/bessel_integer_scan.py",
            "finite/verify_finite_return.py --selftest",
            f"big_d/check_block_certificates.py --sample --workers {jobs}",
            "big_d/check_witness_center.py",
            "big_d/check_trial20.py",
            "big_d/check_balanced_witness.py --records",
            "big_d/check_geometric_plateaus_500.py",
        ]
    if group == "small":
        return [f"big_d/check_block_certificates.py --workers {jobs}"]
    if group == "witness":
        return [
            "big_d/check_witness_center.py",
            f"big_d/check_balanced_witness.py --workers {jobs}",
        ]
    if group == "balanced":
        return [
            "big_d/check_witness_center.py",
            "big_d/check_balanced_runtime.py",
            "big_d/check_geometric_plateaus_500.py",
            f"big_d/check_balanced_lattice.py 1000 60000 {jobs}",
            "big_d/check_balanced_columns.py 1000 60000",
            "big_d/check_balanced_agreement.py",
            "big_d/verify_balanced_records.py",
            "big_d/export_balanced_bands.py",
            "big_d/check_balanced_reference.py",
            f"big_d/check_balanced_witness.py --workers {jobs}",
        ]
    if group == "upper":
        return [
            s
            for s in (ROOT / "upper.txt").read_text(encoding="ascii").splitlines()
            if s.strip() and not s.startswith("#")
        ]
    raise ValueError(group)


def run_group(args):
    cmds = steps(args.group, args.workers, args.reference)
    for cmd in cmds:
        path = (ROOT / cmd.split()[0]).resolve()
        require(ROOT in path.parents and path.suffix == ".py" and path.is_file(), path)
    if args.list:
        for cmd in cmds:
            print("python -B", cmd)
        return
    if args.group == "records":
        integrity()
        coverage()
    regenerate = args.group in ("small", "witness", "upper", "balanced")
    if regenerate != bool(args.work):
        raise SystemExit(
            "Use --work NEW_DIRECTORY only for small, witness, upper or balanced."
            " Each of these four groups needs its own fresh directory."
        )
    with tempfile.TemporaryDirectory(prefix="schiffer-") as tmp:
        base = ROOT
        if args.group == "records" or regenerate:
            # The large-range checks write summaries. Never change a source record.
            base = Path(args.work).resolve() if regenerate else Path(tmp)
            if regenerate:
                require(
                    base != ROOT and ROOT not in base.parents,
                    "Choose a path outside the repository",
                )
                base.mkdir(exist_ok=False, parents=True)
                print("Writing to", base, flush=True)
            exclude = ["__pycache__"]
            if args.group == "small":
                exclude.append("verification_small")
            if args.group in ("balanced", "witness"):
                exclude.append("witnesses")
            if args.group == "balanced":
                exclude.append("verification_balanced")
            shutil.copytree(ROOT / "big_d", base / "big_d", ignore=shutil.ignore_patterns(*exclude))
            if args.group == "records":
                shutil.copytree(ROOT / "checks", base / "checks")
            if args.group in ("small", "balanced"):
                (base / "big_d" / ("verification_" + args.group)).mkdir()
        env = os.environ.copy()
        env.pop("PYTHONOPTIMIZE", None)
        if args.group in ("finite", "sample"):
            env["LLVMLITE_ENABLE_OPAQUE_POINTERS"] = "1"
        env.update(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        for i, cmd in enumerate(cmds, 1):
            argv = shlex.split(cmd)
            print(f"[{i}/{len(cmds)}] python -B {cmd}", flush=True)
            flags = ["-S"] if sys.flags.no_site else []
            call = [sys.executable, "-B", "-u", *flags, *argv]
            if regenerate:
                log = base / f"{i:02d}_{Path(argv[0]).stem}.log"
                with log.open("w", encoding="utf8") as out:
                    print("python", cmd, file=out, flush=True)
                    result = subprocess.run(
                        call, cwd=base, env=env, stdout=out, stderr=subprocess.STDOUT
                    )
                    print("Exit code", result.returncode, file=out)
                if result.returncode:
                    raise SystemExit(f"Failed. See {log}")
            else:
                subprocess.run(call, cwd=base, env=env, check=True)
    print("Completed", args.group, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "group",
        choices=[
            "integrity",
            "planar",
            "dirichlet",
            "split",
            "finite",
            "records",
            "sample",
            "small",
            "balanced",
            "witness",
            "upper",
        ],
    )
    p.add_argument("--list", action="store_true", help="show the Python commands and exit")
    p.add_argument("--reference", action="store_true", help="use Python integer scans in finite")
    p.add_argument("--workers", type=int, default=3, help="number of workers where applicable")
    p.add_argument(
        "--work",
        type=Path,
        help="new output directory outside the repository for a full recomputation",
    )
    args = p.parse_args()
    if args.workers < 1 or (args.reference and args.group != "finite"):
        p.error("Positive worker count required. --reference applies to finite only.")
    if args.group == "integrity":
        if args.list or args.work:
            p.error("The integrity check takes no --work or --list option.")
        integrity()
    else:
        run_group(args)
