# Strictly convex counterexamples to the Schiffer and Berenstein conjectures in every dimension

Matthew J. Colbrook and George Stepaniants

The supplements and verification programs accompany the two theorems of the paper.

| Result | Supplement | Source | Verification |
| --- | --- | --- | --- |
| Theorem 1.1 · Schiffer and Pompeiu | [Uniform estimates for the Schiffer problem in large dimensions](supplement/upper_supplement.pdf) | [LaTeX](supplement/upper_supplement.tex) | [Schiffer calculations](#schiffer-calculations) |
| Theorem 1.2 · Berenstein | [Berenstein’s conjecture in every dimension](berenstein/berenstein_supplement.pdf) | [LaTeX](berenstein/berenstein_supplement.tex) | [Berenstein calculations](berenstein/code/README.md) |

The [program index](INDEX.md) relates each calculation to its place in the proof. To check the files against [SHA256SUMS](SHA256SUMS) and compare the Berenstein tables with their inputs, run the following commands from the repository root. Both use only the Python standard library.

```sh
python verify.py integrity
python berenstein/code/check_records.py
```

The [Berenstein guide](berenstein/code/README.md) gives the commands to reproduce the calculations for Theorem 1.2.

## Schiffer calculations

The remaining commands on this page concern Theorem 1.1. Section numbers refer to the paper and labels such as C4 and F4 to the Schiffer supplement.

### First checks

The planar example and the estimates for the Dirichlet problem require only the Python standard library. Run these commands from the repository root with assertions enabled.

```sh
python verify.py planar
python verify.py dirichlet
```

The first command checks the disk data for angular frequency 409, the strip estimates, the two signs at amplitudes 0.006911 and 0.006922, and strict convexity. The second checks the common estimates in Sections 7–10 for dimensions at least 200.

For the remaining calculations, use a fresh environment with 64-bit CPython 3.10.12 on x86-64. The [requirements](requirements.txt) give the package versions.

```sh
python -m pip install -r requirements.txt
python verify.py records
python verify.py sample
```

- **`records`** compares the files with [SHA256SUMS](SHA256SUMS), checks dimension coverage and reads the stored decisions. It uses a temporary copy for scripts that write summaries. The digests refer to the exact file bytes, including line endings.
- **`sample`** recomputes selected estimates. These include all 197 primary propagations for dimensions 3–199, comparisons of the compiled integer scans with Python, 18 block fits with 64 extra bits of precision, and the weight, pressure and inverse estimates listed by `python verify.py sample --list`.

Checking records establishes their consistency. Reproducing the numerical inequalities requires the calculations below. Both depend on the analytic estimates and arithmetic assumptions in the paper.

## Schiffer calculations by dimension

For a full calculation, run the planar and Dirichlet checks above and the four commands in this table. Paths following `--work` must be new directories outside the repository. Each command with `--work` creates a working copy and writes a log for each program it runs there.

| Dimension | Command | Calculation |
| --- | --- | --- |
| 3–199 | `python verify.py finite` | Full integer scans, finite moment bounds, Jacobi products and completion |
| 200–999 | `python verify.py small --workers 3 --work ../block-run` | All 800 fits, both inverse tests and the common cutoff |
| 1,000–59,999 | `python verify.py balanced --workers 3 --work ../balanced-run` | Inertia, inverse columns, radial agreement, interval comparisons and polynomial witnesses |
| 60,000 and above | `python verify.py upper --work ../uniform-run` | The 18 programs in [upper.txt](upper.txt), including the phase scan and the uniform tail estimate |

To repeat Part B alone, run `python verify.py split`. The long runs can require substantial time and memory. The `--workers` option sets the pool size for the parallel portions of `small`, `balanced` and `witness`. Use `--list` with any group to see the individual commands. Any failed assertion, exception or nonzero exit status leaves that calculation incomplete.

### Finite scans

The input for dimension three is in [the Legendre verifier](finite/verify_legendre_recovery.py). The six CSV tables in [finite](finite/) cover the next 196 dimensions. The table [finite_recovery_labels.csv](finite/finite_recovery_labels.csv) covers 4–45. For 46–146 the four tables are [axial_return.csv](finite/axial_return.csv), [balanced_return.csv](finite/balanced_return.csv), [balanced_quarter_return.csv](finite/balanced_quarter_return.csv) and [odd_block_return.csv](finite/odd_block_return.csv).

For dimensions 147–199, the first nine columns of [finite_return_147_199.csv](finite/finite_return_147_199.csv) specify the parameters of Section 5.

| Columns | Meaning |
| --- | --- |
| `n`, `N`, `k` | Dimension, harmonic degree and integer determining the radial bracket |
| `q`, `m` | Upper bound on the maximum sum of reciprocals when `m = 0`. For `m > 0`, the calculation treats `m` exceptional rows separately and `q = 0` is a flag. |
| `cut`, `diagonal_cut` | Cutoff multipliers $c$ and $c'$ for the complementary and diagonal estimates. The second is zero when `m = 0`. |
| `radius`, `wcap` | Half-length $r$ of the interval about 2 and the a priori bound on $\|v\|_{1/2}$ |

The six columns ending in `_e8` give upper bounds in units of $10^{-8}$. In order they bound the power parameter, the two contraction constants, the ordinary complementary radius, the scalar error and the height. The interval comparisons precede rounding.

The [finite scan transcript](checks/finite.log) gives the source and input digests and the command and result for each dimension. For example, the following commands check individual cases in a POSIX shell.

```sh
export LLVMLITE_ENABLE_OPAQUE_POINTERS=1
python finite/verify_more_schiffer_labels.py --n 4
python finite/verify_two_sum_labels.py --n 80
python finite/verify_finite_return.py --n 197
unset LLVMLITE_ENABLE_OPAQUE_POINTERS
```

Use `python verify.py finite --reference` to replace the accelerated loops by Python integer arithmetic. This is considerably slower. With llvmlite 0.44, the accelerated scans use opaque pointers. The driver sets `LLVMLITE_ENABLE_OPAQUE_POINTERS=1` for `finite` and `sample`. Set this variable before calling a finite scan directly. Section 5 gives the compiler and integer range assumptions.

### Block fits and polynomial witnesses

[The input table](big_d/block_parameters.csv) specifies the integer parameters for the fits in Section 11.

| Columns | Meaning |
| --- | --- |
| `n`, `endpoint` | Dimension and coordinate choice (0 for monomials, 1 for endpoint-normalised Jacobi polynomials) |
| `J`, `level` | $J=\lceil\lambda n/2\rceil$ and $10\lambda$ |
| `bi`, `gi` | $100B$ and $100g$ |
| `K`, `L`, `q`, `m` | Polynomial and Taylor truncation parameters |
| `mi` | The weights change at $t=\lceil \text{mi}\,n/2000\rceil$. |
| `bits` | Precision in bits |

Of the 800 fits, 739 use monomial coordinates and 61 use endpoint coordinates. The [records](big_d/verification_small/transfer.jsonl) contain the input digests and one row per dimension. The [summary](checks/block_fits.log) reports the maximum cutoff ratio. The interval tests precede rounding for display. Parallel runs can write the rows in different orders.

Section 12.2 defines the reference polynomial by a [fixed dyadic coefficient table](big_d/balanced_coefficients.npy). Section 13 gives the inverse bounds and Appendix C gives the rounding error estimates. For an independent comparison in dimensions 1,000 and 1,023, we propagate columns in the endpoint basis at fixed truncation. The [inverse records](big_d/verification_balanced/complete.txt) cover 117,782 tests by inertia and 218 by inverse columns. The radial agreement checks compare binary64 values exactly. The command `python verify.py balanced --workers 3 --work ../balanced-run` generates and compares both sets of values on the same installation.

To repeat just the polynomial verification using those radial inputs, run

```sh
python verify.py witness --workers 3 --work ../witness-run
```

The [witness file](big_d/witnesses/witnesses.npz) contains a row for each dimension. The five columns give the dimension, ordinary cutoff, pressure cutoff, displacement bound multiplied by 10²⁰ and residual bound multiplied by 10²⁸. Both bounds are rounded upwards after the interval comparisons.

For a distributed replay use a new shared directory. Run the preparation once, the middle command in each array task numbered 0 through 235, and the collection after all 236 tasks succeed. Each task covers 250 dimensions.

```sh
python big_d/check_balanced_witness.py --folder ../parts --prepare
python big_d/check_balanced_witness.py --folder ../parts --batch "$SLURM_ARRAY_TASK_ID"
python big_d/check_balanced_witness.py --folder ../parts --collect
```

### Uniform estimates

In filenames the suffix `30000` refers to the lower bound on $p$. The parameter is the half-dimension `p = n/2`. Part C4 covers 1,340,000 dimensions from 60,000 through 1,399,999. The [scan transcript](checks/retained_scan.log) records 134 batches. The largest upper bound for the total loss divided by p was 0.009581 at dimension 66,800. Part C5 covers dimensions 1,400,000 and above by a finite sum over path eigenvalues.

These commands reproduce the first phase batch, an independent comparison at four labels, the tail sum, and the first transport batch.

```sh
python big_d/check_retained_scan.py --workers 1 --start 60000 --stop 70000
python big_d/check_retained_reference.py
python big_d/check_retained_tail.py
python big_d/check_grades_30000.py 0 10
```

The upper endpoints of the batch intervals are excluded. The [transport](checks/grades_30000.log) and [angular path](checks/angular_paths_30000.log) calculations cover both directions on 952 active bins. The [pressure calculation](checks/moving_pressure_30000.log) tests 9,694 boxes. The [logarithmic norm bound](checks/moving_pressure_log.log) is checked separately.

## Arithmetic for the Schiffer calculations

The proofs use integers and rational numbers, Arb enclosures through python-flint, and the binary64 estimates specified in Appendix C of the paper and Section C4 of the Schiffer supplement. Use round-to-nearest and gradual underflow. Preserve the stated order of operations and disable fast math, reassociation and fused multiply-add contraction. Leave Python optimisation off. The runtime probes check the arithmetic assumptions on test cases. The compiler and the arithmetic libraries are part of the computational basis of the proof.

The runs used x86-64 Linux, CPython 3.10.12, python-flint 0.9.0, NumPy 2.2.6, Numba 0.61.2 and llvmlite 0.44.0. The polynomial identities use SymPy 1.9 with mpmath 1.2.1.

## Rebuilding the Schiffer supplement

The [supplement source](supplement/upper_supplement.tex) is self-contained. To rebuild it without changing the distributed PDF, copy the TeX file to an empty directory and run `pdflatex -halt-on-error upper_supplement.tex` three times there.

## Citation and licences

If you use the programs or data, please cite the following paper.

> Matthew J. Colbrook and George Stepaniants, *Strictly convex counterexamples to the Schiffer and Berenstein conjectures in every dimension* (2026). [Citation metadata](CITATION.cff)

The verification programs are available under the [MIT licence](LICENSE). The numerical data, certificates and logs are available under the [Creative Commons Attribution 4.0 International licence](LICENSE-DATA).

Matthew J. Colbrook and George Stepaniants retain copyright in both mathematical supplements. Neither licence applies to the supplements or their LaTeX sources.
