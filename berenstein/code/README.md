# Verification of the Berenstein construction

Section numbers refer to the [Berenstein supplement](../berenstein_supplement.pdf). Each command block starts in `berenstein/code/`.

## Checking the supplied results

Both commands use the Python standard library.

```sh
python -B check_files.py
python -B check_records.py
```

The first compares the files with [SHA256SUMS.txt](SHA256SUMS.txt). The second matches the tables for dimensions 2–899 to the prescribed inputs, checks the derivative bounds for dimensions 900–59,999 and recovers the counts in Section 38. The numerical calculations themselves can be repeated as follows.

## Reproducing the inequalities

The calculations used 64-bit CPython 3.10.12 on x86-64 Linux. Use a fresh environment with assertions enabled and install the [listed packages](Berenstein/requirements.txt).

```sh
python -m pip install -r Berenstein/requirements.txt
```

### Dimensions 2–899

```sh
cd Berenstein/schiffer_transfer
python -B verify_range.py --verify --jobs 4
```

The five [input lists](Berenstein/schiffer_transfer/verify_range.py) and the planar example partition these 898 dimensions as in Section 37. The 720 [balanced polynomials](Berenstein/schiffer_transfer/balanced_data/) enter only for dimensions 180–899. Omitting `--verify` checks the partition and the presence of the input files. The [summary](Berenstein/schiffer_transfer/verification.txt) gives the largest values in the supplied tables.

To produce and compare a separate set of tables, use

```sh
cd Berenstein/schiffer_transfer
python -B verify_range.py --verify --jobs 4 --logs ../../../../../berenstein-tables
python -B replay_report.py --logs ../../../../../berenstein-tables
```

### Dimensions 900 and above

```sh
cd Berenstein
python -B verify_domains.py -j 2
```

This runs all four parts of Section 38, including the Robin estimates. The driver uses a temporary directory for the arrays and certificates. To retain these files, add `--work` followed by a new directory outside the verification tree. To list the individual commands, add `--list`.

| Option | Dimensions | Calculation |
| --- | --- | --- |
| `--part lower` | 900–999 | [Dyadic polynomials](Berenstein/bridge/extra.jsonl) and [derivative bounds](Berenstein/evidence/lower.log) |
| `--part finite` | 1,000–59,999 | [Polynomial bounds](Berenstein/evidence/trials.log) and [derivative tests](Berenstein/evidence/derivatives.log) in 59 blocks |
| `--part uniform` | 60,000 and above | [Order-76 expansion, choice of the split and inverse estimates](Berenstein/evidence/uniform.log) |
| `--part robin` | 900 and above | [Order-44 polynomial](Berenstein/schiffer_transfer/robin/short.log), [spectral gap](Berenstein/schiffer_transfer/robin/gap.log) and [bounds on the fitted graph](Berenstein/schiffer_transfer/robin/checks.log) |

### The 59 finite blocks

A block starting at $a$ contains the dimensions $a$ through $a+999$. Its [input](Berenstein/bridge/data/) consists of dyadic coefficients. Its [certificate](Berenstein/balanced/certificates/) includes digests of the input and of the four files used to assemble and test the bands. For example, to recompute the block starting at 3,000, run

```sh
cd Berenstein
python -B verify_domains.py --part finite --start 3000 --end 4000
```

The options `--part trials` and `--part gaps` separate the polynomial and derivative calculations. Use the same arithmetic environment for both. The tests assume round-to-nearest arithmetic, gradual underflow and the order of operations specified in Section 14.

In each certificate, the entries of `certificates` are $n$, the test index, the truncation orders $m,q$ and the two lower bounds divided by $\tau$. Indices 0 and 1 denote triangular solves on the two bands and index 2 denotes inertia. The entries of `additional` have their two bounds in [additional.csv](Berenstein/evidence/additional.csv). Reversed inertia covers 39 dimensions and a direct product covers the other 98. The [summary](Berenstein/evidence/summary.json) gives the counts and minima.

To check the stored block certificates and recompute all 137 additional bounds, run

```sh
cd Berenstein
python -B verify_domains.py --part records
```
