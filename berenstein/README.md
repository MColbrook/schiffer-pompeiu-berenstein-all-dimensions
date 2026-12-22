# Berenstein’s conjecture in every dimension

[Supplement (PDF)](berenstein_supplement.pdf) · [LaTeX source](berenstein_supplement.tex) · [Verification programs and data](code/) · [Program index](../INDEX.md#berenstein)

Matthew J. Colbrook and George Stepaniants

This supplement gives the proof of Theorem 1.2 of *Strictly convex counterexamples to the Schiffer and Berenstein conjectures in every dimension*. In each dimension the domain admits a sign-changing Dirichlet eigenfunction with constant normal derivative.

| Dimensions | Construction | Sections of the supplement |
| --- | --- | --- |
| 2–179 | A single distinguished harmonic, with separate estimates for exceptional degrees | 1–6 |
| 180–899 | Simultaneous correction of the field and the boundary | 7–12 |
| 900–59,999 | Polynomial trials and bounds for the derivative | 13–15 |
| 60,000 and above | Polynomial expansion, choice of block dimensions and inverse estimates | 16–30 |
| 900 and above | Regular Helmholtz field, Robin spectral gap and correction of the boundary | 31–36 |

Sections 37 and 38 describe the finite calculations. The [verification guide](code/README.md) gives the commands and links to the corresponding data. To check the files and the dimension lists from this directory, use

```sh
python -B code/check_files.py
python -B code/Berenstein/schiffer_transfer/verify_range.py
```

These checks use only the Python standard library. They compare file digests and check coverage through dimension 899. The numerical calculations are separate.

The LaTeX source is self-contained. To rebuild the supplement, copy the source to an empty directory and run `pdflatex -halt-on-error berenstein_supplement.tex` three times there.
