# Program index

The [Schiffer calculations](#schiffer) follow the numbering of the main paper and the [Schiffer supplement](supplement/upper_supplement.pdf). The [Berenstein calculations](#berenstein) follow the numbering of the [Berenstein supplement](berenstein/berenstein_supplement.pdf). Run `python verify.py integrity` from the repository root to check the files for both theorems.

## Berenstein

The [verification guide](berenstein/code/README.md) gives the commands, dependencies and input files. Sections 37 and 38 specify which calculations enter the proof. From dimension 900 onwards, `verify_domains.py` includes the Robin estimates in the full calculation.

| Section | Program | Calculation |
| --- | --- | --- |
| 37–38 | [check_records.py](berenstein/code/check_records.py) | Match the finite tables, derivative bounds and inputs to the counts in both sections |
| 37 | [verify_range.py](berenstein/code/Berenstein/schiffer_transfer/verify_range.py) | Dimension lists and checks for all 898 dimensions from 2 through 899 |
| 3–6 | [verify.py](berenstein/code/Berenstein/verify.py), [verify_transfer.py](berenstein/code/Berenstein/schiffer_transfer/verify_transfer.py), [pair.py](berenstein/code/Berenstein/schiffer_transfer/pair.py) | Planar example, single harmonic and exceptional degrees |
| 7–12 | [middle.py](berenstein/code/Berenstein/schiffer_transfer/middle.py) | Simultaneous correction in dimensions 180–899 |
| 38 | [verify_domains.py](berenstein/code/Berenstein/verify_domains.py) | Finite and uniform calculations from dimension 900 onwards |
| 13–15 | [trials.py](berenstein/code/Berenstein/bridge/trials.py), [range_verify.py](berenstein/code/Berenstein/balanced/range_verify.py), [extend.py](berenstein/code/Berenstein/bridge/extend.py) | Polynomial trials, derivative estimates and the extension to 900–999 |
| 16–30 | [Uniform calculation](berenstein/code/Berenstein/verify_domains.py), option `--part uniform` | Polynomial expansion, choice of split, angular estimates and inverse |
| 31–36 | [short.py](berenstein/code/Berenstein/schiffer_transfer/robin/short.py), [gap.py](berenstein/code/Berenstein/schiffer_transfer/robin/gap.py), [checks.py](berenstein/code/Berenstein/schiffer_transfer/robin/checks.py) | Order-44 polynomial, weights, finite estimates and Robin spectral gap |

## Schiffer

Section numbers refer to the paper. A letter followed by a number, such as C4, refers to the [Schiffer supplement](supplement/upper_supplement.pdf). Appendices B and C of the paper give the arithmetic assumptions and error estimates. The [guide](README.md) gives commands for reproducing each calculation and describes the input tables. The group column for the Schiffer calculations identifies the programs called directly by `verify.py`. Imported modules run through their callers. Auxiliary comparisons can be run separately from the repository root.

The coefficient table in Section 12.2 is fixed dyadic input. The witness command recalculates the polynomial and proves the required inequalities separately in each dimension.

### Driver

| File | Group or use | Location or role |
| --- | --- | --- |
| [`verify.py`](verify.py) | Entry point | Reproduction commands and file checks (Appendix B). |

### The planar domain

| File | Group or use | Location or role |
| --- | --- | --- |
| [`check_disk_409.py`](planar/check_disk_409.py) | Imported | Section 2, Lemma 2.1. Integer intervals for the disk data. |
| [`strip_bounds.py`](planar/strip_bounds.py) | Imported | Section 2. Common forcing estimate used through dimension 199. |
| [`verify_planar_schiffer.py`](planar/verify_planar_schiffer.py) | planar | Section 2. Strip, moment and curvature bounds. |

### Dimensions 3 through 199

| File | Group or use | Location or role |
| --- | --- | --- |
| [`bessel_integer_scan.py`](finite/bessel_integer_scan.py) | sample | Section 5. Integer recurrences and range tests. |
| [`check_near_column.py`](finite/check_near_column.py) | finite | Section 5 and Appendix A.4. Localization and cubic integral in the proof of (M6). |
| [`check_sharp_complement.py`](finite/check_sharp_complement.py) | Imported | Section 5. Weighted bound for the primary angular multiplier. |
| [`check_sharp_scalar.py`](finite/check_sharp_scalar.py) | Imported | Section 5. Primary coefficient and scalar bounds. |
| [`radius.py`](finite/radius.py) | Imported | Section 5. Radial enclosures. |
| [`separated_reciprocals.py`](finite/separated_reciprocals.py) | Imported | Section 5. Separate the largest reciprocals in each integer window. |
| [`verify_completion.py`](finite/verify_completion.py) | finite, sample | Sections 3 through 5. Primary data, height, endpoint signs and the low correction. |
| [`verify_finite_return.py`](finite/verify_finite_return.py) | finite, sample | Section 5. Dimensions 147 through 199. |
| [`verify_legendre_recovery.py`](finite/verify_legendre_recovery.py) | finite | Sections 3 and 5. Dimension three. |
| [`verify_more_schiffer_labels.py`](finite/verify_more_schiffer_labels.py) | finite | Sections 3 and 5. Dimensions 4 through 45. |
| [`verify_positive_jacobi_recurrence.py`](finite/verify_positive_jacobi_recurrence.py) | finite | Appendix A. Jacobi identities. |
| [`verify_strip.py`](finite/verify_strip.py) | finite, sample | Section 4. Spherical strip and high trace. |
| [`verify_two_sum_labels.py`](finite/verify_two_sum_labels.py) | finite | Sections 3 and 5. Dimensions 46 through 146. |
| [`verify_weighted_jacobi_bound.py`](finite/verify_weighted_jacobi_bound.py) | finite | Appendix A. Weighted Jacobi product bound. |

### Dimensions 200 and above

| File | Group or use | Location or role |
| --- | --- | --- |
| [`block_endpoint.py`](big_d/block_endpoint.py) | Imported | Section 11. Endpoint-coordinate fits. |
| [`block_monomial.py`](big_d/block_monomial.py) | Imported | Section 11. Monomial fits and common acceptance tests. |
| [`check_angular_paths_30000.py`](big_d/check_angular_paths_30000.py) | upper | Supplement D4. Truncation of angular paths and restoration of the signed terms. |
| [`check_balanced_agreement.py`](big_d/check_balanced_agreement.py) | balanced | Section 13.6 and Appendix C.5. Exact threshold comparisons and replay of the supplementary column tests. |
| [`check_balanced_columns.py`](big_d/check_balanced_columns.py) | balanced | Section 13.6 and Appendix C.5. Local right inverses at the prescribed radii and splits. |
| [`check_balanced_lattice.py`](big_d/check_balanced_lattice.py) | balanced | Sections 13.4–13.6 and Appendix C. Inertia estimates for both weighted inverse bounds. |
| [`check_balanced_reference.py`](big_d/check_balanced_reference.py) | balanced | Section 13. Independent comparison with Arb in dimensions 1,000 and 1,023. |
| [`check_balanced_runtime.py`](big_d/check_balanced_runtime.py) | balanced | Appendix C. Machine arithmetic and compiler settings. |
| [`check_balanced_witness.py`](big_d/check_balanced_witness.py) | records, sample, witness, balanced | Sections 13.2–13.3 and Appendix C.1–C.2. Refined radial zeros and 59,000 polynomial witnesses. |
| [`check_block_certificates.py`](big_d/check_block_certificates.py) | records, sample, small | Section 11. All 800 finite fits and the common cutoff test. |
| [`check_centered_cauchy_unitary.py`](big_d/check_centered_cauchy_unitary.py) | split, upper | Supplement B1 and B2. Column estimates in the centred Jacobi basis. |
| [`check_current_grades.py`](big_d/check_current_grades.py) | split, upper | Supplement A4, B5 and B6. Degree-20 trial, derivatives and commutators. |
| [`check_current_selection.py`](big_d/check_current_selection.py) | split, upper | Supplement B2 to B4 and B8. Inertia count, mass and localization. |
| [`check_dirichlet_iteration.py`](big_d/check_dirichlet_iteration.py) | dirichlet, sample | Sections 7–10 and 14.5. Flux, traces, common cutoff and iteration. |
| [`check_geometric_plateaus_500.py`](big_d/check_geometric_plateaus_500.py) | sample, balanced | Section 13. Geometric plateau inequalities for p ≥ 500. |
| [`check_grades_30000.py`](big_d/check_grades_30000.py) | upper | Supplement D5. Graded estimates for both directions of the transport remainder. |
| [`check_hilbert_fit.py`](big_d/check_hilbert_fit.py) | sample, upper | Section 14.3 and Supplement E1 through E3 and F4. Weighted Hilbert inverse and final contraction. |
| [`check_inertia_low_mass.py`](big_d/check_inertia_low_mass.py) | split, upper | Supplement B3. Low angular mass. |
| [`check_moving_pressure.py`](big_d/check_moving_pressure.py) | sample, upper | Supplement D6 through D8. Two radii, directed pressure bounds and logarithmic norms. |
| [`check_pressure_algebra.py`](big_d/check_pressure_algebra.py) | sample, upper | Supplement D6 and D7. Exact pressure coefficients and matrix identities. |
| [`check_retained_inputs.py`](big_d/check_retained_inputs.py) | sample, upper | Supplement C1, C3 and C4. Comparison constants, radial and cell bounds. |
| [`check_retained_reference.py`](big_d/check_retained_reference.py) | Auxiliary | Optional direct Arb cross-check of Supplement C4 at four labels, including both maxima. |
| [`check_retained_scan.py`](big_d/check_retained_scan.py) | upper | Supplement C4. Integer loss sums for n from 60000 through 1399999. |
| [`check_retained_tail.py`](big_d/check_retained_tail.py) | sample, upper | Supplement C5. Sine projection and multiplicity for n at least 1400000. |
| [`check_retained_weights.py`](big_d/check_retained_weights.py) | sample, upper | Supplement C2. One loss budget and lower bounds for the weights. |
| [`check_short_fit20.py`](big_d/check_short_fit20.py) | upper | Section 14.4 and Supplement F. The first 160 equations and high rows. |
| [`check_single_current.py`](big_d/check_single_current.py) | split, upper | Supplement B7. Wronskian cancellation and signed speed. |
| [`check_taper_transfer.py`](big_d/check_taper_transfer.py) | split, upper | Supplement B9. Gradual cutoff and comparison with the finite moment derivative. |
| [`check_trial20.py`](big_d/check_trial20.py) | sample, upper | Sections 12.3 and 14.1 and Supplement A3. Polynomial construction and shape estimates. |
| [`check_trial_jets.py`](big_d/check_trial_jets.py) | upper | Supplement A3 and F3. Transformed coefficients through order 17. |
| [`check_uniform_angular_inertia.py`](big_d/check_uniform_angular_inertia.py) | Imported | Supplement B2. Integer routines used by check_current_selection. |
| [`check_witness_center.py`](big_d/check_witness_center.py) | sample, witness, balanced | Sections 12 and 13. Dyadic centre, shape and band truncation. |
| [`export_balanced_bands.py`](big_d/export_balanced_bands.py) | balanced | Section 13. Reference comparisons in dimensions 1,000 and 1,023. |
| [`trial_core.py`](big_d/trial_core.py) | Imported | Supplement A2 and A3. Rational transfer and exact correction through order five. |
| [`verify_balanced_records.py`](big_d/verify_balanced_records.py) | records, balanced | Section 13. Count and check both sets of decisions. |
| [`verify_run_records.py`](big_d/verify_run_records.py) | records | Sections 13 and 14. Radial agreement, phase batches, transport and pressure records. |
