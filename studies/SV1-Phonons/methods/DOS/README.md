# SV1-DOS for matbench_phonons

**Retrospective evaluation.** Our upstream checkpoint was selected on separate materials with a peak metric whose settings had been informed by earlier work on public reference spectra. The [selection audit](BACKBONE.md#checkpoint-selection-and-retrospective-risk) covers all 55 candidates. This historical limitation applies even to methods with no DOS calculation downstream. No reported model or prediction was changed in this review.

This is a zero-downstream-fit experiment. A single, frozen external model predicts forces from each input geometry. Brillouin-zone integration turns those forces into a last phonon DOS peak. The same predictor applies to all five test sets. No Matbench labels, training structures or per-fold parameters are needed to make a prediction.

## Reproduction

Install the checkout specified in requirements.txt and the pinned dependencies in a Python 3.13 environment. Use a new output directory. Matminer needs access to the official task data.

```sh
python -m pip install -r requirements.txt
python audit.py
python reproduce.py --out replay
python audit.py replay/results.json.gz
```

The middle command rebuilds every submitted prediction from the structure inputs and the supplied numeric checkpoint. It can run with the submitted results file moved aside. The audit command separately verifies file hashes, the external training and development rosters and the official splits. With a replay, it reports the discrepancies from the submitted values.

## Prediction

1. Generate symmetry-reduced, paired displacements of 0.002 Å. Use SV1 in double precision to compute the forces. Reconstruct the symmetric Hessian and project out translations. This is short-range harmonic response without a separate non-analytical polar correction.
2. Use a uniform 31 × 31 × 31 Γ-centered mesh. Only time reversal is used to reduce the mesh. Γ counts once and the 14,895 pairs each count twice. Diagonalize the Hermitian mass-scaled dynamical matrix at each point. Negative eigenvalues are represented by signed frequencies.
3. Deposit the weight of each frequency linearly into the two adjacent 0.01 THz bins. Convolve with a Gaussian of standard deviation 0.1 THz truncated at ten standard deviations. Return the last local maximum at a strictly positive frequency. There is no fitted threshold, intensity cutoff, label adjustment or averaging with another predictor. Return zero if there is no such peak. Convert THz to inverse centimeters with the constant in response.py.
4. Store predictions for all 1,265 crystals before recording any scores. The benchmark API is used for the test inputs with include_target=False and for the official record calls. No cross-sample fit, hyperparameter search or seed selection occurs.

## Scope and prior development

The [Phonopy example](https://phonopy.github.io/phonopy/examples.html) illustrates a 31³ mesh. A [published Mg₂Si calculation](https://pure.mpg.de/rest/items/item_2403333_3/component/file_2574179/content#page=36) illustrates Gaussian smearing of 0.1 THz. Our combination, choice of standard deviation and bin width of one tenth of that deviation are numerical conventions fixed before running this evaluation. They are not official target-generation parameters. A coarse mesh or weak high-frequency extremum can change the last peak. Results can also depend on floating-point and symmetry-library behavior. Symmetry warnings were left enabled in the reference run.

This is retrospective work. We previously examined reference spectra and error cases from this public task when studying DOS reconstruction. Those earlier runs used a density depending on cell size and a width and pitch estimated from reference data. This submission discards those settings, past predictions and target spectra. The predictor was specified in advance of the new run, without a sweep on this benchmark. The team has seen the benchmark and does not claim a new, independent blind test. The label-free designation refers specifically to downstream inference and fitting. The upstream model used supervised energy, force and response data. See [BACKBONE.md](BACKBONE.md) for the training lineage, exclusion checks and limitations. No training of the external backbone is needed for this submission.

The grid, width and peak detector were fixed before the first run. The initial implementation used primitive point-group reduction. After its result was already known, a label-free consistency test showed that the predicted finite-supercell response did not always support that reduction. We replaced it uniformly with time reversal, fixed the change before scoring again, and retained the corrected version regardless of the direction of the change. See [GRID_CHECK.md](GRID_CHECK.md).

The submitted replay ran on one CPU thread. The original external training took about 4.38 aggregate device hours across the four stages. No downstream training is required. Optional CUDA inference may change near-tied extrema.
