# SV1-Kernel on matbench_phonons

**Retrospective evaluation.** Our upstream checkpoint was selected on separate materials with a peak metric whose settings had been informed by earlier work on public reference spectra. The [selection audit](BACKBONE.md#checkpoint-selection-and-retrospective-risk) covers all 55 candidates. This historical limitation applies even to methods with no DOS calculation downstream. No reported model or prediction was changed in this review.

This research control asks how much a conventional supervised readout can extract from frozen response descriptors. It uses only scalar peak labels downstream. It is deliberately kept as a comparator in the series regardless of its score.

## Reproduction

Use Python 3.13 in a fresh environment. After reconstructing this directory, run the following commands with fresh output paths.

```sh
python -m pip install -r requirements.txt
python audit.py
python reproduce.py --out replay
python audit.py replay/results.json.gz
python reproduce.py --fit --device cuda --out refit
python audit.py refit/results.json.gz
```

The default replay uses the supplied numeric kernel models and external SV1 checkpoint. It recomputes every test descriptor from structure and does not read the submitted results. The audit script separately checks the original and reproduced predictions. The optional last two commands regenerate the training features for each split and repeat kernel training. CUDA accelerates SV1 feature extraction. The kernel solve uses SciPy on the CPU. Omitting the device flag permits CPU-only refitting.

## What the regression sees

- For every atom, the frozen network and the predicted mass-weighted on-site 3 × 3 block provide 516 site features. Compute their means and standard deviations over atoms, keeping those two 516-dimensional blocks separate.
- Compute nine physical features. Two each are the mean and standard deviation of log atomic mass and log local on-site frequency. Four are log power means of absolute predicted frequencies over all modes with irreducible-point weights, for orders 1 through 4. The last is the log RMS on-site frequency. This RMS also sets the reference for learning the target log ratio.
- The power means use a fixed 31³ Γ-centered mesh. This method never calls the DOS peak detector. It has no predicted band maximum, last peak, quantile, target-specific lookup or historically screened feature list. The strongest eigenfrequency of a local on-site block is a site scale, separate from a crystal's full-spectrum band edge.
- For each inner or final training split, learn mean and standard deviation solely on its training rows. Floor the standard deviation at 10⁻⁵, clip standardized values to ±6 and store float32 support vectors. Average three Gaussian kernels with squared distances divided by twice the block dimension. Fit ridge regression with the training mean of log target ratio as the offset. Weights, support vectors and statistics are contained in the snapshots.

Three deterministic internal splits hold out chemical systems. The penalty is chosen from 0.001, 0.01, 0.1 and 1 by the average per-material validation MAE. Refit using only the 1,012 training rows of the current outer fold. No per-fold fit, statistic or prediction is transferred. Seed 17 and fit receipts are included. Each final model sees the 253 held-out structures independently. All predictions are saved before the official record calls.

## Limits

Only time reversal is used to reduce the 31³ mesh. See [GRID_CHECK.md](GRID_CHECK.md) for the numerical correction made to the series before fitting this method.

The team previously examined public benchmark labels, spectra, error cases and proxy features in unrelated variants. This is retrospective. The inputs above were fixed before the new kernel run without reusing the screened proxy set, old weights or older feature masks. The mesh follows an independent [Phonopy example](https://phonopy.github.io/phonopy/examples.html). See [BACKBONE.md](BACKBONE.md) for the external checkpoint and data exclusions.

The original fits used precomputed structure-only descriptors on a single A100 job per split, with the ridge solve on its associated CPU. The original environment and inner selection evidence are recorded in training_evidence.json. The reported replay uses a single CPU thread. Numerical differences in the response graph or eigenvalues may change predictions. This regression is a structure-to-scalar readout and does not produce a corrected microscopic dynamical matrix.
