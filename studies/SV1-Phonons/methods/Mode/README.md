# SV1-Mode on matbench_phonons

**Retrospective evaluation.** Our upstream checkpoint was selected on separate materials with a peak metric whose settings had been informed by earlier work on public reference spectra. The [selection audit](BACKBONE.md#checkpoint-selection-and-retrospective-risk) covers all 55 candidates. This historical limitation applies even to methods with no DOS calculation downstream. No reported model or prediction was changed in this review.

Can a single scalar label guide a physically constrained change to the predicted vibrations? This experiment learns one site-wise stiffness coefficient from each local environment. It then recomputes the phonon density of states and its last positive local maximum. Every inference starts with a crystal structure.

## Reproducibility

Use Python 3.13 and the replay environment in requirements.txt. Run inside the stand-alone folder. Each output path must be new. The default command recomputes predictions from the included numeric snapshots and the official crystal structures. The submitted results can be moved aside for this step. The two audit commands verify and compare the distributed record.

```sh
python -m pip install -r requirements.txt
python audit.py
python reproduce.py --out replay
python audit.py replay/results.json.gz
python reproduce.py --fit --device cuda --out refit
python audit.py refit/results.json.gz
```

The optional last two commands repeat feature generation and training. CPU refitting is possible by omitting the device argument. Refitting repeats computation inside each outer split and is slower than replay. Original training ran on a single A100, with Python 3.11, PyTorch 2.8.0 and NumPy 1.26.4. The training evidence file provides recorded package versions, timing, split fingerprints, candidate losses and selected epochs. Inference for the reported scores uses one CPU thread. Differences in arithmetic, libraries and tied extrema can alter the last peak.

## From geometry to a corrected spectrum

1. The external SV1 network generates local atomic features and a symmetric, translation-free force-constant matrix. Mass weighting and Fourier transformation yield a Hermitian matrix D(q) for each reciprocal-space point.
2. Each atom has 516 input features. The site head sees its normalized features and the crystal mean. Two SiLU layers of widths 96 and 48 predict a scalar bounded in magnitude by 0.75. The diagonal matrix R repeats the scalar on the atom's three Cartesian axes.
3. Let L be the maximum absolute eigenvalue across the grid of the current **predicted** crystal. Use D′ = D + D R D / L. The scale only normalizes the update. It is not a learned input feature or a training reference. If Dv vanishes then D′v vanishes. The correction retains Hermiticity. Because the norm of R D / L is below one, it introduces no additional exact zero modes in exact arithmetic.
4. Recompute the eigenvalues of each corrected matrix. Use a fixed 31³ Γ-centered mesh with only time-reversal pairing, signed frequencies, 0.01 THz linear binning and Gaussian standard deviation 0.1 THz. Read the highest-frequency local maximum at a positive frequency. The readout has no learned threshold. See [GRID_CHECK.md](GRID_CHECK.md) for the correction made before fitting this method.

## Training and approximation

The only task supervision consists of 1,012 peak labels per outer training fold. At each site we use frozen mode participation near the **predicted** peak to approximate its change during training. The weights combine reciprocal-space multiplicity, a Gaussian around the predicted peak within five standard deviations, eigenvalue divided by L, and squared eigenvector amplitudes at the site. The proxy peak is the frozen peak times the square root of one plus the inner product of the participation weights and site coefficients. It is used only to train the head and choose an epoch. Full matrix updates and exact rediagonalization on the grid produce every test prediction.

Three inner folds hold out complete chemical systems. Each inner fit learns its feature scaling on its own training atoms. Mean absolute error of the training approximation on held-out inner rows selects 10, 25, 50 or 100 epochs. The final head and normalizer are newly fitted on all 1,012 training materials. The seed is 17. Training uses AdamW at 0.001 with weight decay 0.01, batch size 32, smooth L1 loss and gradient norm clipping at 5. No DDB, additional physical labels, earlier fitted heads or cross-fold predictions are used.

## Interpretation and prior development

This is a retrospective study of a public benchmark. Previous work inspected reference spectra, peak conventions and errors. All earlier readout settings and downstream weights were excluded here. The common readout was fixed before the new runs. [Phonopy](https://phonopy.github.io/phonopy/examples.html) illustrates a 31³ mesh and a [Mg₂Si study](https://pure.mpg.de/rest/items/item_2403333_3/component/file_2574179/content#page=36) illustrates smearing of 0.1 THz. The combination and step size are our numerical conventions. See [BACKBONE.md](BACKBONE.md) for upstream exclusions.

The proxy cannot differentiate a discontinuous change in which peak is last. A successful last-peak prediction need not imply better microscopic forces or better transfer to other materials. The null-space guarantee is a constraint on this model, not an experimental validation of the corrected force constants.
