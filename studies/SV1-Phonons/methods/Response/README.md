# SV1-Response, a training-only DFPT study

**Retrospective evaluation.** Our upstream checkpoint was selected on separate materials with a peak metric whose settings had been informed by earlier work on public reference spectra. The [selection audit](BACKBONE.md#checkpoint-selection-and-retrospective-risk) covers all 55 candidates. This historical limitation applies even to methods with no DOS calculation downstream. No reported model or prediction was changed in this review.

**Separate supervision condition.** This method uses displacement Hessians from the same first-principles calculations that produced the benchmark targets. In each fit the auxiliary examples are restricted to the corresponding official training materials. The test predictor accepts only the structure. This is a research result with a distinct eligibility question. It must not be described as standard scalar-label-only training or an accepted leaderboard entry.

## Replay

Use Python 3.13 and the included pins. Run the commands inside a stand-alone method folder and use new output paths.

```sh
python -m pip install -r requirements.txt
python audit.py
python reproduce.py --out replay
python audit.py replay/results.json.gz
```

The default command requires the official structure inputs and the numeric model checkpoints. It does not open raw DDB files, external material IDs or stored predictions. The audit script separately checks the recorded result file.

## Optional training from raw auxiliary data

Obtain [DDB files by Petretto et al.](https://doi.org/10.6084/m9.figshare.5857959) for the [published study](https://doi.org/10.1038/sdata.2018.65). For the archive ddbs.tar.bz2 used here, the SHA-256 digest is `edaa1178081a9942d1d83889a5e48583260a9d8372f5bceb24a6eb845317bc5e`. Extract the original files without changing line endings and point the program to the directory containing files named like mp-1000_DDB.

```sh
python reproduce.py --fit --ddb-dir /path/to/ddbs --device cuda --out refit
python audit.py refit/results.json.gz
```

The task's training API returns structures and scalar labels together. The driver discards the scalar labels before building the auxiliary samples. The released crosswalk contains only task row IDs, MP IDs and file hashes. The builder opens a DDB file only when the corresponding training row is being processed. IDs have no role in inference. Each original training job received only that fold's prepared examples. This folder does not distribute the source DDBs or any table of reference peak positions.

| Fold | Available training crystals | Matched DDBs | Probes | Test predictions |
|---|---:|---:|---:|---:|
| 0 | 1,012 | 1,003 | 32,096 | 253 |
| 1 | 1,012 | 1,003 | 32,096 | 253 |
| 2 | 1,012 | 1,004 | 32,128 | 253 |
| 3 | 1,012 | 1,001 | 32,032 | 253 |
| 4 | 1,012 | 1,005 | 32,160 | 253 |

Across all folds there are 1,254 distinct matchable materials. Each is eligible in four training sets. Ten additional rows have incompatible primitive bases and one has an ambiguous site correspondence. Only the training transformation is affected. Every official test input is predicted. The per-fold skipped IDs and numerical receipts are in training_evidence.json.

## Algorithm

1. Read the irreducible atomic perturbations and reconstruct incomplete blocks by symmetry and time reversal. Convert to Cartesian units, symmetrize and subtract the symmetric self-force drift estimated at Γ. Match each reference primitive cell to the corresponding training crystal by species, rotation, basis transformation and lattice translations. Refuse incompatible bases and site correspondences with a maximum displacement above 0.5 Å.
2. Draw 32 q-point probes per matched material with replacement using irreducible multiplicity weights. Alternate between the top mass-weighted eigenvector and a normalized complex Gaussian direction. A reproducible seed is derived from the file hash and 17. Apply the training Hessian to each displacement to obtain the force response. Carry atom-image phases through the edge translations.
3. Initialize a fresh copy of the same external SV1 network for each fold. Match the real and imaginary components of the predicted Bloch forces and the displacement-projected work. Divide the sum of squared mass-scaled force error and squared work error by each crystal's squared mass-scaled target norm, floored at 10⁻⁶. Use AdamW with batch size 32, weight decay 0.01, gradient clipping at 1, cosine decay from 0.0001 to 0.00001 and seed 17. There is one probe per crystal per epoch. The energy-only output stays frozen. Use the last of 32 epochs with no checkpoint selection.
4. At prediction time, generate forces from the single fine-tuned network at paired displacements of the official geometry. Reconstruct force constants and calculate the spectrum with a 31³ Γ-centered mesh, 0.1 THz Gaussian standard deviation and 0.01 THz spacing. Read the last positive peak. The numerical convention was fixed for the series before evaluating the new DOS path. [Phonopy](https://phonopy.github.io/phonopy/examples.html) and an independent [Mg₂Si study](https://pure.mpg.de/rest/items/item_2403333_3/component/file_2574179/content#page=36) provide separate precedents.

## Prior work, resources and limits

The training probes preserve irreducible weights from the reference DDB calculations. Prediction uses only time reversal to reduce the common 31³ grid of the predicted finite-supercell response. See [GRID_CHECK.md](GRID_CHECK.md).

This series is retrospective. Earlier experiments studied public reference spectra, multiple response models, electrical corrections and ensembles. This implementation uses none of the prior fitted fold weights, estimated readout settings, multi-branch selections or electrical target models. Its new single-branch result cannot be used as a numerical reproduction of those experiments. The input and reference structures may differ even after matching. No explicit non-analytical electric-field term is added. A reduction in peak error would not by itself establish accurate force predictions.

See [BACKBONE.md](BACKBONE.md) for the supervised external pretraining and exclusions. The original fits ran on one A100 at a time. The actual fit environment, losses and timing are recorded in training_evidence.json. The reported replay uses one CPU thread. Structure matching, degenerate eigenvectors, arithmetic and GPU reductions may slightly change a fresh fit or produce a different last peak. The default numerical snapshots allow replay without that variation.
