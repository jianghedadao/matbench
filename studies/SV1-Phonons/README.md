# SV1 Phonons

A structure-only inference study by **SV1 Phonons Team** on [matbench_phonons](https://matbench.materialsproject.org/). The target is the last peak of the phonon density of states. The unit throughout is cm⁻¹. Lower error is better.

Working snapshot with two completed runs. The five-method plan is in [PROTOCOL.md](PROTOCOL.md).

## What the backbone contributes

SV1 is a harmonic response model trained on external data. The [training lineage](common/BACKBONE.md) and chemical-system checks are shared. One path predicts the spectrum without using a task label. Two controls isolate local curvature and ordinary regression. A site-wise correction learns from scalar labels. A separate arm uses additional first-principles supervision in place of peak labels.

| Method | Training signal after pretraining | Prediction | Five-fold MAE | Median absolute error | 90th percentile |
|---|---|---|---:|---:|---:|
| [SV1-DOS](methods/DOS/README.md) | No downstream training | Fixed SV1 and DOS integration | 13.9533 | 7.3738 | 30.9741 |
| [SV1-Local](methods/Local/README.md) | Training-fold peak labels | Local curvature and smooth pooling | 15.9399 | 9.4790 | 35.8347 |

Each number comes from 1,265 predictions on the same official five test sets. The means average five equal-sized folds of 253. All 1,012 training rows are available in each fold. Training-only DDB targets are a separate experimental condition. They share the source calculation with the task and cannot be assumed eligible for a standard leaderboard entry.

## Compare the same crystals

Positive reduction means the first method has smaller mean absolute error. The interval resamples complete chemical systems, retaining paired predictions from the same crystals.

| First method vs reference | MAE reduction | Descriptive 95% interval | First method closer | Folds with lower MAE |
|---|---:|---:|---:|---:|
| DOS vs Local | +1.987 | [+0.694, +3.238] | 699 / 1,265 | 5 / 5 |

SV1-DOS has lower MAE than SV1-Local on all five folds. Local is closer on 566 of the 1,265 crystals. The two use different readouts and supervision, so this comparison cannot isolate the effect of either component. The Mode comparison with DOS uses the same backbone and numerical peak convention. See [per-fold scores](folds.csv), [all paired counts](paired.csv), the [grid correction](methods/DOS/GRID_CHECK.md) and [scope and limitations](PROTOCOL.md).

The [data audit](DATA_AUDIT.md) distinguishes excluded task systems, unique training IDs and repeated frames. It also documents direct full-grid checks of all changed peak estimates.

## Reproduce a method

Run from this directory with Python 3.13. Each method has a reviewed inventory of the exact files it needs. The first command checks the inventories using only the Python standard library. Extraction to an empty output directory copies shared assets to make a self-contained folder.

```sh
python materialize.py
python materialize.py DOS --out replay-inputs
cd replay-inputs/matbench_v0.1_SV1-DOS
python -m pip install -r requirements.txt
python audit.py
python reproduce.py --out replay
python audit.py replay/results.json.gz
```

Use `python materialize.py all --out all-methods` to build every folder. For model training, follow each method’s README. With Matbench installed, `python compare.py` from the study root independently recomputes the paired statistics after loading all completed submissions. The training and prediction code never imports it.

## Status and interpretation

This is a retrospective research archive. [SV1-Local PR #463](https://github.com/materialsproject/matbench/pull/463) is the first upstream submission. Consult the upstream repository for review status. A report or result file here does not imply official acceptance. No test spectra, historical numerical settings inferred from references, private compute credentials or raw training labels are distributed in this archive.
