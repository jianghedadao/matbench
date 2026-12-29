# SV1 Phonons

A structure-only inference study by **SV1 Phonons Team** on [matbench_phonons](https://matbench.materialsproject.org/). The target is the last peak of the phonon density of states. The unit throughout is cm⁻¹. Lower error is better.

**Retrospective study.** The external training and development sets exclude benchmark materials and chemical systems. The metric used to choose the shared checkpoint on external data nevertheless used task-informed spectral settings. See the [selection audit](common/BACKBONE.md#checkpoint-selection-and-retrospective-risk) and [all 55 candidates](common/checkpoint_selection.json). This limits claims of independence for all five methods. This research branch does not establish leaderboard acceptance.

## What the backbone contributes

SV1 is a harmonic response model trained on external data. The [training lineage](common/BACKBONE.md) and chemical-system checks are shared. One path predicts the spectrum without using a task label. Two controls isolate local curvature and ordinary regression. A site-wise correction learns from scalar labels. A separate arm uses additional first-principles supervision in place of peak labels.

| Method | Training signal after pretraining | Prediction | Five-fold MAE | Median absolute error | 90th percentile |
|---|---|---|---:|---:|---:|
| [SV1-DOS](methods/DOS/README.md) | No downstream training | Fixed SV1 and DOS integration | 13.9533 | 7.3738 | 30.9741 |
| [SV1-Mode](methods/Mode/README.md) | Training-fold peak labels | Site correction of full dynamical matrices | 12.8119 | 7.0286 | 29.3694 |
| [SV1-Local](methods/Local/README.md) | Training-fold peak labels | Local curvature and smooth pooling | 15.9399 | 9.4790 | 35.8347 |
| [SV1-Kernel](methods/Kernel/README.md) | Training-fold peak labels | Kernel on pooled response descriptors | 20.3733 | 11.4668 | 45.1327 |
| [SV1-Response](methods/Response/README.md) | Training-fold DFPT only | Force fine-tuning with auxiliary DDB targets | 12.0060 | 7.0711 | 26.3306 |

Each number comes from 1,265 predictions on the same official five test sets. The means average five equal-sized folds of 253. All 1,012 training rows are available in each fold. Training-only DDB targets are a separate experimental condition. They share the source calculation with the task and cannot be assumed eligible for a standard leaderboard entry.

On December 28, 2026, the [task page](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_phonons/) listed 20 entries. The lowest displayed MAE was 24.9243 for TabPFN-MatSelect-HYD. Frozen DOS had a lower MAE on all five folds and a smaller absolute error on 795 of 1,265 crystals. These are matched historical records with different training resources. The comparison excludes pending work and does not assign an official rank. See the [reference comparison](REVIEW.md#archived-reference).

## Compare the same crystals

Positive reduction means the first method has smaller mean absolute error. The interval resamples complete chemical systems, retaining paired predictions from the same crystals.

| First method vs reference | MAE reduction | Descriptive 95% interval | First method closer | Folds with lower MAE |
|---|---:|---:|---:|---:|
| DOS vs Local | +1.987 | [+0.694, +3.238] | 699 / 1,265 | 5 / 5 |
| Mode vs DOS | +1.141 | [+0.371, +1.971] | 649 / 1,265 | 5 / 5 |
| Mode vs Local | +3.128 | [+1.948, +4.306] | 738 / 1,265 | 5 / 5 |
| Mode vs Kernel | +7.561 | [+5.959, +9.293] | 797 / 1,265 | 5 / 5 |
| Response vs DOS | +1.947 | [+1.200, +2.742] | 671 / 1,265 | 5 / 5 |
| Response vs Mode | +0.806 | [+0.101, +1.520] | 645 / 1,265 | 4 / 5 |

SV1-DOS has lower MAE than SV1-Local on all five folds. Local is closer on 566 of the 1,265 crystals. The two use different readouts and supervision, so this comparison cannot isolate the effect of either component. The Mode comparison with DOS uses the same backbone and numerical peak convention. See [per-fold scores](folds.csv), [all paired counts](paired.csv), the [grid correction](common/GRID_CHECK.md) and [scope and limitations](PROTOCOL.md).

The [data audit](DATA_AUDIT.md) distinguishes excluded task systems, unique training IDs and repeated frames. It also documents direct full-grid checks of all changed peak estimates.

## Does a training crystal have the same element set?

An extra diagnostic, added after the two-method preview. For each test crystal we check whether the exact set of elements occurs anywhere in its official training fold. The groups use the same split for every method, including DOS, which uses no fold labels. Response has a smaller matched subset for fitting.

| MAE by method | Present in the training fold (288) | Absent from the training fold (977) |
|---|---:|---:|
| DOS | 14.239 | 13.869 |
| Mode | 12.358 | 12.946 |
| Local | 12.628 | 16.916 |
| Kernel | 14.964 | 21.968 |
| Response | 11.956 | 12.021 |

This split diagnostic keeps every prediction. A shared element set does not imply the same structure, stoichiometry or label. Sample difficulty can also differ between groups. These are descriptive subsets of the original evaluation, without an independent transfer test or evidence of a causal effect. The [upstream exclusions](DATA_AUDIT.md) apply to both groups.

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

This is a retrospective research archive. [SV1-Local PR #463](https://github.com/materialsproject/matbench/pull/463) is the first upstream submission. Consult the upstream repository for review status. A report or result file here does not imply official acceptance. The provenance notes document historical numerical settings and their influence on checkpoint selection. The downstream spectrum calculations use the new fixed readout. The archive excludes reference spectra, private compute credentials and raw training labels.

See the [review guide](REVIEW.md) for a map of the evidence. Run `python audit_lineage.py` for the roster, material identifier, chemical system, split and parent-chain checks.
