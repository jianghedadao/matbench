# Methods, comparison and limitations

## Scientific questions

| Condition | Role | What can be inferred |
|---|---|---|
| Frozen SV1-DOS | Transfer without fitting task labels | How well does the fixed external model predict a last peak when followed by explicit spectrum calculation? |
| SV1-Mode | Standard task supervision | Can training-fold scalar labels guide bounded changes to site stiffness and improve the recalculated peak? |
| SV1-Local | Local control | How much accuracy can a supervised predictor get without a reciprocal-space calculation? |
| SV1-Kernel | Regression control | What can a conventional supervised fit extract from fixed local and spectral summaries? |
| SV1-Response | Separate training condition | How does training on displacement-force responses affect the peak? The model changes as well as the supervision. |

None of the fitted approaches consumes extra per-material inputs at inference. The main distinction is the information made available during training. The no-downstream-fit designation refers to Matbench. The upstream model itself was trained on energy, force and response data.

## What was known before this evaluation

Our group has previously worked on this public task, including examining errors, inspecting reference spectra, estimating numerical readout settings and testing multiple ensembles. The prior results are development history. Prior knowledge cannot be erased by a rerun.

The new downstream calculations leave out historical spectrum settings inferred from the benchmark, previously selected combinations, target-derived proxy lists and earlier predictions. SV1-Local replays the separately defined local control with its original weights. The other methods have their own new evaluation protocol.

**The upstream choice still depended on historical spectral settings.** Our external development archive contains 122 comparisons on the same 530 crystals. The final cost rule considered 55 of them, including 19 single models and 36 combinations. The other 67 comparisons include controls and intermediate development work. For example, the last training stage ran for 48 epochs. The 40-epoch snapshot entered the choice set, while the 48-epoch snapshot was a development comparison. The [selection audit](common/BACKBONE.md#checkpoint-selection-and-retrospective-risk) reproduces the decision among those 55 candidates. Replacing the readout on the external panel changed the decision. The audit cannot establish how the candidate set would have been defined without previous benchmark knowledge.

All five methods retain the original SV1 snapshot, including the two downstream controls that never locate a peak. This is a retrospective comparison. We make no claim of a previously unseen test distribution, a confirmatory evaluation, an official record or an exact reproduction of earlier scores.

The frozen external checkpoint is common to all five methods. Its pretraining sets and the external development partition excluded the exact chemical systems of the benchmark. See [training provenance](common/BACKBONE.md) for the distinction between exclusions we can verify and limitations concerning upstream database generation. Coverage of elements or structural prototypes can still overlap.

## Splits and fitting

Every result uses the five official Matbench v0.1 splits. The input is a periodic structure. The task row identifier only associates records with splits, training-only source material and scores. No identifier is passed to the predictor.

- **No downstream fit.** SV1-DOS applies the same deterministic model to each crystal independently. Phonopy is used with a fixed 31³ Γ-centered grid. The Gaussian standard deviation is 0.1 THz and spacing is 0.01 THz. These numerical choices were fixed prior to the new DOS evaluation. [Phonopy](https://phonopy.github.io/phonopy/examples.html) and a [Mg₂Si calculation](https://pure.mpg.de/rest/items/item_2403333_3/component/file_2574179/content#page=36) motivate the grid and width independently. The combination is our own. Mode and Response use the same readout.
- **Peak-label supervision.** Every inner or outer model is fresh. The training partition of the current split alone sets normalization and model selection. Local uses shuffled inner splits. Mode and Kernel group inner splits by chemical system. Kernel inputs exclude band edges, quantiles and DOS peak estimates. Mode uses participation around a peak predicted by the frozen backbone. Its training approximation is replaced by full diagonalization for prediction.
- **Auxiliary supervision.** The pressure to represent actual force responses motivates a separate experiment on [Petretto et al. DDBs](https://doi.org/10.6084/m9.figshare.5857959). These training targets share the first-principles calculation source of the benchmark. Only the current outer training materials can supply these responses. No extra test-material property enters the model. This difference is material for eligibility and comparison. It is not equivalent to a fit with scalar peak labels.
- **Isolation.** Fixed unlabelled transformations can be cached one structure at a time. No scaling, imputation or choice of input representation is fitted across the benchmark. Fresh jobs for the new supervised methods receive only the allowed training rows. The independent scoring path rebuilds test inputs from the official structures with `include_target=False`, saves all 1,265 predictions and then invokes the official record calls.

## Numerical correction after the preliminary run

We retained the 31³ mesh, width, pitch and last-peak definition throughout. The first frozen DOS run used a primitive point-group reduction. After the preliminary score was known, we checked the quadrature using only predicted matrices, without reference labels. Some predicted finite-supercell responses did not support all primitive symmetry operations. We froze a uniform change to use time reversal only before the corrected run and before the other spectrum-based fits. Both scores and the scope of the check are disclosed in the grid note. The correction applies regardless of the change in MAE. SV1-Local does not integrate a reciprocal-space spectrum.

## Reading a difference

The main quantity is the average of five MAEs in inverse centimeters. Each fold has 253 held-out cases. Median and 90th-percentile absolute errors pool the 1,265 predictions. The outcome for each method is retained regardless of score. Kernel is designated a research control irrespective of its position. Changes to a future method or an official review decision must be documented separately.

The paired difference is the reference absolute error minus the first method's absolute error. The paired count uses a numerical tie tolerance of 10⁻¹⁰ cm⁻¹. For a descriptive uncertainty range, resample 1,082 distinct chemical systems with replacement 10,000 times using NumPy default_rng with seed 17. Keep all rows for a sampled system together, compute the sample-weighted mean difference, and use the 2.5th and 97.5th percentiles. The comparison preserves paired predictions. It does not capture model refitting, common upstream training, overlap of cross-validation training sets or the effects of having previously studied this public benchmark.

A lower last-peak error does not demonstrate more accurate force constants or improved out-of-distribution transfer. In particular, the peak convention can change which local maximum is selected. Comparing Local with DOS changes both the computation and the training labels. Comparing Response with Mode also changes the fitted parameters. These comparisons measure differences between whole methods. They cannot isolate individual causal effects.
