# A guide to reviewing the five experiments

The study contains one fixed external initialization and five evaluation paths. It is intended for paired inspection. A single benchmark folder can be reconstructed with `python materialize.py METHOD --out review`. Materialization copies files from `common/` and `methods/METHOD/` after validating their SHA-256 digests against the individual manifest.

## First, verify the shared data boundary

1. Run `python audit_lineage.py` after installing the pinned replay environment. It uses the official task's unlabelled structures, an MP identifier crosswalk in the Response source manifest and the independent training and development rosters. The identifiers are used for auditing only in this script. The script reproduces the exclusions and the historical hash-based partition.
2. Inspect [BACKBONE.md](common/BACKBONE.md) and [pretraining.json](common/pretraining.json). The recorded checkpoint epoch is the epoch actually exported. The configured optimizer schedule could be longer. The four exported epochs were 100, 80, 40 and 40. Each stage starts from the parent hash recorded in the previous stage.
3. Inspect [sv1.py](common/sv1.py) and [response.py](common/response.py). The frozen numeric state contains no optimizer or pickled model objects. The asset needed for benchmark replication is supplied. Recreating the complete upstream databases and re-running the original four-stage pretraining are outside this archive. The roster test checks what is reported in the manifests. It cannot reconstruct a training run from its hash alone.

## Next, trace each target

| Method | Input to downstream training | Fitted component and selection | Where to check |
|---|---|---|---|
| DOS | None | No fit or search | [Driver](methods/DOS/reproduce.py), [fixed mesh](common/spectrum.py) |
| Local | 1,012 peak labels per fold | Local head with independent inner epoch selection | [Head](methods/Local/local_readout.py), [training evidence](methods/Local/training_evidence.json) |
| Mode | 1,012 peak labels per fold | Site network, epoch selected inside the current split | [Fit](methods/Mode/site_fit.py), [matrix update](methods/Mode/modal.py), [evidence](methods/Mode/training_evidence.json) |
| Kernel | 1,012 peak labels per fold | Gaussian kernel ridge, penalty selected inside each split | [Descriptors](methods/Kernel/moments.py), [fit](methods/Kernel/regression.py), [evidence](methods/Kernel/training_evidence.json) |
| Response | Training-only DDB responses, no scalar peak labels | One SV1 initialization per split, fixed final epoch | [Source processing](methods/Response/probes.py), [fine-tuning](methods/Response/bloch.py), [evidence](methods/Response/training_evidence.json) |

Each method is stored with its own result file. [evaluation.py](common/evaluation.py) is the common driver for Mode, Kernel and Response. Local and DOS use their own short drivers. All test inputs are requested with `include_target=False`. All predictions are written before the first official recording call. The comparison utility is used only on already-scored results.

## Scope of the data checks

Review the [checkpoint selection record](common/BACKBONE.md#checkpoint-selection-and-retrospective-risk) even when assessing the Local and Kernel controls. Run `python common/check_selection.py` to replay the cost rule on all four sets of 55 aggregate entries. The original development panel contains no Matbench structures. Its spectral criterion still had an indirect dependency on historical studies of public reference spectra. The alternative criteria are retrospective sensitivity checks. None of the original predictions were replaced in response to them.

- The chemical-system split uses the first 12 hexadecimal digits of the SHA-256 digest of `clean-17|` followed by the alphabetically sorted, hyphen-separated set of element symbols. Take the remainder modulo 1,000. Values 0–49 are held out, 50–99 are for development and 100–999 are for training. The primary exclusions were applied before this split.
- For the new scalar fits, site features are computed independently per crystal with a fixed upstream checkpoint. The job that fits the head has only that fold's training descriptors and labels. Normalization and regularization selection are separate within each split. The two methods do not use one another's outputs.
- The Response crosswalk contains material identifiers and source hashes. Files are opened for the allowed training IDs only. A different primitive basis or ambiguous correspondence prevents construction of a training target. Every official test case still gets a prediction. The accompanying README explains the additional supervision.
- Model quality and eligibility are separate questions. The auxiliary condition requires explicit consideration by the maintainers. Prior familiarity with the public benchmark applies to every method, including controls. More details are in [PROTOCOL.md](PROTOCOL.md).

## Check the numerical integration

Read [GRID_CHECK.md](common/GRID_CHECK.md). After materializing Mode to the directory all-methods, run `python check_grid.py all-methods/matbench_v0.1_SV1-Mode`. It compares the final time-reversal implementation against all 29,791 points, both before and after a synthetic bounded site correction. It never requests reference labels.

## Finally, reproduce and compare

Run the independent audit and replay commands in each reconstructed directory. The supplied weights are intended for direct replay. Retraining on another device can affect summation order, epoch selection, paired geometry matching or which local maximum is last. To inspect fixed results without retraining, run `python compare.py` from the study root. It reports both directions of paired changes and retains ties.

## Archived reference

For an optional post-record comparison, obtain the original `results.json.gz` from [TabPFN-MatSelect-HYD in the Matbench repository](https://github.com/materialsproject/matbench/tree/102cff4f2765abf6222348b98e65f65957b6e77e/benchmarks/matbench_v0.1_TabPFN_MatSelect_HYD). Run `python compare.py --reference /path/to/results.json.gz` from this directory. The script verifies the exact archive digest, aligns the five test ID sets and computes absolute errors on the same 1,265 crystals. It uses only the phonon task. The third-party archive is not redistributed here.

The reference was checked after the two-method preview and after the other model definitions were frozen. No model loads these reference predictions. The external comparison is descriptive. It does not control the amount or type of pretraining. Interpret the DFPT experiment separately from either standard peak-label supervision or inference with a frozen external model.
