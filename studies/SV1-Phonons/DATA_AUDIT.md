# Data provenance and numerical checks

These checks have different scopes. The rosters and the benchmark results can be verified from the public files. The training-array checks below were run separately against the archived upstream inputs.

## Exclusions checked before downstream training

We matched all 1,265 task MP identifiers and all 1,082 complete task chemical systems against the archived pretraining exclusion list. That list also covers materials reserved for other studies. It contains 2,103 excluded IDs and 1,389 excluded systems. The SHA-256 digest of the archived exclusion file is `7a52fb1b2bbb7a5711f17d4358bed4e3a4845f025be8a7c439393b7b49d11fd7`. The additional exclusions are not extra benchmark examples.

We checked the four array digests in [pretraining.json](common/pretraining.json) and rebuilt the element set of each frame from its atomic numbers. We compared the set with the ID, the assigned partition and the exclusion list. No excluded material or system occurred, and no material crossed partitions.

| Archived input | Training frames | Distinct training IDs | Development frames | Reserved frames |
|---|---:|---:|---:|---:|
| MatPES PBE | 309,123 | 85,289 | 17,107 | 15,879 |
| Paired response, bridge05 | 18,832 | 18,832 | 1,150 | 0 |
| Paired response, bridge06 | 18,832 | 18,832 | 1,150 | 0 |
| Paired response, bridge07 | 18,832 | 18,832 | 1,150 | 0 |

The three response arrays describe the same parent materials with different training targets. Do not add the three counts. Across the four archives, the union including development and reserved examples is 98,200 IDs in 38,628 systems. The **training union** is 88,816 IDs in 34,801 systems. The 4,875 development IDs span 1,964 systems. A subset of 530 external crystals was used for upstream evaluation. See [BACKBONE.md](common/BACKBONE.md) for sources, limits and the distinction from upstream candidate generation.

## What is reproducible here

The materialized audit checks benchmark chemical systems against both training and development rosters. Every replay loads a numeric checkpoint. Its digest can be checked against the training lineage. This provides a reproducible downstream evaluation without requiring distribution of the original multi-gigabyte training archives. An external reader cannot prove from file hashes alone that every upstream training step used only those inputs.

## Numerical verification

The first primitive-point-group DOS calculation was superseded after a check using predicted force constants alone. Of the 1,265 crystals, 102 triggered a warning about the supercell point group. The time-reversal implementation agreed with brute-force evaluation of all 29,791 wavevectors on those 102 crystals. After the corrected run we separately checked the three additional changed predictions without those warnings. All 49 predictions that changed agreed with full-grid calculations. This post-run check did not change any prediction or training decision.

The peak difference between successive numerical implementations is a diagnostic of the integration approximation. Only comparisons against the official targets give the MAE. A large change for one crystal can coexist with a small change in the mean. No sample was removed from testing.
