# Numerical correction to the reciprocal-space integration

All four spectrum-based experiments use the same fixed 31³ Γ-centered grid of 29,791 points. Only time-reversal partners are combined. The mesh dimensions, bin spacing of 0.01 THz, Gaussian standard deviation of 0.1 THz and peak definition for DOS-based methods were not tuned in this check. The Local control does not use reciprocal-space integration.

## Why the implementation changed

A preliminary frozen SV1-DOS replay used Phonopy's primitive point-group reduction. That replay scored 13.971025 cm⁻¹ and was already known when we investigated numerical warnings. We found 102 structures with a warning about different primitive and supercell point groups. For these structures, direct evaluation of all 29,791 wavevectors changed 46 peak estimates. The largest change within that subset was 32.689281 cm⁻¹. This compared two predictions without loading reference targets.

This is a quadrature identity check. A finite supercell and its predicted force constants need not respect every primitive symmetry. For real force constants the mass-scaled dynamical matrix at −q is the complex conjugate of the matrix at q. They have identical real eigenvalues. A real diagonal site update of the form D + D R D / L preserves the relation. Each ±q pair counts twice except Γ, which is counted once. Only 14,896 diagonalizations are necessary to cover all 29,791 points.

## Verification and reporting

We specified the correction for every structure before scoring again, without conditioning the decision on which run scored better. The paired implementation reproduced the direct full-grid peaks for all 102 warning cases. It also matched both the original and perturbed full-grid peaks for 14 examples with bounded synthetic site updates. Whole-spectrum moment discrepancies on those examples were below 10⁻⁷ THz.

Across all 1,265 structures, 49 frozen DOS estimates changed by more than 10⁻⁸ cm⁻¹. The mean absolute change in predictions was 0.087017 cm⁻¹. The corrected frozen DOS score is 13.953296 cm⁻¹. Only the corrected calculation is used in the series. These two numbers describe the frozen DOS predictor, not a choice between fitted models. The other spectrum-based fits had not begun when this decision was made.
