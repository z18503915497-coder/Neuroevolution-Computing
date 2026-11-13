# Lab 8 hypotheses (preregistered before the E2 main comparison)

This file is written before any E1/E2/E3 run of Lab 8. It fixes the
hypotheses, the compared quantities and the decision rule. The E2 section must
be committed to Git before the E2 runs; afterward it is not edited.

## E1 — calibration and temperature (search, one seed)

Reference: formulas (8.4)–(8.6). Fit `T*` on clean val only; test is used for
final numbers only.

Prediction: temperature scaling leaves every predicted class unchanged and
does not increase val NLL, while reducing ECE when the model is overconfident.
If test ECE increases, the direction of the change is reported and explained,
not hidden. ECE is reported with `M`, bin scheme and the number of empty bins.

## E2 — calibration under shift (main comparison, seeds 1, 2, 3)

Reference: formulas (8.4) and (8.6), experiment E2 on page 9 of the Lab 8 PDF.

- Model: the profile architecture `cnn` (`lab8_arch`), three frozen Lab 2
  `r=1` checkpoints with seeds 1, 2, 3.
- Corruption: profile type `contrast` (`lab8_corruption`), severity 0..5,
  fixed parameters and seed `20261113`.
- Condition A: clean test. Condition B: test corrupted at severity 5.
  `T*` is fitted on clean val only and is the same in A and B.
- Gain: `g = ECE(T=1) − ECE(T*)`, ECE with `M = 15` equal-width bins.
- Paired difference for seed `s`: `Δs = gA(s) − gB(s)`.
- Mean `Δ̄`, sample standard deviation `sΔ` and `2sΔ` follow (8.14).

Prediction (from [11], Ovadia et al.): temperature fitted on clean data helps
more on clean test than on corrupted test, i.e. `Δ̄ > 0`.

Decision rule (unchanged from the PDF):
- "temperature helps more on clean data" is established iff all three `Δs`
  are positive and `Δ̄ ≥ 2sΔ`;
- the reverse conclusion is established iff all three `Δs` are negative and
  `|Δ̄| ≥ 2sΔ`;
- otherwise the result is written as "difference in transfer not established".

Fixed factors: CIFAR-10 Lab 0 split (`seed 1729`), the six Lab 2 checkpoints and
their normalization, the corruption parameter table, the test set, ECE scheme
and the temperature search interval. The only changing factor is the
corruption condition.

Additional E2 checks, fixed in advance: the smallest severity with `g ≤ 0`
(or its absence), and `T5` fitted on val corrupted at severity 5 compared with
`T*`.

## E3 — FGSM and PGD (search, one seed)

Reference: formulas (8.8)–(8.10). Attack the same fixed 1000-image test subset
for all methods. `ε` is in 1/255 units; PGD uses `K = 10`,
`α = 2.5ε/K`, one random start. The robustness check uses `K = 20`, `R = 2`.

Prediction: at the profile `ε = 8/255`, PGD accuracy is not higher than FGSM
accuracy. If it is higher, the implementation is treated as suspect and the
error is diagnosed rather than reported as a property of the model.
