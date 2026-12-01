# E35 descriptive-interval calibration acceptance rule

Author: Khushi Mhamane. Recorded 26 November 2026, Asia/Kolkata.

This file and the calibration implementation must be SHA256-frozen in a separate receipt BEFORE any calibration draw. This is one attempt per family. Independent validation is used only for pass/fail, never to change a critical value, tolerance, scenario list, exclusions, RNG seed or method. Every attempt, including failures, is retained.

## Scope and data

Use existing rest, donor-heading and E34 uniform raw development rows only, at 500k and 1M, for seeds 71001–71030. Do not generate cases, run a simulator or train a policy. The existing case SHA256 is 52eb2818f5c4d804d932b5768c32675951f521b2b02845fe8093209a7d1cb724.

Population for this check: the finite empirical product distribution of 30 seed labels and 192 site-date blocks. Site-date blocks are sampled jointly, within four fixed seasonal strata (48 blocks each); route families and residual realizations stay together inside each block. The same seed and block weights are paired across arms and budgets. This checks that particular resampling model, not independence of ocean conditions.

## Families and estimators

1. **Completion means:** six scenarios: rest, donor and uniform, each at 500k and 1M. Estimate the unweighted policy/case mean.
2. **Paired differences:** nine scenarios: the three pairwise differences between these arms at each budget, plus the 1M-minus-500k difference for each arm. Differences retain seed and case pairing.
3. **Conditional gate capture:** 72 scenarios: the six arm/budget combinations crossed with twelve fixed absolute-entry-error bins [0,15), ... [165,180] degrees. Estimate pooled captured/activated legs, conditional on reaching that gate, using actual heading at goal activation. Jointly resample captured and entered counts. Include the first leg and identify it in the source table.

Before any simulation, label structurally ineligible ratio scenarios: fewer than30 entered legs, fewer than10 contributing seeds, zero observed standard error, or no entered legs. These have point estimates/counts only and are listed explicitly. This is not permission to drop an eligible scenario after seeing its validation. Completion/difference scenarios with zero observed variance are also shown without an interval; zero variance is not evidence of certainty about unseen outcomes.

For each eligible scenario compute the exact conditional product-bootstrap variance for a linear mean under seed multinomial sampling (n=30) and site-date multinomial sampling within each seasonal stratum (n=48 each). Include the seed-by-block interaction variance. For ratios apply the same variance formula to the ratio influence matrix (capture minus estimated probability times entered), divided by mean entered. The ratio approximation itself is subject to the coverage check below.

Construct symmetric studentized intervals estimate +/- q times SE, clipped to the known parameter range ([0,1] for probabilities, [-1,1] for differences). This clipping cannot remove the true bounded parameter. No normality or t-distribution critical value is used. All experimental intervals are **pointwise**, not simultaneous, and descriptive. No NI, equivalence, sufficiency or plateau test is performed.

## Number of draws, one tuning attempt and pass criterion

For EACH eligible scenario draw exactly20,000 calibration samples and20,000 independent validation samples. Each sample resamples30 seed labels and48 site-date labels in EACH of four seasonal strata, preserving all eight nested route/residual rows. No outcome data are added. Use NumPy PCG64 with SeedSequence([202611261330, family_index, scenario_index, stage]), where stage0 means calibration and stage1 validation; fixed lexicographic scenario order is saved before drawing.

For calibration, calculate |sample estimate - known empirical-population truth| / sample SE. A zero SE with nonzero error gives infinity; a zero SE with zero error gives zero. A missing ratio denominator is a failure, not a discarded draw. The critical value for a family is the MAXIMUM of its scenarios' empirical95th-percentile order statistics (method=higher), from this SINGLE calibration attempt. No minimum normal/t critical, recentering, tail trimming or recalibration is allowed.

Validate using the independent20,000 samples per scenario and the FROZEN family critical value. The prespecified acceptable coverage band is **94% to100%**: the procedure may be conservative. Require the exact one-sided99% Clopper-Pearson lower confidence bound for EACH eligible scenario's validation coverage to be at least94%. This criterion accounts for Monte Carlo error; it does not require the observed coverage to equal95%. Report achieved coverage, covered/20,000, exact lower bound, and interval width for every scenario. If the critical value is nonfinite, any eligible scenario has an undefined draw, or ANY eligible scenario misses the coverage criterion, the ENTIRE family fails and receives no experimental intervals. A family with no eligible scenarios is unavailable. No second attempt or tuning after validation.

The target is95% pointwise coverage; the declared validation acceptance floor is94%, not a validation of at least95% coverage. The result supports only calibration under the saved, finite, empirical resampling model. It does not validate the future crossed-block design or guarantee coverage for unobserved E35 arm distributions. Future arm-specific sparse/zero-variance/zero-denominator cases remain without intervals. A passing old-data calibration does not validate new variances, tails or policy-dependent gate-entry distributions. Disclose these transfer limitations with every interval summary.

Only all-gate pooled bin curves are candidates for interval bands. Later-only, per-gate-index, equal-policy sensitivity and guidance curves receive points/counts only. The first leg is identified separately in raw tables, and all-gate curves are not described as pure turn-entry curves.

Before the empirical calibration attempt, perform one implementation audit on synthetic constant, seed-only, block-only, additive and interaction matrices. This does not generate navigation cases or train/evaluate controllers. Compare the exact linear bootstrap variance with20,000 direct bootstrap draws from PCG64 SeedSequence([202611261331]); require relative variance discrepancy at most5% in every nonconstant matrix and absolute variance at most1e-12 for the constant matrix. Also compare the ratio delta formula with the direct influence-matrix formula on deterministic synthetic count matrices at fixed weights (absolute tolerance1e-10). Save all audit outputs. A failed audit stops the attempt before empirical calibration; it is not permission to tune against validation outcomes.

## Subsequent protocol and outputs

Before training, freeze PROTOCOL.md, the calibration pass/fail result and implementation hashes. Freeze the same conditional resampling construction for descriptive analysis, retaining20,000 crossed bootstrap draws per reported scenario and saved RNG weights. Check the exact linear variance against the Monte Carlo variance as an audit, without changing the rule based on the outcome. If a family fails, show raw counts, all per-seed points, worst seed and paired changes without replacement intervals.

Disclose the naive seed-only one-sided nominal2.5% false-NI rates: approximately7.0%,5.85%,5.1% and4.19% for N10,15,20,30 respectively under the Phase2 zero-correlation finite empirical model. These are planning-model results, not false-positive estimates for E35, which has no NI claim.

All saved outputs are new files inside this experiment directory. Historical sources, endpoints, preparation records, dashboards and final-test data are untouched.
