# E35: descriptive dose-response of goal-relative reset-heading support

Author: Khushi Mhamane. Prepared26November2026, Asia/Kolkata. FINAL PROTOCOL recorded 2026-11-26T13:06:24.597331+05:30. Training requires the matching PROTOCOL-FREEZE.json, whose source hashes are checked at execution.

## Question and authorized allocation

Within the existing fixed SAC/HPG navigation recipe, how does uniform goal-relative reset-heading half-width W affect completion of the registered9-gate development routes? This is a prospective descriptive dose-response extension informed by previously observed endpoints, not a new algorithm or a preregistration made before all historical data were seen.

Train only W45,90,135degrees, each with seeds71001â€“71030:90learners total. Each learner receives exactly1,000,000 environment decisions and999,500 gradient updates. Retain100k,250k,500k,1M policy checkpoints. Evaluate500k and1M on all1,536existing development cases; these are two checkpoints of the SAME continued learner. Reuse the existing30 near-aligned rest policies (U[-0.5,+0.5]rad) and30 uniform180degree policies without retraining. Reuse donor-heading results only as a separate diagnostic reference, not as a member of the uniform-width family.

The user's26November approvals supersede historical no-additional-experiment scope only for this extension. No extra seeds, arms, budgets, hyperparameters, cases or final tests are authorized. Do not modify historical code, raw rows, manifests, preparation artifacts or dashboard records. All writes and operational recoveries belong in this new subtree and its matching new server directory. No publication/push.

## Sole intervention and controlled implementation

Call the existing EntryEnv.reset once, retaining its bank-index draw and latent U[-0.5,+0.5]rad draw. Let bearing=atan2(goalEast-startEast,goalNorth-startNorth), clockwise from north. Set initial yaw=bearing+2W*(baseYaw-bearing), with W in radians. This algebra reproduces the existing full-circle uniform arm at W=pi and the rest distribution at W=0.5, without an additional random draw. W45/90/135are symmetric uniform goal-relative reset errors. Do not newly wrap absolute yaw; wrap heading-minus-bearing to[-pi,pi) for diagnostics. Recompute observation after changing yaw.

Initial water-relative surge/sway, yaw rate, shaft and rudder are zero. Ground motion may include current. The identical teacher-derived bank positions/goals/current contexts remain. Matched seed labels give the same ORDINAL reset-context stream, not identical policy trajectories or numbers of resets, and do not establish any particular correlation between final seed scores. Donor headings are an empirical, not explicitly symmetrized, bank distribution; donors are simulated guidance states, not real vehicle logs.

SAC is fixed:2x64MLP, learning rate3e-4, batch128, buffer50k, learning_starts500, gamma0.99, tau0.005, train_freq1, gradient_steps1;14observations/2actions. Use the same single-thread CPU implementation and package environment as E34. Prior measurements found this faster than the GPU for this small network. Physics step0.1s, action decision1Hz; reduced horizontal REMUS-derived20m model; ideal observations/current. No claim of Tethys-class field dynamics, battery fidelity or deployed reliability.

Each development route has9legs, roughly115â€“145m per leg, with4m capture gates. Leg time allowance135s and effort proxy allowance101.25effort-seconds renew per gate while physical vehicle/time continue. The effort metric is an actuator-use proxy, not electrical energy. Retain timeouts, effort exhaustion, data-edge and all other failures; do not remove bad seeds.

## Frozen development cases and primary descriptive outputs

Case SHA256:52eb2818f5c4d804d932b5768c32675951f521b2b02845fe8093209a7d1cb724. Exactly1,536cases=12fixed sites x16date windows in four seasonal months of2022 x4routefamilies x2nested residual realizations. There are192site-date blocks and768geometry/time configurations, not1,536independent ocean events. All policies share case bytes. No generation, download or access to final-test data.

Primary output: observed mean completion versus W at1M, every seed shown as a dot, with worst-seed outcome. Secondary:500k curve; each arm's paired1M-minus500k changes; adjacent-width and new-width-minus-uniform/donor descriptive contrasts; failure-type counts; conditional gate capture versus actual entry error in fixed15degree bins. Lines connect means without imposing monotonicity. No best-checkpoint, best-seed, best-case selection or post-hoc width optimization.

Rising completion with W is a FORECAST to be confronted with the curve, not a confirmatory hypothesis test. Flat, nonmonotone, negative and ugly results receive identical reporting. The empirical guidance heading envelope is167.57degrees; only180degrees lies beyond it. **Sufficiency and plateau are not tested.** There is no confirmatory non-inferiority/equivalence test, no sufficient-width estimand, no three-point margin decision and no plateau inference. Do not interpret a zero-spanning contrast interval as equivalence, or a null finding as saturation. The archived predictions memo remains unchanged and its former threshold speculation is not an E35 claim.

## Entry definition and conditioning

Measure vehicle yaw against bearing from actual vehicle position to the newly active goal at physical leg activation, before any action on that leg; wrap yaw-minus-bearing to[-pi,pi). Include initial-state first-leg entries. Later activation is reconstructed from the prior successful raw leg-end state, preserving sub-second activation times. A held action can continue to the next1Hz policy decision; physical activation differs from first new-goal action.

Verify a saved-video subset against sampled observations where activation time exactly matches a1Hz trace sample; report unmatched sub-second times, not as directly validated. Planned geometric turn is a secondary diagnostic, not a replacement for actual entry error. Each arm supplies its own entry distribution; conditional capture is conditional on activating/reaching that leg, and early failure removes later entries. All-gate curves include the initial leg and are not pure turn curves. Guidance references are kept separate; the envelope167.57degrees is an empirical yardstick, not a mathematical necessary width.

## Interval rule and multiplicity

Use only interval families that pass the single preregistered CALIBRATION-PLAN.md attempt. Separate20,000calibration and20,000validation draws per eligible existing-data scenario; one fit per family; frozen family critical before validation; no retuning. Target95% pointwise coverage; acceptable band94â€“100%, requiring each scenario's exact one-sided99% binomial lower coverage bound>=94%. A failing family gets no intervals; show counts, estimates and per-seed dots. Sparse/undefined/zero-SE future cells also get no intervals, never a degenerate certainty band or a nominal-percentile fallback.

## Frozen interval-calibration outcome

Attempt1 completed 2026-11-26T07:31:37.443698+00:00; elapsed603.9s. No retuning.
- completion_means: PASS; 6 scenarios; critical 4.0365868532112605; validation coverage range0.9518–0.9938; minimum exact99% lower bound0.9482.
- paired_differences: PASS; 9 scenarios; critical 3.8472320583854085; validation coverage range0.9514–0.9998; minimum exact99% lower bound0.9477.
- conditional_gate_capture: PASS; 72 scenarios; critical 8.454692233177777; validation coverage range0.9478–1.0000; minimum exact99% lower bound0.9440.

Target95%; accepted floor94%; conservative model coverage is permitted. These results are conditional on resampled existing data and do not validate the future crossed-block design. Complete per-scenario results and draws remain in calibration-attempt-1.

Retain every fit, validation outcome and failure artifact. Report achieved model coverage and the acceptance floor.

For descriptive analysis retain20,000paired product-bootstrap draws over seed labels and JOINT site-date blocks, within four fixed seasonal strata. Route/residual rows remain together. This two-factor design is explicitly different from the older separate seed/location/date resampling. Use the exact product-bootstrap SE (including the interaction), or its ratio influence SE, with the passing calibrated symmetric critical. Check Monte Carlo variance as an audit without retuning. Shared weights preserve paired arm/budget comparisons. Intervals are pointwise; the collection is not a simultaneous rank-confidence set. No hypothesis accept/reject rules or multiplicity-adjusted confirmatory claims are made.

**Validation is conditional on resampled existing data and does not validate the future crossed-block design.** Passing existing-data scenarios does not prove future-width tail/variance/coverage transfer, block independence or field reliability. Disclose this next to interval summaries. All-gate pooled ratio bins are the only gate curves eligible for bands; later-only, per-gate-index, equal-policy and guidance diagnostics receive counts/points only.

Disclose the naive one-sided nominal2.5% false-NI rates from Phase2 under the zero-correlation empirical seed model: approximately7.0%,5.85%,5.1%,4.19% for N10,15,20,30. These motivate caution; they are not estimates of E35 false-positive rates and E35 performs no NI test.

## Preflight, execution, recovery and verification

After freeze, before learning: verify source/data hashes; all30seed streams across256resets each; shared bank/current/RNG contexts; zero motion/actuators; fresh observations; and algebraic endpoints against original rest/uniform environments. This preflight does not create navigation cases or train extra smoke policies.

Use8single-thread learner workers and2evaluation workers on the college server, bounded to the90approved learners/180panels. Interleave widths within seed. Run detached with stdin closed, so loss of SSH/PuTTY or laptop connection does not terminate the server process. This does not guarantee survival of server power, storage or process failures. No early stopping for performance. No schedule/budget expansion in response to results.

Reuse E34 full policy/replay/environment/RNG recovery and journals, with rolling recovery every25k and permanent milestone policies. A new guard reconciles a missing current-milestone commitment only from hash-verified recovery and the identical retained policy, rejecting conflicting commitments. It changes recovery bookkeeping, not learning. Never restart a learner silently from scratch. Log operational failures; stop new launches and drain valid workers on an unhandled failure.

Evaluate only committed milestones; verify checkpoint counters, seed, full identity and policy hash. Save all1,536raw rows and a payload-hashed receipt for every panel. Before reporting, verify90final recoveries,360retained policy metadata/tensors,180payloads, case/factor coverage, completion/gate arithmetic and all failures. CSVs and plots must reconcile to verified raw tensors.

Generate360illustrative videos:90newlearners x4retained checkpoints, using the SAME four preselected E34 case definitions cycled by seed. No new case selection based on outcome. Verify all180500k/1Mreplays against their quantitative row;100k/250kare illustrations only, not full-panel evaluations. Save video, path image, trace, replay JSON, decode check and hashes. Show every checkpoint in a separate gallery.

## Deliverables and remaining contribution

Save per-seed completion/changes; worst-seed/failure table; heading-bin denominators/contributing seed counts; tensor and bootstrap audits; plots at both budgets; hashed manifests; results.md; and DRAFT-E35.json in the existing dashboard schema. Do not import the draft into the historical dashboard. Record every scientific/operational deviation separately; automatic completion still requires independent review before manuscript claims.

This can contribute a controlled, modest simulator case study of sensitivity to reset angular support. It does not establish a new learning algorithm, teacher-context irrelevance, a sufficient width, a plateau, a universal ranking, better guidance than classical control or real-world reliability. Update conclusions from actual outputs even when the new curve weakens the study.
