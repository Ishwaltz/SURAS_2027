# E38: reset-heading width with matching shared-mission training

Author: Khushi Mhamane. Protocol prepared 30 November 2026, Asia/Kolkata, before E38 scientific training. Earlier E35–E37 outcomes are already known. This is a prospective protocol for E38, not a claim of blindness to earlier results. Hash this protocol, scope, specification, implementation and data manifests before scientific training.

## Question and authorized comparison

For one fixed SAC recipe trained on continuous nine-gate missions with the shared effort allowance it will encounter at evaluation, how does changing only the initial goal-relative heading distribution from uniform ±0.5 rad to uniform ±π affect completion and operating metrics?

Train two arms from scratch, 30 seeds per arm, 1,000,000 action decisions per learner. The seed labels are 71001–71030 in both arms. Retain 100k, 250k, 500k and 1M checkpoints. Evaluate every seed at 500k and 1M on every one of the existing 1,536 development cases. There is no outcome-selected checkpoint, seed, case, training budget or hyperparameter. Report losses and null results as observed.

The primary goal is descriptive. Thirty seeds are the authorized allocation, not a demonstrated power guarantee for this new task. No non-inferiority, equivalence, sufficient-width, plateau, monotonic-width-law or field-reliability claim is registered. Only two reset widths are trained; no intermediate widths are authorized.

E38 versus E37 is a contextual comparison between new matching continuous-route/shared-budget training and earlier frozen-policy transfer. It changes a training bundle, including full-route exposure and its terminal targets, rather than isolating budget matching alone. Within E38, the planned intervention is the initial heading range.

## Fixed simulator, allowance and policy interface

Use the verified E37 mission integrator: 0.1 s physics; one action decision per simulated second; commands held through gate transitions; a reduced planar vehicle; HPG currents; ideal observations; a 4 m capture radius; and the existing operating boundary. Position, heading, velocity, yaw rate, actuators, cumulative effort/path and ocean time remain continuous across gates. No vehicle state is reset at an intermediate gate.

Every mission starts with one allowance of 911.25 proxy effort-seconds. It is never refilled at a gate. Keep the 135 s deadline for each active leg. Stop precedence is effort exhaustion, operating boundary, capture, then timeout, as in E37. The effort integrand is `(rpm/1525)^2 + 0.05*(rudder/(pi/12))^2`. Effort is an actuator proxy, not electrical energy, battery charge or physical cost of transport. It cannot be converted into those physical quantities from these data.

Preserve the exact existing 14-component float32 observation and two-component action definitions. Zero-indexed input 13 is `max(0, 911.25 - cumulative_effort)/100`, initially 9.1125, in BOTH training and evaluation. Input 12 is remaining active-leg time divided by 100, initially 1.35. Add no normalization, clipping adapter, new observation or reward component. Other inputs retain active-goal body coordinates, heading, motion/current, actuator and thrust features under their existing definitions. Reset water-relative surge/sway/yaw motion and shaft/rudder to zero at the start of a mission only.

The observation does not expose future goals, the gate count or remaining planned route length. Matching budget semantics does not make mission allocation fully observed or establish optimal budgeting. Fixed guidance additionally uses its existing segment geometry; this information difference remains disclosed.

The reward is the existing continuous-route reward: progress toward the active goal divided by 2.5, minus 0.03 per simulated second and 0.04 per proxy effort-second, plus 15 for each captured gate and minus 10 on mission failure. Switching the active goal contributes no artificial negative jump in distance. An episode ends when all nine gates are captured or the first mission failure occurs. External data exhaustion is an integrity/truncation event and must be retained and reviewed rather than silently relabelled as task failure or dropped.

## Training data and paired route contexts

Training reads only the four existing train windows: 5 February, 26 February, 19 March and 9 April 2023. The training manifest records GOFS 3.1 HYCOM + NCODA Global Analysis, GLBy0.08, experiment 93.0, depth 20 m. Its SHA256 is `ec055eae42d5a7d6d97a3b3b42df6469561a9ab3ca14058056c87716d4b9579b`. Every listed cache hash must be checked on each execution host. No development or final-test ocean payload is used by the trainer.

Reuse the existing train-only route generator. It samples east/north starts uniformly in ±1,200 m, an initial bearing uniformly over a full circle, a common leg length uniformly from 115 to 145 m, and a mirror sign from {-1,+1}. The nine planned relative turns are `[0,60,-90,120,-60,90,-90,120,-60]` degrees multiplied by the mirror sign. Planned route length is therefore 1.035–1.305 km. Existing train-block selection, valid start-time margins and field/residual seed generation stay unchanged. HPG is the existing recipe, not a newly tuned disturbance strength. Its source and data dependencies are included in the implementation freeze.

At mission ordinal k for a given training seed, both arms must receive the same route, train block, ocean start time and field seed, and a common latent uniform heading variate. The narrow arm sets `heading = first_goal_bearing + epsilon`, with `epsilon ~ U[-0.5,0.5)`. The broad arm uses `epsilon ~ U[-pi,pi)`. Equivalently, scale the same centered unit variate by the chosen half-width. Heading is positive relative to the goal bearing under the existing uniform-arm convention; any displayed signed difference is wrapped to [-π,π). A pure angular wrap may not alter the represented orientation.

Do not consume an extra context RNG draw in only one arm. Preflight must compare non-heading context fields at matched episode ordinals and verify support/zero-motion assertions. Policy-dependent episode lengths mean the two arms need not visit the same number of contexts or physical states by 1M decisions. Shared ordinal context streams do not imply equal achieved visitation or an isolated visitation mechanism.

## SAC and exact interaction budget

Use the existing SAC implementation and pin its package/runtime versions. Fixed parameters are two 64-unit MLP hidden layers, learning rate 3e-4, batch size 128, replay capacity 50,000, learning starts 500, gamma 0.99, tau 0.005, one environment decision per collection step, train frequency 1 and gradient steps 1. Preserve the existing constructor defaults for all other settings and record their resolved values/version in the run configuration. An unintended default/version change blocks launch; benchmarking is not permission for hyperparameter tuning.

Each scientific learner receives exactly 1,000,000 decisions and 999,500 gradient updates. Across 60 learners this is 60,000,000 decisions and 59,970,000 updates. Save the four specified retained policy checkpoints, complete training/reset/episode journals, full recovery states and run identity. A 500k checkpoint has 499,500 updates; 1M has 999,500. Retained checkpoint counters, tensors/weights and receipts must be audited. No under-budget learner may be reported as complete.

Recovery must preserve replay, optimizer/entropy state, RNG state, episode/route state and journal extent. A recovery may not silently restart an episode, reset the context ordinal, lose replay history or duplicate completed training. Preserve interrupted/uncommitted tails and checked recovery receipts. An integrity failure pauses the affected untrusted task for review; it does not authorize replacing a bad scientific seed, discarding its outcome or changing the protocol without a recorded amendment.

## Hardware benchmark and assignment freeze

Benchmark the available college and local machines before scientific launch. Select the fastest verified feasible host/backend/concurrency allocation using measured completed decisions and gradient updates per wall-second, memory use and numerical/integrity checks. Report actual end-to-end throughput; utilization percentages do not identify the bottleneck. Do not select a setup by reward, completion or promising seed scores.

Benchmark learners use separately registered technical pilot IDs outside 71001–71030. They start from scratch, are not extended into or counted in the scientific cohort, and their rows/checkpoints are never pooled with the scientific results. Technical checks may reuse preselected existing development cases, but do not generate cases or exclude any of the full 1,536 from final evaluation.

After the benchmark and before scientific training, freeze an allocation receipt listing the host, device/backend, environment versions and concurrency assigned to every seed. Both arms for a seed use the same host/backend; seed labels therefore pair across the intervention without condition–hardware confounding. Numerical environment/interface parity and actual-update accounting must pass on every chosen backend. Cross-device training need not be bit-identical and hardware-induced numerical variation remains a limitation. Host allocation and later recovery decisions may not depend on scientific scores. A material backend change requires a documented integrity review before resumption.

## Evaluation, guidance reuse and output retention

Quantitative evaluation uses only the existing locked development cases, SHA256 `52eb2818f5c4d804d932b5768c32675951f521b2b02845fe8093209a7d1cb724`. There are 120 learned evaluation panels: 2 arms × 30 seeds × 2 checkpoints, each with all 1,536 cases, or 184,320 learned mission attempts. The cases have 192 site/date blocks and eight nested route/residual definitions per block; repeated policy–case rows are not independent ocean events. Initial development headings stay as registered, including their near-aligned first goals. No new case, route, ocean realization or final-test access is permitted.

Evaluation is deterministic for each saved policy and case. The 500k results cannot change later training, checkpoints or seed allocation. Retain every mission, including premature failures, zero-success learners, activated-leg end states, termination/gate counts and all finite metric values. Leave unactivated goals and undefined conditional means missing; never fill them with zero. No every-step trace or new video is promised by this protocol.

The E37 fixed LOS and endpoint guidance full rows may be reused only after proving identical case bytes, integrator/dependencies, numerical rules, guidance operating point and policy/input semantics relevant to the guide. Record all source/raw receipt hashes and the reuse proof. Guidance ignores the changed budget input. There are zero training seeds for either guide; each contributes one 1,536-case panel, not 30 independent replications. If the proof fails, stop the guidance comparison and report the mismatch; a new speed grid, tuning panel or unapproved guide sweep is not authorized. Preserve the fixed 2.4 m/s guide operating points and LOS lookahead 25 m. They are not an efficiency-optimized or speed-matched frontier.

## Descriptive estimands and presentation

Report completion, gates reached and failure causes, with every per-seed result and the worst seed, at both checkpoints. The primary reset contrast is broad minus narrow, paired by seed label and case. Report 500k-to-1M changes for each continued learner. Do not choose or combine checkpoints after observing performance.

For each controller, checkpoint and site/date block, and overall, report path length, accumulated proxy effort, simulated elapsed time, active finite-segment tracking RMS and maximum, reference-normalized expenditure and sampled active-goal proximity. Derive mission RMS by time-weighting squared leg RMS values within the mission; overall tables average mission RMS values rather than taking one global time-weighted RMS. A mean of mission maxima is labelled as such.

Completed-mission cost is each completed mission's effort divided by planned reference-route kilometres, then averaged over eligible missions. Also retain spent effort/reference kilometre for every attempt, including failures; lower failed-attempt expenditure is not evidence of successful-mission efficiency. Proximity uses minima sampled at 0.1 s while each goal is active; captured-goal proximity is censored by first entry into the 4 m capture disk and does not measure unrestricted centre-seeking precision. A failed active goal is reported separately; unactivated goals remain missing.

Separate all-attempt, completed-only and failed-only tables with cohort completion and metric-specific eligible counts. Compare operating metrics on common-success pairs for broad versus narrow, each learner versus each guide, and 500k versus 1M; state the paired support. Such intersections remain selected subsets and do not identify unconditional efficiency superiority. Pooled mission means and equal-contributing-seed conditional means have different weights: give each its own labelled points, denominators and n/30 support. Preserve conditional estimates missing for zero-success seeds.

The first delivery is descriptive: raw counts, seed dots, means and paired changes without new confidence intervals, significance or precision claims. Do not reuse E36 interval calibration; it does not cover E38's learned outcomes or estimands. Any later uncertainty method needs its own declared scope and freeze. No outcome is hidden because it weakens the paper.

## Freeze, launch gates and deviations

Before scientific launch, hash PROTOCOL.md, CURRENT-SCOPE.json, protocol_spec.json, all runtime code/dependencies, train/development data manifests and the benchmark/allocation/preflight receipts. Validate that the materialized scientific task set is exactly the registered Cartesian product, contains no pilot IDs, and resolves every host/backend field. Source/runtime/data parity, mission accounting, paired ordinal contexts, finite rewards, recovery and decision/update controls must pass. Parent/reviewer clearance of fatal integrity blockers precedes launch.

Keep valid jobs running detached; do not terminate another project's work. Hash completed outputs, preserve original E35–E37 evidence and the E36 descriptive/statistical releases, and record actual start/end timestamps and measured elapsed time. New files stay in this E38 subtree. Dashboard updates append experiment/reviewer history after verified evidence; no publication or repository push is authorized.

Log every protocol deviation, failed technical check, restart and hardware reassignment. This protocol grants no permission for extra arms, altered seed counts, training extensions, new normalization, tuning, new evaluation cases or final-test access. Matching training may improve or worsen results; acceptance and novelty are not guaranteed by the design.
