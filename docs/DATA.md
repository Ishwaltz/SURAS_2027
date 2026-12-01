# Data and results

## Development case lock

`data/registered/development-cases.json` contains the 1,536 registered development cases in the order used by both compact arrays. The published SHA-256 is `52eb2818f5c4d804d932b5768c32675951f521b2b02845fe8093209a7d1cb724`. The training-only guidance reset bank in the same folder has 2,304 contexts. The ocean directory contains four training caches from February–April 2023 and 48 development caches covering 12 sites in January, April, July and October 2022. Their manifests specify the exact source, coordinates, dates or month and file hashes.

## Evaluation records

Both compact NumPy archives are loadable with `numpy.load(path, allow_pickle=False)`. Axes are named by adjacent arrays so order can be checked before any join.

| Archive | Layout and meaning |
| --- | --- |
| `data/single-goal/route-outcomes.npz` | `gates` and `termination` use arm × checkpoint × seed × case. The eight arms comprise five reset widths, empirical donor heading at rest, donor-moving single-goal and original continuous route. `entry_bin` adds a final axis for gates 1–9, for the five widths plus donor heading at rest. Its values 0–11 encode absolute 15° bins from 0° to 180°. Value 255 marks an unactivated leg. |
| `data/full-mission/route-metrics.npz` | `gates` and `termination` use panel × case. Each panel is keyed by `arms`, `steps` and `seeds`. The 120 learned panels are followed by one LOS panel and one endpoint panel. `metrics` adds a field axis named by `metric_names`. `closest_goal_m` adds a gate axis. NaN indicates an undefined measurement, such as cost for a failed mission or proximity to an unactivated goal. |

Both archives store the number of captured gates, from 0 to 9. Index `cause_names` with the `termination` value for the corresponding label. Original evaluation rows and analyzed full-mission CSVs were checked while packaging. Their upstream hashes are in `provenance/`. The release includes the compact values used for the paper. Original long-form training journals and replay buffers are outside this package.

## Operating metrics

- **Path length (m)** is accumulated ground displacement.
- **Effort (proxy-s)** is the time integral of squared shaft speed normalized by 1,525 rpm plus 0.05 times squared rudder angle normalized by 15°. Its size depends on the command history and it has no calibrated conversion to energy.
- **Completed cost (proxy-s per planned km)** is each completed route’s effort divided by its planned polyline length, then averaged across eligible routes. The archive separately retains spent effort per planned km for failed attempts.
- **Time (s)** is simulated elapsed mission time.
- **Tracking RMS (m)** is calculated against each active finite path segment, time-weighted within each mission and then averaged across missions. The archive also retains the maximum.
- **Waypoint proximity (m)** is the mean per-captured-goal closest sampled distance while that goal was active. First entry into a 4 m capture disk stops that leg. The failed active goal’s closest approach is saved separately.

`results/diagnostics/` groups metrics by completion status, HYCOM month and site/date. The matched comparisons require both policies to complete the same case. The original-rule efficiency companion contains archived per-seed paired summaries. The corresponding runs used a different effort-allowance arrangement, so they are reported separately.

## Uncertainty and replay illustrations

`data/statistics/` holds the exact interval inputs and archived calibration and validation draws. Reproduction recalculates the printed width-study intervals, the nominal uniform-minus-donor percentile summaries and the calibration checks. Width-study calibration used 20,000 separately saved calibration and validation draws per eligible scenario on older resampled data. These checks are conditional on that resampling setup. The later-leg chart shows raw conditional rates and counts, with bins flagged below 30 entries or 10 contributing seeds. Full-mission comparisons are descriptive.

`data/illustrations/archived-tracks.json` records the provenance and selection of the examples used in Figure 2. These are illustrations of saved outcomes, separate from the quantitative panel.

## Code map

- `scripts/reproduce.py` computes the release’s reported estimates from the compact evidence.
- `scripts/replay_policy.py` loads an evaluated checkpoint and drives the original trajectory generator on the locked development cases.
- `study/original/` contains the original study, current generation and training/evaluation snapshots, including the donor and full-circle arms.
- `study/heading-width/` contains the original width sweep and interval source.
- `study/full-mission/` contains the shared-allowance integrator, worker and full-mission analysis sources.
- `tools/` contains the allowlisted extractors used when packaging the release. Their input is the original study archive. Follow the README to reproduce the paper using the public inputs.
