"""Regenerate the SURAS 2027 tables, quantitative figures and audit from archived data."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from statistics_audit import verify
from support import CASES_SHA256, DATA, STEPS, WIDTHS, digest, read, save_csv, save_json, table, verify_manifest

SEEDS = np.arange(71001, 71031)
METRICS = (
    "path_m", "effort_s", "completed_cost_effort_per_reference_km",
    "time_s", "tracking_rms_m", "captured_goal_min_mean_m",
)


def registered_cases():
    path = DATA / "registered/development-cases.json"
    assert digest(path) == CASES_SHA256
    cases = read(path)
    assert len(cases) == len({case["id"] for case in cases}) == 1536
    assert {case["scope"] for case in cases} == {"development"}
    return cases


def single_goal(out, cases):
    with np.load(DATA / "single-goal/route-outcomes.npz") as archive:
        gates = archive["gates"]
        bins = archive["entry_bin"]
        arms = list(archive["arms"])
        assert list(archive["steps"]) == list(STEPS)
        np.testing.assert_array_equal(archive["seeds"], SEEDS)
        np.testing.assert_array_equal(archive["case_ids"], [case["id"] for case in cases])
        assert gates.shape == (8, 2, 30, 1536) and (gates <= 9).all()
        assert np.array_equal(archive["termination"] == 0, gates == 9)
        assert arms[:6] == [*WIDTHS, "heading"] and bins.shape == (6, 2, 30, 1536, 9)

    seed_rows, change_rows, capture_rows = [], [], []
    group = {}
    captured_last = gates == 9
    for ai, arm in enumerate(arms):
        counts = captured_last[ai].sum(axis=-1)
        group[arm] = dict(zip(STEPS, counts.mean(axis=1) / len(cases) * 100, strict=True))
        for bi, step in enumerate(STEPS):
            for si, seed in enumerate(SEEDS):
                seed_rows.append(dict(
                    arm=arm, steps=step, seed=seed, attempted=len(cases),
                    first_gate=int((gates[ai, bi, si] > 0).sum()),
                    completed=int(counts[bi, si]), completion_pct=counts[bi, si] / len(cases) * 100,
                ))
        for si, seed in enumerate(SEEDS):
            change_rows.append(dict(
                arm=arm, seed=seed, completion_500k_pct=counts[0, si] / len(cases) * 100,
                completion_1m_pct=counts[1, si] / len(cases) * 100,
                change_pp=(counts[1, si] - counts[0, si]) / len(cases) * 100,
            ))

    reference = {
        (r["arm"], int(r["steps"]), int(r["seed"])): int(r["completed"])
        for r in table(DATA / "statistics/width-study/per-seed-results.csv")
    }
    for row in seed_rows:
        key = row["arm"], row["steps"], row["seed"]
        if key in reference:
            assert row["completed"] == reference[key], key

    # The newly active leg uses the previous leg's actual final state.
    # A leg which was never activated contributes neither to numerator nor denominator.
    for ai, arm in enumerate(arms[:6]):
        for bi, step in enumerate(STEPS):
            captured = np.arange(9)[None, None, :] < gates[ai, bi, :, :, None]
            assert np.all((bins[ai, bi] <= 11) == (
                np.arange(9)[None, None, :] <= gates[ai, bi, :, :, None]
            ))
            for population, legs in (("all", slice(None)), ("initial", slice(0, 1)), ("later", slice(1, 9))):
                for index in range(12):
                    entered = bins[ai, bi, :, :, legs] == index
                    total = int(entered.sum())
                    successes = int((entered & captured[:, :, legs]).sum())
                    seeds = int(entered.any(axis=(1, 2)).sum())
                    capture_rows.append(dict(
                        arm=arm, steps=step, population=population, low_deg=index*15,
                        high_deg=(index+1)*15, entered=total, captured=successes,
                        unique_seeds=seeds, sparse=total < 30 or seeds < 10,
                        capture_fraction=successes / total if total else None,
                    ))

    archived_bins = {
        (row["arm"], int(row["steps"]), int(row["bin_low_deg"])): row
        for row in table(DATA / "statistics/width-study/conditional-capture-by-heading-bin.csv")
    }
    for row in capture_rows:
        if row["population"] == "all":
            old = archived_bins[row["arm"], row["steps"], row["low_deg"]]
            assert (row["entered"], row["captured"], row["unique_seeds"]) == (
                int(old["entered"]), int(old["captured"]), int(old["contributing_seeds"])
            )

    # Paper Table 1. Fractions remain full precision in CSV.
    save_csv(out / "tables/table-1-width-completion.csv", [
        dict(arm=arm, reset_half_width_deg=width, completion_500k_pct=group[arm][500000],
             completion_1m_pct=group[arm][1000000])
        for arm, width in WIDTHS.items()
    ])
    save_csv(out / "diagnostics/single-goal-completion-by-seed.csv", seed_rows)
    save_csv(out / "diagnostics/single-goal-budget-change-by-seed.csv", change_rows)
    save_csv(out / "diagnostics/capture-by-heading-bin.csv", capture_rows)

    first = [row for row in capture_rows if row["arm"] == "rest" and row["steps"] == 1000000
             and row["population"] == "initial"]
    later = {
        row["arm"]: [row["captured"], row["entered"]]
        for row in capture_rows if row["steps"] == 1000000 and row["population"] == "later"
        and row["low_deg"] == 120 and row["arm"] in {"rest", "uniform"}
    }
    assert (sum(r["captured"] for r in first), sum(r["entered"] for r in first)) == (46050, 46080)
    assert later == {"rest": [6085, 14362], "uniform": [32750, 32818]}
    assert np.isclose(group["rest"][1000000], 6503 / 46080 * 100, rtol=0, atol=1e-12)
    return group, {"narrow_initial_captured_entered": [46050, 46080], "later_120_to_135_deg": later}


def metric_means(matrix, mask, metric_names):
    result = {}
    for fi, name in enumerate(metric_names):
        values = matrix[:, :, fi][mask]
        values = values[np.isfinite(values)]
        result[name] = float(values.mean()) if len(values) else None
    return result


def full_mission(out, cases):
    with np.load(DATA / "full-mission/route-metrics.npz") as archive:
        arms, steps, seeds = (archive[k] for k in ("arms", "steps", "seeds"))
        gates, termination = (archive[k] for k in ("gates", "termination"))
        metrics, metric_names = (archive[k] for k in ("metrics", "metric_names"))
        cause_names = archive["cause_names"]
        np.testing.assert_array_equal(archive["case_ids"], [case["id"] for case in cases])
        closest = archive["closest_goal_m"]
        assert closest.shape == (122, 1536, 9)
    assert gates.shape == termination.shape == (122, 1536)
    completed = gates == 9
    assert np.array_equal(completed, termination == 0)
    assert np.array_equal(np.isfinite(metrics[:, :, list(metric_names).index(METRICS[2])]), completed)
    group, table3, detail, gate_capture, failures, site_date, per_seed = {}, [], [], [], [], [], []
    month_rows, paired, changes = [], [], []
    categories = [(arm, step) for step in STEPS for arm in ("narrow", "broad")]
    categories += [("los", 0), ("endpoint", 0)]
    months = np.array([case["date"][:7] for case in cases])
    blocks = defaultdict(list)
    for index, case in enumerate(cases):
        blocks[(case["location"], case["date"])].append(index)
    assert len(blocks) == 192 and set(map(len, blocks.values())) == {8}
    guides = {arm: np.flatnonzero((arms == arm) & (steps == 0)).item() for arm in ("los", "endpoint")}
    assert all(completed[i].all() for i in guides.values())

    ref = {
        (row["arm"], int(row["steps"]), int(row["seed"])): int(row["completed"])
        for row in table(DATA / "full-mission/reference/per-seed-completion.csv")
    }
    for arm, step in categories:
        idx = np.flatnonzero((arms == arm) & (steps == step))
        if step:
            np.testing.assert_array_equal(seeds[idx], SEEDS)
        ok, m = completed[idx], metrics[idx]
        group[arm, step] = ok.mean() * 100
        successful_metrics = metric_means(m, ok, metric_names)
        table3.append(dict(
            arm=arm, steps=step, completed=int(ok.sum()), attempted=ok.size,
            completion_pct=group[arm, step],
            **{name: successful_metrics[name] for name in METRICS},
        ))
        for i in idx:
            assert int(completed[i].sum()) == ref.get((arm, step, int(seeds[i])), len(cases) if step == 0 else -1)
            per_seed.append(dict(
                arm=arm, steps=step, seed=int(seeds[i]), completed=int(completed[i].sum()),
                attempted=len(cases), completion_pct=completed[i].mean()*100,
            ))
        for code, name in enumerate(cause_names):
            failures.append(dict(arm=arm, steps=step, cause=name, attempts=int((termination[idx] == code).sum())))
        for gate in range(1, 10):
            selected = gates[idx] >= gate - 1
            gate_capture.append(dict(
                arm=arm, steps=step, gate=gate, activated=int(selected.sum()),
                captured=int((gates[idx] >= gate).sum()), attempted=ok.size,
            ))
        for key, filt in (("all", np.ones(ok.shape, dtype=bool)), ("completed", ok), ("failed", ~ok)):
            detail.append(dict(
                arm=arm, steps=step, population=key, attempts=int(filt.sum()),
                **metric_means(m, filt, metric_names),
            ))
        for month in sorted(set(months)):
            sel = months == month
            assert sel.sum() == 384
            month_rows.append(dict(
                month=month, arm=arm, steps=step, completed=int(ok[:, sel].sum()),
                attempted=ok[:, sel].size, completion_pct=ok[:, sel].mean()*100,
                **metric_means(m[:, sel], ok[:, sel], metric_names),
            ))
        for (location, date), cols in sorted(blocks.items()):
            keep = ok[:, cols]
            for population, mask in (("completed", keep), ("failed", ~keep)):
                site_date.append(dict(
                    arm=arm, steps=step, location=location, date=date, population=population,
                    completed=int(keep.sum()), attempted=keep.size, in_population=int(mask.sum()),
                    **metric_means(m[:, cols], mask, metric_names),
                ))
        if step:
            for name, guide in guides.items():
                mask = ok & completed[guide]
                differences = m - metrics[guide]
                paired.append(dict(
                    arm=arm, steps=step, guide=name, both_completed=int(mask.sum()),
                    completion_gap_pp=100*(ok.mean()-completed[guide].mean()),
                    **metric_means(differences, mask, metric_names),
                ))

    for arm in ("narrow", "broad"):
        before, after = [
            completed[(arms == arm) & (steps == step)].sum(axis=1) for step in STEPS
        ]
        for seed, k, m in zip(SEEDS, before, after, strict=True):
            changes.append(dict(arm=arm, seed=int(seed), completion_500k_pct=100*k/len(cases),
                                completion_1m_pct=100*m/len(cases), change_pp=100*(m-k)/len(cases)))

    monthly_table = []
    for month in sorted(set(months)):
        row = {"month": str(month)}
        for arm, step in [*categories[:4], ("los", 0)]:
            row[f"{arm}_{step}_completion_pct"] = next(
                r["completion_pct"] for r in month_rows
                if (r["month"], r["arm"], r["steps"]) == (month, arm, step)
            )
        monthly_table.append(row)

    save_csv(out / "tables/table-3-full-mission-operating-metrics.csv", table3)
    save_csv(out / "tables/table-4-completion-by-hycom-month.csv", monthly_table)
    for name, rows in (
        ("full-mission-completion-by-seed", per_seed), ("full-mission-budget-change-by-seed", changes),
        ("full-mission-metrics-by-status", detail), ("full-mission-metrics-by-month", month_rows),
        ("full-mission-metrics-by-site-date", site_date), ("full-mission-matched-success-comparisons", paired),
        ("full-mission-gate-capture", gate_capture), ("full-mission-terminations", failures),
    ):
        save_csv(out / f"diagnostics/{name}.csv", rows)

    # Cross-check the calculations against the original archived summaries.
    old = {
        (r["arm"], int(r["steps"])): r for r in table(DATA / "full-mission/reference/overall-by-status.csv")
        if r["status"] == "completed"
    }
    for row in table3:
        reference = old[row["arm"], row["steps"]]
        assert row["completed"] == int(reference["completed"])
        for name in METRICS:
            assert np.isclose(row[name], float(reference[f"{name}_mean"]), rtol=0, atol=1e-9)
    totals = Counter()
    for row in failures:
        if row["cause"] != "success":
            totals[row["cause"]] += row["attempts"]
    assert totals == {"timeout": 10863, "operating_boundary": 215, "effort_exhaustion": 0, "data_edge": 0}
    max_effort = float(metrics[:, :, list(metric_names).index("effort_s")].max())
    assert round(max_effort, 2) == 691.05
    at_1m = [completed[(arms == arm) & (steps == 1000000)].mean(axis=1) for arm in ("narrow", "broad")]
    wins = [int((at_1m[0] > at_1m[1]).sum()), int((at_1m[1] > at_1m[0]).sum())]
    assert wins == [15, 15]
    return group, {
        "failed_attempts_by_cause": dict(totals), "failed_attempts": sum(totals.values()),
        "maximum_effort_proxy_s": max_effort, "allowance_proxy_s": 911.25,
        "1m_narrow_broad_seed_wins": wins, "1m_narrow_broad_worst_seed_pct": [100 * float(a.min()) for a in at_1m],
        "1m_matched_success_vs_los": [p for p in paired if p["steps"] == 1000000 and p["guide"] == "los"],
    }


def original_rule_efficiency(out):
    source = table(DATA / "original-rule/paired-versus-guidance.csv")
    grouped = defaultdict(list)
    for row in source:
        grouped[row["arm"], int(row["steps"]), row["reference"]].append(row)
    rows = []
    for (arm, step, guide), rs in sorted(grouped.items()):
        row = dict(arm=arm, steps=step, guide=guide,
                   matched_success_pairs=sum(int(r["common_successes"]) for r in rs))
        for name in ("path_m", "time_s", "effort_s", "tracking_rms_m", "completion_effort_per_reference_km"):
            values = [float(r[f"{name}_difference_mean"]) for r in rs if r[f"{name}_difference_mean"]]
            row[f"{name}_equal_seed_change"] = float(np.mean(values)) if values else None
        rows.append(row)
    save_csv(out / "diagnostics/original-rule-matched-success-comparisons.csv", rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced"))
    args = parser.parse_args()
    start = perf_counter()
    checked = verify_manifest()
    cases = registered_cases()
    original, heading_check = single_goal(args.output, cases)
    mission, mission_check = full_mission(args.output, cases)
    rows = [
        dict(arrangement=arm, completion_500k_pct=original[arm][500000],
             completion_1m_pct=original[arm][1000000])
        for arm in ("heading", "moving", "route")
    ]
    rows.extend(dict(arrangement=f"full_mission_{arm}", completion_500k_pct=mission[arm, 500000],
                     completion_1m_pct=mission[arm, 1000000]) for arm in ("narrow", "broad"))
    save_csv(args.output / "tables/table-2-training-arrangements.csv", rows)
    original_rule_efficiency(args.output)
    statistics = verify()
    save_json(args.output / "diagnostics/statistics-audit.json", statistics)
    save_json(args.output / "diagnostics/paper-audit.json", {
        "status": "PASS", "hashed_release_files": checked, "registered_development_cases": len(cases),
        "heading_diagnostics": heading_check, "full_mission_diagnostics": mission_check,
    })
    from figures import render
    render(args.output)
    print(f"PASS: {checked} hashes, four tables, two figures, interval and development-outcome checks.")
    print(f"Output: {args.output.resolve()} ({perf_counter()-start:.1f} seconds)")


if __name__ == "__main__":
    main()

