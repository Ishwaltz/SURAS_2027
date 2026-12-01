"""Rerun a saved controller on the registered development panel using the archived integrators."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from reproduce import METRICS, SEEDS, registered_cases
from support import DATA, ROOT, STEPS, WIDTHS, read, save_csv, verify_manifest

ORIGINAL = (*WIDTHS, "heading", "moving", "route")
FULL = ("narrow", "broad", "los", "endpoint")


def load_policy(arm, seed, steps):
    import torch
    from stable_baselines3 import SAC

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    member = f"{seed}/policy-{steps}.zip"
    record = read(ROOT / "provenance/policy-checkpoint-receipts.json")[f"{arm}/{member}"]
    with ZipFile(ROOT / f"checkpoints/{arm}.zip") as bundle:
        payload = bundle.read(member)
    assert sha256(payload).hexdigest() == record["sha256"]
    model = SAC.load(BytesIO(payload), device="cpu", print_system_info=False)
    assert (model.seed, model.num_timesteps, model._n_updates) == (seed, steps, record["updates"])
    assert all(torch.isfinite(tensor).all() for tensor in model.policy.state_dict().values())
    return model


def engine(arm):
    if arm in FULL:
        sys.path.insert(0, str(ROOT / "study/full-mission"))
        from mission_env import OceanStore, configure_study, trajectory

        configure_study(ROOT / "study/full-mission/vendor/study")
    else:
        sys.path.insert(0, str(ROOT / "study/original/snapshot/revision/reviewer-response"))
        from control_env import OceanStore, trajectory
    return OceanStore, trajectory


def replay(store, trajectory, case, model, guide):
    rollout = trajectory(store, case)
    obs, _, done, info = next(rollout)
    decisions = 0
    while not done:
        action = guide(obs, case, info) if model is None else model.predict(obs, deterministic=True)[0]
        obs, _, done, info = rollout.send(action)
        decisions += 1
    return info, decisions


def guide_controller(arm):
    # Import only guidance functions. The full-mission integrator is loaded first
    # and retains its own pinned dynamics modules.
    sys.path.insert(0, str(ROOT / "study/original/snapshot/revision/reviewer-response"))
    from control_env import guidance, los_action

    def act(obs, case, info):
        if arm == "endpoint":
            return guidance(obs, 2.4)
        goal = info["leg_index"]
        points = case["points"]
        return los_action(obs, points[goal-1], points[goal],
                          (info["east_m"], info["north_m"]), 2.4, 25.0)

    return act


def expected_outcomes(arm, steps, seed):
    path = "full-mission/route-metrics.npz" if arm in FULL else "single-goal/route-outcomes.npz"
    with np.load(DATA / path) as archive:
        if arm in FULL:
            index = np.flatnonzero((archive["arms"] == arm) & (archive["steps"] == steps) & (archive["seeds"] == seed)).item()
            metric_names = list(archive["metric_names"])
            metrics = archive["metrics"][index, :, :][:, [metric_names.index(name) for name in METRICS]]
        else:
            index = tuple(list(archive[key]).index(value) for key, value in (("arms", arm), ("steps", steps), ("seeds", seed)))
            metrics = None
        return archive["gates"][index], archive["cause_names"][archive["termination"][index]], metrics


def calculate_metrics(info, case):
    from math import dist

    legs = info["legs"]
    reference_km = sum(dist(a, b) for a, b in zip(case["points"], case["points"][1:])) / 1000
    captured = [leg["min_goal_m"] for leg in legs if leg["cause"] == "success"]
    return dict(zip(METRICS, (
        info["path_m"], info["effort"], info["effort"] / reference_km if info["complete"] else None,
        info["elapsed_s"], info["cross_track_rms_m"], sum(captured) / len(captured) if captured else None,
    ), strict=True))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*ORIGINAL, *FULL))
    parser.add_argument("--seed", type=int, choices=SEEDS, default=71001)
    parser.add_argument("--steps", type=int, choices=STEPS, default=1000000)
    parser.add_argument("--case", help="Run one existing case ID. By default, run all 1,536 registered cases.")
    parser.add_argument("--output", type=Path, help="Target CSV. Defaults to reproduced/rollouts/.")
    parser.add_argument("--verify-only", action="store_true", help="Check inputs and load the controller, without rolling out any case.")
    args = parser.parse_args()
    verify_manifest()
    cases = registered_cases()
    selected = [(i, c) for i, c in enumerate(cases) if args.case is None or c["id"] == args.case]
    if not selected:
        parser.error("case ID does not exist in the registered development panel")
    guide = args.arm in {"los", "endpoint"}
    seed, steps = (0, 0) if guide else (args.seed, args.steps)
    model = None if guide else load_policy(args.arm, seed, steps)
    sys.path.insert(0, str(ROOT / "study/original/snapshot/revision/guidance"))
    OceanStore, trajectory = engine(args.arm)
    store = OceanStore(DATA / "ocean/development", splits=("development",))
    guidance = guide_controller(args.arm) if guide else None
    old_gates, old_causes, old_metrics = expected_outcomes(args.arm, steps, seed)
    if args.verify_only:
        if model is not None:
            action, _ = model.predict(np.zeros(model.observation_space.shape, dtype=np.float32), deterministic=True)
            assert action.shape == (2,) and np.isfinite(action).all()
        print("PASS: archived inputs and controller loaded for CPU replay. No routes executed.")
        return

    rows = []
    for index, case in selected:
        info, decisions = replay(store, trajectory, case, model, guidance)
        computed = calculate_metrics(info, case)
        outcome_match = info["gates"] == old_gates[index] and info["termination"] == old_causes[index]
        metric_match = None if old_metrics is None else bool(np.allclose(
            [float("nan") if value is None else value for value in computed.values()],
            old_metrics[index], rtol=1e-6, atol=1e-6, equal_nan=True,
        ))
        rows.append(dict(
            case=case["id"], arm=args.arm, steps=steps, seed=seed, decisions=decisions,
            gates=info["gates"], termination=info["termination"], archived_gates=old_gates[index],
            archived_termination=old_causes[index], outcome_matches=bool(outcome_match),
            metrics_match_tolerance=metric_match, **computed,
        ))
    suffix = f"-{args.case}" if args.case else ""
    output = args.output or Path(f"reproduced/rollouts/{args.arm}-{seed}-{steps}{suffix}.csv")
    save_csv(output, rows)
    outcomes = sum(row["outcome_matches"] for row in rows)
    metrics = sum(row["metrics_match_tolerance"] is True for row in rows)
    print(f"Archived outcome matches: {outcomes}/{len(rows)}")
    if old_metrics is not None:
        print(f"Archived metric matches within tolerance: {metrics}/{len(rows)}")
    print(output.resolve())
    if outcomes != len(rows) or (old_metrics is not None and metrics != len(rows)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

