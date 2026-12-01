"""Single-process SB3 SAC. Immutable policy snapshots and one rolling full recovery state."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import time
import traceback

import cloudpickle
import gymnasium as gym
import numpy as np
import psutil
import torch
from stable_baselines3 import SAC


def atomic_json(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def append_event(path, **fields):
    with path.open("a", encoding="utf8") as stream:
        print(json.dumps(dict(time_utc=time.time(), **fields), allow_nan=False), file=stream)


class EpisodeLog(gym.Wrapper):
    def __init__(self, env, out):
        super().__init__(env)
        self.out = out.resolve()
        self.total_reward = 0.

    def reset(self, **kwargs):
        self.total_reward = 0.
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, ended, truncated, info = self.env.step(action)
        self.total_reward += float(reward)
        if ended or truncated:
            append_event(self.out/"training-episodes.jsonl", event="episode",
                         scenario=self.env.unwrapped.scenario, reward=self.total_reward,
                         termination=info["termination_cause"], elapsed_s=info["elapsed_s"],
                         goal_distance_m=info["goal_distance_m"], effort=info["control_effort"])
        return obs,reward,ended,truncated,info


def fingerprint(cfg, recipe, seed):
    h = hashlib.sha256(json.dumps([cfg, recipe, seed], sort_keys=True).encode())
    for name in ("train.py", "navigation.py", "vehicle.py", "ocean.py", "cases.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    base=Path(cfg["data_dir"])
    records=json.loads((base/"training_manifest.json").read_text())["blocks"]
    for record in sorted((r for r in records if r["split"]=="train"),key=lambda r:r["id"]):
        path=base/record["cache"]
        h.update(record["id"].encode())
        h.update(record["sha256"].encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def save_state(model, out, mark, signature):
    n = model.num_timesteps
    stage = out / "writing"
    stage.mkdir(exist_ok=True)
    model.save(stage / "policy.zip")
    model.save_replay_buffer(stage / "replay.pkl")
    with (stage / "env.pkl").open("wb") as stream:
        cloudpickle.dump(model.get_env(), stream)
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
           torch.cuda.get_rng_state_all() if model.device.type == "cuda" else None)
    with (stage / "rng.pkl").open("wb") as stream:
        pickle.dump(rng, stream)
    journal=out/"training-episodes.jsonl"
    atomic_json(stage / "state.json", dict(steps=n, signature=signature, updates=model._n_updates,
                                          episode_bytes=journal.stat().st_size if journal.exists() else 0))
    if mark:
        tmp = out / "policy.tmp"
        shutil.copyfile(stage / "policy.zip", tmp)
        os.replace(tmp, out / f"policy-{n}.zip")
    dest = out / f"recovery-{n}"
    if dest.exists():
        # Keep an orphan from a crash between publishing a directory and its pointer.
        dest.rename(out / f"uncommitted-{n}-{time.time_ns()}")
    stage.rename(dest)
    atomic_json(out / "latest.json", dict(directory=dest.name, steps=n))
    # These are transient copies from this run only. Permanent milestone policies are separate.
    for old in out.glob("recovery-*"):
        if old != dest and old.name.removeprefix("recovery-").isdigit() and not old.is_symlink():
            shutil.rmtree(old)


def load_state(out, signature, device):
    latest = json.loads((out / "latest.json").read_text())
    src = out / f"recovery-{int(latest['steps'])}"
    state = json.loads((src / "state.json").read_text())
    if state["signature"] != signature:
        raise ValueError("Recovery configuration or source differs")
    with (src / "env.pkl").open("rb") as stream:
        env = cloudpickle.load(stream)
    model = SAC.load(src / "policy.zip", env=env, device=device, force_reset=False)
    model.load_replay_buffer(src / "replay.pkl")
    with (src / "rng.pkl").open("rb") as stream:
        py, np_rng, cpu, cuda = pickle.load(stream)
    random.setstate(py)
    np.random.set_state(np_rng)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)
    if model.num_timesteps != latest["steps"] or model._n_updates != state["updates"]:
        raise RuntimeError("Inconsistent recovery state")
    journal=out/"training-episodes.jsonl"
    if journal.exists():
        extent=state["episode_bytes"]
        if journal.stat().st_size<extent:
            raise RuntimeError("Committed episode journal is incomplete")
        if journal.stat().st_size>extent:
            with journal.open("rb+") as stream:
                stream.seek(extent)
                with (out/f"uncommitted-episodes-{time.time_ns()}.jsonl").open("xb") as saved:
                    shutil.copyfileobj(stream,saved)
                stream.truncate(extent)
    return model


def run(args):
    from cases import training_env
    cfg = json.loads(args.config.read_text())
    budget = cfg["budget"]
    marks = sorted({int(budget*f/100) for f in (10, 25, 50, 100)})
    if not cfg.get("pilot", False) and not cfg.get("freeze", {}).get("passed"):
        raise ValueError("Main study requires the verified pilot freeze")
    if not 0 < marks[0] < marks[-1] or args.until and args.until > budget:
        raise ValueError("Invalid checkpoint or stop budget")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    signature = fingerprint(cfg, args.recipe, args.seed)
    torch.set_num_threads(1)
    if (out / "latest.json").exists():
        model = load_state(out, signature, args.device)
        append_event(out / "events.jsonl", event="resumed", steps=model.num_timesteps)
    else:
        if (out / "events.jsonl").exists():
            append_event(out / "events.jsonl", event="restart_before_first_recovery")
        env = EpisodeLog(training_env(cfg, args.recipe, args.seed),out)
        h = cfg["sac"]
        model = SAC("MlpPolicy", env, policy_kwargs={"net_arch":h["layers"]},
                    learning_rate=h["learning_rate"], buffer_size=h["buffer_size"],
                    learning_starts=h["learning_starts"], batch_size=h["batch_size"],
                    gamma=h["gamma"], tau=h["tau"], train_freq=1, gradient_steps=1,
                    seed=args.seed, device=args.device, verbose=0)
        model.save(out / "policy-0.zip")
        append_event(out / "events.jsonl", event="created", steps=0, signature=signature,
                     recipe=args.recipe, seed=args.seed, device=str(model.device))
    limit = args.until or budget
    if model.num_timesteps >= limit:
        if model.num_timesteps in marks and not (out/f"policy-{model.num_timesteps}.zip").exists():
            raise RuntimeError("Committed recovery lacks its policy milestone")
        atomic_json(out/"status.json",dict(phase="complete" if model.num_timesteps==budget else "training",
                    budget=budget,recipe=args.recipe,seed=args.seed,steps=model.num_timesteps,reconciled=True))
        return
    proc = psutil.Process()
    while model.num_timesteps < limit:
        start = model.num_timesteps
        stop = min([m for m in marks if m > start] + [limit, start + cfg["chunk"]])
        # Isolate post-warm-up blocks when recording throughput.
        if start < model.learning_starts < stop:
            stop = model.learning_starts
        clock = time.monotonic()
        cpu = sum(proc.cpu_times()[:2])
        updates = model._n_updates
        model.learn(stop-start, reset_num_timesteps=False, progress_bar=False, log_interval=None)
        duration = time.monotonic()-clock
        if model.num_timesteps != stop:
            raise RuntimeError("Unexpected transition count")
        metrics = dict(steps=stop, start=start, seconds=duration, updates=model._n_updates-updates,
                       transitions_per_second=(stop-start)/duration, cpu_seconds=sum(proc.cpu_times()[:2])-cpu,
                       rss_bytes=proc.memory_info().rss,
                       gpu_peak_bytes=torch.cuda.max_memory_allocated() if model.device.type=="cuda" else 0)
        for key,val in model.logger.name_to_value.items():
            if key.startswith("train/") and np.isscalar(val):
                metrics[key]=float(val)
        append_event(out / "events.jsonl", event="training", **metrics)
        if stop in marks or stop == limit or stop % cfg["recovery_interval"] == 0:
            save_state(model, out, stop in marks, signature)
        atomic_json(out / "status.json", dict(phase="complete" if stop==budget else "training",
                                             budget=budget, recipe=args.recipe, seed=args.seed, **metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recipe", choices=["H","HP","HG","HPG"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=["cpu","cuda"], required=True)
    parser.add_argument("--until", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    lock=(args.out/"training.lock").open("a")
    if sys.platform.startswith("linux"):
        import fcntl
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("This run already has an active training process")
    try:
        run(args)
    except Exception:
        args.out.mkdir(parents=True, exist_ok=True)
        append_event(args.out / "events.jsonl", event="exception", detail=traceback.format_exc())
        sys.exit(1)
