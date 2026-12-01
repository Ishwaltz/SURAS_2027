"""Deterministic scenario construction. All coordinates are local meters, east then north."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from navigation import NavigationEnv, baseline_action
from ocean import Field, OceanStore


def make_case(store, cfg, rng, split, horizon, block, family, purpose, number):
    mission = cfg["mission"][horizon]
    duration = mission["duration_s"]
    times = np.asarray(store.times(block), dtype=float)
    if times[-1]-times[0] <= duration + 2:
        raise ValueError(f"Archive block {block} has insufficient time margin")
    start = rng.uniform(-cfg["mission"]["start_box_half_width_m"], cfg["mission"]["start_box_half_width_m"], 2)
    bearing = rng.uniform(-math.pi, math.pi)
    dist = rng.uniform(*mission["distance_range_m"])
    heading_error = rng.uniform(-cfg["mission"]["heading_error_rad"],cfg["mission"]["heading_error_rad"])
    return dict(scenario=f"{purpose}-{split}-{horizon}-{number:07d}", number=int(number), split=split, block=str(block),
                family=family, purpose=purpose, horizon=horizon, severity=1.0,
                start_east_m=float(start[0]), start_north_m=float(start[1]),
                goal_east_m=float(start[0]+dist*math.sin(bearing)), goal_north_m=float(start[1]+dist*math.cos(bearing)),
                initial_heading_rad=float(bearing+heading_error), duration_s=duration,
                effort_limit_s=.75*duration, operating_radius_m=2.*dist+20.,
                goal_radius_m=cfg["mission"]["goal_radius_m"], start_s=float(rng.uniform(times[0]+1,times[-1]-duration-1)),
                field_seed=int(rng.integers(0,2**53)), save_trace=False)


class FieldFactory:
    def __init__(self, cfg, splits=None):
        self.store=OceanStore(Path(cfg["data_dir"]),splits=splits)

    def __call__(self, s):
        return Field(self.store,s["block"],s["start_s"],s["family"],s["field_seed"],s["duration_s"],severity=s["severity"])


class TrainingCases:
    def __init__(self,cfg,recipe,seed,store):
        self.cfg,self.recipe,self.seed,self.store=cfg,recipe,seed,store

    def __call__(self,rng):
        # Address by episode identity. No field randomness is consumed by a step.
        number=int(rng.integers(0,2**53))
        local=np.random.default_rng(np.random.SeedSequence([self.seed,number,117]))
        blocks=self.store.blocks("train")
        horizon=("short","long")[local.integers(2)]
        return make_case(self.store,self.cfg,local,"train",horizon,blocks[local.integers(len(blocks))],
                         self.recipe,"training",number)


def training_env(cfg,recipe,seed):
    f=FieldFactory(cfg,splits=("train",))
    return NavigationEnv(TrainingCases(cfg,recipe,seed,f.store),f)


def explicit_only(rng):
    raise ValueError("Evaluation requires an explicit manifest case")


def evaluation_env(cfg):
    return NavigationEnv(explicit_only,FieldFactory(cfg,splits=("train",) if cfg["pilot"] else None))


def outcome(info):
    cause=info["termination_cause"]
    return dict(success=int(cause=="success"),termination=cause,elapsed_s=float(info["elapsed_s"]),
                path_length_m=float(info["path_length_m"]),goal_distance_m=float(info["goal_distance_m"]),
                effort=float(info["control_effort"]),saturation=float(info["saturation_fraction"]))


def location(env):
    return list(map(float,env.position_en()))


def manifest(cfg,pilot):
    store=OceanStore(Path(cfg["data_dir"]),splits=("train",) if pilot else None)
    rows=[]
    groups=[("train","pilot",cfg["pilot_cases"])] if pilot else [
        ("validation","validation",cfg["validation_cases"]),("test","full",cfg["test_cases"]),
        ("test","severity",cfg["severity_cases"])]
    purpose_entropy={"pilot":11,"validation":22,"full":33,"severity":44}
    for split,purpose,n in groups:
        blocks=store.blocks(split)
        for hi,horizon in enumerate(("short","long")):
            for i in range(n):
                rng=np.random.default_rng(np.random.SeedSequence([cfg["scenario_seed"],purpose_entropy[purpose],hi,i]))
                row=make_case(store,cfg,rng,split,horizon,blocks[i%len(blocks)],"HPG",purpose,i)
                row["save_trace"]=i<min(2,len(blocks))
                families=["HPG","ALT"] if purpose=="full" else ["HPG"]
                levels=[0,.5,1,1.5] if purpose=="severity" else [1.]
                for family in families:
                    for severity in levels:
                        rows.append(dict(row,family=family,severity=severity))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    cfg=json.loads(a.config.read_text())
    contents=json.dumps(manifest(cfg,cfg["pilot"]),indent=2,allow_nan=False).encode()
    if a.output.exists() and a.output.read_bytes()!=contents:
        raise FileExistsError("Different frozen manifest exists")
    a.output.write_bytes(contents)
    print(a.output,hashlib.sha256(contents).hexdigest())
