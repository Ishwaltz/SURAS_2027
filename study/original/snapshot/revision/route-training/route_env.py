"""Continuous route training and evaluation using the verified route integrator."""
from pathlib import Path
import sys
import numpy as np
import gymnasium as gym

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/"outputs/study"))
from ocean import Field, OceanStore
from navigation import NavigationEnv
from kernel import trajectory

TURNS = [0,60,-90,120,-60,90,-90,120,-60]


def make_route(store, block, rng, identity):
    start = rng.uniform(-1200,1200,2)
    bearing = float(rng.uniform(-np.pi,np.pi))
    heading = bearing + float(rng.uniform(-.5,.5))
    length = float(rng.uniform(115,145))
    mirror = int(rng.choice([-1,1]))
    times = store.times(block)
    points = [start.tolist()]
    for turn in TURNS:
        bearing += mirror*np.deg2rad(turn)
        points.append((np.asarray(points[-1])+length*np.array([np.sin(bearing),np.cos(bearing)])).tolist())
    return dict(id=identity,block=block,start_s=float(rng.uniform(times[0]+2,times[-1]-1215-2)),
                field_seed=int(rng.integers(0,2**53)),heading=heading,leg_length_m=length,points=points)


class RouteEnv(gym.Env):
    def __init__(self, data_dir, split, training_seed=0):
        self.store = OceanStore(Path(data_dir),splits=(split,))
        self.split = split
        self.training_seed = training_seed
        base = NavigationEnv(None,None)
        self.action_space = base.action_space
        self.observation_space = base.observation_space
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            case = options["case"]
        else:
            number = int(self.np_random.integers(0,2**53))
            rng = np.random.default_rng(np.random.SeedSequence([self.training_seed,number,4401]))
            blocks = self.store.blocks(self.split)
            case = make_route(self.store,blocks[int(rng.integers(len(blocks)))],rng,f"train-route-{self.training_seed}-{number}")
        self.scenario = case
        self.generator = trajectory(self.store,case)
        self.history = []
        self.done = False
        obs,_,_,info = next(self.generator)
        return obs,info

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the completed route")
        self.history.append(np.asarray(action).copy())
        obs,reward,self.done,info = self.generator.send(action)
        return obs,reward,self.done and info["termination_cause"]!="data_edge",self.done and info["termination_cause"]=="data_edge",info

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("generator",None)
        return state

    def __setstate__(self,state):
        self.__dict__.update(state)
        if hasattr(self,"scenario"):
            self.generator=trajectory(self.store,self.scenario)
            next(self.generator)
            for action in self.history:
                self.generator.send(action)


def training_env(cfg, recipe, seed):
    if recipe != "HPG":
        raise ValueError("The locked route experiment trains full-mixture SAC")
    return RouteEnv(cfg["data_dir"],"train",seed)
