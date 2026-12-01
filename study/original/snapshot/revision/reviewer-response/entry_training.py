"""Single-goal environments with paired training contexts and coupled moving starts."""
from pathlib import Path
from math import atan2,hypot
import hashlib
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"outputs/study"))
from navigation import NavigationEnv
from ocean import OceanStore,Field
from vehicle import State


class OffsetField:
    def __init__(self,store,record):
        self.base=Field(store,record["block"],record["start_s"],"HPG",record["field_seed"],1215.)
        self.offset=record["elapsed"]
    def __call__(self,east,north,time):
        return self.base(east,north,time+self.offset)


class EntryEnv(NavigationEnv):
    def __init__(self,data_dir,bank_path,arm,training_seed):
        self.store=OceanStore(Path(data_dir),splits=("train",))
        self.bank=json.loads(Path(bank_path).read_text())
        assert {r["block"] for r in self.bank}==set(self.store.blocks("train"))
        self.arm,self.training_seed=arm,training_seed
        super().__init__(None,None)

    def reset(self,*,seed=None,options=None):
        import gymnasium as gym
        gym.Env.reset(self,seed=seed)
        index=int(self.np_random.integers(len(self.bank)))
        record=self.bank[index]
        state=record["state"]
        sx,sy=state[:2];gx,gy=record["goal"]
        route=hypot(gx-sx,gy-sy)
        heading=atan2(gx-sx,gy-sy)+float(self.np_random.uniform(-.5,.5))
        self.scenario=dict(scenario=f"bank-{self.arm}-{index}",bank_index=index,block=record["block"],
            start_east_m=sx,start_north_m=sy,goal_east_m=gx,goal_north_m=gy,initial_heading_rad=heading,
            duration_s=135.,goal_radius_m=4.,effort_limit_s=101.25,operating_radius_m=2*record["leg_length_m"]+20)
        self.field=OffsetField(self.store,record)
        self.duration,self.radius,self.max_effort=135.,4.,101.25
        self.start,self.goal=(sx,sy),(gx,gy)
        self.boundary=self.scenario["operating_radius_m"]
        self.state=State(**dict(zip(("east","north","heading","u","v","r","rpm","fin"),state))) if self.arm=="moving" else State(sx,sy,heading,0.,0.,0.,0.,0.)
        self.scenario["potential_rest_heading_rad"]=heading
        self.scenario["initial_heading_rad"]=self.state.heading
        assert 0.<=self.state.rpm<=1525. and abs(self.state.fin)<=np.pi/12+1e-10
        self.current=self.field(sx,sy,0.)
        self.elapsed=self.effort=self.path_length=self.saturated_s=0.
        self.distance=route
        self.done=False
        return self._observation(),self._info("running")
