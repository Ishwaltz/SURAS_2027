"""Heading exposure with stationary dynamics, paired to the existing donor contexts."""
from dataclasses import replace
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REVIEW=HERE.parent/"reviewer-response"
sys.path.insert(0,str(REVIEW))
from entry_training import EntryEnv


class HeadingEnv(EntryEnv):
    def __init__(self,data_dir,bank_path,training_seed):
        super().__init__(data_dir,bank_path,"heading",training_seed)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed,options=options)
        donor=self.bank[self.scenario["bank_index"]]
        self.scenario["potential_rest_heading_rad"]=self.scenario["initial_heading_rad"]
        self.state=replace(self.state,heading=donor["state"][2])
        self.scenario["initial_heading_rad"]=self.state.heading
        assert all(getattr(self.state,key)==0. for key in ("u","v","r","rpm","fin"))
        return self._observation(),self._info("running")
