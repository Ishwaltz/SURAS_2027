"""Full-circle goal-relative reset; same latent draws/context stream as donors."""
from extension_common import base
from entry_training import EntryEnv
from dataclasses import replace
from math import atan2,pi

class UniformHeadingEnv(EntryEnv):
    def __init__(self,data_dir,bank_path,training_seed):
        super().__init__(data_dir,bank_path,'uniform',training_seed)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed,options=options)
        bearing=atan2(self.goal[0]-self.start[0],self.goal[1]-self.start[1])
        latent_error=self.state.heading-bearing
        error=2*pi*latent_error
        if not -pi-1e-12<=error<pi+1e-12:raise ValueError('Uniform reset support invalid')
        self.state=replace(self.state,heading=bearing+error)
        self.scenario.update(initial_heading_rad=self.state.heading,goal_bearing_rad=bearing,
            initial_goal_relative_heading_rad=error,uniform_latent_draw=latent_error+.5,
            reset_distribution='uniform_goal_relative_full_circle_at_rest')
        assert all(getattr(self.state,k)==0. for k in ('u','v','r','rpm','fin'))
        return self._observation(),self._info('running')
