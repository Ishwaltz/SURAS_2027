"""The sole intervention is uniform goal-relative reset-heading half-width."""
from width_common import base,arm_name
from entry_training import EntryEnv
from dataclasses import replace
from math import atan2,radians,pi

class WidthHeadingEnv(EntryEnv):
    def __init__(self,data_dir,bank_path,training_seed,half_width_deg):
        if half_width_deg not in (45,90,135):raise ValueError('Only registered new widths can train')
        self.half_width_deg=half_width_deg
        super().__init__(data_dir,bank_path,arm_name(half_width_deg),training_seed)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed,options=options)
        bearing=atan2(self.goal[0]-self.start[0],self.goal[1]-self.start[1])
        latent_error=self.state.heading-bearing
        width=radians(self.half_width_deg)
        error=2*width*latent_error
        if not -width-1e-12<=error<width+1e-12:raise ValueError('Heading outside registered support')
        self.state=replace(self.state,heading=bearing+error)
        self.scenario.update(initial_heading_rad=self.state.heading,goal_bearing_rad=bearing,
            initial_goal_relative_heading_rad=error,uniform_latent_draw=latent_error+.5,
            reset_half_width_deg=self.half_width_deg,reset_distribution='uniform_goal_relative_at_rest')
        assert all(getattr(self.state,k)==0. for k in ('u','v','r','rpm','fin'))
        return self._observation(),self._info('running')
