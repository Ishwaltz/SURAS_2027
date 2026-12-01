"""Gymnasium waypoint environment and observation-matched reference guidance."""
from math import atan2, cos, hypot, isfinite, sin

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from field_errors import DomainError
from vehicle import ACTION_DT, FIN_LIMIT, PHYSICS_DT, RPM_LIMIT, State, advance, thrust, to_body


def baseline_action(obs):
    """Request a water-relative velocity using the observed ground goal direction."""
    gx,gy = obs[:2]
    length = hypot(gx,gy)
    if length == 0:
        return np.array([0.,-1.],dtype=np.float32)
    desired_forward = 1.5*gx/length - float(obs[6])*2.5
    desired_starboard = 1.5*gy/length - float(obs[7])*2.5
    yaw_error = atan2(desired_starboard,desired_forward)
    fin = np.clip(4.5*yaw_error-3.*float(obs[8]),-1.,1.)
    target_speed = min(2.4,hypot(desired_forward,desired_starboard))
    measured = hypot(float(obs[4]-obs[6]),float(obs[5]-obs[7]))*2.5
    fraction = np.clip(target_speed/2.5+0.16*(target_speed-measured),0.12,1.)
    return np.array([fin,2.*fraction-1.],dtype=np.float32)


class NavigationEnv(gym.Env):
    """Angles run clockwise from north; the field uses east/north metres and m/s."""
    metadata = {"render_modes":[]}

    def __init__(self,scenario_factory,field_factory, *, physics_dt=PHYSICS_DT):
        super().__init__()
        if not 0 < physics_dt <= PHYSICS_DT:
            raise ValueError("Invalid dynamics step")
        self.physics_dt = physics_dt
        self.scenario_factory = scenario_factory
        self.field_factory = field_factory
        self.action_space = spaces.Box(-1.,1.,(2,),np.float32)
        self.observation_space = spaces.Box(-np.inf,np.inf,(14,),np.float32)
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        s = options["scenario"] if options and "scenario" in options else self.scenario_factory(self.np_random)
        self.scenario = dict(s)
        self.field = self.field_factory(self.scenario)
        self.duration = float(s["duration_s"])
        self.radius = float(s.get("goal_radius_m",4.))
        self.max_effort = float(s.get("effort_limit_s",0.75*self.duration))
        self.start = float(s["start_east_m"]),float(s["start_north_m"])
        self.goal = float(s["goal_east_m"]),float(s["goal_north_m"])
        route = hypot(self.goal[0]-self.start[0],self.goal[1]-self.start[1])
        self.boundary = float(s.get("operating_radius_m",2.*route+20))
        if not all(map(isfinite,(*self.start,*self.goal,self.duration,self.radius,self.max_effort,self.boundary,float(s["initial_heading_rad"])))):
            raise ValueError("Nonfinite scenario")
        if min(self.duration,self.radius,self.max_effort,self.boundary)<=0 or route<=self.radius:
            raise ValueError("Invalid mission bounds or trivial goal")
        self.state = State(*self.start,float(s["initial_heading_rad"]),0.,0.,0.,0.,0.)
        self.current = self.field(*self.start,0.)
        self.elapsed = self.effort = self.path_length = self.saturated_s = 0.
        self.distance = route
        self.done = False
        return self._observation(),self._info("running")

    def position_en(self):
        return self.state.east,self.state.north

    def _observation(self):
        s = self.state
        bg = to_body(self.goal[0]-s.east,self.goal[1]-s.north,s.heading)
        bc = to_body(*self.current,s.heading)
        scale = 30.+self.distance
        return np.array([
            bg[0]/scale,bg[1]/scale,cos(s.heading),sin(s.heading),
            (s.u+bc[0])/2.5,(s.v+bc[1])/2.5,bc[0]/2.5,bc[1]/2.5,
            s.r,s.rpm/RPM_LIMIT,s.fin/FIN_LIMIT,
            thrust(s.rpm,hypot(s.u,s.v))/110.,
            max(0.,self.duration-self.elapsed)/100.,
            max(0.,self.max_effort-self.effort)/100.
        ],dtype=np.float32)

    def _info(self,cause):
        return dict(termination_cause=cause,elapsed_s=self.elapsed,
                    path_length_m=self.path_length,goal_distance_m=self.distance,
                    control_effort=self.effort,
                    saturation_fraction=self.saturated_s/self.elapsed if self.elapsed else 0.,
                    east_m=self.state.east,north_m=self.state.north,
                    rpm=self.state.rpm,rudder_rad=self.state.fin,
                    effort_fraction=self.effort/self.max_effort)

    def step(self,action):
        if self.done:
            raise RuntimeError("Reset before stepping a finished mission")
        a = np.asarray(action,dtype=float)
        if a.shape!=(2,) or not np.isfinite(a).all():
            raise ValueError("Expected two finite actions")
        rudder,shaft = np.clip(a,-1.,1.)
        cmd = float(rudder)*FIN_LIMIT,float(shaft+1.)*RPM_LIMIT/2.
        saturated = max(abs(rudder),abs(shaft))>=0.99
        before_distance,before_effort,before_time = self.distance,self.effort,self.elapsed
        until = min(self.elapsed+ACTION_DT,self.duration)
        cause = "running"
        while self.elapsed < until-1e-10:
            dt = min(self.physics_dt,until-self.elapsed)
            prior = self.state
            try:
                new,c = advance(prior,cmd,self.current,self.field,self.elapsed,dt)
            except DomainError:
                cause = "data_edge"
                break
            if not all(map(isfinite,(new.east,new.north,new.u,new.v,new.r,*c))):
                raise FloatingPointError("Nonfinite dynamics or current")
            self.path_length += hypot(new.east-prior.east,new.north-prior.north)
            def effort_rate(s):
                return (s.rpm/RPM_LIMIT)**2+0.05*(s.fin/FIN_LIMIT)**2
            self.effort += dt*(effort_rate(prior)+effort_rate(new))/2
            self.elapsed += dt
            self.saturated_s += dt*float(saturated)
            self.state,self.current = new,c
            self.distance = hypot(self.goal[0]-new.east,self.goal[1]-new.north)
            if self.effort > self.max_effort:
                cause = "effort_exhaustion"
            elif hypot(new.east-self.start[0],new.north-self.start[1])>self.boundary:
                cause = "operating_boundary"
            elif self.distance<=self.radius:
                cause = "success"
            elif self.elapsed>=self.duration-1e-10:
                cause = "timeout"
            if cause!="running":
                break
        self.done = cause!="running"
        reward = ((before_distance-self.distance)/2.5
                  -0.03*(self.elapsed-before_time)-0.04*(self.effort-before_effort))
        if self.done and cause!="data_edge":
            reward += 15. if cause=="success" else -10.
        # The mission deadline is part of the MDP and visible to both controllers.
        # Archive exhaustion is an external truncation at the last valid state.
        return self._observation(),float(reward),self.done and cause!="data_edge",cause=="data_edge",self._info(cause)
