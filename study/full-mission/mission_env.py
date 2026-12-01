"""E38 full-mission Gym environment using the byte-audited E37 integrator.

Dynamics, rewards, stop precedence and held control are copied unchanged.
Training generates full routes; development cases retain their stored headings.
Effort is a squared-RPM/rudder proxy, not electrical energy or physical COT.
"""
from math import hypot, isfinite, sqrt
from pathlib import Path
import copy, hashlib, importlib, json, math, os, sys
import numpy as np
import gymnasium as gym

HERE = Path(__file__).resolve().parent
DEFAULT_STUDY = Path(os.environ.get("AUV_E38_STUDY_DIR", HERE/"vendor/study")).resolve()
_STUDY = None
_STUDY_HASHES = None

def configure_study(study_dir=None):
    """Pin the four vendored modules; refuse a silently mixed import cache."""
    global _STUDY, _STUDY_HASHES, NavigationEnv, FIN_LIMIT, PHYSICS_DT, RPM_LIMIT, advance, thrust, DomainError, Field, OceanStore
    requested = DEFAULT_STUDY if study_dir is None else Path(study_dir).resolve()
    if _STUDY is not None:
        if requested != _STUDY: raise ValueError("A process may use only one vendored STUDY directory")
        return dict(_STUDY_HASHES)
    names = ("field_errors", "vehicle", "ocean", "navigation")
    paths = {name:requested/(name+".py") for name in names}
    for name,path in paths.items():
        if not path.is_file(): raise FileNotFoundError("Missing vendored dependency: "+str(path))
        prior = sys.modules.get(name)
        if prior is not None and Path(prior.__file__).resolve() != path:
            raise RuntimeError("Mixed source import refused: "+name)
    sys.path.insert(0,str(requested))
    modules = {name:importlib.import_module(name) for name in names}
    for name,mod in modules.items():
        if Path(mod.__file__).resolve() != paths[name]:raise RuntimeError("Unexpected imported source: "+name)
    NavigationEnv = modules["navigation"].NavigationEnv
    vehicle = modules["vehicle"]
    FIN_LIMIT, PHYSICS_DT, RPM_LIMIT = vehicle.FIN_LIMIT, vehicle.PHYSICS_DT, vehicle.RPM_LIMIT
    advance, thrust = vehicle.advance, vehicle.thrust
    DomainError = modules["field_errors"].DomainError
    Field, OceanStore = modules["ocean"].Field, modules["ocean"].OceanStore
    _STUDY, _STUDY_HASHES = requested, {name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()}
    return dict(_STUDY_HASHES)

configure_study()

COLUMNS=('east','north','heading','u','v','r','rpm','fin')

def axial_power(state):
    """Signed work rate by the modeled net screw force against axial water-relative motion."""
    return thrust(state.rpm,hypot(state.u,state.v))*state.u

def make_env(store,c):
    def field(s):
        return Field(store,c["block"],c["start_s"],"HPG",c["field_seed"],135.*(len(c["points"])-1))
    return NavigationEnv(None,field)

def scenario(c,mission_mode=True):
    s,g=c["points"][:2]
    return dict(scenario=c["id"],start_east_m=s[0],start_north_m=s[1],
                goal_east_m=g[0],goal_north_m=g[1],duration_s=135.,initial_heading_rad=c["heading"],
                effort_limit_s=(911.25 if mission_mode else 101.25),goal_radius_m=4.,operating_radius_m=2*c["leg_length_m"]+20.)

def path_error(p,start,goal):
    ax,ay=start; dx=goal[0]-ax;dy=goal[1]-ay
    t=max(0.,min(1.,((p.east-ax)*dx+(p.north-ay)*dy)/(dx*dx+dy*dy)))
    return hypot(p.east-ax-t*dx,p.north-ay-t*dy)

def effort_rate(s):
    return (s.rpm/RPM_LIMIT)**2+.05*(s.fin/FIN_LIMIT)**2

def checkpoint(e):
    return [e.elapsed,e.effort,e.path_length,e.saturated_s,e.distance,
            *(getattr(e.state,n) for n in COLUMNS),*e.current]

def trajectory(store,c,decision_hz=1,mission_mode=True,audit_sink=None):
    if decision_hz not in (1,5,10):
        raise ValueError("decision_hz must be 1, 5 or 10")
    decision_dt=1./decision_hz
    shaft_cubic=axial_work=leg_cubic_start=leg_work_start=0.
    trace=False
    pts=c["points"]
    e=make_env(store,c)
    obs,_=e.reset(options={"scenario":scenario(c,mission_mode)})
    leg=1
    logs=[]; tracepoints=[]
    first=None
    budget_start=0.;time_start=0.;distance_start=0.;sat_start=0.
    square_error=0.;route_square_error=0.;peak_error=0.;route_peak=0.
    closest=e.distance
    cause="running"
    while cause=="running":
        if audit_sink is not None:audit_sink(e,leg,obs)
        info=e._info("running")
        info["gates"]=leg-1
        info["leg_index"]=leg
        a=np.asarray((yield obs,0. if e.elapsed==0 else reward,False,info),dtype=float)
        reward=0.
        action_start=e.elapsed
        action_effort=e.effort
        if a.shape!=(2,) or not np.isfinite(a).all():raise ValueError("Nonfinite action")
        rudder,shaft=np.clip(a,-1.,1.)
        cmd=float(rudder)*FIN_LIMIT,float(shaft+1)*RPM_LIMIT/2.
        saturated=max(abs(rudder),abs(shaft))>=.99
        until=e.elapsed+decision_dt
        if trace and (not tracepoints or e.elapsed>=tracepoints[-1][0]+4.9):
            tracepoints.append([e.elapsed,leg,e.state.east,e.state.north,e.effort])
        while e.elapsed<until-1e-10:
            dt=min(PHYSICS_DT,until-e.elapsed,e.duration-e.elapsed)
            prior=e.state
            prior_range=e.distance
            try:
                new,current=advance(prior,cmd,e.current,e.field,e.elapsed,dt)
            except DomainError:
                cause="data_edge"
                break
            if not all(map(isfinite,(new.east,new.north,new.heading,new.u,new.v,new.r,*current))):
                raise ArithmeticError("Nonfinite route dynamics")
            cross0=path_error(prior,pts[leg-1],pts[leg])
            cross1=path_error(new,pts[leg-1],pts[leg])
            square_error+=dt*(cross0**2+cross1**2)/2.
            peak_error=max(peak_error,cross0,cross1)
            e.path_length+=hypot(new.east-prior.east,new.north-prior.north)
            e.effort+=dt*(effort_rate(prior)+effort_rate(new))/2.
            shaft_cubic+=dt*((prior.rpm/RPM_LIMIT)**3+(new.rpm/RPM_LIMIT)**3)/2.
            axial_work+=dt*(axial_power(prior)+axial_power(new))/2.
            e.elapsed+=dt
            e.saturated_s+=dt*float(saturated)
            e.state,e.current=new,current
            e.distance=hypot(e.goal[0]-new.east,e.goal[1]-new.north)
            closest=min(closest,e.distance)
            reward+=(prior_range-e.distance)/2.5
            if e.effort>e.max_effort:cause="effort_exhaustion"
            elif hypot(new.east-e.start[0],new.north-e.start[1])>e.boundary:cause="operating_boundary"
            elif e.distance<=e.radius:cause="success"
            elif e.elapsed>=e.duration-1e-10:cause="timeout"
            if cause!="running":
                reward+=15. if cause=="success" else -10.
                end=checkpoint(e)
                if first is None:first=(cause,end)
                logs.append(dict(leg=leg,cause=cause,start_s=time_start,elapsed_s=e.elapsed-time_start,
                                 shaft_cubic_s=shaft_cubic-leg_cubic_start,axial_thrust_work_j=axial_work-leg_work_start,
                                 effort=e.effort-budget_start,path_m=e.path_length-distance_start,
                                 saturated_s=e.saturated_s-sat_start,min_goal_m=closest,final_goal_m=e.distance,
                                 cross_track_rms_m=sqrt(square_error/(e.elapsed-time_start)),
                                 cross_track_max_m=peak_error,end_state=end))
                route_square_error+=square_error;route_peak=max(route_peak,peak_error)
                if cause!="success" or leg==len(pts)-1:break
                # Hold command through the remainder of this held control interval.
                leg+=1
                old_state=e.state
                leg_cubic_start,leg_work_start=shaft_cubic,axial_work
                time_start,budget_start,distance_start,sat_start=e.elapsed,e.effort,e.path_length,e.saturated_s
                e.start=pts[leg-1]; e.goal=pts[leg]
                e.distance=hypot(e.goal[0]-new.east,e.goal[1]-new.north)
                e.duration=time_start+135.
                if not mission_mode:e.max_effort=budget_start+101.25
                else:assert e.max_effort==911.25
                assert e.state is old_state and e.elapsed==end[0] and e.effort==end[1]
                square_error=0.;peak_error=0.;closest=e.distance;cause="running"
        reward-=.03*(e.elapsed-action_start)+.04*(e.effort-action_effort)
        if cause=="running":obs=e._observation()
    if cause=="data_edge":
        # Frozen margins rule this out in normal dynamics; preserve the failed case.
        end=checkpoint(e)
        if first is None:first=(cause,end)
        logs.append(dict(leg=leg,cause=cause,start_s=time_start,elapsed_s=e.elapsed-time_start,
                         shaft_cubic_s=shaft_cubic-leg_cubic_start,axial_thrust_work_j=axial_work-leg_work_start,
                                 effort=e.effort-budget_start,path_m=e.path_length-distance_start,saturated_s=e.saturated_s-sat_start,
                         min_goal_m=closest,final_goal_m=e.distance,cross_track_rms_m=sqrt(square_error/max(e.elapsed-time_start,1e-12)),
                         cross_track_max_m=peak_error,end_state=end))
        route_square_error+=square_error;route_peak=max(route_peak,peak_error)
    if trace:tracepoints.append([e.elapsed,leg,e.state.east,e.state.north,e.effort])
    gates=sum(x["cause"]=="success" for x in logs)
    assert abs(sum(x["elapsed_s"] for x in logs)-e.elapsed)<1e-7 and abs(sum(x["effort"] for x in logs)-e.effort)<1e-7
    info=dict(task="route",termination=cause,complete=int(cause=="success" and gates==len(pts)-1),gates=gates,
              elapsed_s=e.elapsed,effort=e.effort,path_m=e.path_length,final_goal_m=e.distance,
              cross_track_rms_m=sqrt(route_square_error/max(e.elapsed,1e-12)),cross_track_max_m=route_peak,
              saturation=e.saturated_s/max(e.elapsed,1e-12))
    info.update(e._info(cause))
    info.update(leg_index=leg,shaft_cubic_s=shaft_cubic,axial_thrust_work_j=axial_work)
    info["legs"]=logs
    info["first"]=first
    yield e._observation(),float(reward),True,info



TURNS = [0,60,-90,120,-60,90,-90,120,-60]
ALLOWED_WIDTHS = (.5, math.pi)

def _validate_width(half_width):
    if isinstance(half_width,bool) or half_width not in ALLOWED_WIDTHS:
        raise ValueError("E38 permits only narrow0.5rad or broad pi-rad half-widths")
    return float(half_width)

def wrap(angle):
    return (float(angle)+math.pi)%(2*math.pi)-math.pi

def make_route(store, block, rng, identity, half_width):
    """Original route_env sampling order, using one shared heading unit draw.

    Returns case and metadata. Conditional on the same seed/ordinal, only the
    initial heading differs between arms. Context pairing is ordinal, not an
    assertion that equal training decisions encounter equal episode numbers.
    """
    half_width = _validate_width(half_width)
    start = rng.uniform(-1200,1200,2)
    bearing = float(rng.uniform(-np.pi,np.pi))
    unit = float(rng.random())
    offset = half_width*(2.*unit-1.)
    heading = bearing+offset
    length = float(rng.uniform(115,145))
    mirror = int(rng.choice([-1,1]))
    times = store.times(block)
    points = [start.tolist()]
    for turn in TURNS:
        bearing += mirror*np.deg2rad(turn)
        points.append((np.asarray(points[-1])+length*np.array([np.sin(bearing),np.cos(bearing)])).tolist())
    case = dict(id=identity,block=block,start_s=float(rng.uniform(times[0]+2,times[-1]-1215-2)),
                field_seed=int(rng.integers(0,2**53)),heading=heading,leg_length_m=length,points=points)
    metadata = dict(heading_unit_draw=unit,heading_half_width_rad=half_width,
                    initial_goal_relative_heading_rad=wrap(offset))
    return case,metadata

def context_fingerprint(case):
    """Hash exact physical context, excluding the treatment heading only."""
    context = {k:case[k] for k in ('id','block','start_s','field_seed','leg_length_m','points')}
    return hashlib.sha256(json.dumps(context,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def _identical(a,b):
    if isinstance(a,np.ndarray) or isinstance(b,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(_identical(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return isinstance(b,(list,tuple)) and len(a)==len(b) and all(_identical(x,y) for x,y in zip(a,b))
    return a==b

class MissionEnv(gym.Env):
    """One episode is a continuous nine-gate mission, never an individual leg.

    Development reset requires an explicit locked case and preserves its heading.
    Recovery replays the current action prefix without consuming reset RNG draws.
    """
    metadata = {"render_modes":[]}

    def __init__(self, data_dir, split="train", training_seed=71001, half_width=.5, study_dir=None):
        self.study_hashes = configure_study(study_dir)
        self.mission_source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if split not in ("train","development"):raise ValueError("Only train/development data may be opened")
        if isinstance(training_seed,bool) or not isinstance(training_seed,(int,np.integer)) or training_seed<0:
            raise ValueError("Training seed must be a nonnegative integer")
        self.half_width = _validate_width(half_width)
        self.training_seed = int(training_seed)
        # A reset without an external seed must still obey the learner label.
        # SB3 may explicitly reseed the first reset; both paths then agree.
        super().reset(seed=self.training_seed)
        self.split = split
        data_path = Path(data_dir).resolve()
        if any(x in data_path.parts for x in ("final-test","final-test-data","test-data","final-data")):
            raise ValueError("Final-test data path forbidden")
        self.data_dir = str(data_path)
        self.store = OceanStore(data_path,splits=(split,))
        self.blocks = tuple(self.store.blocks(split))
        if not self.blocks:raise ValueError("No allowed ocean blocks")
        base = NavigationEnv(None,None)
        self.action_space,self.observation_space=base.action_space,base.observation_space
        self.reset_ordinal = 0
        self.done = True
        self.history = []
        self._last_payload = None
        self._reset_metadata = {}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None and set(options)!={"case"}:raise ValueError("Only explicit case reset option is supported")
        if options is not None:
            case=copy.deepcopy(options["case"])
            if case.get("scope",self.split)!=self.split:raise ValueError("Explicit case scope differs from allowed split")
            if self.split=="development" and case.get("scope")!="development":raise ValueError("Development case requires its stored scope")
            metadata=dict(reset_ordinal=None,context_number=None,heading_unit_draw=None,
                          heading_half_width_rad=None,heading_transform_applied=False)
        else:
            if self.split!="train":raise ValueError("Development evaluation requires an existing explicit case")
            self.reset_ordinal+=1
            number=int(self.np_random.integers(0,2**53))
            rng=np.random.default_rng(np.random.SeedSequence([self.training_seed,number,4401]))
            block=self.blocks[int(rng.integers(len(self.blocks)))]
            case,metadata=make_route(self.store,block,rng,f"train-route-{self.training_seed}-{number}",self.half_width)
            metadata.update(reset_ordinal=self.reset_ordinal,context_number=number,heading_transform_applied=True)
        if case['block'] not in self.blocks:raise ValueError("Explicit case block is outside allowed split")
        if len(case['points'])!=10:raise ValueError("E38 requires exactly nine existing-rule route gates")
        first_bearing=math.atan2(case['points'][1][0]-case['points'][0][0],case['points'][1][1]-case['points'][0][1])
        metadata.update(training_seed=self.training_seed,scope=self.split,
                        context_fingerprint=context_fingerprint(case),initial_heading_rad=case['heading'],
                        initial_goal_relative_heading_rad=wrap(case['heading']-first_bearing))
        self.scenario=case
        self._reset_metadata=metadata
        self.history=[]
        self.generator=trajectory(self.store,self.scenario)
        self._last_payload=next(self.generator)
        self.done=False
        obs,_,done,info=self._last_payload
        if done:raise RuntimeError("Mission terminated at initialization")
        return obs,dict(info,**metadata)

    def step(self,action):
        if self.done:raise RuntimeError("Reset the completed mission")
        action=np.asarray(action,dtype=float)
        if action.shape!=(2,) or not np.isfinite(action).all():raise ValueError("Expected two finite actions")
        obs,reward,self.done,info=self.generator.send(action)
        self.history.append(action.copy())
        self._last_payload=(obs,reward,self.done,info)
        edge=info["termination_cause"]=="data_edge"
        return obs,reward,self.done and not edge,self.done and edge,dict(info,**self._reset_metadata)

    def __getstate__(self):
        state=self.__dict__.copy()
        state.pop("generator",None)
        return state

    def __setstate__(self,state):
        self.__dict__.update(state)
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=self.mission_source_sha256:
            raise RuntimeError("Mission source changed across environment recovery")
        if configure_study()!=self.study_hashes:raise RuntimeError("Vendored dynamics changed across environment recovery")
        if hasattr(self,"scenario"):
            self.generator=trajectory(self.store,self.scenario)
            payload=next(self.generator)
            for action in self.history:payload=self.generator.send(action)
            if not _identical(payload,self._last_payload):raise RuntimeError("Mission reconstruction differs from saved endpoint")

    def close(self):
        if hasattr(self,"generator"):self.generator.close()


def training_env(cfg,recipe,seed):
    """Small compatibility factory; caller must explicitly select narrow/broad width."""
    if recipe!="HPG":raise ValueError("E38 locks HPG currents")
    if "half_width" not in cfg:raise ValueError("Missing explicit E38 heading half-width")
    return MissionEnv(cfg['data_dir'],"train",seed,cfg['half_width'],cfg.get('study_dir'))
