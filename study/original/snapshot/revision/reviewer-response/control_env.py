"""Reviewer comparison using the archived trajectory at fixed 0.1 s physics steps."""
from math import hypot, isfinite, sqrt
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'outputs'/'study'))
sys.path.insert(0,str(HERE.parent/'guidance'))
from navigation import NavigationEnv
from vehicle import FIN_LIMIT, PHYSICS_DT, RPM_LIMIT, advance, thrust
from field_errors import DomainError
from ocean import Field,OceanStore
from guidance import guidance

COLUMNS=('east','north','heading','u','v','r','rpm','fin')

def axial_power(state):
    """Signed work rate by the modeled net screw force against axial water-relative motion."""
    return thrust(state.rpm,hypot(state.u,state.v))*state.u

def los_action(obs,start,goal,position,speed,lookahead_m):
    """Finite-segment line of sight, measured-current compensation, archived inner loop."""
    de=goal[0]-start[0]
    dn=goal[1]-start[1]
    length=hypot(de,dn)
    if length<=0 or lookahead_m<=0:
        raise ValueError('A nonzero active segment and positive lookahead are required')
    te,tn=de/length,dn/length
    along=(position[0]-start[0])*te+(position[1]-start[1])*tn
    ahead=min(length,max(0.,along+lookahead_m))
    east=start[0]+ahead*te-position[0]
    north=start[1]+ahead*tn-position[1]
    # Observed heading is [cos, sin] in the archived north-clockwise frame.
    projected=np.asarray(obs).copy()
    projected[0]=north*float(obs[2])+east*float(obs[3])
    projected[1]=east*float(obs[2])-north*float(obs[3])
    return guidance(projected,speed)

def make_env(store,c):
    def field(s):
        return Field(store,c["block"],c["start_s"],"HPG",c["field_seed"],135.*(len(c["points"])-1))
    return NavigationEnv(None,field)

def scenario(c):
    s,g=c["points"][:2]
    return dict(scenario=c["id"],start_east_m=s[0],start_north_m=s[1],
                goal_east_m=g[0],goal_north_m=g[1],duration_s=135.,initial_heading_rad=c["heading"],
                effort_limit_s=101.25,goal_radius_m=4.,operating_radius_m=2*c["leg_length_m"]+20.)

def path_error(p,start,goal):
    ax,ay=start; dx=goal[0]-ax;dy=goal[1]-ay
    t=max(0.,min(1.,((p.east-ax)*dx+(p.north-ay)*dy)/(dx*dx+dy*dy)))
    return hypot(p.east-ax-t*dx,p.north-ay-t*dy)

def effort_rate(s):
    return (s.rpm/RPM_LIMIT)**2+.05*(s.fin/FIN_LIMIT)**2

def checkpoint(e):
    return [e.elapsed,e.effort,e.path_length,e.saturated_s,e.distance,
            *(getattr(e.state,n) for n in COLUMNS),*e.current]

def trajectory(store,c,decision_hz=1):
    if decision_hz not in (1,5,10):
        raise ValueError("decision_hz must be 1, 5 or 10")
    decision_dt=1./decision_hz
    shaft_cubic=axial_work=leg_cubic_start=leg_work_start=0.
    trace=False
    pts=c["points"]
    e=make_env(store,c)
    obs,_=e.reset(options={"scenario":scenario(c)})
    leg=1
    logs=[]; tracepoints=[]
    first=None
    budget_start=0.;time_start=0.;distance_start=0.;sat_start=0.
    square_error=0.;route_square_error=0.;peak_error=0.;route_peak=0.
    closest=e.distance
    cause="running"
    while cause=="running":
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
                e.duration=time_start+135.;e.max_effort=budget_start+101.25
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

