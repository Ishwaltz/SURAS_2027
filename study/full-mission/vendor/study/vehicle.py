"""Fixed-depth, level-attitude REMUS 100 projection. See VEHICLE.md for equations."""
from dataclasses import dataclass
from math import atan2, cos, exp, hypot, log, pi, sin, sqrt


LENGTH = 1.6
DIAMETER = 0.19
RHO = 1026.0
RPM_LIMIT = 1525.0
FIN_LIMIT = pi / 12
SHAFT_TAU = 1.0
FIN_TAU = 0.1
PHYSICS_DT = 0.10
ACTION_DT = 1.0


def _inertias():
    a, b = LENGTH / 2, DIAMETER / 2
    mass = 4 * pi * RHO * a * b*b / 3
    iz = mass * (a*a + b*b) / 5
    e = sqrt(1 - (b/a)**2)
    log_ratio = log((1+e)/(1-e))
    alpha = 2 * (1-e*e) / e**3 * (0.5*log_ratio-e)
    beta = 1/e**2 - (1-e*e)*log_ratio/(2*e**3)
    k_yaw = e**4*(beta-alpha)/((2-e*e)*(2*e*e-(2-e*e)*(beta-alpha)))
    return mass, mass * 2/(2-alpha), mass * 2/(2-beta), iz*(1+k_yaw)


MASS, SURGE_INERTIA, SWAY_INERTIA, YAW_INERTIA = _inertias()
STRIP_WIDTH = LENGTH / 20
STRIP_CENTERS = tuple(-LENGTH/2+(i+0.5)*STRIP_WIDTH for i in range(20))
# Interpolate the two neighboring samples of Hoerner's crossflow curve at B/(2T)=0.5.
CROSS_CD = 1.2108 + (0.5-0.4933)/(0.5585-0.4933)*(1.0836-1.2108)
STRIP_DRAG = 0.5*RHO*DIAMETER*CROSS_CD*STRIP_WIDTH
HULL_DRAG = 0.5*RHO*0.42*pi*(DIAMETER/2)**2
FIN_LIFT = 0.5*RHO*(2*0.00665)*0.5


def thrust(rpm, relative_speed):
    """Net axial screw force (N) after thrust deduction, forward shaft range."""
    revs = rpm/60
    kt_slope = (0.1798-0.4566)/0.6632
    return 0.9*RHO*0.14**4*(0.4566*revs**2 + kt_slope*0.944*relative_speed*revs/0.14)


def to_body(east, north, heading):
    c, s = cos(heading), sin(heading)
    return north*c+east*s, east*c-north*s


def to_en(surge, sway, heading):
    c, s = cos(heading), sin(heading)
    return surge*s+sway*c, surge*c-sway*s


def _forces(u, v, r, fin, rpm):
    speed = hypot(u, v)
    low_speed = exp(-3*speed)/20
    # At fixed pitch the upstream lift/drag routine is axial. Resolve the
    # axial resistance against axial flow in reverse and at pure sideslip.
    axial = thrust(rpm,speed) - HULL_DRAG*u*abs(u) - SURGE_INERTIA*low_speed*u
    side = -FIN_LIFT*speed**2*fin
    axial -= FIN_LIFT*speed**2*fin*fin
    moment = -LENGTH/2*side - YAW_INERTIA*r
    side -= SWAY_INERTIA*low_speed*v
    for x in STRIP_CENTERS:
        lateral = v + x*r
        drag = -STRIP_DRAG*lateral*abs(lateral)
        side += drag
        moment += x*drag
    # Projected upstream rigid-body Coriolis terms. Its horizontal added-mass
    # Coriolis pairs are suppressed with the upstream Munk-moment approximation.
    return axial + MASS*v*r, side - MASS*u*r, moment


@dataclass(frozen=True, slots=True)
class State:
    east: float
    north: float
    heading: float
    u: float  # body-frame surge relative to the local water (m/s)
    v: float  # body-frame sway relative to the local water (m/s)
    r: float  # clockwise yaw rate (rad/s)
    fin: float
    rpm: float

    def velocity_en(self, current):
        east, north = to_en(self.u,self.v,self.heading)
        return east+current[0], north+current[1]


def advance(state, command, current, field, t, dt):
    """Explicit midpoint integration, exact lag, differential of sampled current.

    Field queries use physical position/time and are deterministic. Returned
    current belongs to the returned state. No query leaves state half-updated.
    """
    fin_cmd = max(-FIN_LIMIT,min(FIN_LIMIT,command[0]))
    rpm_cmd = max(0.,min(RPM_LIMIT,command[1]))
    def actuator(initial,target,tau,elapsed):
        return target+(initial-target)*exp(-elapsed/tau)
    def change(cnew, heading):
        return to_body(cnew[0]-current[0], cnew[1]-current[1], heading)
    h = 0.5*dt
    e0,n0 = state.velocity_en(current)
    midpoint_e,midpoint_n = state.east+h*e0,state.north+h*n0
    midpoint_h = state.heading+h*state.r
    cm = field(midpoint_e,midpoint_n,t+h)
    du,dv = change(cm,midpoint_h)
    x,y,n = _forces(state.u,state.v,state.r,state.fin,state.rpm)
    u = state.u + (h*x-MASS*du)/SURGE_INERTIA
    v = state.v + (h*y-MASS*dv)/SWAY_INERTIA
    r = state.r + h*n/YAW_INERTIA
    fin = actuator(state.fin,fin_cmd,FIN_TAU,h)
    rpm = actuator(state.rpm,rpm_cmd,SHAFT_TAU,h)
    x,y,n = _forces(u,v,r,fin,rpm)
    ve,vn = to_en(u,v,midpoint_h)
    east = state.east+dt*(ve+cm[0])
    north = state.north+dt*(vn+cm[1])
    heading = state.heading+dt*r
    c1 = field(east,north,t+dt)
    du,dv = change(c1,midpoint_h)
    new = State(east,north,atan2(sin(heading),cos(heading)),
                state.u+(dt*x-MASS*du)/SURGE_INERTIA,
                state.v+(dt*y-MASS*dv)/SWAY_INERTIA,
                state.r+dt*n/YAW_INERTIA,
                actuator(state.fin,fin_cmd,FIN_TAU,dt),
                actuator(state.rpm,rpm_cmd,SHAFT_TAU,dt))
    return new, c1
