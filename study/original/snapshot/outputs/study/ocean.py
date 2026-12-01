"""Bounded, in-memory HYCOM interpolation and scenario-clock current disturbances."""
import hashlib
import json
import math
from bisect import bisect_right
from pathlib import Path

import numpy as np
from field_errors import DomainError


SIGMA = 0.25  # vector RMS m/s for each unit-normalized prescribed component
OU_TAU = 12.0  # seconds
OU_STEP = 1.0
P_WAVELENGTHS = (180., 410.)  # meters
P_PERIODS = (480., 930.)  # seconds


def local_axes(lat, lon):
    """WGS84 tangent linearization about the center of this small box."""
    lat0 = (lat[0] + lat[-1]) / 2
    lon0 = (lon[0] + lon[-1]) / 2
    phi = math.radians(lat0)
    a, flattening = 6378137., 1 / 298.257223563
    e2 = flattening * (2 - flattening)
    d = math.sqrt(1 - e2 * math.sin(phi) ** 2)
    east = np.radians(lon - lon0) * a * math.cos(phi) / d
    north = np.radians(lat - lat0) * a * (1 - e2) / d**3
    return east, north


def bracket(axis, value):
    if not axis[0] <= value <= axis[-1]:
        raise DomainError("Query outside cached HYCOM space-time domain")
    i = min(bisect_right(axis, value) - 1, len(axis) - 2)
    return i, (value - axis[i]) / (axis[i + 1] - axis[i])


class OceanStore:
    def __init__(self, data_dir, splits=None):
        base = Path(data_dir)
        index = base / "manifest.json"
        if splits is not None and set(splits) == {"train"} and not index.exists():
            index = base / "training_manifest.json"
        self.manifest = json.loads(index.read_text(encoding="utf8"))
        if splits is not None:
            allowed = set(splits)
            self.manifest["blocks"] = [row for row in self.manifest["blocks"] if row["split"] in allowed]
            if set(row["split"] for row in self.manifest["blocks"]) != allowed:
                raise ValueError(f"Missing requested ocean split in {base}")
        self._cache = {}
        for record in self.manifest["blocks"]:
            key = record["id"]
            path = base / record["cache"]
            if key in self._cache or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"Changed or duplicate HYCOM cache {key}")
            with np.load(path, allow_pickle=False) as archive:
                t, lat, lon = (archive[k] for k in ("times", "lat", "lon"))
                east, north = local_axes(lat, lon)
                v = archive["velocity"]
            if v.shape != (len(t), len(north), len(east), 2) or not all(
                np.isfinite(axis).all() and len(axis) >= 2 and np.all(np.diff(axis) > 0)
                for axis in (t, north, east)
            ):
                raise ValueError(f"Invalid cache dimensions or grid for {key}")
            t.flags.writeable = False
            self._cache[key] = t, east.tolist(), north.tolist(), v

    def blocks(self, split):
        return [r["id"] for r in self.manifest["blocks"] if r["split"] == split]

    def times(self, block):
        return self._cache[block][0]

    def current(self, block, time_s, east_m, north_m):
        times, east_axis, north_axis, v = self._cache[block]
        k, ft = bracket(times, time_s)
        j, fy = bracket(north_axis, north_m)
        i, fx = bracket(east_axis, east_m)
        # The weights are shared by the two geographic vector components.
        # Scalar arithmetic avoids allocating arrays at every dynamics substep.
        def sample(c):
            a = v[k, j, i, c].item() * (1-fx) + v[k, j, i+1, c].item() * fx
            b = v[k, j+1, i, c].item() * (1-fx) + v[k, j+1, i+1, c].item() * fx
            d = v[k+1, j, i, c].item() * (1-fx) + v[k+1, j, i+1, c].item() * fx
            e = v[k+1, j+1, i, c].item() * (1-fx) + v[k+1, j+1, i+1, c].item() * fx
            return ((1-fy)*a + fy*b)*(1-ft) + ((1-fy)*d + fy*e)*ft
        u, w = sample(0), sample(1)
        if not math.isfinite(u + w):
            raise DomainError("Masked HYCOM interpolation stencil")
        return float(u), float(w)


class Field:
    """Current in east/north m/s; seed, point and scenario time fully determine each query."""
    def __init__(self, store, block, start_s, recipe, seed, duration_s, severity=1):
        if recipe not in ("H", "HP", "HG", "HPG", "ALT") or not math.isfinite(severity) or severity < 0:
            raise ValueError("Unknown current recipe or invalid severity")
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("Mission duration must be positive and finite")
        if not (store.times(block)[0] <= start_s and start_s + duration_s <= store.times(block)[-1]):
            raise DomainError("Mission exceeds archived time coverage")
        self.store, self.block, self.start = store, block, start_s
        self.recipe, self.severity, self.duration = recipe, severity, duration_s
        self.modes = ()
        self.ou = None
        pseed, gseed, altseed = np.random.SeedSequence(int(seed)).spawn(3)
        if "P" in recipe:
            rng = np.random.default_rng(pseed)
            modes = []
            for wavelength, period in zip(P_WAVELENGTHS, P_PERIODS):
                angle, phase = rng.uniform(0, math.tau, 2)
                cx, cy = math.cos(angle), math.sin(angle)
                k = math.tau / wavelength
                modes.append((k*cx, k*cy, math.tau / period, float(phase), -cy, cx))
            # Two independent uniform-phase unit-direction cosines: E|sum|^2 = 1.
            self.modes = tuple(modes)
        if "G" in recipe:
            rng = np.random.default_rng(gseed)
            self.rho = math.exp(-OU_STEP / OU_TAU)
            noise = rng.standard_normal((math.ceil(duration_s / OU_STEP)+2, 2)) / math.sqrt(2)
            noise_scale = math.sqrt(1 - self.rho**2)
            for k in range(1, len(noise)):
                noise[k] = self.rho*noise[k-1] + noise_scale*noise[k]
            self.ou = noise
        if recipe == "ALT":
            # Independent meandering shear layer derived from a log-cosh streamfunction.
            rng = np.random.default_rng(altseed)
            angle, self.alt_phase = rng.uniform(0, math.tau, 2)
            self.alt_dir = math.cos(angle), math.sin(angle)
            self.alt_offset = rng.uniform(-400., 400.)

    def residual(self, east, north, t):
        if not 0 <= t <= self.duration + 1e-8:
            raise DomainError("Query outside scenario clock")
        u = v = 0.
        for kx, ky, omega, phi, dx, dy in self.modes:
            wave = math.cos(kx*east + ky*north - omega*t + phi)
            u += dx * wave
            v += dy * wave
        if self.ou is not None:
            tick = t / OU_STEP
            i = int(tick)
            f = tick - i
            # Variance-normalized linear interpolation preserves unit expected vector RMS.
            q = math.sqrt(1. - 2*f*(1-f)*(1-self.rho))
            u += ((1-f)*self.ou[i,0] + f*self.ou[i+1,0])/q
            v += ((1-f)*self.ou[i,1] + f*self.ou[i+1,1])/q
        if self.recipe == "ALT":
            cx, cy = self.alt_dir
            along, cross = cx*east+cy*north, -cy*east+cx*north
            theta = math.tau*along/800. - math.tau*t/600. + self.alt_phase
            along_v = math.sqrt(2.) * math.tanh((cross - self.alt_offset - 110.*math.sin(theta))/120.)
            cross_v = along_v*110.*math.tau/800.*math.cos(theta)
            u, v = cx*along_v-cy*cross_v, cy*along_v+cx*cross_v
        return self.severity*SIGMA*u, self.severity*SIGMA*v

    def __call__(self, east_m, north_m, elapsed_s):
        du, dv = self.residual(east_m, north_m, elapsed_s)
        u, v = self.store.current(self.block, self.start+elapsed_s, east_m, north_m)
        return u+du, v+dv



