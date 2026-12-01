"""Noise and Cartesian finite-precision memory in the actual Astra transport itinerary."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math

import mpmath as mp
import numpy as np

from src.astra_model.model import BirthCircle, Updater


ALLOCATIONS = ("exponential", "polynomial")
PRECISIONS = ("float16", "float32", "float64", "mp128")
SIGMAS = (0., 1e-12, 1e-9, 1e-6, 1e-4)
LAST = 40
TAU = math.pi / 4
REF = mp.mp.clone()
REF.prec = 220


def energy(j, allocation):
    if allocation == "exponential":
        return REF.mpf(2) ** -j
    if allocation == "polynomial":
        return 6 / (REF.pi**2 * j**2)
    raise ValueError(allocation)


@lru_cache
def radii(allocation, n):
    w = [energy(j,allocation) for j in range(1,n+1)]
    reserve = [REF.sqrt(1-REF.fsum(w[:j])) for j in range(1,n+1)]
    return ([REF.sqrt(e) for e in w], [REF.sqrt(1+e) for e in w], reserve)


def local_bound(sigma, allocation):
    if sigma == 0:
        return {"last_guaranteed_stage": None, "first_unguaranteed_stage": None, "unbounded": True}
    a = REF.sin(REF.pi/4) / REF.mpf(str(sigma))
    critical = REF.log(a*a, 2) if allocation == "exponential" else REF.sqrt(6)*a/REF.pi
    last = int(REF.floor(critical))
    return {"last_guaranteed_stage": last, "first_unguaranteed_stage": last+1, "unbounded": False}


def isolated_reads(allocation, sigma):
    rows = []
    for n in range(2,LAST+1):
        w = float(energy(n,allocation))
        r, active = math.sqrt(w), math.sqrt(1+w)
        # Include the tangent to the noise disk and the opposite direction as well as a regular mesh.
        directions = np.r_[np.linspace(0, math.tau, 256, endpoint=False),
                           math.acos(-min(1.,sigma/r)), math.pi]
        disturbed = r + sigma*np.exp(1j*directions)
        observed = np.angle(disturbed)
        worst = float(np.max(np.abs(observed)))
        maximum = math.asin(sigma/r) if sigma < r else (math.pi if sigma > r else math.pi/2)
        read = active*np.exp(1j*observed)
        rows.append({"n": n, "w": w, "gain": active/r, "worst_rad_measured": worst,
                     "worst_rad_theory": maximum, "max_abs_norm2_error": float(
                         np.max(np.abs((3-active**2)+np.abs(read)**2-3)))})
    return {"guarantee": local_bound(sigma,allocation),
            "first_measured_failure": next((r["n"] for r in rows if r["worst_rad_measured"] > TAU), None),
            "rows": rows}


@dataclass(frozen=True)
class Tick:
    src: int
    dst: int
    weight: int
    noise_unit: tuple
    birth: Fraction | None
    stage: int
    first_read_turn: Fraction | None


@lru_cache(maxsize=16)
def itinerary(seed, last):
    updater = Updater()
    state = updater.initial()
    birth_rng = np.random.default_rng([seed,271])
    noise_rng = np.random.default_rng([seed,811])
    ticks = []
    while True:
        src = state.head
        dst = state.law.successors[src]
        weight = state.law.weights[src]
        result = updater.relation(state)
        birth = None
        if isinstance(result, BirthCircle):
            birth = Fraction(int(birth_rng.integers(1 << 32)), 1 << 32)
            state = result.at(birth)
        else:
            state = result
        phase = 2*REF.pi*int(noise_rng.integers(1 << 32))/(1 << 32)
        unit = (REF.cos(phase), REF.sin(phase))
        read = state.phases[-1] if dst == state.n-1 else None
        ticks.append(Tick(src,dst,weight,unit,birth,state.n,read))
        if state.n == last and read is not None:
            return ticks


class Arithmetic:
    """Two real coordinates per site, with native trigonometry at the stated precision."""
    def __init__(self, precision):
        self.is_mp = precision == "mp128"
        if self.is_mp:
            self.ctx = mp.mp.clone()
            self.ctx.prec = 128
            self.cast = self.ctx.mpf
            self.cos, self.sin, self.atan2 = self.ctx.cos, self.ctx.sin, self.ctx.atan2
        else:
            self.cast = np.dtype(precision).type
            self.cos, self.sin, self.atan2 = np.cos, np.sin, np.arctan2
        self.pi = self.constant(REF.pi)
        self.kappa = self.constant(REF.pi/6)
        self.right_angle = self.constant(REF.pi/2)

    def constant(self, v):
        return self.cast(v if self.is_mp else float(v))

    def polar(self, radius, theta):
        return radius*self.cos(theta), radius*self.sin(theta)

    def angle(self, v):
        return self.atan2(v[1],v[0])

    def birth_angle(self, turn):
        return self.constant(2*REF.pi*turn.numerator/turn.denominator)

    def perturb(self, v, unit, sigma):
        # Apply the external Cartesian kick before rounding its sum to storage precision.
        if not sigma:
            return v
        if self.is_mp:
            s = self.cast(str(sigma))
            return tuple(self.cast(x + s*self.cast(q)) for x,q in zip(v,unit))
        return tuple(self.cast(float(x)+sigma*float(q)) for x,q in zip(v,unit))

    def norm_error(self, sites, u, reserve):
        if self.is_mp:
            values = [self.ctx.fmul(x,x) for pair in (*sites,u) for x in pair]
            return float(abs(self.ctx.fsum([reserve*reserve,*values])-3))
        return abs(math.fsum([float(reserve)**2, *(float(x)**2 for pair in (*sites,u) for x in pair)])-3)


def phase_error(pair, reference_turn):
    def high(x):
        return REF.mpf(float(x)) if isinstance(x,np.floating) else REF.mpf(x)
    x,y = map(high,pair)
    if x == y == 0:
        return math.pi
    target = 2*REF.pi*reference_turn.numerator/reference_turn.denominator
    diff = REF.atan2(y,x)-target
    return float(abs(REF.atan2(REF.sin(diff),REF.cos(diff))))


def endurance_path(seed, allocation, precision, sigma, last=LAST):
    ar = Arithmetic(precision)
    quiet, active, reserve = ([ar.constant(v) for v in amounts] for amounts in radii(allocation,last))
    init = Updater().initial()
    sites = [ar.polar((active if j == 0 else quiet)[j], ar.birth_angle(t)) for j,t in enumerate(init.phases)]
    u = (ar.cast(1), ar.cast(0))
    max_norm = ar.norm_error(sites,u,reserve[1])
    lost = 0
    rows = []
    for tick_no,t in enumerate(itinerary(seed,last),1):
        source = ar.angle(sites[t.src])
        noisy = ar.perturb(sites[t.dst], t.noise_unit, sigma)
        lost += int(noisy[0] == 0 and noisy[1] == 0)
        incoming = ar.angle(noisy)
        target = incoming + ar.cast(t.weight)*source
        u = ar.polar(ar.cast(1), ar.angle(u) + ar.right_angle + ar.kappa*ar.cos(source))
        sites[t.src] = ar.polar(quiet[t.src],source)
        sites[t.dst] = ar.polar(active[t.dst],target)
        if t.birth is not None:
            sites.append(ar.polar(quiet[len(sites)], ar.birth_angle(t.birth)))
        max_norm = max(max_norm, ar.norm_error(sites,u,reserve[t.stage-1]))
        if t.first_read_turn is not None:
            error = phase_error(sites[t.dst],t.first_read_turn)
            rows.append({"n": t.stage, "tick": tick_no, "exact_turn": str(t.first_read_turn),
                         "phase_error_rad": error, "failed": error > TAU, "max_norm2_error_to_tick": max_norm})
    failure = next((r["n"] for r in rows if r["failed"]),None)
    return {"seed": seed, "allocation": allocation, "precision": precision, "sigma": sigma,
            "first_failure": failure, "last_stage_tested": last, "failed_reads": sum(r["failed"] for r in rows),
            "zero_noisy_reads": lost, "max_norm2_error": max_norm, "stages": rows}


def summarize(rows):
    return {"phase_tolerance_rad": TAU, "precision_bits": {"float16": 11, "float32": 24, "float64": 53, "mp128": 128},
            "stage_range": [2,LAST], "noise_amplitudes": SIGMAS,
            "isolated": {a: {str(s): isolated_reads(a,s) for s in SIGMAS} for a in ALLOCATIONS},
            "trajectories": rows}
