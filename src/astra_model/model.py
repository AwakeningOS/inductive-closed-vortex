"""The common autonomous site update of §§4–5, with zero-based internal site IDs."""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, replace
from fractions import Fraction

from .cantor import CantorAddress, peano


@dataclass(frozen=True)
class UnaryCycle:
    """One marked state, which is also the initial state; each edge consumes '1'."""

    edges: tuple[int, ...] = (1, 0)
    mark: int = 0

    def __post_init__(self) -> None:
        q = self.mark
        visited = set()
        while 0 <= q < len(self.edges) and q not in visited:
            visited.add(q)
            q = self.edges[q]
        if not visited or len(visited) != len(self.edges) or q != self.mark:
            raise ValueError("transition table must be a single marked cycle")

    def double_cover(self) -> UnaryCycle:
        # Lift each existing edge. Only the edge entering the mark changes sheet.
        p = len(self.edges)
        edges = tuple(target + p * (sheet ^ int(target == self.mark))
                      for sheet in (0, 1) for target in self.edges)
        return UnaryCycle(edges, self.mark)


@dataclass(frozen=True)
class Transport:
    successors: tuple[int, ...] = (1, 0)
    weights: tuple[int, ...] = (1, 1)

    def extend(self, weight: int) -> Transport:
        n = len(self.weights)
        # Subdivide the old edge from the last site back to site 1.
        return Transport(self.successors[:-1] + (n, self.successors[-1]),
                         self.weights + (weight,))


@dataclass(frozen=True)
class Shift:
    size: int | None = None

    def __post_init__(self) -> None:
        if self.size is not None and self.size < 2:
            raise ValueError("a ring needs at least two axes")

    def outside_images(self, n: int) -> tuple[int, ...]:
        """Nonzero basis rows of (I-P_n) S P_n; each distinct row contributes rank 1."""
        if self.size is not None and n > self.size:
            raise ValueError("stage exceeds ambient ring")
        images = range(1, n + 1)
        if self.size is not None:
            images = (j % self.size for j in images)
        return tuple(sorted({j for j in images if j >= n}))


@dataclass(frozen=True)
class State:
    u: complex
    s: Fraction | CantorAddress
    phases: tuple[Fraction, ...]
    head: int
    law: Transport
    rule: UnaryCycle
    cursor: int

    @property
    def n(self) -> int:
        return len(self.phases)


@dataclass(frozen=True)
class BirthCircle:
    """All successors of one birth in the relation model, parametrized in turns."""

    transported: State
    weight: int

    def at(self, turn: Fraction) -> State:
        state = self.transported
        return replace(state, phases=state.phases + (turn % 1,),
                       law=state.law.extend(self.weight))

    def grid(self, q: int) -> tuple[State, ...]:
        if q < 1:
            raise ValueError("phase grid must be nonempty")
        return tuple(self.at(Fraction(j, q)) for j in range(q))


@dataclass(frozen=True)
class Updater:
    shift: Shift = Shift()
    C: Fraction = Fraction(1)
    B: Fraction = Fraction(1)
    W: Fraction = Fraction(1)
    kappa: float = math.pi / 6

    def __post_init__(self) -> None:
        if min(self.C, self.B, self.W) <= 0 or not 0 < self.kappa < math.pi / 4:
            raise ValueError("require positive energies and 0 < kappa < pi/4")

    def initial(self, s: Fraction | CantorAddress = Fraction(0),
                phases: tuple[Fraction, Fraction] = (Fraction(1, 8), Fraction(3, 8))) -> State:
        if len(phases) != 2 or not isinstance(s, CantorAddress) and not 0 <= s <= 1:
            raise ValueError("invalid initial coordinates")
        rule = UnaryCycle()
        return State(complex(math.sqrt(self.C)), s, tuple(t % 1 for t in phases),
                     0, Transport(), rule, rule.mark)

    def relation(self, state: State) -> State | BirthCircle:
        """One site tick. Consume the old phase, edge weight and one unary symbol."""
        h = state.head
        target = state.law.successors[h]
        phase = state.phases[h]
        angle = math.pi / 2 + self.kappa * math.cos(math.tau * float(phase))
        u = state.u * cmath.rect(1, angle)
        phases = list(state.phases)
        phases[target] = (phases[target] + state.law.weights[h] * phase) % 1
        q = state.rule.edges[state.cursor]
        moved = replace(state, u=u, phases=tuple(phases), head=target, cursor=q)
        if target != 0:
            return moved
        moved = replace(moved, cursor=state.rule.mark)
        if not self.shift.outside_images(state.n):
            return moved
        if q == state.rule.mark:
            lifted = state.rule.double_cover()
            return BirthCircle(replace(moved, rule=lifted, cursor=lifted.mark),
                               len(state.rule.edges))
        return BirthCircle(moved, 1)

    def step(self, state: State) -> State:
        result = self.relation(state)
        if isinstance(result, BirthCircle):
            residual, turn = peano(state.s)
            return replace(result.at(turn), s=residual)
        return result

    def coordinates(self, state: State) -> tuple[complex, ...]:
        reserve = math.ldexp(float(self.W), -state.n)
        b = cmath.rect(math.sqrt(reserve), math.pi * float(state.s))
        sites = []
        for j, turn in enumerate(state.phases):
            energy = math.ldexp(float(self.W), -j - 1)
            if j == state.head:
                energy += float(self.B)
            sites.append(cmath.rect(math.sqrt(energy), math.tau * float(turn)))
        return state.u, b, *sites

    def run(self, state: State, ticks: int) -> State:
        if ticks < 0:
            raise ValueError("negative tick count")
        for _ in range(ticks):
            state = self.step(state)
        return state
