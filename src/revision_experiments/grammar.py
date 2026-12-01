"""An outcome-rewritten rule table whose productions compose oscillator operators."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch


PRIMITIVES = ("portal", "gate", "feedback", "frequency")
Word = tuple[tuple[str, int], ...]


@dataclass
class Rule:
    word: Word
    rewards: list[float] = field(default_factory=list)
    keeps: int = 0

    def value(self, total: int) -> float:
        if not self.rewards:
            return math.inf
        return float(np.mean(self.rewards)) + 0.45 * math.sqrt(math.log1p(total) / len(self.rewards))


@dataclass
class Regime:
    rules: list[Rule] = field(default_factory=lambda: [Rule(())])
    # Observed normalized residual, bounded selection reward, program, retention.
    evidence: list[tuple[float, float, Word, bool]] = field(default_factory=list)
    retired: set[Word] = field(default_factory=set)


class RuleTable:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.regimes = [Regime()]
        self.split: float | None = None
        self.edits: list[dict] = []

    def select(self, residual: float) -> tuple[int, Word]:
        index = int(self.split is not None and residual > self.split)
        regime = self.regimes[index]
        scores = [r.value(len(regime.evidence)) for r in regime.rules]
        # A fixed tie decision makes identical-context interventions repeatable.
        return index, regime.rules[int(np.argmax(scores))].word

    def structure(self) -> dict:
        prefixes = {()}
        active = set()
        for regime in self.regimes:
            for rule in regime.rules:
                active.add(rule.word)
                prefixes.update(rule.word[:i] for i in range(1, len(rule.word) + 1))
        return {"regimes": len(self.regimes), "productions": sum(len(r.rules) for r in self.regimes),
                "distinct_words": len(active), "trie_nodes": len(prefixes),
                "max_word_length": max(map(len, active))}

    def record(self, index: int, word: Word, residual: float, reward: float, keep: bool, trial: int):
        regime = self.regimes[index]
        bounded = math.tanh(reward / 0.20)
        rule = next(r for r in regime.rules if r.word == word)
        rule.rewards.append(bounded)
        rule.keeps += int(keep)
        regime.evidence.append((residual, bounded, word, keep))
        if len(regime.evidence) % 4:
            return
        # Retire only supported failures, while keeping the identity as an exploration anchor.
        for branch in list(regime.rules):
            if branch.word and len(branch.rewards) >= 3 and not branch.keeps and np.mean(branch.rewards) < -0.25:
                regime.rules.remove(branch)
                regime.retired.add(branch.word)
                self.edits.append(dict(trial=trial, regime=index, edit="retire", word=branch.word))
        measured = [r for r in regime.rules if r.rewards and len(r.word) < 5]
        if measured and len(regime.rules) < 8:
            # Breed a continuation of a rewarded synthesis rule. Both signs start equally likely.
            parents = sorted(measured, key=lambda r: np.mean(r.rewards), reverse=True)
            parent = parents[int(self.rng.integers(min(2, len(parents))))]
            occupied = {r.word for r in regime.rules} | regime.retired
            children = [parent.word + ((p, s),) for p in PRIMITIVES for s in (-1, 1)
                        if parent.word + ((p, s),) not in occupied
                        and (not parent.word or parent.word[-1] != (p, -s))]
            if children:
                child = children[int(self.rng.integers(len(children)))]
                regime.rules.append(Rule(child))
                self.edits.append(dict(trial=trial, regime=index, edit="extend", parent=parent.word, word=child))
        if self.split is None and len(regime.evidence) >= 16:
            cut = float(np.median([e[0] for e in regime.evidence]))
            groups = [[e for e in regime.evidence if (e[0] > cut) == side] for side in (False, True)]
            if min(map(len, groups)) >= 6 and abs(np.mean([e[1] for e in groups[0]]) -
                                                    np.mean([e[1] for e in groups[1]])) >= 0.15:
                # Each leaf starts with its own observations for the inherited productions.
                self.split = cut
                self.regimes = []
                for group in groups:
                    rules = []
                    for old in regime.rules:
                        here = [e for e in group if e[2] == old.word]
                        rules.append(Rule(old.word, [e[1] for e in here], sum(e[3] for e in here)))
                    self.regimes.append(Regime(rules, group, set(regime.retired)))
                self.edits.append(dict(trial=trial, edit="split", residual_threshold=cut))

    def export(self) -> dict:
        return {"split": self.split, "structure": self.structure(),
                "rules": [[{"word": r.word, "uses": len(r.rewards), "keeps": r.keeps,
                            "reward_sum": sum(r.rewards)} for r in g.rules] for g in self.regimes],
                "edits": list(self.edits)}


def compose(mode, word: Word, recipe) -> None:
    """Interpret a typed word in order. Orthogonal rotations preserve the portal/gate norms and skew."""
    angle = math.pi / 3 * float(recipe.raw_latent[0].sigmoid())
    for primitive, sign in word:
        c, s = math.cos(angle), sign * math.sin(angle)
        if primitive == "portal":
            a, b = mode.portal_mat.T
            mode.portal_mat = torch.stack((c*a + s*b, c*b - s*a), dim=1)
        elif primitive == "gate":
            basis = mode.portal_mat / recipe.portal_gain
            u, v = basis.T
            g = mode.gate_vec
            a, b = torch.dot(g, u), torch.dot(g, v)
            mode.gate_vec = g + ((c-1)*a - s*b)*u + (s*a + (c-1)*b)*v
        elif primitive == "feedback":
            a, b = mode.back_skew_1, mode.back_skew_2
            mode.back_skew_1, mode.back_skew_2 = c*a + s*b, c*b - s*a
        elif primitive == "frequency":
            mode.omega *= math.exp(sign * 0.25 * float(recipe.raw_latent[1].sigmoid()))
        else:
            raise ValueError(f"unknown synthesis primitive {primitive}")
