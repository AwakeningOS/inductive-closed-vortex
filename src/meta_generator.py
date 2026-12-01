"""Endogenous proposal policy shared by the fixed and evolving grammar arms."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass
class GenerativeGrammarConfig:
    evolve_grammar: bool = True
    lr_grammar: float = 0.14
    explore_std: float = 0.70
    mdl_cost_per_dim: float = 0.038
    seed: int = 20261202


@dataclass
class CandidateRecipe:
    portal_gain: float
    freq_detuning: float
    backreaction_gain: float
    cov_alignment: float
    energy_cap_share: float
    raw_latent: torch.Tensor
    context_feat: torch.Tensor
    exploration: torch.Tensor
    mean_latent: torch.Tensor

    def audit(self) -> dict:
        return {
            "portal_gain": self.portal_gain,
            "freq_detuning": self.freq_detuning,
            "backreaction_gain": self.backreaction_gain,
            "cov_alignment": self.cov_alignment,
            "energy_cap_share": self.energy_cap_share,
            "raw_latent": self.raw_latent.tolist(),
            "context": self.context_feat.tolist(),
            "exploration": self.exploration.tolist(),
            "mean_latent": self.mean_latent.tolist(),
        }


class SelfEvolvingGenerator:
    """Bounded contextual Gaussian proposal policy with a lagged reward baseline."""

    def __init__(self, cfg: GenerativeGrammarConfig | None = None) -> None:
        self.cfg = cfg or GenerativeGrammarConfig()
        self.rng = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        self.w_g = torch.zeros((5, 5), dtype=torch.float64)
        self.b_g = torch.tensor([-0.8, -1.0, -1.2, -1.0, -0.8], dtype=torch.float64)
        self.initial_bias = self.b_g.clone()
        self.reward_baseline = 0.0
        self.proposals_total = 0
        self.survivals_total = 0
        self.history: list[dict] = []

    @staticmethod
    def _decode_latent(z: torch.Tensor) -> tuple[float, float, float, float, float]:
        p = z.sigmoid().tolist()
        return 0.25 + 2.25 * p[0], 1.0 + 1.4 * p[1], 0.1 + 1.9 * p[2], p[3], 0.06 + 0.22 * p[4]

    def recent_survival_rate(self, window: int = 6) -> float:
        recent = self.history[-window:]
        return sum(item["survived"] for item in recent) / len(recent) if recent else 0.5

    def propose_recipe(
        self,
        current_dim: int,
        nmse_residual: float,
        spectral_entropy: float,
        free_energy_ratio: float,
    ) -> CandidateRecipe:
        context = torch.tensor(
            [
                min(1.0, math.log(current_dim / 5.0) / math.log(5.0)),
                nmse_residual / (1.0 + nmse_residual),
                spectral_entropy,
                free_energy_ratio,
                1.0 - self.recent_survival_rate(),
            ],
            dtype=torch.float64,
        )
        mean = self.w_g @ context + self.b_g
        exploration = torch.randn(5, generator=self.rng, dtype=torch.float64)
        raw = mean + self.cfg.explore_std * exploration
        self.proposals_total += 1
        return CandidateRecipe(*self._decode_latent(raw), raw, context, exploration, mean)

    def update_from_selection_outcome(self, recipe: CandidateRecipe, assessment: dict, survived: bool) -> None:
        self.survivals_total += int(survived)
        update = 0.0
        reward = assessment["mdl_fitness"]
        if assessment["eligibility_failures"]:
            reward = min(0.0, reward) - 0.05 * len(assessment["eligibility_failures"])

        if self.cfg.evolve_grammar:
            advantage = math.tanh((reward - self.reward_baseline) / 0.12)
            factor = self.cfg.lr_grammar * advantage / (1.0 + float(recipe.context_feat.square().sum()))
            direction = (factor / self.cfg.explore_std) * recipe.exploration
            bias = (self.b_g + direction).clamp(-3.0, 3.0)
            weights = (self.w_g + torch.outer(direction, recipe.context_feat)).clamp(-1.5, 1.5)
            update = math.hypot(float((bias - self.b_g).norm()), float((weights - self.w_g).norm()))
            self.b_g, self.w_g = bias, weights
            self.reward_baseline += 0.2 * (max(-0.5, min(0.5, reward)) - self.reward_baseline)

        self.history.append({
            "proposal_idx": self.proposals_total,
            "survived": survived,
            **recipe.audit(),
            **assessment,
            "selection_reward": reward,
            "grammar_update_norm": update,
            "grammar_bias": self.b_g.tolist(),
            "grammar_weight_norm": float(self.w_g.norm()),
        })
