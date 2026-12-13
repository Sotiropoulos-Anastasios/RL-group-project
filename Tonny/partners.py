"""Fixed policies: the rule partner, scripted baselines, and a wrapper for trained policies.

Every policy is a callable (game, agent, rng) -> action index and only uses the
agent's private information (its estimate, weights, the current offer).
"""
from __future__ import annotations

import numpy as np

from comm_env import PROPOSE_OPTIONS, NegotiationGame


class RulePartner:
    """Threshold negotiator, the multi-turn version of notebook 09's `rule_decision`.

    1. ACCEPT the partner's offer if its estimated own utility >= reservation_ratio x
       (best own utility on the current estimate)  [or always, if accept_any].
    2. Otherwise SHARE a private fact while fewer than `fact_budget` were sent.
       strategy: "informative" (farthest from 50, i.e. changes the partner's estimate
       most), "highest" or "random".
    3. Otherwise PROPOSE the solver option maximising (1-fp)*own + fp*fair among
       options that meet the reservation level (own-optimal always qualifies).
    Because acceptance uses the *current estimate*, facts received from the other
    agent can change this partner's decision: that is what makes communication matter.
    """

    def __init__(self, reservation_ratio=0.85, fact_budget=1, strategy="informative",
                 fairness_pref=0.2, accept_any=False):
        self.reservation_ratio, self.fact_budget = reservation_ratio, fact_budget
        self.strategy, self.fairness_pref, self.accept_any = strategy, fairness_pref, accept_any

    def __call__(self, game: NegotiationGame, agent: int, rng: np.random.Generator) -> int:
        legal = game.legal_mask(agent)
        floor = self.reservation_ratio * game.best_own_estimate(agent) - 1e-10
        if legal[game.accept_action]:
            if self.accept_any or game.local_scores(agent, game.offer)[1] >= floor:
                return game.accept_action
        shares = [c for c in range(game.propose_base) if legal[c]]
        if shares and len(game.shared[agent]) < self.fact_budget:
            values = [game.views[agent].observed[divmod(c, game.n)] for c in shares]
            if self.strategy == "informative":
                return shares[int(np.argmax(np.abs(np.array(values) - game.world.unknown_score)))]
            if self.strategy == "highest":
                return shares[int(np.argmax(values))]
            if self.strategy == "random":
                return int(rng.choice(shares))
            raise ValueError(self.strategy)
        opts = game.options_for(agent)
        eligible = [k for k, name in enumerate(PROPOSE_OPTIONS) if opts[name]["own"] >= floor]
        fp = self.fairness_pref
        k = max(eligible, key=lambda k: (1 - fp) * opts[PROPOSE_OPTIONS[k]]["own"] + fp * opts[PROPOSE_OPTIONS[k]]["fair"])
        return game.propose_base + k


class EvidenceCounter:
    """Strong scripted communicator: on its first turn(s) attach k facts to a PROPOSE of
    solver option `option`; from turn `accept_from` on, accept whatever is offered.
    Facts are chosen like RulePartner ("informative" = farthest from 50, or "random")."""

    def __init__(self, k=3, option="own", strategy="informative", accept_from=2):
        self.k, self.option, self.strategy, self.accept_from = k, option, strategy, accept_from

    def __call__(self, game, agent, rng):
        legal = game.legal_mask(agent)
        if legal[game.accept_action] and game.turn >= self.accept_from:
            return game.accept_action
        shares = [c for c in range(game.propose_base) if legal[c]]
        if shares and game.turn_facts < self.k:
            if self.strategy == "random":
                return int(rng.choice(shares))
            values = np.array([game.views[agent].observed[divmod(c, game.n)] for c in shares])
            return shares[int(np.argmax(np.abs(values - game.world.unknown_score)))]
        return game.propose_base + PROPOSE_OPTIONS.index(self.option)


class RandomAgent:
    """Uniformly random legal action (sanity baseline)."""

    def __call__(self, game, agent, rng):
        return int(rng.choice(np.flatnonzero(game.legal_mask(agent))))


class PolicyAgent:
    """Wrap a trained sb3-contrib MaskablePPO policy (or model) as a fixed policy."""

    def __init__(self, policy, deterministic=True):
        self.policy, self.deterministic = policy, deterministic

    def __call__(self, game, agent, rng):
        obs = game.observation(agent)
        action, _ = self.policy.predict(obs, deterministic=self.deterministic,
                                        action_masks=game.legal_mask(agent))
        return int(action)


def default_partner() -> RulePartner:
    """The fixed partner used for training stage 1 and for evaluation."""
    return RulePartner()


def baselines() -> dict:
    """Scripted policies to compare a learned policy against (all play the learner's seat)."""
    return {
        "no_comm": RulePartner(fact_budget=0),
        "random_facts": RulePartner(fact_budget=2, strategy="random"),
        "extreme_facts": RulePartner(fact_budget=2, strategy="informative"),
        "highest_facts": RulePartner(fact_budget=2, strategy="highest"),
        "accept_any": RulePartner(fact_budget=0, accept_any=True),
        "extreme_then_accept": RulePartner(fact_budget=2, strategy="informative", accept_any=True),
        "counter_no_facts": EvidenceCounter(k=0),
        "counter_random_facts": EvidenceCounter(k=3, strategy="random"),
        "counter_extreme_facts": EvidenceCounter(k=3, strategy="informative"),
        "random_legal": RandomAgent(),
    }
