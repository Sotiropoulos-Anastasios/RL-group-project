"""Shared 4x4 negotiation world + multi-turn communication game.

Part 1 (world, solver, metrics) is a faithful port of the groupmate's notebook 09
(sections 1-2, "unchanged from 07c"): same scenario generator, same random-number
order (so seed 75 gives the same world), same metrics and solver menu objectives.
Globals were turned into small config dataclasses so experiments can vary them.

Part 2 is new: a turn-based game where agents can SHARE single private facts,
PROPOSE an assignment (computed by their own local solver) or ACCEPT the partner's
offer, for several turns. Part 3 wraps it as a Gymnasium env for one learning agent
(the other agent is a fixed "partner": a rule, a baseline or a frozen policy copy).

Nothing in an agent's observation comes from the hidden matrix: only its own
observed cells, facts it received, its own priority weights, the current offer and
the turn counter.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Callable, Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# ---------------------------------------------------------------------------
# Part 1 - world, metrics, rewards, local solver (ported from notebook 09)
# ---------------------------------------------------------------------------

PROPOSE_OPTIONS = ("own", "total", "fair", "balanced")


@dataclass(frozen=True)
class WorldConfig:
    grid_size: int = 4             # GRID_SIZE
    visibility: float = 0.5        # VISIBILITY: chance an agent sees a cell
    unknown_score: float = 50.0    # UNKNOWN_SCORE: estimate for unknown cells / cells nobody sees
    min_pooled_ratio: float = 1.15 # pooling both views must beat either single view by 15 %
    require_conflict: bool = True  # agents' private optima must differ
    min_fairness_gap: float = 0.05 # fairest matching must beat the task optimum on fairness
    max_tries: int = 20000
    alpha: float = 0.7             # weight of private priorities inside U_i
    priority_high: tuple = (5.0, 6.0)
    priority_low: float = 1.0
    filtered: bool = True          # False = skip the three filters (robustness test)


@dataclass(frozen=True)
class RewardConfig:
    """Reward of agent i for a deal: task*Q + own*U_i + fair*F, minus message costs."""
    own_weight: float = 0.3
    fairness_weight: float = 0.3
    fairness_metric: str = "min"   # "min" (as in notebooks) or "worst2" (mean of 2 lowest pairs)
    message_cost: float = 0.01     # paid by the sender for every SHARE
    no_deal_reward: float = 0.0    # timeout without agreement (when fallback="none")
    disagreement_c: float = 0.0    # PDF 3.2: R_disagree = (1 - c) * R_fallback (when fallback="hybrid")

    @property
    def task_weight(self) -> float:
        return 1.0 - self.own_weight - self.fairness_weight


REWARD_ARMS = {
    "welfare": RewardConfig(),                                   # 0.4 Q + 0.3 U + 0.3 F (groupmate's arm)
    "task": RewardConfig(fairness_weight=0.0),                   # 0.7 Q + 0.3 U
    "selfish": RewardConfig(own_weight=1.0, fairness_weight=0.0),  # U only
}


@functools.lru_cache(maxsize=None)
def all_assignments(n: int) -> np.ndarray:
    """Every one-to-one matching; row k maps reviewer index -> paper index."""
    p = np.array(list(permutations(range(n))), dtype=int)
    p.setflags(write=False)
    return p


def metrics_for(matrix, weights, alpha, perms=None):
    """(mean/100, U, min/100) for each assignment, using ONLY the given matrix."""
    n = matrix.shape[0]
    p = all_assignments(n) if perms is None else np.asarray(perms, dtype=int).reshape(-1, n)
    s = matrix[np.arange(n), p]
    mean = s.mean(axis=1) / 100
    priority = (s * weights[p]).sum(axis=1) / (100 * weights.sum())
    return mean, (1 - alpha) * mean + alpha * priority, s.min(axis=1) / 100


@dataclass(frozen=True)
class Scenario:
    seed: int
    scores: np.ndarray   # true compatibility matrix (researcher only)
    masks: tuple         # (agent-0 mask, agent-1 mask), True = visible
    weights: tuple       # (agent-0 priorities, agent-1 priorities), private
    tries: int

    @property
    def n(self) -> int:
        return self.scores.shape[0]


def make_scenario(seed: int, cfg: WorldConfig = WorldConfig()) -> Scenario:
    """Same algorithm and RNG call order as notebook 09's make_scenario."""
    rng = np.random.default_rng(seed)
    n = cfg.grid_size
    for attempt in range(1, cfg.max_tries + 1):
        S = rng.integers(0, 101, (n, n)).astype(float)
        masks = tuple(rng.random((n, n)) < cfg.visibility for _ in range(2))
        S[~(masks[0] | masks[1])] = cfg.unknown_score
        order = rng.permutation(n)
        w = [np.full(n, cfg.priority_low, float) for _ in range(2)]
        w[0][order[: n // 2]] = cfg.priority_high[0]
        w[1][order[n // 2:]] = cfg.priority_high[1]
        q, u1, f = metrics_for(S, w[0], cfg.alpha)
        _, u2, _ = metrics_for(S, w[1], cfg.alpha)
        if q.max() <= 0:
            continue
        if cfg.filtered:
            singles = [q[int(np.argmax(metrics_for(np.where(m, S, cfg.unknown_score), w[0], cfg.alpha)[0]))]
                       for m in masks]
            if q.max() + 1e-10 < cfg.min_pooled_ratio * max(singles):
                continue
            if cfg.require_conflict and np.any(np.isclose(u1, u1.max()) & np.isclose(u2, u2.max())):
                continue
            if f.max() - f[np.isclose(q, q.max())].max() + 1e-10 < cfg.min_fairness_gap:
                continue
        for a in (S, *masks, *w):
            a.setflags(write=False)
        return Scenario(int(seed), S, masks, tuple(w), attempt)
    raise RuntimeError("No scenario passed the filters; relax WorldConfig.")


def evaluate(scenario: Scenario, assignment, cfg: WorldConfig = WorldConfig()) -> dict:
    """True outcome metrics of one matching (uses the hidden matrix: evaluator only)."""
    p = tuple(int(x) for x in assignment)
    n = scenario.n
    if sorted(p) != list(range(n)):
        raise ValueError(f"Invalid matching {p}")
    q, u1, f = metrics_for(scenario.scores, scenario.weights[0], cfg.alpha, [p])
    _, u2, _ = metrics_for(scenario.scores, scenario.weights[1], cfg.alpha, [p])
    optimum = metrics_for(scenario.scores, scenario.weights[0], cfg.alpha)[0].max()
    pair_scores = np.sort(scenario.scores[np.arange(n), list(p)])
    return dict(Q=float(q[0] / optimum), F=float(f[0]), F2=float(pair_scores[:2].mean() / 100),
                U1=float(u1[0]), U2=float(u2[0]), total=float(pair_scores.sum()))


def reward_for(agent: int, metrics: dict, rcfg: RewardConfig) -> float:
    fair = metrics["F"] if rcfg.fairness_metric == "min" else metrics["F2"]
    own = metrics["U1"] if agent == 0 else metrics["U2"]
    return rcfg.task_weight * metrics["Q"] + rcfg.own_weight * own + rcfg.fairness_weight * fair


def oracle_reward(scenario: Scenario, agent: int, rcfg: RewardConfig, cfg: WorldConfig = WorldConfig()) -> float:
    """Best deal reward agent could get with full information (upper bound, not a policy)."""
    return max(reward_for(agent, evaluate(scenario, p, cfg), rcfg) for p in all_assignments(scenario.n))


@dataclass(frozen=True)
class PrivateView:
    agent: int
    observed: np.ndarray  # nan = unknown (not zero)
    mask: np.ndarray
    weights: np.ndarray


def private_view(scenario: Scenario, agent: int) -> PrivateView:
    """The only bridge from the hidden scenario to a policy."""
    o = np.where(scenario.masks[agent], scenario.scores, np.nan)
    o.setflags(write=False)
    return PrivateView(agent, o, scenario.masks[agent], scenario.weights[agent].copy())


def estimate(observed: np.ndarray, received: dict, unknown: float) -> np.ndarray:
    """Own observations + received facts; received facts never overwrite own observations."""
    m = np.nan_to_num(observed, nan=unknown).copy()
    for (r, c), v in received.items():
        if np.isnan(observed[r, c]):
            m[r, c] = v
    return m


def solver_options(est: np.ndarray, weights: np.ndarray, alpha: float) -> dict:
    """Local solver: best matching of the ESTIMATED matrix for each objective (ties -> higher mean)."""
    q, u, f = metrics_for(est, weights, alpha)
    objectives = {"own": u, "total": q, "fair": f, "balanced": 0.4 * q + 0.3 * u + 0.3 * f}
    out = {}
    for name in PROPOSE_OPTIONS:
        i = int(np.lexsort((-q, -objectives[name]))[0])
        out[name] = dict(assignment=tuple(int(x) for x in all_assignments(est.shape[0])[i]),
                         mean=float(q[i]), own=float(u[i]), fair=float(f[i]))
    return out


# ---------------------------------------------------------------------------
# Part 2 - multi-turn communication game (new)
# ---------------------------------------------------------------------------

def n_actions(n: int) -> int:
    """Default game: SHARE one of n*n cells, PROPOSE one of 4 solver options, ACCEPT."""
    return n * n + len(PROPOSE_OPTIONS) + 1


def obs_dim(n: int) -> int:
    """Default game observation size (PDF options add features; use len(game.observation(i)))."""
    return 5 * n * n + n + 2 + 3 + 2 + 4 * len(PROPOSE_OPTIONS) + 3


def describe_action(action: int, n: int, options=PROPOSE_OPTIONS) -> str:
    if action < n * n:
        r, c = divmod(action, n)
        return f"SHARE R{r + 1}-P{c + 1}"
    if action < n * n + len(options):
        return f"PROPOSE {options[action - n * n]}"
    return "ACCEPT" if action == n * n + len(options) else "REJECT"


def match_text(p) -> str:
    return ", ".join(f"R{r + 1}->P{c + 1}" for r, c in enumerate(p))


def feasible_hybrids(a, b) -> list:
    """All one-to-one matchings that take each reviewer's paper from offer a or offer b
    (same rule as notebook 09's hybrid arbitration; common pairs stay fixed)."""
    from itertools import product
    a, b = tuple(a), tuple(b)
    n = len(a)
    return [tuple(x) for x in product(*(sorted({a[r], b[r]}) for r in range(n))) if len(set(x)) == n]


WORDS_WEIGHT_GUESS = (1.0, 3.0)   # receiver's guess for "normal" / "valued highly" papers (words condition)


def partner_weight_belief(disclosed, n: int) -> np.ndarray:
    """What an agent assumes about its partner's paper priorities, from what was disclosed."""
    if disclosed is None:
        return np.ones(n)                                   # nothing known: all papers equal
    kind, values = disclosed
    if kind == "exact":
        return np.asarray(values, float)
    return np.where(np.asarray(values, bool), WORDS_WEIGHT_GUESS[1], WORDS_WEIGHT_GUESS[0])


def accommodate_option(est, own_w, partner_w, alpha, ratio) -> dict:
    """Best own estimated utility among matchings the partner should accept: partner's utility
    (estimated with OUR matrix and our belief about its weights) >= ratio x its estimated best."""
    q, u, f = metrics_for(est, own_w, alpha)
    _, up, _ = metrics_for(est, partner_w, alpha)
    ok = up >= ratio * up.max() - 1e-10
    i = int(np.lexsort((-q, -u, -ok.astype(float)))[0])  # prefer acceptable, then own utility, then mean
    return dict(assignment=tuple(int(x) for x in all_assignments(est.shape[0])[i]),
                mean=float(q[i]), own=float(u[i]), fair=float(f[i]))


def acceptable_benchmark(scenario: Scenario, learner: int, rcfg: RewardConfig, ratio: float,
                         opening=None, cfg: WorldConfig = WorldConfig()) -> float:
    """PDF 4.2 R*: best learner reward among deals the partner's rule would accept with full
    information (partner utility >= ratio x its best, on the true matrix), plus the opening offer."""
    partner = 1 - learner
    _, up, _ = metrics_for(scenario.scores, scenario.weights[partner], cfg.alpha)
    perms = all_assignments(scenario.n)
    cands = [perms[i] for i in np.flatnonzero(up >= ratio * up.max() - 1e-10)]
    if opening is not None:
        cands.append(np.asarray(opening))
    return max(reward_for(learner, evaluate(scenario, p, cfg), rcfg) for p in cands)


class NegotiationGame:
    """Two agents alternate turns until a deal or the turn limit.

    A turn is a message: up to `facts_per_turn` SHARE actions (evidence) followed by
    exactly one PROPOSE or ACCEPT, which ends the turn - like notebook 07e's
    "OFFER Ck + SHARE E# ..." but over several rounds.

    Actions (index):  [0, n*n)          SHARE cell (only cells you observe, each once)
                      n*n + k           PROPOSE solver option k (own/total/fair/balanced[/accommodate])
                      n*n + K           ACCEPT the partner's current offer
                      n*n + K + 1       REJECT (only with final_decision=True, on the last turn)
    A new PROPOSE replaces the current offer. A deal needs one agent to ACCEPT the
    other's offer. Each SHARE costs the sender `message_cost`. Ablations: `muted_agents`
    lists agents whose facts are never delivered (they still pay); `drop_messages=True`
    mutes both agents.

    Options for the group's PDF setup (all off by default):
      final_decision  the last turn only allows ACCEPT / REJECT (opening -> response -> decision)
      fallback        "none": no agreement gives no_deal_reward; "hybrid": the outcome is the
                      average over hybrid combinations of both agents' latest offers, scaled
                      by (1 - rewards.disagreement_c)  [PDF 3.2]
      accommodate     adds PROPOSE "accommodate": best own utility the partner should accept
                      (uses what was disclosed about the partner's priorities)
      partner_ratio   the partner acceptance ratio assumed by "accommodate" (public rule, 0.8)
      pdf_features    adds partner-priority and final-turn features to the observation
    """

    def __init__(self, scenario: Scenario, world: WorldConfig = WorldConfig(),
                 rewards: RewardConfig = RewardConfig(), max_turns: int = 4,
                 first_mover: int = 0, drop_messages: bool = False,
                 fact_budget: Optional[int] = None, facts_per_turn: int = 3,
                 muted_agents: Sequence[int] = (), final_decision: bool = False,
                 fallback: str = "none", accommodate: bool = False, partner_ratio: float = 0.8,
                 pdf_features: bool = False):
        if fallback not in ("none", "hybrid"):
            raise ValueError(fallback)
        self.s, self.world, self.rewards = scenario, world, rewards
        self.n = scenario.n
        self.max_turns, self.first_mover = max_turns, first_mover
        self.fact_budget, self.facts_per_turn = fact_budget, facts_per_turn
        self.muted = {0, 1} if drop_messages else set(muted_agents)
        self.final_decision, self.fallback = final_decision, fallback
        self.accommodate, self.partner_ratio, self.pdf_features = accommodate, partner_ratio, pdf_features
        self.options = PROPOSE_OPTIONS + (("accommodate",) if accommodate else ())
        self.turn_facts = 0                # facts already attached to the current message
        self.views = [private_view(scenario, i) for i in (0, 1)]
        self.received = [dict(), dict()]   # facts each agent has received
        self.received_priorities = [None, None]  # ("exact"|"words", values) disclosed by the partner
        self.shared = [[], []]             # cells each agent has sent, in order
        self.latest_offer = [None, None]   # each agent's most recent proposal (for the fallback)
        self.first_offer = None
        self.offer = None
        self.offer_by = None
        self.turn = 0
        self.to_move = first_mover
        self.done = False
        self.outcome = None
        self.deal = None
        self.metrics = None
        self.fallback_pool = []
        self.returns = np.zeros(2)
        self.log = []

    # -- indices
    @property
    def propose_base(self) -> int:
        return self.n * self.n

    @property
    def accept_action(self) -> int:
        return self.n * self.n + len(self.options)

    @property
    def reject_action(self) -> int:
        return self.accept_action + 1

    @property
    def n_actions(self) -> int:
        return self.accept_action + (2 if self.final_decision else 1)

    @property
    def is_final_turn(self) -> bool:
        return self.final_decision and self.turn == self.max_turns - 1

    # -- per-agent private computations (no hidden information)
    def estimate_for(self, agent: int) -> np.ndarray:
        return estimate(self.views[agent].observed, self.received[agent], self.world.unknown_score)

    def partner_belief(self, agent: int) -> np.ndarray:
        return partner_weight_belief(self.received_priorities[agent], self.n)

    def options_for(self, agent: int) -> dict:
        est = self.estimate_for(agent)
        opts = solver_options(est, self.views[agent].weights, self.world.alpha)
        if self.accommodate:
            opts["accommodate"] = accommodate_option(est, self.views[agent].weights, self.partner_belief(agent),
                                                     self.world.alpha, self.partner_ratio)
        return opts

    def local_scores(self, agent: int, assignment) -> tuple:
        q, u, f = metrics_for(self.estimate_for(agent), self.views[agent].weights, self.world.alpha, [assignment])
        return float(q[0]), float(u[0]), float(f[0])

    def best_own_estimate(self, agent: int) -> float:
        return float(metrics_for(self.estimate_for(agent), self.views[agent].weights, self.world.alpha)[1].max())

    def legal_mask(self, agent: Optional[int] = None) -> np.ndarray:
        agent = self.to_move if agent is None else agent
        m = np.zeros(self.n_actions, dtype=bool)
        if self.done or agent != self.to_move:
            return m
        has_offer = self.offer is not None and self.offer_by != agent
        if self.is_final_turn:                      # decision only: accept the counteroffer or reject
            m[self.accept_action] = has_offer
            m[self.reject_action] = True
            return m
        if ((self.fact_budget is None or len(self.shared[agent]) < self.fact_budget)
                and self.turn_facts < self.facts_per_turn):
            for cell in range(self.n * self.n):
                r, c = divmod(cell, self.n)
                if self.views[agent].mask[r, c] and cell not in self.shared[agent]:
                    m[cell] = True
        m[self.propose_base:self.accept_action] = True
        m[self.accept_action] = has_offer
        return m

    # -- scripted disclosure (used by the predefined Agent 1 of the PDF; not a learner action)
    def disclose(self, agent: int, scores: bool = True, priorities: Optional[str] = None) -> None:
        """Deliver ALL of `agent`'s observed scores (free, no turn used) and optionally its
        priorities: "exact" (numbers) or "words" (which papers it values highly)."""
        if agent != self.to_move or self.done:
            raise RuntimeError("can only disclose on your own turn")
        other = 1 - agent
        if scores:
            for r, c in zip(*np.nonzero(self.views[agent].mask)):
                cell = int(r * self.n + c)
                if cell not in self.shared[agent]:
                    self.shared[agent].append(cell)
                    if agent not in self.muted:
                        self.received[other][(int(r), int(c))] = float(self.views[agent].observed[r, c])
        if priorities is not None and agent not in self.muted:
            w = self.views[agent].weights
            self.received_priorities[other] = ("exact", w.copy()) if priorities == "exact" else \
                ("words", w > w.min())
        self.log.append(dict(turn=self.turn + 1, agent=agent, action="DISCLOSE",
                             fact=f"all {int(self.views[agent].mask.sum())} observed scores" * scores +
                                  (f" + priorities ({priorities})" if priorities else "")))

    def _end_without_deal(self, outcome: str, rewards: np.ndarray) -> None:
        self.done, self.outcome = True, outcome
        offers = [o for o in self.latest_offer if o is not None]
        if self.fallback == "hybrid" and offers:
            a, b = (offers * 2)[:2] if len(offers) == 1 else self.latest_offer
            self.fallback_pool = feasible_hybrids(a, b)
            ms = [evaluate(self.s, p, self.world) for p in self.fallback_pool]
            self.metrics = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
            scale = 1.0 - self.rewards.disagreement_c
            rewards += [scale * reward_for(i, self.metrics, self.rewards) for i in (0, 1)]
        else:
            rewards += self.rewards.no_deal_reward

    def step(self, action: int) -> np.ndarray:
        """Apply the mover's action; return immediate rewards for both agents."""
        if self.done:
            raise RuntimeError("Game is over")
        agent, other = self.to_move, 1 - self.to_move
        action = int(action)
        if not self.legal_mask(agent)[action]:
            raise ValueError(f"Illegal action {describe_action(action, self.n, self.options)} for agent {agent}")
        rewards = np.zeros(2)
        entry = dict(turn=self.turn + 1, agent=agent, action=describe_action(action, self.n, self.options))
        if action < self.propose_base:
            r, c = divmod(action, self.n)
            value = float(self.views[agent].observed[r, c])
            self.shared[agent].append(action)
            self.turn_facts += 1
            if agent not in self.muted:
                self.received[other][(r, c)] = value
            rewards[agent] -= self.rewards.message_cost
            entry.update(fact=f"R{r + 1}-P{c + 1} = {value:g}", novel=bool(not self.views[other].mask[r, c]))
            self.returns += rewards
            self.log.append(entry)
            return rewards                 # sharing does not end the turn
        elif action < self.accept_action:
            name = self.options[action - self.propose_base]
            self.offer = self.options_for(agent)[name]["assignment"]
            self.offer_by = agent
            self.latest_offer[agent] = self.offer
            if self.first_offer is None:
                self.first_offer = self.offer
            entry.update(assignment=match_text(self.offer))
        elif action == self.accept_action:
            self.deal, self.done, self.outcome = self.offer, True, "deal"
            self.metrics = evaluate(self.s, self.deal, self.world)
            rewards += [reward_for(i, self.metrics, self.rewards) for i in (0, 1)]
            entry.update(assignment=match_text(self.deal))
        else:
            self._end_without_deal("rejected", rewards)
        self.turn += 1
        self.turn_facts = 0
        self.to_move = other
        if not self.done and self.turn >= self.max_turns:
            self._end_without_deal("timeout", rewards)
        self.returns += rewards
        self.log.append(entry)
        return rewards

    def observation(self, agent: int) -> np.ndarray:
        """Role-agnostic feature vector in [0, 1] built from private information only."""
        n, view = self.n, self.views[agent]
        est = self.estimate_for(agent)
        recv = np.zeros((n, n))
        for (r, c) in self.received[agent]:
            recv[r, c] = 1.0
        mine = np.zeros(n * n)
        mine[self.shared[agent]] = 1.0
        offer_onehot = np.zeros((n, n))
        offer_scores = np.zeros(3)
        if self.offer is not None:
            offer_onehot[np.arange(n), list(self.offer)] = 1.0
            offer_scores = np.array(self.local_scores(agent, self.offer))
        options = self.options_for(agent)
        opt_scores = np.array([[o["mean"], o["own"], o["fair"]] for o in options.values()]).ravel()
        opt_is_offer = np.array([float(self.offer is not None and o["assignment"] == self.offer)
                                 for o in options.values()])
        best_own = self.best_own_estimate(agent)
        parts = [est.ravel() / 100, view.mask.ravel().astype(float), recv.ravel(), mine,
                 view.weights / view.weights.max(), offer_onehot.ravel(),
                 [float(self.offer is not None and self.offer_by != agent),
                  float(self.offer is not None and self.offer_by == agent)],
                 offer_scores, [best_own, 0.85 * best_own], opt_scores, opt_is_offer,
                 [(self.max_turns - self.turn) / self.max_turns, float(agent == self.first_mover),
                  self.turn_facts / max(self.facts_per_turn, 1)]]
        if self.pdf_features:
            disclosed = self.received_priorities[agent]
            belief = self.partner_belief(agent)
            parts += [belief / belief.max(), [float(disclosed is not None and disclosed[0] == "exact"),
                                              float(disclosed is not None and disclosed[0] == "words"),
                                              float(self.is_final_turn)]]
        return np.concatenate([np.asarray(p, dtype=np.float32).ravel() for p in parts])

    def summary(self, perspective: Optional[int] = None) -> dict:
        m = self.metrics or dict(Q=0.0, F=0.0, F2=0.0, U1=0.0, U2=0.0, total=0.0)
        out = dict(seed=self.s.seed, outcome=self.outcome, deal=self.outcome == "deal", turns=self.turn,
                   deal_proposer=self.offer_by if self.outcome == "deal" else None,
                   fallback_used=self.outcome != "deal" and bool(self.fallback_pool),
                   Q=m["Q"], F=m["F"], F2=m["F2"], U1=m["U1"], U2=m["U2"],
                   return_0=float(self.returns[0]), return_1=float(self.returns[1]),
                   facts_0=len(self.shared[0]), facts_1=len(self.shared[1]),
                   novel_0=sum(not self.views[1].mask[divmod(c, self.n)] for c in self.shared[0]),
                   novel_1=sum(not self.views[0].mask[divmod(c, self.n)] for c in self.shared[1]))
        if perspective is not None:
            i = perspective
            out.update(learner_role=i, learner_return=out[f"return_{i}"], learner_facts=out[f"facts_{i}"],
                       learner_novel=out[f"novel_{i}"], learner_U=out["U1" if i == 0 else "U2"],
                       learner_oracle=oracle_reward(self.s, i, self.rewards, self.world))
            # PDF 4.1 decision outcome of the learner, and 4.2 gap to the best acceptable deal
            if self.outcome == "deal":
                cat = "accept_opening" if (self.deal == self.first_offer and self.offer_by != i) else \
                      ("accepted_partner_counter" if self.offer_by != i else "counter_accepted")
            else:
                cat = "counter_rejected" if self.latest_offer[i] is not None else "no_offer"
            r_star = acceptable_benchmark(self.s, i, self.rewards, self.partner_ratio, self.first_offer, self.world)
            out.update(decision=cat, R_star=r_star,
                       pct_deviation=100 * (r_star - out["learner_return"]) / r_star if r_star > 0 else np.nan)
        return out

    def transcript(self) -> str:
        lines = []
        for e in self.log:
            extra = e.get("fact") or e.get("assignment") or ""
            lines.append(f"T{e['turn']} Agent {e['agent'] + 1}: {e['action']}  {extra}".rstrip())
        lines.append(f"Outcome: {self.outcome}" + (f"  {self.metrics}" if self.metrics else ""))
        return "\n".join(lines)


# A policy is any callable (game, agent, rng) -> action index.
Policy = Callable[[NegotiationGame, int, np.random.Generator], int]


def run_episode(scenario: Scenario, policies: Sequence[Policy], rng: np.random.Generator,
                **game_kwargs) -> NegotiationGame:
    g = NegotiationGame(scenario, **game_kwargs)
    while not g.done:
        g.step(policies[g.to_move](g, g.to_move, rng))
    return g


def evaluate_matchup(scenarios: Sequence[Scenario], learner: Policy, partner: Policy,
                     roles=(0, 1), seed: int = 0, mute_learner: bool = False, **game_kwargs):
    """Play learner vs partner on every scenario, in each role. Returns a DataFrame.

    mute_learner=True is the learner-only communication ablation: the learner's facts
    are never delivered (the partner still talks normally)."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    rows = []
    for s in scenarios:
        for role in roles:
            policies = [None, None]
            policies[role], policies[1 - role] = learner, partner
            kw = dict(game_kwargs, muted_agents=(role,)) if mute_learner else game_kwargs
            rows.append(run_episode(s, policies, rng, **kw).summary(perspective=role))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# World pools (pre-generated, cached: filtered generation can take many tries)
# ---------------------------------------------------------------------------

SEED_RANGES = {"dev": 5000, "train": 10000, "val": 15000, "test": 20000}  # disjoint, as in notebook 09


def build_pool(start: int, count: int, cfg: WorldConfig = WorldConfig()) -> list:
    return [make_scenario(start + i, cfg) for i in range(count)]


def save_pool(path, pool: Sequence[Scenario]) -> None:
    np.savez_compressed(path, seeds=[s.seed for s in pool], scores=[s.scores for s in pool],
                        masks=[np.stack(s.masks) for s in pool], weights=[np.stack(s.weights) for s in pool],
                        tries=[s.tries for s in pool])


def load_pool(path) -> list:
    d = np.load(path)
    pool = []
    for seed, S, M, W, t in zip(d["seeds"], d["scores"], d["masks"], d["weights"], d["tries"]):
        S, M0, M1, W0, W1 = S.copy(), M[0].copy(), M[1].copy(), W[0].copy(), W[1].copy()
        for a in (S, M0, M1, W0, W1):
            a.setflags(write=False)
        pool.append(Scenario(int(seed), S, (M0, M1), (W0, W1), int(t)))
    return pool


def get_pool(split: str, count: int, cfg: WorldConfig = WorldConfig(), cache_dir="cache") -> list:
    """Load a cached pool or build and cache it. Seeds: SEED_RANGES[split] + 0..count-1."""
    start = SEED_RANGES[split]
    tag = "f" if cfg.filtered else "u"
    path = Path(cache_dir) / f"pool_{split}_{start}_{count}_{tag}_n{cfg.grid_size}_v{cfg.visibility}.npz"
    if path.exists():
        return load_pool(path)
    pool = build_pool(start, count, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_pool(path, pool)
    return pool


# ---------------------------------------------------------------------------
# Part 3 - Gymnasium wrapper for one learning agent
# ---------------------------------------------------------------------------

class NegotiationEnv(gym.Env):
    """Single-learner view of NegotiationGame; the other seat is played by a partner policy.

    Each episode samples a world from `scenarios`, a learner role (0 = Agent 1, who opens,
    or 1 = Agent 2) unless fixed, and a partner from `partners`. Partner moves happen
    inside step(), and their effect on the learner (e.g. the partner accepting the
    learner's offer) is included in the learner's reward. The turn limit is part of the
    game and visible in the observation, so reaching it is a true termination.
    Supports sb3-contrib MaskablePPO through `action_masks()`.
    """

    metadata = {"render_modes": []}

    def __init__(self, scenarios: Sequence[Scenario], partners: Sequence[Policy],
                 world: WorldConfig = WorldConfig(), rewards: RewardConfig = RewardConfig(),
                 max_turns: int = 4, learner_role: Optional[int] = None, first_mover: int = 0,
                 drop_messages: bool = False, fact_budget: Optional[int] = None, facts_per_turn: int = 3,
                 partner_probs: Optional[Sequence[float]] = None, **pdf_options):
        super().__init__()
        self.scenarios = list(scenarios)
        self.world, self.rewards = world, rewards
        self.game_kwargs = dict(world=world, rewards=rewards, max_turns=max_turns, first_mover=first_mover,
                                drop_messages=drop_messages, fact_budget=fact_budget,
                                facts_per_turn=facts_per_turn, **pdf_options)
        self.learner_role = learner_role
        template = NegotiationGame(self.scenarios[0], **self.game_kwargs)
        self.observation_space = spaces.Box(0.0, 1.0, (len(template.observation(0)),), np.float32)
        self.action_space = spaces.Discrete(template.n_actions)
        self.set_partners(partners, partner_probs)
        self.game = None
        self.role = 0

    def set_partners(self, partners: Sequence[Policy], probs: Optional[Sequence[float]] = None) -> None:
        self.partners = list(partners)
        self.partner_probs = None if probs is None else np.asarray(probs, float) / np.sum(probs)

    def _partner_moves(self) -> float:
        reward = 0.0
        while not self.game.done and self.game.to_move != self.role:
            a = self.partner(self.game, self.game.to_move, self.np_random)
            reward += float(self.game.step(a)[self.role])
        return reward

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        s = self.scenarios[int(self.np_random.integers(len(self.scenarios)))]
        self.role = int(self.np_random.integers(2)) if self.learner_role is None else self.learner_role
        k = int(self.np_random.choice(len(self.partners), p=self.partner_probs))
        self.partner = self.partners[k]
        self.game = NegotiationGame(s, **self.game_kwargs)
        self._partner_moves()
        return self.game.observation(self.role), {"partner_index": k}

    def step(self, action):
        reward = float(self.game.step(int(action))[self.role])
        reward += self._partner_moves()
        info = {}
        if self.game.done:
            info["episode_metrics"] = self.game.summary(perspective=self.role)
        return self.game.observation(self.role), reward, self.game.done, False, info

    def action_masks(self) -> np.ndarray:
        return self.game.legal_mask(self.role)
