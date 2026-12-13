"""The group's PDF setup in Tonny's game: one learning receiver vs a predefined Agent 1.

Flow (3 turns, no timeouts possible):
  T1  Agent 1 (rule) discloses information per CONDITION, then PROPOSEs an opening.
  T2  Agent 2 (learner: PPO or LLM) either ACCEPTs the opening, or sends up to 3 of its own
      facts (communication back to Agent 1) plus a counteroffer (PROPOSE a solver option).
  T3  Agent 1 ACCEPTs the counter if its estimated utility >= 0.8 x its best estimated
      utility (its estimate includes the learner's facts), otherwise REJECTs.
  Rejection -> hybrid fallback (average over hybrids of opening and counter), and the
  reward is scaled: R_disagree = (1 - c) * R_fallback (PDF 3.2).

Metrics (PDF 4.1/4.2 + Erfan): decision outcome shares, % gap to R* (best deal the rule
would accept), and the unconstrained optimum over all 4! assignments (`learner_oracle`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from typing import Optional

import numpy as np

from comm_env import (NegotiationGame, RewardConfig, REWARD_ARMS, Scenario, WorldConfig,
                      match_text, run_episode)

ACCEPT_RATIO = 0.8                       # group agreement (PDF example value)
C_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)   # PDF 3.2
CONDITIONS = {                           # PDF 3.3 (+ "0_none" as a no-disclosure ablation)
    "1_exact": dict(scores=True, priorities="exact"),
    "2_words": dict(scores=True, priorities="words"),
    "3_scores": dict(scores=True, priorities=None),
    "0_none": dict(scores=False, priorities=None),
}
RECEIVER = 1                             # the learner is Agent 2

PDF_GAME = dict(max_turns=3, first_mover=0, final_decision=True, fallback="hybrid",
                accommodate=True, partner_ratio=ACCEPT_RATIO, pdf_features=True)


def pdf_rewards(c: float, arm: str = "welfare") -> RewardConfig:
    return replace(REWARD_ARMS[arm], disagreement_c=float(c))


def pdf_game_kwargs(c: float, arm: str = "welfare", world: WorldConfig = WorldConfig(), **extra) -> dict:
    return dict(PDF_GAME, world=world, rewards=pdf_rewards(c, arm), **extra)


class PDFAgent1:
    """Predefined Agent 1. Opening: disclose per condition, then PROPOSE `opening` option.
    Final turn: accept iff own estimated utility of the counter >= ratio x best estimate."""

    def __init__(self, condition: str = "3_scores", ratio: float = ACCEPT_RATIO, opening: str = "own"):
        self.condition, self.ratio, self.opening = condition, ratio, opening

    def __call__(self, game: NegotiationGame, agent: int, rng) -> int:
        if game.turn == 0:
            cfg = CONDITIONS[self.condition]
            if cfg["scores"] or cfg["priorities"]:
                game.disclose(agent, scores=cfg["scores"], priorities=cfg["priorities"])
            return game.propose_base + game.options.index(self.opening)
        legal = game.legal_mask(agent)
        if legal[game.accept_action] and \
                game.local_scores(agent, game.offer)[1] >= self.ratio * game.best_own_estimate(agent) - 1e-10:
            return game.accept_action
        return game.reject_action if game.final_decision else game.propose_base + game.options.index(self.opening)


# ---------------------------------------------------------------------------
# One receiver message = facts (<= 3 own cells) + move. Used by the LLM and for enumeration.
# ---------------------------------------------------------------------------

MOVES = ("accept", "own", "total", "fair", "balanced", "accommodate")


@dataclass(frozen=True)
class Reply:
    facts: tuple = ()        # cell indices r*n + c
    move: str = "accept"

    def text(self, n: int = 4) -> str:
        facts = ", ".join(f"R{c // n + 1}-P{c % n + 1}" for c in self.facts) or "none"
        return f"SHARE: {facts} | MOVE: {self.move}"


class _ReplyPolicy:
    def __init__(self, reply: Reply):
        self.reply, self.queue = reply, None

    def __call__(self, game, agent, rng):
        if self.queue is None:
            last = game.accept_action if self.reply.move == "accept" else \
                game.propose_base + game.options.index(self.reply.move)
            self.queue = list(self.reply.facts) + [last]
        return self.queue.pop(0)


def start_game(scenario: Scenario, condition: str, c: float = 0.0, arm: str = "welfare",
               agent1: Optional[PDFAgent1] = None, **extra) -> NegotiationGame:
    """Play Agent 1's opening; returns the game waiting for the receiver's reply."""
    g = NegotiationGame(scenario, **pdf_game_kwargs(c, arm, **extra))
    a1 = agent1 or PDFAgent1(condition)
    g.step(a1(g, 0, None))
    return g


def is_valid(game: NegotiationGame, reply: Reply) -> bool:
    if reply.move not in MOVES or len(reply.facts) > game.facts_per_turn or len(set(reply.facts)) != len(reply.facts):
        return False
    if reply.move == "accept" and reply.facts:
        return False                      # facts before accepting are pointless; keep the space small
    legal = game.legal_mask(RECEIVER)
    return all(0 <= f < game.propose_base and legal[f] for f in reply.facts)


def play_reply(scenario: Scenario, condition: str, reply: Reply, c: float = 0.0, arm: str = "welfare",
               invalid_reward: float = 0.0, **extra):
    """Exact reward of one receiver reply (deterministic, no LLM calls). Returns (reward, game|None)."""
    g = start_game(scenario, condition, c, arm, **extra)
    if not is_valid(g, reply):
        return invalid_reward, None
    pol = [PDFAgent1(condition), _ReplyPolicy(reply)]
    while not g.done:
        g.step(pol[g.to_move](g, g.to_move, None))
    return float(g.returns[RECEIVER]), g


def all_replies(game: NegotiationGame, max_facts: int = 3) -> list:
    cells = [f for f in range(game.propose_base) if game.legal_mask(RECEIVER)[f]]
    out = [Reply((), "accept")]
    for k in range(max_facts + 1):
        for fs in combinations(cells, k):
            out += [Reply(fs, m) for m in MOVES[1:]]
    return out


def replay_all_c(scenario: Scenario, condition: str, reply: Reply, c_values=C_VALUES, arm="welfare") -> dict:
    """The receiver never sees c, so one reply can be scored for every c (PDF evaluation shortcut):
    play once at c=0; a deal pays the same for every c, a rejection pays (1-c) x fallback - message costs."""
    r0, g = play_reply(scenario, condition, reply, 0.0, arm)
    if g is None or g.outcome == "deal":
        return {c: r0 for c in c_values}
    cost = g.rewards.message_cost * len(reply.facts)
    return {c: (1 - c) * (r0 + cost) - cost for c in c_values}


# ---------------------------------------------------------------------------
# Scripted receivers (baselines in the learner's seat)
# ---------------------------------------------------------------------------

class ScriptedReceiver:
    """accept_any, or counter with `move` after sharing `k` facts chosen by `facts`
    ("extreme": farthest from 50, "novel_extreme": only cells Agent 1 cannot see, "high")."""

    def __init__(self, move="accommodate", k=0, facts="novel_extreme", accept_if_ok=False):
        self.move, self.k, self.facts, self.accept_if_ok = move, k, facts, accept_if_ok

    def __call__(self, game, agent, rng):
        legal = game.legal_mask(agent)
        if self.move == "accept":
            return game.accept_action
        if self.accept_if_ok and legal[game.accept_action]:
            # accept the opening if it is at least as good (own estimate) as our counter
            mine = game.options_for(agent)[self.move]["own"]
            if game.local_scores(agent, game.offer)[1] >= mine - 1e-10:
                return game.accept_action
        cells = [c for c in range(game.propose_base) if legal[c]]
        if cells and game.turn_facts < self.k:
            obs = game.views[agent].observed
            if self.facts == "novel_extreme":
                novel = [c for c in cells if (divmod(c, game.n) not in game.received[agent])]
                cells = novel or cells
            vals = np.array([obs[divmod(c, game.n)] for c in cells])
            key = vals if self.facts == "high" else np.abs(vals - game.world.unknown_score)
            return cells[int(np.argmax(key))]
        return game.propose_base + game.options.index(self.move)


def receiver_baselines() -> dict:
    return {
        "accept_opening": ScriptedReceiver("accept"),
        "counter_own": ScriptedReceiver("own"),
        "counter_balanced": ScriptedReceiver("balanced"),
        "counter_accommodate": ScriptedReceiver("accommodate"),
        "counter_accommodate_3facts": ScriptedReceiver("accommodate", k=3),
        "smart_accommodate_3facts": ScriptedReceiver("accommodate", k=3, accept_if_ok=True),
    }


def evaluate_receiver(scenarios, receiver, condition: str, c: float, arm: str = "welfare",
                      mute_receiver: bool = False, seed: int = 0):
    """Play `receiver` as Agent 2 vs PDFAgent1 on every world; one row per world (DataFrame)."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    kw = pdf_game_kwargs(c, arm, muted_agents=(RECEIVER,) if mute_receiver else ())
    rows = [run_episode(s, [PDFAgent1(condition), receiver], rng, **kw).summary(perspective=RECEIVER)
            for s in scenarios]
    return pd.DataFrame(rows)


def best_reply_table(scenarios, condition: str, c_values=C_VALUES, arm: str = "welfare"):
    """Per world: best achievable reward within the message space (best single reply), for every c.
    This is the ceiling for any receiver policy in this interface (LLM or PPO)."""
    import pandas as pd
    rows = []
    for s in scenarios:
        g0 = start_game(s, condition, 0.0, arm)
        replies = all_replies(g0)
        scores = {c: [] for c in c_values}
        for rep in replies:
            for c, r in replay_all_c(s, condition, rep, c_values, arm).items():
                scores[c].append(r)
        for c in c_values:
            v = np.array(scores[c])
            rows.append(dict(seed=s.seed, condition=condition, c=c, best_reply=v.max(), mean_reply=v.mean(),
                             best_reply_text=replies[int(v.argmax())].text(s.n),
                             accept_opening=v[0], n_replies=len(v)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# LLM prompt / parsing (used by the Kaggle notebook; CPU-testable)
# ---------------------------------------------------------------------------

def _paper_line(w, words: bool) -> str:
    if words:
        hi = [f"P{j + 1}" for j in np.flatnonzero(w)]
        return "Agent 1 values these papers highly: " + (", ".join(hi) or "none") + "; the rest are normal."
    return "Agent 1 paper weights: " + ", ".join(f"P{j + 1}={x:g}" for j, x in enumerate(w))


def build_prompt(game: NegotiationGame) -> str:
    """Receiver's prompt after Agent 1's opening. Uses only the receiver's private information."""
    n, me = game.n, RECEIVER
    v = game.views[me]
    def grid(fn):
        return "\n".join("  R%d: " % (r + 1) + " ".join(fn(r, c) for c in range(n)) for r in range(n))
    own = grid(lambda r, c: f"{int(v.observed[r, c]):>3}" if v.mask[r, c] else "  ?")
    recv = game.received[me]
    told = grid(lambda r, c: f"{int(recv[(r, c)]):>3}" if (r, c) in recv else "  -")
    pri = game.received_priorities[me]
    pri_text = "Agent 1 did not say which papers it prioritises." if pri is None else _paper_line(pri[1], pri[0] == "words")
    opts = game.options_for(me)
    opt_lines = "\n".join(f"  {k}: {match_text(o['assignment'])}  (your estimate: mean {o['mean']:.2f}, "
                          f"your utility {o['own']:.2f}, fairness {o['fair']:.2f})" for k, o in opts.items())
    q, u, f = game.local_scores(me, game.offer)
    cells = [f"R{c // n + 1}-P{c % n + 1}" for c in range(game.propose_base) if game.legal_mask(me)[c]]
    return (
        "You are Agent 2 negotiating a reviewer-paper assignment (4 reviewers R1-R4, 4 papers P1-P4, "
        "each reviewer gets exactly one paper). Scores are 0-100 fit; '?' means you cannot see it (assume 50).\n"
        f"Your paper weights (your priorities): {', '.join(f'P{j + 1}={x:g}' for j, x in enumerate(v.weights))}\n"
        f"Scores you observe:\n{own}\n"
        f"Scores Agent 1 told you:\n{told}\n{pri_text}\n\n"
        f"Agent 1 proposes: {match_text(game.offer)}  (your estimate: mean {q:.2f}, your utility {u:.2f}, "
        f"fairness {f:.2f})\n"
        f"Agent 1 will accept a counteroffer only if it keeps at least {int(game.partner_ratio * 100)}% of its own "
        "best utility, judged by what Agent 1 knows (scores you share change what it knows). If it rejects, "
        "a compromise between the two offers is imposed, which is usually worse for everyone.\n"
        "Your goal: a good assignment overall (quality), fair to both agents, and good for you.\n\n"
        f"Counteroffer options (computed by your solver):\n{opt_lines}\n"
        f"Scores you may share (at most 3): {', '.join(cells)}\n\n"
        "Reply with exactly two lines:\nSHARE: <comma-separated cells like R1-P2, or none>\n"
        "MOVE: <accept | own | total | fair | balanced | accommodate>"
    )


def parse_reply(text: str, n: int = 4) -> Optional[Reply]:
    """Parse 'SHARE: R1-P2, R3-P4 / MOVE: fair'. Returns None if malformed."""
    import re
    share = re.search(r"SHARE\s*:\s*(.*)", text, re.I)
    move = re.search(r"MOVE\s*:\s*([A-Za-z]+)", text, re.I)
    if not move:
        return None
    m = move.group(1).lower()
    if m not in MOVES:
        return None
    facts = []
    if share:
        for r, c in re.findall(r"R\s*(\d)\s*[-_ ]?\s*P\s*(\d)", share.group(1).split("\n")[0], re.I):
            r, c = int(r) - 1, int(c) - 1
            if not (0 <= r < n and 0 <= c < n):
                return None
            facts.append(r * n + c)
    if len(set(facts)) != len(facts):
        return None
    return Reply(tuple(facts), m)
