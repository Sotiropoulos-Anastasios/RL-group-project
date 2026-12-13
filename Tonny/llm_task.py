"""Experiment B task: the LLM writes ONE turn (a message) in the negotiation game.

A message = up to 3 of the agent's own facts + one move:
    PROPOSE own | total | fair | balanced      (the agent's local solver computes the matching)
    ACCEPT                                     (only as Agent 2, accepting the opening offer)
The LLM seat is Agent 1 (opens, turn 1) or Agent 2 (answers the rule partner's opening, turn 2).
Everything else is fixed: the partner is RulePartner; after its message the LLM seat
follows a fixed continuation (default: accept the partner's next offer).

`play_message` is the reward function for GRPO later: it is exact and deterministic, and
needs no extra LLM calls. `all_messages` enumerates every possible message for the
reward-spread preflight (notebook 03).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional

import numpy as np

from comm_env import PROPOSE_OPTIONS, NegotiationGame, RewardConfig, Scenario, WorldConfig
from partners import RulePartner

MOVES = (*PROPOSE_OPTIONS, "accept")


@dataclass(frozen=True)
class Message:
    facts: tuple = ()      # cell indices r*n + c, from the sender's own observed cells
    move: str = "own"      # one of MOVES

    def text(self, n: int = 4) -> str:
        facts = ", ".join(f"R{c // n + 1}-P{c % n + 1}" for c in self.facts) or "none"
        return f"facts [{facts}] + {self.move.upper()}"


class AcceptNext:
    """Continuation for the LLM seat after its message: accept any partner offer, else repeat `fallback`."""

    def __init__(self, fallback: str = "own"):
        self.fallback = fallback

    def __call__(self, game, agent, rng):
        if game.legal_mask(agent)[game.accept_action]:
            return game.accept_action
        return game.propose_base + PROPOSE_OPTIONS.index(self.fallback)


class _ScriptedTurn:
    """Plays the message during the LLM seat's first turn, then hands over to `continuation`."""

    def __init__(self, message: Message, continuation):
        self.message, self.continuation = message, continuation
        self.queue, self.turn_index = None, None

    def __call__(self, game, agent, rng):
        if self.turn_index is None:
            self.turn_index = game.turn
            moves = game.accept_action if self.message.move == "accept" else \
                game.propose_base + PROPOSE_OPTIONS.index(self.message.move)
            self.queue = [*self.message.facts, moves]
        if game.turn == self.turn_index and self.queue:
            return self.queue.pop(0)
        return self.continuation(game, agent, rng)


def start_game(scenario: Scenario, role: int, partner=None, **game_kwargs) -> NegotiationGame:
    """Game positioned at the start of the LLM seat's turn (partner has opened if role == 1)."""
    partner = partner or RulePartner()
    g = NegotiationGame(scenario, **game_kwargs)
    rng = np.random.default_rng(0)
    while g.to_move != role:
        g.step(partner(g, g.to_move, rng))
    return g


def is_valid(game: NegotiationGame, role: int, message: Message) -> bool:
    legal = game.legal_mask(role)
    if len(set(message.facts)) != len(message.facts) or len(message.facts) > game.facts_per_turn:
        return False
    if any(not (0 <= c < game.propose_base) or not legal[c] for c in message.facts):
        return False
    if message.move not in MOVES:
        return False
    return message.move != "accept" or bool(legal[game.accept_action])


def play_message(scenario: Scenario, role: int, message: Message, partner=None, continuation=None,
                 **game_kwargs) -> tuple[float, NegotiationGame]:
    """Exact return of the LLM seat for this message (invalid message -> raises ValueError)."""
    partner = partner or RulePartner()
    continuation = continuation or AcceptNext()
    g = start_game(scenario, role, partner, **game_kwargs)
    if not is_valid(g, role, message):
        raise ValueError(f"invalid message {message}")
    policies = [None, None]
    policies[role], policies[1 - role] = _ScriptedTurn(message, continuation), partner
    rng = np.random.default_rng(0)
    while not g.done:
        g.step(policies[g.to_move](g, g.to_move, rng))
    return float(g.returns[role]), g


def all_messages(scenario: Scenario, role: int, max_facts: int = 3, partner=None, **game_kwargs) -> list:
    """Every valid message for this seat: fact subsets of size 0..max_facts x moves."""
    g = start_game(scenario, role, partner, **game_kwargs)
    legal = g.legal_mask(role)
    cells = [c for c in range(g.propose_base) if legal[c]]
    out = []
    for k in range(min(max_facts, g.facts_per_turn) + 1):
        for facts in combinations(cells, k):
            for move in PROPOSE_OPTIONS:
                out.append(Message(facts, move))
    if legal[g.accept_action]:
        out.append(Message((), "accept"))
    return out


def extreme_message(scenario: Scenario, role: int, k: int = 3, move: str = "own", partner=None,
                    **game_kwargs) -> Message:
    """Scripted reference message: the k own facts farthest from 50 + `move`."""
    g = start_game(scenario, role, partner, **game_kwargs)
    legal = g.legal_mask(role)
    cells = [c for c in range(g.propose_base) if legal[c]]
    vals = np.array([g.views[role].observed[divmod(c, g.n)] for c in cells])
    order = np.argsort(-np.abs(vals - g.world.unknown_score), kind="stable")
    return Message(tuple(sorted(cells[i] for i in order[:k])), move)
