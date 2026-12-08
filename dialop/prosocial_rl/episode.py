"""Bounded, logged two-agent episodes on top of the Phase 1B DialOp interface.

This module does not change scenario generation, assignment scoring or turns.
Only the experiment controller should have access to the Episode object.
A policy receives an immutable AgentView, never the underlying game object.
"""
from dataclasses import asdict, dataclass
import random
import re
from typing import Callable

import numpy as np
from dialop.envs import OptimizationEnv


@dataclass(frozen=True)
class AgentView:
    """Everything the currently acting policy is permitted to receive."""
    player: str
    instructions: str
    observation: str  # Own scaled private table + own dialogue observations.
    reviewers: tuple[str, ...]  # Public names; tuple positions are stable IDs.
    papers: tuple[str, ...]
    actions_left: int  # Public budget, including the current attempted action.
    legal_actions: tuple[str, ...]  # Legal action types, not a guarantee of valid content.


@dataclass(frozen=True)
class ActionRecord:
    """One attempted action; contains private data for researchers only."""
    attempt: int
    actor: str
    observation_before: str
    actions_left_before: int
    legal_actions_before: tuple[str, ...]
    action: str
    action_type: str
    invalid_action: bool | None  # None means a software failure, not a policy error.
    error: str | None
    next_player: str | None
    reward: float | None  # None means no trustworthy reward due to software failure.
    terminated: bool
    truncated: bool
    failed: bool
    assignment_score: float | None


class Episode:
    """Manage a fresh synthetic game with a hard, external action budget.

    All attempts, including invalid actions, count towards the budget.
    A valid agreement on the final allowed attempt takes precedence over timeout.
    On timeout no assignment is awarded, and no proposal is accepted automatically.
    """

    def __init__(self, seed: int, max_actions: int = 30):
        if type(max_actions) is not int or max_actions < 1:
            raise ValueError("max_actions must be a positive integer.")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32).")
        self.seed = seed
        self.max_actions = max_actions
        self._env = OptimizationEnv()  # Reuse the validated implementation.
        self.reset()

    def reset(self) -> AgentView:
        """Recreate the same seeded scenario and clear all episode statistics."""
        # DialOp uses global RNGs. Restore their prior state to avoid perturbing
        # other experiments; generation here is sequential, not thread-safe.
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            random.seed(self.seed)
            np.random.seed(self.seed)
            obs = self._env.reset()
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        self._observations = {p: obs[p] for p in self._env.players}
        self._turn = obs["turn_player"]
        self._records: list[ActionRecord] = []
        self.terminated = False
        self.truncated = False
        self.failed = False
        self._assignment_score = None
        self._accepted_assignment = None
        return self.current_view()

    @property
    def done(self) -> bool:
        """The controller must stop on agreement, timeout or software failure."""
        return self.terminated or self.truncated or self.failed

    @property
    def records(self) -> tuple[ActionRecord, ...]:
        """Researcher-only trace; policies must never be given this property."""
        return tuple(self._records)

    def current_view(self) -> AgentView:
        """Build the view of only the player whose turn it is."""
        if self.done:
            raise RuntimeError("Episode is closed. Reset before requesting another action.")
        game = self._env.game
        i = self._env.players.index(self._turn)
        # Text proposals are always complete in the corrected environment.
        legal = ("accept", "reject") if game.proposal is not None else ("message", "propose")
        return AgentView(
            player=self._turn,
            instructions=self._env.instructions[i],
            observation=self._observations[self._turn],
            reviewers=tuple(game.WORKERS[:game.num_rows]),
            papers=tuple(game.TASKS[:game.num_cols]),
            actions_left=self.max_actions - len(self._records),
            legal_actions=legal,
        )

    def step(self, action: str) -> ActionRecord:
        """Process one policy output and log its actual result."""
        view = self.current_view()  # Also prevents stepping after closure.
        if not isinstance(action, str):
            raise TypeError("Policy must return a text action (str).")
        match = re.match(r"\s*\[(\w+)\]", action)
        action_type = match.group(1) if match else "malformed"
        attempt = len(self._records) + 1

        try:
            obs, resample = self._env.step(action)
            # A resample is an unexpected processing failure, not a valid
            # transition. Do not retry blindly: the game may have mutated.
            if resample:
                raise RuntimeError("DialOp returned resample=True.")
            info = obs["info"]
            invalid = bool(info["invalid_action"])
            reward = float(obs["reward"])
            self.terminated = bool(obs["done"])
            if self.terminated:
                self._assignment_score = float(info["score"])
                self._accepted_assignment = [
                    [int(r), int(c)] for r, c in self._env.game.proposal
                ]
            # Preserve the original turn policy, including after rejection.
            self._turn = obs["turn_player"]
            # Append only each player's own observation delta. Never append info
            # or the other player's private table to a policy's prompt.
            for player in self._env.players:
                if obs[player]:
                    self._observations[player] += "\n" + obs[player]
            # Agreement wins if it arrives on the final allowed attempt.
            self.truncated = not self.terminated and attempt >= self.max_actions
        except Exception as exc:
            self.failed = True
            self.terminated = False
            self.truncated = False
            self._records.append(ActionRecord(
                attempt, view.player, view.observation, view.actions_left,
                view.legal_actions, action, action_type, None, str(exc), None,
                None, False, False, True, None,
            ))
            raise RuntimeError("Episode aborted: unexpected environment failure.") from exc

        record = ActionRecord(
            attempt, view.player, view.observation, view.actions_left,
            view.legal_actions, action, action_type, invalid, info.get("error"),
            None if self.done else self._turn, reward, self.terminated,
            self.truncated, False, self._assignment_score,
        )
        self._records.append(record)
        return record

    def summary(self) -> dict:
        """Return episode-level metrics (not a policy observation)."""
        valid = [r for r in self.records if r.invalid_action is False]
        return {
            "seed": self.seed,
            "max_actions": self.max_actions,
            "agreement": self.terminated and not self.failed,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "failed": self.failed,
            "num_actions": len(self.records),
            "num_valid_actions": len(valid),
            "num_invalid_actions": sum(r.invalid_action is True for r in self.records),
            "num_messages": sum(r.action_type == "message" for r in valid),
            "num_proposals": sum(r.action_type == "propose" for r in valid),
            "num_rejections": sum(r.action_type == "reject" for r in valid),
            "num_acceptances": sum(r.action_type == "accept" for r in valid),
            "assignment_score": self._assignment_score if not self.failed else None,
            "task_reward": None if self.failed else sum(r.reward for r in self.records),
        }

    def trajectory(self) -> dict:
        """Export a JSON-ready private trace for analysis or future training."""
        return {
            "summary": self.summary(),
            "accepted_assignment": self._accepted_assignment if not self.failed else None,
            "actions": [asdict(r) for r in self.records],
        }


def run_episode(episode: Episode, policies: dict[str, Callable[[AgentView], str]]) -> dict:
    """Collect a trajectory using two interchangeable policies.

    Policies receive their own view only. Exceptions from policies are allowed
    to propagate; do not treat a policy implementation failure as a game score.
    """
    while not episode.done:
        view = episode.current_view()  # Select the actual current player.
        action = policies[view.player](view)  # Script now; LLM policy later.
        episode.step(action)  # Apply and log the policy's action.
    return episode.summary()
