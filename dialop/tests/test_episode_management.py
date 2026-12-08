"""Regression tests for Phase 2A; no model, GPU or network required."""
from dataclasses import asdict
import random
import unittest
from unittest.mock import patch

import numpy as np
from dialop.envs import OptimizationEnv
from prosocial_rl.episode import Episode, run_episode


def proposal(game, pairs):
    """Researcher helper: serialize explicit reviewer-paper pairs."""
    return "[propose] Proposal:\n" + "\n".join(
        f"{game.TASKS[c]}: {game.WORKERS[r]}" for r, c in pairs
    )


class EpisodeManagementTests(unittest.TestCase):
    def test_agreement_on_final_attempt(self):
        ep = Episode(seed=42, max_actions=2)
        game = ep._env.game  # Privileged access only in a correctness test.
        ep.step(proposal(game, game.best_assignment))
        final = ep.step("[accept]")
        self.assertTrue(final.terminated)
        self.assertFalse(final.truncated)
        self.assertEqual(final.reward, 1.0)
        self.assertEqual(final.assignment_score, 637)
        self.assertEqual(ep.summary()["num_actions"], 2)
        with self.assertRaises(RuntimeError):
            ep.step("[accept]")

    def test_timeout_without_agreement(self):
        ep = Episode(42, max_actions=2)
        ep.step("[message] Hello")
        ep.step("[message] Still discussing")
        self.assertTrue(ep.truncated)
        self.assertFalse(ep.terminated)
        self.assertEqual(ep.summary()["task_reward"], 0)
        self.assertIsNone(ep.summary()["assignment_score"])
        with self.assertRaises(RuntimeError):
            ep.step("[message] Extra action")

    def test_pending_proposal_at_timeout(self):
        ep = Episode(42, max_actions=1)
        game = ep._env.game
        result = ep.step(proposal(game, game.best_assignment))
        self.assertTrue(result.truncated)
        self.assertFalse(result.terminated)
        self.assertEqual(result.reward, 0)
        self.assertIsNone(ep.trajectory()["accepted_assignment"])

    def test_invalid_attempts_count_and_keep_turn(self):
        ep = Episode(42, max_actions=2)
        first = ep.step("[accept]")
        self.assertTrue(first.invalid_action)
        self.assertEqual(ep.current_view().player, "player-1")
        self.assertEqual(ep.current_view().actions_left, 1)
        second = ep.step("[unknown] no")
        self.assertTrue(second.truncated)
        self.assertEqual(ep.summary()["num_invalid_actions"], 2)
        self.assertEqual(ep.summary()["num_valid_actions"], 0)

    def test_rejection_retains_turn(self):
        ep = Episode(42, max_actions=4)
        game = ep._env.game
        action = proposal(game, game.best_assignment)
        ep.step(action)
        ep.step("[reject]")
        self.assertEqual(ep.current_view().player, "player-2")
        ep.step(action)
        ep.step("[accept]")
        self.assertEqual(ep.summary()["num_rejections"], 1)
        self.assertEqual(ep.summary()["num_proposals"], 2)
        self.assertEqual(ep.summary()["task_reward"], 1.0)

    def test_private_views_and_error_isolation(self):
        ep = Episode(42, max_actions=4)
        original = ep._env._init_from_action_log()
        first = ep.current_view()
        self.assertEqual(first.observation, original["player-1"])
        self.assertNotEqual(first.observation, original["player-2"])
        self.assertNotIn("best_assignment", asdict(first))
        ep.step("[unknown] PRIVATE_INVALID_MARKER")
        self.assertIn("PRIVATE_INVALID_MARKER", ep.current_view().observation)
        ep.step("[message] PUBLIC_MARKER")
        second = ep.current_view()
        self.assertEqual(second.player, "player-2")
        self.assertTrue(second.observation.startswith(original["player-2"]))
        self.assertIn("PUBLIC_MARKER", second.observation)
        self.assertNotIn("PRIVATE_INVALID_MARKER", second.observation)
        self.assertNotIn(original["player-1"], second.observation)

    def test_reset_clears_state_and_reproduces_scenario(self):
        ep = Episode(42, max_actions=1)
        initial = ep.current_view()
        ep.step("[message] old episode")
        self.assertTrue(ep.done)
        self.assertEqual(ep.reset(), initial)
        self.assertFalse(ep.done)
        self.assertEqual(len(ep.records), 0)
        self.assertEqual(ep.summary()["task_reward"], 0)

    def test_unexpected_failure_not_a_policy_error(self):
        ep = Episode(42, max_actions=3)
        with patch.object(ep._env, "step", return_value=({}, True)):
            with self.assertRaises(RuntimeError):
                ep.step("[message] hello")
        self.assertTrue(ep.failed)
        self.assertTrue(ep.done)
        self.assertIsNone(ep.records[0].invalid_action)
        self.assertIsNone(ep.summary()["task_reward"])
        self.assertFalse(ep.truncated)

    def test_scripted_policies_receive_only_current_view(self):
        ep = Episode(42, max_actions=3)
        seen = []
        def policy(view):
            seen.append(view.player)
            return "[message] testing"
        result = run_episode(ep, {"player-1": policy, "player-2": policy})
        self.assertEqual(seen, ["player-1", "player-2", "player-1"])
        self.assertTrue(result["truncated"])
        self.assertEqual(result["num_messages"], 3)

    def test_generation_preserves_global_rng_states(self):
        random.seed(123)
        np.random.seed(123)
        py_state = random.getstate()
        np_state = np.random.get_state()
        Episode(42)
        self.assertEqual(random.getstate(), py_state)
        now = np.random.get_state()
        self.assertEqual(now[0], np_state[0])
        np.testing.assert_array_equal(now[1], np_state[1])
        self.assertEqual(now[2:], np_state[2:])


if __name__ == "__main__":
    unittest.main()
