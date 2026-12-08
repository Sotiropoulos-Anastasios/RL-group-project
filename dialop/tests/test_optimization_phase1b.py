import random
import unittest
import numpy as np
from dialop.envs.optimization import OptimizationEnv
from dialop.envs.base_env import GameError


class OptimizationRegression(unittest.TestCase):
    def make_env(self, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        env = OptimizationEnv()
        env.reset()
        return env

    def text(self, game, pairs, sep="\n", full=False):
        titles = game.TASKS if full else [
            t.split(":", 1)[0] for t in game.TASKS
        ]
        return "[propose] " + sep.join(["Proposal:"] + [
            f"{titles[c]}: {game.WORKERS[r]}" for r, c in pairs
        ])

    def accept(self, env, pairs, sep="\n", full=False):
        game = env.game
        obs, resample = env.step(self.text(game, pairs, sep, full))
        self.assertFalse(resample)
        self.assertFalse(obs["done"])
        self.assertFalse(obs["info"]["invalid_action"])
        self.assertEqual(obs["reward"], 0)
        self.assertEqual(set(game.proposal), set(pairs))
        obs, resample = env.step("[accept]")
        self.assertFalse(resample)
        self.assertTrue(obs["done"])
        expected = sum(game.table.values[r, c] for r, c in pairs)
        self.assertEqual(obs["info"]["score"], expected)
        self.assertAlmostEqual(obs["reward"], expected / game.best_assignment_reward)
        return obs

    def test_optimum(self):
        env = self.make_env()
        obs = self.accept(env, env.game.best_assignment)
        self.assertEqual(obs["info"]["score"], 637)
        self.assertEqual(obs["reward"], 1.0)

    def test_suboptimal(self):
        env = self.make_env()
        pairs = [(int(r), int(c)) for r, c in env.game.best_assignment]
        pairs[0], pairs[1] = (pairs[0][0], pairs[1][1]), (pairs[1][0], pairs[0][1])
        obs = self.accept(env, pairs, sep="<br/>", full=True)
        self.assertEqual(obs["info"]["score"], 542)

    def test_text_duplicate(self):
        env = self.make_env()
        obs, resample = env.step(self.text(env.game, [(0, 0)] * 8))
        self.assertFalse(resample)
        self.assertTrue(obs["info"]["invalid_action"])
        self.assertIsNone(env.game.proposal)
        self.assertEqual(env.game.turn_player, 0)

    def test_game_duplicate_and_out_of_range(self):
        env = self.make_env()
        game = env.game
        for pairs in ([(0, 0)] * 8, [(r, 0) for r in range(8)],
                      [(0, c) for c in range(8)],
                      [(-1, 0)] + [(r, r) for r in range(1, 8)],
                      [(8, 0)] + [(r, r) for r in range(1, 8)],
                      [(0.0, 0)] + [(r, r) for r in range(1, 8)]):
            with self.subTest(pairs=pairs):
                with self.assertRaises(ValueError):
                    game.table.score(pairs)
                with self.assertRaises(ValueError):
                    game.propose(None, 0, proposal_ids=pairs)
                self.assertIsNone(game.proposal)
                self.assertEqual(game.turn_player, 0)

    def test_partial_cannot_be_accepted(self):
        env = self.make_env()
        game = env.game
        game.propose(None, 0, proposal_ids=[(0, 0)])
        self.assertFalse(game.is_full_proposal)
        with self.assertRaises(ValueError):
            game.proposal_response({"accept": True}, 1)
        self.assertFalse(game.terminated)

    def test_reject_then_propose(self):
        env = self.make_env()
        game = env.game
        env.step(self.text(game, game.best_assignment))
        obs, resample = env.step("[reject]")
        self.assertFalse(resample)
        self.assertFalse(obs["done"])
        self.assertEqual(obs["reward"], 0)
        self.assertIsNone(game.proposal)
        self.assertFalse(game.is_full_proposal)
        self.assertEqual(game.turn_player, 1)
        self.assertEqual(obs["turn_player"], "player-2")
        self.accept(env, game.best_assignment)

    def test_no_repeated_acceptance(self):
        env = self.make_env()
        self.accept(env, env.game.best_assignment)
        with self.assertRaises(GameError):
            env.step("[accept]")
        with self.assertRaises(ValueError):
            env.game.proposal_response({"accept": True}, env.game.turn_player)

    def test_message_turns_and_multiline(self):
        env = self.make_env()
        for i in range(4):
            before = env.game.turn_player
            obs, resample = env.step("[message] first\nsecond")
            self.assertFalse(resample)
            self.assertEqual(env.game.turn_player, 1 - before)
            self.assertEqual(obs["turn_player"], env.players[1 - before])
            self.assertEqual(env.game.action_log[-1]["player"], before)
            self.assertEqual(env.game.action_log[-1]["message"]["data"], "first\nsecond")
            self.assertEqual(obs["info"]["num_msgs"], i + 1)

    def test_unknown_paper_and_actions(self):
        env = self.make_env()
        invalid = self.text(env.game, env.game.best_assignment).replace(
            env.game.TASKS[2].split(":")[0], "NO_SUCH_PAPER")
        for text in (invalid, "[accept]", "[unknown] test", "[accept] extra"):
            obs, resample = env.step(text)
            self.assertFalse(resample)
            self.assertTrue(obs["info"]["invalid_action"])
            self.assertEqual(obs["reward"], 0)
            self.assertEqual(obs["info"]["num_msgs"], 0)
            self.assertIsNone(env.game.proposal)

    def test_several_seeds(self):
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                env = self.make_env(seed)
                obs = self.accept(env, env.game.best_assignment)
                self.assertEqual(obs["reward"], 1.0)


if __name__ == "__main__":
    unittest.main()
