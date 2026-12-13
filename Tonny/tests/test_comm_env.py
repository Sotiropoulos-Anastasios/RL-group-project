import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comm_env import (PROPOSE_OPTIONS, REWARD_ARMS, NegotiationEnv, NegotiationGame, RewardConfig,  # noqa: E402
                      WorldConfig, all_assignments, evaluate, load_pool, make_scenario, metrics_for,
                      n_actions, obs_dim, oracle_reward, reward_for, run_episode, save_pool)
from partners import RandomAgent, RulePartner, baselines  # noqa: E402

S75 = make_scenario(75)


def test_seed75_matches_groupmate_world():
    # Values copied from results/phase07e_terminal_acceptance/.../worlds.jsonl (notebook 07e/09).
    expected = [[93, 7, 12, 74], [50, 32, 10, 27], [50, 50, 36, 100], [50, 1, 13, 46]]
    assert np.array_equal(S75.scores, expected)
    assert S75.tries == 510
    assert S75.weights[0].tolist() == [5, 1, 1, 5] and S75.weights[1].tolist() == [1, 6, 6, 1]
    assert S75.masks[0][0].tolist() == [False, False, True, True]
    assert S75.masks[1][0].tolist() == [True, True, False, True]


def test_filters_hold():
    for seed in range(10000, 10010):
        s = make_scenario(seed)
        q, u1, f = metrics_for(s.scores, s.weights[0], 0.7)
        _, u2, _ = metrics_for(s.scores, s.weights[1], 0.7)
        assert not np.any(np.isclose(u1, u1.max()) & np.isclose(u2, u2.max()))  # real conflict
        assert np.all(s.scores[~(s.masks[0] | s.masks[1])] == 50)


def test_evaluate_and_reward():
    best = max(all_assignments(4), key=lambda p: S75.scores[np.arange(4), p].sum())
    m = evaluate(S75, best)
    assert m["Q"] == pytest.approx(1.0) and m["total"] == 238
    with pytest.raises(ValueError):
        evaluate(S75, (0, 0, 1, 2))
    r = reward_for(1, m, REWARD_ARMS["welfare"])
    assert r == pytest.approx(0.4 * m["Q"] + 0.3 * m["U2"] + 0.3 * m["F"])
    assert oracle_reward(S75, 1, REWARD_ARMS["welfare"]) >= r - 1e-12


def test_legal_actions_and_illegal_rejected():
    g = NegotiationGame(S75)
    mask = g.legal_mask(0)
    assert mask.shape == (n_actions(4),)
    observed_cells = {r * 4 + c for r, c in zip(*np.nonzero(S75.masks[0]))}
    assert {i for i in range(16) if mask[i]} == observed_cells
    assert not mask[g.accept_action]            # no offer yet
    assert not g.legal_mask(1).any()            # not agent 1's turn
    unseen = next(i for i in range(16) if i not in observed_cells)
    with pytest.raises(ValueError):
        g.step(unseen)


def test_share_updates_partner_estimate_only_for_unknown_cells():
    g = NegotiationGame(S75)
    # Agent 0 sees R1-P3 = 12; agent 1 does not see it.
    cell = 0 * 4 + 2
    assert S75.masks[0][0, 2] and not S75.masks[1][0, 2]
    r = g.step(cell)
    assert r[0] == pytest.approx(-RewardConfig().message_cost)
    assert g.estimate_for(1)[0, 2] == 12 and g.log[-1]["novel"]
    assert g.to_move == 0 and g.turn == 0     # sharing does not end the turn
    with pytest.raises(ValueError):           # cannot share the same cell twice
        g.step(cell)
    # A shared fact can never overwrite an observed cell.
    g2 = NegotiationGame(S75)
    g2.received[1][(0, 0)] = 0.0              # agent 1 observes R1-P1 = 93
    assert g2.estimate_for(1)[0, 0] == 93


def test_facts_per_turn_limit_and_turn_end():
    g = NegotiationGame(S75, facts_per_turn=2)
    cells = [i for i in range(16) if g.legal_mask(0)[i]]
    g.step(cells[0]); g.step(cells[1])
    assert not g.legal_mask(0)[:16].any()     # message full: must PROPOSE now
    g.step(g.propose_base)
    assert g.to_move == 1 and g.turn == 1 and g.turn_facts == 0
    assert g.legal_mask(1)[g.accept_action]


def test_mute_ablations():
    g = NegotiationGame(S75, drop_messages=True)
    g.step(2)
    assert g.received[1] == {} and g.estimate_for(1)[0, 2] == 50 and g.shared[0] == [2]
    m = NegotiationGame(S75, muted_agents=(0,))
    m.step(2)
    m.step(m.propose_base)
    assert m.received[1] == {}
    share1 = next(i for i in range(16) if m.legal_mask(1)[i])
    m.step(share1)                             # agent 1 is not muted
    assert len(m.received[0]) == 1


def test_deal_and_timeout():
    g = NegotiationGame(S75)
    g.step(g.propose_base + PROPOSE_OPTIONS.index("total"))
    rewards = g.step(g.accept_action)
    assert g.done and g.outcome == "deal" and g.deal == g.offer
    assert rewards[0] == pytest.approx(reward_for(0, g.metrics, RewardConfig()))
    with pytest.raises(RuntimeError):
        g.step(0)
    t = NegotiationGame(S75, max_turns=2)
    t.step(t.propose_base)
    out = t.step(t.propose_base)                 # counter-proposal on the final turn
    assert t.done and t.outcome == "timeout" and out.tolist() == [0.0, 0.0]


def test_observation_has_no_hidden_information():
    # Change a cell agent 0 cannot see: its observation must not change.
    s2 = make_scenario(75)
    hidden = np.argwhere(~S75.masks[0])[0]
    scores = S75.scores.copy()
    scores[tuple(hidden)] = 99 if scores[tuple(hidden)] != 99 else 1
    scores.setflags(write=False)
    s2 = type(S75)(75, scores, S75.masks, S75.weights, S75.tries)
    a, b = NegotiationGame(S75), NegotiationGame(s2)
    for g in (a, b):
        g.step(g.propose_base)  # agent 0 proposes
    assert np.array_equal(a.observation(0), b.observation(0))
    assert a.observation(0).shape == (obs_dim(4),)
    assert a.observation(0).min() >= 0 and a.observation(0).max() <= 1


def test_episodes_always_end_and_baselines_run():
    rng = np.random.default_rng(0)
    pool = [make_scenario(s) for s in range(10000, 10005)]
    for s in pool:
        for pol in [*baselines().values(), RandomAgent()]:
            g = run_episode(s, [pol, RulePartner()], rng)
            assert g.done and g.turn <= 4


def test_pool_roundtrip(tmp_path):
    pool = [make_scenario(s) for s in (75, 10000)]
    save_pool(tmp_path / "p.npz", pool)
    back = load_pool(tmp_path / "p.npz")
    for x, y in zip(pool, back):
        assert x.seed == y.seed and np.array_equal(x.scores, y.scores)
        assert all(np.array_equal(a, b) for a, b in zip(x.masks, y.masks))


def test_gym_env_contract():
    # gymnasium's check_env samples actions without masks; this env rejects illegal
    # actions by design, so we check the contract with masked random actions instead.
    env = NegotiationEnv([S75, make_scenario(10000)], [RulePartner(), RandomAgent()])
    rng = np.random.default_rng(0)
    for ep in range(50):
        obs, info = env.reset(seed=ep)
        assert obs in env.observation_space and isinstance(info, dict)
        done, steps = False, 0
        while not done:
            mask = env.action_masks()
            assert mask.any()
            obs, r, done, trunc, info = env.step(int(rng.choice(np.flatnonzero(mask))))
            assert obs in env.observation_space and isinstance(r, float) and not trunc
            steps += 1
        assert "episode_metrics" in info and steps <= 2 * (3 + 1)  # 2 learner turns x (3 facts + 1)


def test_unfiltered_worlds():
    s = make_scenario(10000, WorldConfig(filtered=False))
    assert s.tries == 1
