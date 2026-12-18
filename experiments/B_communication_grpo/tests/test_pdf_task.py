"""Tests for the three-turn protocol (receiver vs predefined Agent 1)."""
import numpy as np
import pytest

from comm_env import NegotiationEnv, NegotiationGame, get_pool, make_scenario, n_actions, obs_dim
from pdf_task import (C_VALUES, CONDITIONS, PDFAgent1, Reply, all_replies, build_prompt, evaluate_receiver,
                      parse_reply, pdf_game_kwargs, play_reply, receiver_baselines, replay_all_c, start_game)

S75 = make_scenario(75)


def test_default_game_unchanged():
    g = NegotiationGame(S75)
    assert g.n_actions == n_actions(4) and len(g.observation(0)) == obs_dim(4)


def test_opening_disclosure_by_condition():
    for cond, cfg in CONDITIONS.items():
        g = start_game(S75, cond)
        n_obs = int(g.views[0].mask.sum())
        assert len(g.received[1]) == (n_obs if cfg["scores"] else 0)
        pri = g.received_priorities[1]
        assert (pri is None) == (cfg["priorities"] is None)
        assert g.to_move == 1 and g.offer is not None


def test_fallback_scaling_and_outcomes():
    rewards = {}
    for c in C_VALUES:
        r, g = play_reply(S75, "1_exact", Reply((), "own"), c)
        assert g.outcome == "rejected" and g.summary(1)["decision"] == "counter_rejected"
        rewards[c] = r
    assert rewards[1.0] == 0.0 and rewards[0.0] > 0
    assert rewards[0.5] == pytest.approx(0.5 * rewards[0.0])
    r, g = play_reply(S75, "1_exact", Reply((), "accept"), 0.5)
    assert g.summary(1)["decision"] == "accept_opening"
    r, g = play_reply(S75, "1_exact", Reply((), "accommodate"), 0.5)
    sm = g.summary(1)
    assert sm["decision"] == "counter_accepted" and sm["pct_deviation"] == pytest.approx(0, abs=1e-9)
    assert sm["learner_oracle"] >= sm["R_star"] - 1e-12


def test_replay_shortcut_matches_direct_play():
    g = start_game(S75, "3_scores")
    for rep in all_replies(g)[::37]:
        fast = replay_all_c(S75, "3_scores", rep)
        for c in C_VALUES:
            assert fast[c] == pytest.approx(play_reply(S75, "3_scores", rep, c)[0])


def test_prompt_and_parse():
    g = start_game(S75, "2_words")
    p = build_prompt(g)
    assert "values these papers highly" in p and "MOVE:" in p
    assert parse_reply("SHARE: R1-P1, R3-P4\nMOVE: accommodate") == Reply((0, 11), "accommodate")
    assert parse_reply("SHARE: none\nMOVE: accept") == Reply((), "accept")
    assert parse_reply("I accept") is None
    assert play_reply(S75, "2_words", Reply((2,), "own"))[1] is None   # R1-P3 not observed by Agent 2 -> invalid


def test_receiver_gym_env_and_mute():
    pool = get_pool("dev", 20)
    env = NegotiationEnv(pool, [PDFAgent1("1_exact")], learner_role=1, **pdf_game_kwargs(0.5))
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    rng = np.random.default_rng(0)
    for _ in range(30):
        obs, r, done, trunc, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
        if done:
            assert info["episode_metrics"]["decision"] in ("accept_opening", "counter_accepted", "counter_rejected")
            obs, _ = env.reset()
    d = evaluate_receiver(pool, receiver_baselines()["counter_accommodate_3facts"], "1_exact", 1.0, mute_receiver=True)
    assert (d.learner_facts == 3).all()
