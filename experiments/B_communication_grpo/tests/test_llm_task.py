import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comm_env import make_scenario, run_episode  # noqa: E402
from llm_task import Message, all_messages, extreme_message, play_message, start_game  # noqa: E402
from partners import EvidenceCounter, RulePartner  # noqa: E402

WORLDS = [make_scenario(s) for s in (75, 10000, 10001, 10002)]


@pytest.mark.parametrize("role", [0, 1])
def test_matches_scripted_counter_extreme_baseline(role):
    for s in WORLDS:
        r, _ = play_message(s, role, extreme_message(s, role))
        pols = [RulePartner(), RulePartner()]
        pols[role] = EvidenceCounter(k=3, strategy="informative", option="own")
        g = run_episode(s, pols, np.random.default_rng(0))
        assert r == pytest.approx(g.returns[role])


def test_role1_sees_partner_opening():
    g = start_game(WORLDS[0], 1)
    assert g.to_move == 1 and g.offer is not None and g.offer_by == 0


def test_invalid_messages_rejected():
    s = WORLDS[0]
    unseen = next(r * 4 + c for r in range(4) for c in range(4) if not s.masks[0][r, c])
    seen = [r * 4 + c for r in range(4) for c in range(4) if s.masks[0][r, c]]
    with pytest.raises(ValueError):
        play_message(s, 0, Message((unseen,), "own"))          # fact the sender does not observe
    with pytest.raises(ValueError):
        play_message(s, 0, Message((), "accept"))              # nothing to accept when opening
    with pytest.raises(ValueError):
        play_message(s, 0, Message((seen[0], seen[0]), "own"))  # duplicate fact
    with pytest.raises(ValueError):
        play_message(s, 0, Message(tuple(seen[:4]), "own"))    # more than 3 facts


def test_enumeration_size_and_determinism():
    s = WORLDS[1]
    m = int(s.masks[0].sum())
    msgs = all_messages(s, 0)
    assert len(msgs) == 4 * sum(comb(m, k) for k in range(4))
    assert Message((), "accept") in all_messages(s, 1)
    r1, _ = play_message(s, 0, msgs[5])
    r2, _ = play_message(s, 0, msgs[5])
    assert r1 == r2
