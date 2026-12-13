"""Notebook 06: GRPO for the Qwen receiver, changed to make COMMUNICATION learnable.

Same game, worlds, budget and metrics as notebook 05. Four changes, all motivated by notebooks 04/05:

1. Lenient format.  A reply with an illegal / extra / duplicate score is no longer worth 0: the bad scores are
   dropped, the move is played, and a small format penalty is subtracted. (In the 05 pilot most invalid replies
   came from bad score lists, so the model learned "never share" before it could learn when sharing helps.)
2. Partner table in the prompt.  From what Agent 1 disclosed, the receiver's solver predicts how much of its best
   utility Agent 1 keeps under each counteroffer (Agent 1 accepts at >= 80 %), with and without sharing, and marks
   which of the receiver's scores Agent 1 cannot see. Reading the partner's message = inbound communication;
   choosing scores to share = outbound communication. (The largest loss in 04 was rejected counters.)
3. Informative worlds.  Every train world is screened by enumerating all ~500 replies; worlds where sharing is
   needed for the best reply are sampled 3x more often, worlds where every move gives the same reward 0.3x.
4. Sharing credit.  The game is deterministic, so every sampled reply is replayed with its scores removed; the
   difference (what the message itself earned) is added to the training reward with weight `credit`.

Evaluation reports both the strict score (group-comparable: malformed reply = 0) and the lenient score, plus
communication metrics: scores shared, scores Agent 1 could not see, comm_gain (return minus the same move without
its scores) and how often it shares in worlds where sharing matters.
"""
from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from comm_env import match_text, metrics_for
from pdf_task import (C_VALUES, MOVES, RECEIVER, Reply, all_replies, build_prompt, is_valid, parse_reply,
                      play_reply, replay_all_c, start_game)


# ---------------------------------------------------------------------------
# 2. Partner model from the receiver's information
# ---------------------------------------------------------------------------

def novel_cells(game) -> list:
    """Receiver's shareable cells that Agent 1 did not disclose (so, as far as the receiver knows, cannot see)."""
    n = game.n
    legal = game.legal_mask(RECEIVER)
    return [c for c in range(game.propose_base) if legal[c] and divmod(c, n) not in game.received[RECEIVER]]


def partner_keep(game, assignment, share=()) -> float:
    """Receiver's prediction of Agent 1's estimated utility for `assignment` as a fraction of its best,
    after the receiver shares `share`. Uses only what Agent 1 disclosed (exact in condition 1_exact)."""
    n = game.n
    m = np.full((n, n), float(game.world.unknown_score))
    for (r, c), v in game.received[RECEIVER].items():
        m[r, c] = v
    obs = game.views[RECEIVER].observed
    for cell in share:
        r, c = divmod(cell, n)
        if (r, c) not in game.received[RECEIVER]:
            m[r, c] = obs[r, c]
    w = game.partner_belief(RECEIVER)
    _, u, _ = metrics_for(m, w, game.world.alpha)
    _, ua, _ = metrics_for(m, w, game.world.alpha, [tuple(assignment)])
    return float(ua[0] / u.max()) if u.max() > 0 else 1.0


def best_share(game, assignment, cells, k: int = 3):
    """Best keep-fraction reachable by sharing up to k of `cells` (and that subset)."""
    best, best_s = partner_keep(game, assignment), ()
    for j in range(1, min(k, len(cells)) + 1):
        for s in combinations(cells, j):
            v = partner_keep(game, assignment, s)
            if v > best + 1e-9:
                best, best_s = v, s
    return best, best_s


def build_prompt_v2(game) -> str:
    """Prompt of notebook 05 + partner table + which scores Agent 1 cannot see."""
    n, me = game.n, RECEIVER
    base = build_prompt(game)
    head, _, _ = base.partition("Counteroffer options (computed by your solver):")
    informed = bool(game.received[me]) or game.received_priorities[me] is not None
    ratio = game.partner_ratio
    novel = novel_cells(game)
    lines = []
    for k, o in game.options_for(me).items():
        keep = partner_keep(game, o["assignment"])
        best, _ = best_share(game, o["assignment"], novel)
        verdict = "likely ACCEPTED" if keep >= ratio - 1e-9 else \
            ("could be accepted if you share the right scores" if best >= ratio - 1e-9 else "likely REJECTED")
        lines.append(f"  {k}: {match_text(o['assignment'])}  (you: mean {o['mean']:.2f}, utility {o['own']:.2f}, "
                     f"fairness {o['fair']:.2f}) | Agent 1 keeps ~{keep:.0%} -> {verdict}")
    obs = game.views[me].observed
    legal = game.legal_mask(me)
    share_txt = ", ".join(
        f"R{c // n + 1}-P{c % n + 1}={int(obs[divmod(c, n)])}" + ("*" if c in novel else "")
        for c in range(game.propose_base) if legal[c])
    note = "" if informed else ("\n(Agent 1 disclosed nothing, so the 'Agent 1 keeps' numbers are rough guesses "
                                "assuming every score it has not told you is 50.)")
    return (
        head +
        f"Counteroffer options (your solver; 'Agent 1 keeps' = predicted share of Agent 1's best utility, "
        f"it needs {ratio:.0%}):\n" + "\n".join(lines) + note + "\n"
        "Accepting Agent 1's proposal always gives a deal.\n"
        "Sharing a score tells Agent 1 a fit it cannot see (* = Agent 1 has not seen it). Sharing high scores of pairs "
        "in your counteroffer makes the counteroffer look better to Agent 1; sharing scores Agent 1 already knows does "
        "nothing.\n"
        f"Scores you may share (at most 3): {share_txt}\n\n"
        "Reply with exactly two lines:\nSHARE: <comma-separated cells like R1-P2, or none>\n"
        "MOVE: <accept | own | total | fair | balanced | accommodate>"
    )


# ---------------------------------------------------------------------------
# 1. Lenient parsing
# ---------------------------------------------------------------------------

def parse_lenient(text: str, n: int = 4):
    """(cells, move) with every R?-P? cell in the SHARE line (in range), or None if there is no valid move."""
    move = re.search(r"MOVE\s*:\s*([A-Za-z]+)", text, re.I)
    if not move or move.group(1).lower() not in MOVES:
        return None
    share = re.search(r"SHARE\s*:\s*(.*)", text, re.I)
    cells = []
    if share:
        for r, c in re.findall(r"R\s*(\d)\s*[-_ ]?\s*P\s*(\d)", share.group(1).split("\n")[0], re.I):
            r, c = int(r) - 1, int(c) - 1
            if 0 <= r < n and 0 <= c < n:
                cells.append(r * n + c)
    return cells, move.group(1).lower()


def sanitize(game, cells, move):
    """Drop illegal / duplicate / extra scores (and scores sent with 'accept'). Returns (Reply, n_dropped)."""
    if move == "accept":
        return Reply((), "accept"), len(cells)
    legal = game.legal_mask(RECEIVER)
    kept = []
    for c in cells:
        if legal[c] and c not in kept and len(kept) < game.facts_per_turn:
            kept.append(c)
    return Reply(tuple(kept), move), len(cells) - len(kept)


def strict_ok(game, text) -> bool:
    rep = parse_reply(text)
    return rep is not None and is_valid(game, rep)


# ---------------------------------------------------------------------------
# 3. World screening (exhaustive over all replies; cached)
# ---------------------------------------------------------------------------

def screen_worlds(worlds, condition: str, c_values=C_VALUES, eps: float = 0.01) -> pd.DataFrame:
    """Per world and c: best reply, best reply WITHOUT sharing, whether sharing is needed (critical),
    and the spread between the no-sharing moves (0 = every move gives the same reward)."""
    rows = []
    for s in worlds:
        g0 = start_game(s, condition, 0.0)
        reps = all_replies(g0)
        sc = [replay_all_c(s, condition, r, c_values) for r in reps]
        nofact = np.array([len(r.facts) == 0 for r in reps])
        for c in c_values:
            v = np.array([x[c] for x in sc])
            b, b0 = v.max(), v[nofact].max()
            rows.append(dict(seed=s.seed, condition=condition, c=c, best_reply=b, best_nofacts=b0,
                             critical=bool(b - b0 > eps), move_spread=float(v[nofact].max() - v[nofact].min()),
                             best_reply_text=reps[int(v.argmax())].text(s.n)))
    return pd.DataFrame(rows)


def load_or_screen(worlds, condition: str, split: str, cache_dir="cache") -> pd.DataFrame:
    path = Path(cache_dir) / f"screen_{split}_{condition}_n{len(worlds)}.csv"
    if path.exists():
        return pd.read_csv(path)
    df = screen_worlds(worlds, condition)
    path.parent.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    return df


def world_weights(screen: pd.DataFrame, worlds, c: float, critical_w: float = 3.0, flat_w: float = 0.3):
    d = screen[np.isclose(screen.c, c)].set_index("seed")
    w = []
    for s in worlds:
        r = d.loc[s.seed]
        w.append(critical_w if r.critical else (flat_w if r.move_spread < 1e-6 else 1.0))
    return np.array(w)


# ---------------------------------------------------------------------------
# 1 + 4. Training reward
# ---------------------------------------------------------------------------

def make_reward_fn(condition: str, c: float, format_penalty: float = 0.05, credit: float = 0.5):
    def reward_fn(s, text):
        parsed = parse_lenient(text)
        if parsed is None:
            return 0.0, dict(valid=False, strict=0.0, facts=0.0, novel=0.0, dropped=0.0, credit=0.0, env=0.0)
        g = start_game(s, condition, c)
        reply, dropped = sanitize(g, *parsed)
        r, _ = play_reply(s, condition, reply, c)
        gain = 0.0
        if reply.facts:
            r_mute, _ = play_reply(s, condition, Reply((), reply.move), c)
            gain = r - r_mute
        nov = set(novel_cells(g))
        total = r - format_penalty * (dropped > 0) + credit * gain
        return total, dict(valid=True, strict=float(strict_ok(g, text)), facts=float(len(reply.facts)),
                           novel=float(sum(f in nov for f in reply.facts)), dropped=float(dropped > 0),
                           credit=gain, env=r)
    return reward_fn


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_v2(model, tok, worlds, condition: str, c_values=C_VALUES, prompt="v2", screen=None,
                max_new_tokens: int = 40) -> pd.DataFrame:
    """One greedy reply per world, scored for every c. prompt = "v2" (this notebook) or "v1" (notebook 05)."""
    from llm_grpo import generate
    games = [start_game(s, condition) for s in worlds]
    prompts = [build_prompt_v2(g) if prompt == "v2" else build_prompt(g) for g in games]
    texts, _, _ = generate(model, tok, prompts, greedy=True, max_new_tokens=max_new_tokens)
    crit = {}
    if screen is not None:
        d = screen[screen.condition == condition]
        crit = {(int(a), float(b)): bool(x) for a, b, x in zip(d.seed, d.c, d.critical)}
    rows = []
    for s, g, text in zip(worlds, games, texts):
        base = dict(seed=s.seed, condition=condition, prompt=prompt, text=text.strip()[:200])
        parsed = parse_lenient(text)
        ok = strict_ok(g, text)
        if parsed is None:
            ref = play_reply(s, condition, Reply((), "accept"), 0.0)[1].summary(RECEIVER)   # benchmarks only
            for c in c_values:
                rows.append(dict(base, c=c, parsed=False, strict_valid=False, format_error=True, learner_return=0.0,
                                 strict_return=0.0, muted_return=0.0, decision="invalid", move=None, facts=0,
                                 novel=0, R_star=ref["R_star"], learner_oracle=ref["learner_oracle"], Q=0.0, F=0.0,
                                 learner_U=0.0,
                                 critical=crit.get((s.seed, c))))
            continue
        reply, dropped = sanitize(g, *parsed)
        rew = replay_all_c(s, condition, reply, c_values)
        mute = replay_all_c(s, condition, Reply((), reply.move), c_values)
        _, gg = play_reply(s, condition, reply, 0.0)
        sm = gg.summary(RECEIVER)
        nov = set(novel_cells(g))
        for c in c_values:
            rows.append(dict(base, c=c, parsed=True, strict_valid=ok, format_error=bool(dropped > 0),
                             learner_return=rew[c], strict_return=rew[c] if ok else 0.0, muted_return=mute[c],
                             decision=sm["decision"], move=reply.move, facts=len(reply.facts),
                             novel=sum(f in nov for f in reply.facts), R_star=sm["R_star"],
                             learner_oracle=sm["learner_oracle"], Q=sm["Q"], F=sm["F"], learner_U=sm["learner_U"],
                             critical=crit.get((s.seed, c))))
    return pd.DataFrame(rows)


def summary_v2(df: pd.DataFrame, keys=("condition", "c")) -> pd.DataFrame:
    out = []
    for k, d in df.groupby(list(keys)):
        dec = d.decision.value_counts(normalize=True)
        shared = d.facts > 0
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        row.update(
            mean_return=d.learner_return.mean(), strict_return=d.strict_return.mean(),
            pct_of_Rstar=d.learner_return.mean() / d.R_star.mean(),
            accept_opening=dec.get("accept_opening", 0.0), counter_accepted=dec.get("counter_accepted", 0.0),
            counter_rejected=dec.get("counter_rejected", 0.0), invalid=dec.get("invalid", 0.0),
            format_error=d.format_error.mean(), facts=d.facts.mean(), novel_facts=d.novel.mean(),
            share_rate=shared.mean(), comm_gain=(d.learner_return - d.muted_return).mean(),
            Q=d.Q.mean(), F=d.F.mean())
        if d.critical.notna().any():
            cr = d.critical.fillna(False).astype(bool)
            row.update(share_when_needed=shared[cr].mean() if cr.any() else np.nan,
                       share_when_not_needed=shared[~cr].mean() if (~cr).any() else np.nan)
        out.append(row)
    return pd.DataFrame(out).round(3)
