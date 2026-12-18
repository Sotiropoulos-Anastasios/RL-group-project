"""Demo: one reviewer-paper negotiation, from input to output (CPU only, about 10 seconds).

What it shows
-------------
1. INPUT   - a seeded 4x4 reviewer-paper world. Each agent sees only part of the score matrix and
             has its own private paper priorities.
2. PROMPT  - the exact text the trainable receiver (Agent 2, the Qwen policy in our GRPO notebooks)
             reads after the rule-based Agent 1 opens the negotiation.
3. REPLY   - a receiver reply in the format the LLM is trained to produce, e.g.
             "SHARE: R1-P2, R3-P4 | MOVE: accommodate". You can pass your own with --reply.
4. OUTPUT  - the dialogue transcript, the final assignment, its quality (Q), fairness (F),
             each agent's utility (U1, U2) and the receiver's reward.
5. CONTEXT - the same world played by the scripted baseline receivers, and the best reply found
             by trying every legal reply exhaustively (the upper bound that GRPO is aiming for).

No GPU, model download or API key is needed: the environment and rewards are exact and deterministic.
The trained-LLM versions are in experiments/ (A: negotiation GRPO, B: communication GRPO, C: fixed-belief partner).

Usage (from the repository root)
--------------------------------
    python demo/demo.py
    python demo/demo.py --seed 75 --condition 1_exact --c 0.5
    python demo/demo.py --reply "SHARE: R2-P1 | MOVE: fair"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# The game and task modules live in experiments/B_communication_grpo/ and import each other by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "B_communication_grpo"))

from comm_env import make_scenario, match_text  # noqa: E402
from pdf_task import (C_VALUES, CONDITIONS, RECEIVER, all_replies, build_prompt,  # noqa: E402
                      evaluate_receiver, parse_reply, play_reply, receiver_baselines, start_game)


def show_matrix(title: str, matrix, mask=None) -> None:
    print(title)
    n = matrix.shape[0]
    print("        " + "  ".join(f"P{j + 1:<2}" for j in range(n)))
    for r in range(n):
        cells = [f"{int(matrix[r, c]):>3}" if mask is None or mask[r, c] else "  ?" for c in range(n)]
        print(f"   R{r + 1}  " + "  ".join(cells))


def section(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=75, help="world seed (75 is the group's reference world)")
    ap.add_argument("--condition", default="3_scores", choices=sorted(CONDITIONS),
                    help="what Agent 1 discloses: 1_exact (scores + exact priorities), 2_words "
                         "(scores + priorities in words), 3_scores (scores only), 0_none (nothing)")
    ap.add_argument("--c", type=float, default=0.5, choices=C_VALUES,
                    help="disagreement cost: a rejected counteroffer pays (1 - c) x the fallback reward")
    ap.add_argument("--arm", default="welfare", choices=["welfare", "task", "selfish"],
                    help="reward arm: welfare = 0.4 Q + 0.3 U + 0.3 F")
    ap.add_argument("--reply", default="SHARE: R1-P1 | MOVE: own",
                    help='receiver reply, e.g. "SHARE: R1-P2 | MOVE: fair". The default shares one private '
                         'score; on seed 75 that turns a rejected counteroffer into an accepted one '
                         '(compare with "SHARE: none | MOVE: own")')
    args = ap.parse_args()

    world = make_scenario(args.seed)
    section(f"1. INPUT  - world seed {args.seed}, condition {args.condition}, c = {args.c}, arm = {args.arm}")
    show_matrix("True compatibility scores (hidden from both agents, used only to score the outcome):",
                world.scores)
    for i in (0, 1):
        print()
        show_matrix(f"What Agent {i + 1} can see ('?' = hidden):", world.scores, world.masks[i])
        print("   private paper priorities: " +
              ", ".join(f"P{j + 1}={w:g}" for j, w in enumerate(world.weights[i])))

    section("2. PROMPT - what the receiver (Agent 2) reads after Agent 1's opening")
    game = start_game(world, args.condition, args.c, args.arm)
    print(build_prompt(game))

    section("3. REPLY  - receiver output")
    reply = parse_reply(args.reply.replace("|", "\n"))
    print(f"raw text : {args.reply}")
    if reply is None:
        print("parsed   : INVALID (malformed reply) -> reward 0")
        return
    print(f"parsed   : {reply.text()}")

    reward, played = play_reply(world, args.condition, reply, args.c, args.arm)
    section("4. OUTPUT - transcript and outcome")
    if played is None:
        print("The reply is not legal in this state (e.g. sharing a cell Agent 2 cannot see) -> reward 0")
    else:
        print(played.transcript())
        s = played.summary(perspective=RECEIVER)
        print(f"\nfinal assignment : {match_text(played.deal) if played.deal is not None else 'hybrid fallback'}")
        print(f"decision         : {s['decision']}")
        print(f"quality Q={s['Q']:.3f}  fairness F={s['F']:.3f}  U1={s['U1']:.3f}  U2={s['U2']:.3f}")
        print(f"receiver reward  : {reward:.4f}   (best acceptable deal R* = {s['R_star']:.4f}, "
              f"gap {s['pct_deviation']:.1f}%)")

    section("5. CONTEXT - scripted baselines and the exhaustive best reply on this world")
    for name, policy in receiver_baselines().items():
        row = evaluate_receiver([world], policy, args.condition, args.c, args.arm).iloc[0]
        print(f"  {name:<28} reward {row.learner_return:.4f}   decision {row.decision}")
    replies = all_replies(start_game(world, args.condition, args.c, args.arm))
    scored = [(play_reply(world, args.condition, r, args.c, args.arm)[0], r) for r in replies]
    best_r, best = max(scored, key=lambda x: x[0])
    rewards = np.array([x[0] for x in scored])
    print(f"\n  exhaustive search over {len(replies)} legal replies: best reward {best_r:.4f} "
          f"with '{best.text()}'")
    print(f"  reward spread across replies: min {rewards.min():.4f}, median {np.median(rewards):.4f}, "
          f"max {rewards.max():.4f}  -> this spread is the learning signal GRPO exploits")
    if played is not None:
        better = int((rewards > reward + 1e-12).sum())
        print(f"  your reply: reward {reward:.4f}; {better} of {len(replies)} replies score higher")


if __name__ == "__main__":
    main()
