"""PPO receiver for the three-turn protocol (used by notebook 04). In a module so runs can go in parallel processes.

One run = (information condition, disagreement cost c, seed). It saves to runs_pdf/<cond>_c<c>_s<seed>/:
model.zip, learning_curve.csv, test_episodes.csv (one row per test world, normal + receiver-muted).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULTS = dict(timesteps=60_000, n_train=2000, n_val=200, n_test=300, eval_every=20_000,
                n_envs=8, lr=3e-4, ent_coef=0.03, arm="welfare", runs_dir="runs_pdf", skip_existing=True)


def run_name(cond: str, c: float, seed: int) -> str:
    return f"{cond}_c{c:.2f}_s{seed}"


def summarize(df: pd.DataFrame) -> dict:
    dec = df.decision.value_counts(normalize=True)
    return dict(mean_return=df.learner_return.mean(), R_star=df.R_star.mean(), oracle=df.learner_oracle.mean(),
                pct_deviation=df.pct_deviation.mean(), pct_of_Rstar=df.learner_return.mean() / df.R_star.mean(),
                accept_opening=dec.get("accept_opening", 0.0), counter_accepted=dec.get("counter_accepted", 0.0),
                counter_rejected=dec.get("counter_rejected", 0.0), Q=df.Q.mean(), F=df.F.mean(),
                U_receiver=df.learner_U.mean(), facts_sent=df.learner_facts.mean(), novel_facts=df.learner_novel.mean())


def train_run(cond: str, c: float, seed: int, **overrides) -> str:
    import torch
    torch.set_num_threads(1)
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    from comm_env import NegotiationEnv, get_pool
    from partners import PolicyAgent
    from pdf_task import RECEIVER, PDFAgent1, evaluate_receiver, pdf_game_kwargs

    cfg = {**DEFAULTS, **overrides}
    run_dir = Path(cfg["runs_dir"]) / run_name(cond, c, seed)
    if cfg["skip_existing"] and (run_dir / "test_episodes.csv").exists():
        return f"skip {run_dir.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(dict(cfg, cond=cond, c=c, seed=seed), indent=2))
    train, val, test = get_pool("train", cfg["n_train"]), get_pool("val", cfg["n_val"]), get_pool("test", cfg["n_test"])
    gk = pdf_game_kwargs(c, cfg["arm"])

    def make_env(i):
        def _f():
            env = NegotiationEnv(train, [PDFAgent1(cond)], learner_role=RECEIVER, **gk)
            env.reset(seed=seed * 1000 + i)
            return env
        return _f

    curve, t0 = [], time.time()

    class Curve(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next = 0

        def _log(self):
            d = evaluate_receiver(val, PolicyAgent(self.model.policy), cond, c, cfg["arm"])
            curve.append(dict(timesteps=self.num_timesteps, minutes=(time.time() - t0) / 60, **summarize(d)))
            pd.DataFrame(curve).to_csv(run_dir / "learning_curve.csv", index=False)

        def _on_step(self):
            if self.num_timesteps >= self.next:
                self._log()
                self.next += cfg["eval_every"]
            return True

        def _on_training_end(self):
            self._log()

    vec = DummyVecEnv([make_env(i) for i in range(cfg["n_envs"])])
    model = MaskablePPO("MlpPolicy", vec, learning_rate=cfg["lr"], n_steps=256, batch_size=256, n_epochs=10,
                        gamma=1.0, gae_lambda=0.95, ent_coef=cfg["ent_coef"], clip_range=0.2,
                        policy_kwargs=dict(net_arch=[128, 128]), seed=seed, device="cpu", verbose=0)
    model.learn(total_timesteps=cfg["timesteps"], callback=Curve())
    model.save(run_dir / "model.zip")
    ppo = PolicyAgent(model.policy)
    eps = pd.concat([evaluate_receiver(test, ppo, cond, c, cfg["arm"]).assign(variant="normal"),
                     evaluate_receiver(test, ppo, cond, c, cfg["arm"], mute_receiver=True).assign(variant="receiver muted")])
    eps.to_csv(run_dir / "test_episodes.csv", index=False)
    return f"done {run_dir.name} in {(time.time() - t0) / 60:.1f} min"


def baseline_run(cond: str, c_values, n_test: int = 300, arm: str = "welfare") -> pd.DataFrame:
    """Scripted receivers + the best single reply (ceiling of the message space) on the test worlds."""
    from comm_env import get_pool
    from pdf_task import best_reply_table, evaluate_receiver, receiver_baselines
    test = get_pool("test", n_test)
    rows = []
    for c in c_values:
        for name, pol in receiver_baselines().items():
            rows.append(dict(cond=cond, c=c, policy=name, **summarize(evaluate_receiver(test, pol, cond, c, arm))))
    best = best_reply_table(test, cond, c_values, arm)
    for c, d in best.groupby("c"):
        rows.append(dict(cond=cond, c=c, policy="best_reply (ceiling)", mean_return=d.best_reply.mean()))
    return pd.DataFrame(rows)
