# Reinforcement Learning for Collaborative Language Agents

ECE 1508 (Reinforcement Learning) group project, University of Toronto.
**Team:** Anastasios Sotiropoulos, Ronaldo Luo, Fouziya Tonny.

We ask whether reinforcement learning can teach a language agent to produce **cooperative outcomes** in a
negotiation where each agent has **partial information** and **conflicting private objectives**. We study the
effects of information disclosure, disagreement costs and reward design.

Two agents must agree on a reviewer–paper assignment (from the [DialOp](https://github.com/microsoft/dialop)
optimization game). Each agent sees about half of a 4×4 suitability matrix and has its own priority papers. Agent 1
opens with an offer and discloses some information. Agent 2, a `Qwen2.5-1.5B-Instruct` model with a trainable QLoRA
adapter, accepts or picks a solver-generated counteroffer. We train Agent 2 with **GRPO**, treating each
negotiation as a contextual bandit with terminal reward R = 0.4 Q + 0.3 U2 + 0.3 F.

---

## Quick start

```bash
# 1. Environment (Windows, Python 3.11, CUDA 12.8). See docs/setup.md for Linux, CPU-only and Kaggle.
conda env create -f environment.yml
conda activate dialop-llm
pip install -e dialop
pip install -r experiments/B_communication_grpo/requirements.txt

# 2. Demo: CPU only, ~10 s, no GPU, model download or API key
python demo/demo.py
```

## Experiments

| Report section | Folder | Question |
|---|---|---|
| **Experiment A**: negotiation-focused GRPO under partial disclosure | [`experiments/A_negotiation_grpo/`](experiments/A_negotiation_grpo/) | Does GRPO improve offer selection when Agent 1 discloses exact scores (P3) or low/medium/high ratings (P4)? |
| **Experiment B**: communication-focused GRPO | [`experiments/B_communication_grpo/`](experiments/B_communication_grpo/) | Can Agent 2 also learn *which of its scores to disclose*? |
| **Experiment C**: negotiation with a fixed-belief partner | [`experiments/C_fixed_belief_partner/`](experiments/C_fixed_belief_partner/) | How does the disagreement cost *c* shape the learned policy? |
| **Sensitivity to reward weights** (post-presentation study) | [`experiments/reward_sensitivity/`](experiments/reward_sensitivity/) | What changes under a fair vs a selfish reward? |

Each folder has a README with its notebooks, settings, how to run it and its headline results. Shared settings
(report Table 1) are in [`experiments/README.md`](experiments/README.md).

## Demo: sample input → output

[`demo/demo.py`](demo/demo.py) plays one negotiation in the exact environment and reward used for training, and
prints:

1. **Input**: a seeded world: hidden true scores, each agent's partial view and private priorities.
2. **Prompt**: the exact text Agent 2 reads after Agent 1's opening.
3. **Reply**: a receiver reply in the trained format, `SHARE: R1-P1 | MOVE: own` (or your own via `--reply`).
4. **Output**: transcript, final assignment, Q / F / U1 / U2 and the reward.
5. **Context**: scripted baselines on the same world, and the best of all 651 legal replies.

On the reference world (seed 75), a counteroffer **without** communication is rejected (reward 0.26). The same
counteroffer after sharing **one** score is accepted (0.56, the best possible reply). The full output is in
[`demo/sample_output.txt`](demo/sample_output.txt).

```bash
python demo/demo.py --reply "SHARE: none | MOVE: own"          # same move, no communication
python demo/demo.py --seed 123 --condition 1_exact --c 1.0     # another world and setting
```

## Repository structure

```
RL-group-project/
├── README.md, environment.yml, requirements.txt, runtime_info.txt, .gitignore
├── demo/                         runnable demo + recorded output
├── docs/                         extended documentation
├── experiments/                  the final experiments, one folder per report section
│   ├── A_negotiation_grpo/       Exp. A: P3 / P4 disclosure, 500 and 1,000 updates
│   ├── B_communication_grpo/     Exp. B: game + GRPO/PPO code, notebooks 01–07, tests
│   ├── C_fixed_belief_partner/   Exp. C: disagreement-cost benchmark + plotting script
│   └── reward_sensitivity/       fair vs selfish reward weights under P3 / P4
└── dialop/                       DialOp environment (Microsoft, MIT) + our development work
    ├── dialop/                   original environment package (our Phase 1B fixes applied)
    ├── prosocial_rl/             bounded two-agent episode controller
    ├── notebooks/                development phases 01–09 that led to the final protocol
    ├── results/                  outputs of the development notebooks
    └── tests/                    unit tests for the fixes and the controller
```

## Tests

From the repository root:

```bash
cd dialop && python -m unittest discover -s tests -v && cd ..                  # environment fixes, episode controller
cd experiments/B_communication_grpo && python -m pytest tests -q && cd ../..    # game, LLM task, protocol
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/setup.md`](docs/setup.md) | Installation (conda, pip, CPU-only, Kaggle), tests, reproducibility notes |
| [`docs/methodology.md`](docs/methodology.md) | Environment, metrics, reward, protocol, disclosure conditions, GRPO, evaluation |
| [`docs/notebooks.md`](docs/notebooks.md) | Every notebook (development and experiments) with purpose, hardware and outputs |
| [`docs/repository_structure.md`](docs/repository_structure.md) | What every package and module does, and where files moved from |
| [`docs/results.md`](docs/results.md) | Map of `dialop/results/` folders to the notebooks that produced them |

## Acknowledgements and original work

This project builds on **DialOp** by Jessy Lin, Nicholas Tomlin, Jacob Andreas and Jason Eisner
([repository](https://github.com/microsoft/dialop), [website](https://collaborative-dialogue.github.io/),
[paper](https://aclanthology.org/2024.tacl-1.50/)). The `dialop/dialop/` package, `dialop/assets/` and the Microsoft
policy files are the original authors' work. Our only change to that package is the bug-fix patch in
[`dialop/dialop_phase1b_fixes.patch`](dialop/dialop_phase1b_fixes.patch). Everything else is our group's work.
This repository is an independent academic extension. It is not an official release of DialOp and is not affiliated
with the original authors or Microsoft.

## Citation

> Lin, J., Tomlin, N., Andreas, J., & Eisner, J. (2024). Decision-Oriented Dialogue for Human-AI Collaboration.
> *Transactions of the Association for Computational Linguistics*, 12, 892–911. https://doi.org/10.1162/tacl_a_00679

## License

The original DialOp software is distributed under the MIT License, Copyright (c) Microsoft Corporation (see
[`dialop/LICENSE`](dialop/LICENSE)). Third-party data, models (e.g. Qwen2.5) and dependencies remain subject to their
own licenses.
