# Documentation

Extended documentation for the RL for Collaborative Language Agents project. For a quick overview, see the
[top-level README](../README.md).

| Document | Read it when you want to… |
|---|---|
| [setup.md](setup.md) | install the environment (local GPU, CPU-only or Kaggle) and run the tests |
| [repository_structure.md](repository_structure.md) | find where something lives and what each module does |
| [methodology.md](methodology.md) | understand the game, information conditions, rewards, GRPO and evaluation metrics |
| [../experiments/README.md](../experiments/README.md) | see how the folders map to Experiments A, B, C and the reward study |
| [notebooks.md](notebooks.md) | know what each notebook does, what it needs, and the order to run them in |
| [results.md](results.md) | find the notebook that produced a result folder, and what the files in it mean |

Older design notes kept next to the code:

- [`../dialop/PHASE2A_README.md`](../dialop/PHASE2A_README.md): design decisions for the bounded episode controller.
- [`../dialop/dialop_phase1b_fixes.patch`](../dialop/dialop_phase1b_fixes.patch): our bug fixes to the original
  DialOp environment (already applied in `dialop/dialop/`).
- [`../dialop/README.md`](../dialop/README.md): the original DialOp README (human play, web UI, data).
