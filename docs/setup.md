# Setup and reproducibility

## Environment used for the experiments

| Component | Version |
|---|---|
| OS | Windows 11 (local runs); Kaggle Linux with a T4 GPU (long GRPO runs) |
| Python | 3.11.18 (Anaconda) |
| PyTorch | 2.9.1+cu128 |
| CUDA | 12.8 |
| GPU | NVIDIA RTX 4060 Laptop, 8 GB (local); NVIDIA T4, 16 GB (Kaggle) |
| Conda env name | `dialop-llm` |

The exact versions are recorded in [`../runtime_info.txt`](../runtime_info.txt). Package pins are in
[`../environment.yml`](../environment.yml) (conda) and [`../requirements.txt`](../requirements.txt) (pip). Both
describe the same environment.

## Option A: conda (recommended, Windows + NVIDIA GPU)

```bash
conda env create -f environment.yml
conda activate dialop-llm
pip install -e dialop                   # the DialOp package and its own dependencies (tiktoken, rich, tyro, ...)
pip install -r experiments/B_communication_grpo/requirements.txt   # gymnasium, stable-baselines3, sb3-contrib, pytest (PPO track, demo, tests)
```

`environment.yml` contains Windows-only conda packages (`ucrt`, `vc`, `vc14_runtime`, `vs2015_runtime`). On Linux
or macOS, use Option B instead.

## Option B: pip (any OS)

```bash
python -m venv .venv        # Python 3.11
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e dialop
pip install -r experiments/B_communication_grpo/requirements.txt
```

`requirements.txt` already points pip to the PyTorch CUDA 12.8 wheel index (needed for `torch==2.9.1+cu128`).
On a machine without an NVIDIA GPU, replace that line with the CPU build: `pip install torch==2.9.1`.
`bitsandbytes` (4-bit loading) needs a CUDA GPU. It is only used by the GRPO notebooks.

## Option C: CPU only (demo, environment notebooks, PPO)

The demo, `dialop/notebooks/01`–`05`, `experiments/B_communication_grpo/01`–`04` and all tests run on a CPU:

```bash
pip install numpy pandas scipy matplotlib gymnasium stable-baselines3 sb3-contrib pytest
pip install -e dialop
python demo/demo.py
```

The LLM notebooks `06`–`07e` have a `RUN_LLM` flag. With `RUN_LLM = False` they skip model download and run only
the solver and scripted parts.

## Option D: Kaggle (long GRPO runs)

All notebooks in `experiments/A_negotiation_grpo/`, `experiments/C_fixed_belief_partner/`,
`experiments/reward_sensitivity/` and `experiments/B_communication_grpo/05`–`07` were run on Kaggle with a
**T4 GPU** and internet enabled:

1. Upload the notebook to Kaggle and set *Accelerator → GPU T4 x1* and *Internet → On*.
2. For Experiment B notebooks `05`–`06`, attach the `experiments/B_communication_grpo/` folder as a Kaggle dataset.
   The first cell finds the modules under `/kaggle/input` and copies them to `/kaggle/working`. The other
   notebooks are self-contained and need no dataset.
3. Set `MODE` in the configuration cell (`smoke` → `pilot` → `full`). Outputs and LoRA checkpoints go to
   `/kaggle/working` and are zipped at the end. Download them from the *Output* tab.
4. Resumable notebooks can restart from a saved checkpoint ZIP that is attached as an input dataset.

Model weights (`Qwen/Qwen2.5-1.5B-Instruct`) are downloaded from the Hugging Face Hub on first use.
No API key is needed.

## Running the tests

```bash
# Original environment fixes (Phase 1B) and the episode controller (Phase 2A)
cd dialop
python -m unittest discover -s tests -v

# Communication game, LLM task and PDF setup
cd ../experiments/B_communication_grpo
python -m pytest tests -q
```

## Reproducibility notes

- **Seeds.** Every world is generated from an integer seed (`make_scenario(seed)`). Training worlds start at seed
  10,000 and held-out test worlds at seed 20,000 (100 worlds, 20000–20099), so training and evaluation never overlap.
  Seed 75 is the reference world shared by all notebooks and the tests.
- **Determinism.** The environment, solver, partner rule and reward are exact and deterministic. Randomness comes
  only from LLM sampling and PPO / GRPO training, both seeded (`RANDOM_SEED = 123` in the GRPO notebooks).
- **Run metadata.** Each local notebook run writes `run_metadata.json` or `configuration.json` with its settings
  next to its results (see [results.md](results.md)).
- **GPU nondeterminism.** cuDNN / bitsandbytes kernels are not bit-for-bit deterministic. Re-running GRPO gives
  close but not identical curves.
- **Original environment.** `dialop/requirements-phase1.txt` and `dialop/requirements-llm.txt` are the earlier
  per-phase environments (`dialop-rl`). They are kept for reference. The root files supersede them.
