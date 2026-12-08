RL-group-project

# Reinforcement Learning for Collaborative Language Agents
===

# 

# \## Project Overview

# 

# This repository contains an academic group project investigating reinforcement learning for collaborative language agents operating under partial information and conflicting private objectives.

# 

# Our work builds upon the DialOp framework, focusing on the reviewer–paper assignment optimization environment and extending it to study negotiation, information sharing, social welfare, fairness, and reinforcement learning-based policy improvement.

# 

# \## Original Repository and Acknowledgements

# 

# This project is based on the original open-source DialOp framework developed by Jessy Lin, Nicholas Tomlin, Jacob Andreas, and Jason Eisner.

# 

# \- Original repository: https://github.com/microsoft/dialop

# \- Authors' repository: https://github.com/jlin816/dialop

# \- Project website: https://collaborative-dialogue.github.io/

# \- Original research paper: https://aclanthology.org/2024.tacl-1.50/

# 

# We gratefully acknowledge the original authors for developing and releasing the DialOp environments, which provide the foundation for our experiments.

# 

# This repository is an independent academic extension of DialOp and is not an official release of, or affiliated with, the original project or Microsoft.

# 

# \## Our Project Contributions

# 

# Our extensions focus on:

# 

# \- Environment validation and experimental reproducibility.

# \- Episode management for multi-agent interactions.

# \- Conflicting private objectives and individual utility functions.

# \- Human-centered and prosocial reward formulations.

# \- Social welfare, fairness, and Pareto-optimality analysis.

# \- LLM-based communication under partial information.

# \- Solver-assisted and reciprocal negotiation.

# \- Reinforcement learning using Group Relative Policy Optimization (GRPO).

# \- Parameter-efficient LLM fine-tuning using QLoRA.

# \- Two-language-agent interaction with frozen and trainable policies.

# \- Experimental evaluation, visualization, and analysis.

# 

# The original DialOp implementation remains attributable to its respective authors. The additional experiments, notebooks, modifications, and reinforcement learning extensions constitute the work of our group project.

# 

# \## Environment and Reproducibility

# 

# The development environment used for our experiments includes:

# 

# \- Python 3.11.18

# \- PyTorch 2.9.1+cu128

# \- CUDA 12.8

# \- Conda environment: `dialop-llm`

# 

# The repository provides `environment.yml`, `requirements.txt`, and `runtime\_info.txt` to support experimental reproducibility.

# 

# To recreate the Conda environment:

# 

# &#x20;   conda env create -f environment.yml

# &#x20;   conda activate dialop-llm

# &#x20;   cd dialop

# &#x20;   python -m pip install -e .

# 

# GPU compatibility and platform-specific dependencies may require adjustments.

# 

# \## Citation

# 

# Please cite the original DialOp paper when using the underlying framework:

# 

# Lin, J., Tomlin, N., Andreas, J., \& Eisner, J. (2024). Decision-Oriented Dialogue for Human-AI Collaboration. \*Transactions of the Association for Computational Linguistics\*, 12, 892–911.

# 

# https://doi.org/10.1162/tacl\_a\_00679

# 

# \## License

# 

# The original Microsoft DialOp software is distributed under the MIT License.

# 

# Copyright (c) Microsoft Corporation.

# 

# The original copyright and license notices are retained in the `dialop/LICENSE` file. Third-party data, models, and dependencies remain subject to their respective licenses.

