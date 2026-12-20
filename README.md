# langchain-lab

Hands-on lab for LangChain, LangGraph and LangSmith, with one folder per experiment.

- **Experiments:** the full list is in [EXPERIMENTS.md](EXPERIMENTS.md).
- **Setup:** install [uv](https://docs.astral.sh/uv/). The project needs Python 3.14 or newer.

```bash
# Run an experiment
uv run python -m experiments.hello.main

# Add an experiment
mkdir experiments/my_experiment

# Add a library for all experiments
uv add <library>

# Lint and format
uv run ruff check --fix && uv run ruff format
```
