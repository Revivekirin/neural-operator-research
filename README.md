# Learning robot commands and physical responses

Use the installed `nor` command to replay action heads, analyze temporal bases, fit dynamics and reconstruct task outcomes from Stage 7-B. The frozen implementation is under [original](original/). [RESEARCH_MAP.md](RESEARCH_MAP.md) maps each family to its source and [FINDINGS.md](FINDINGS.md) summarizes the evidence.

## Linux CPU quick start

Run from a checkout of the local `portable-runtime` branch with Python 3.11. Set `BACKUP` to the verified directory containing `backup/retained_files.csv`.

```bash
BACKUP="$HOME/Research/NeuralOperatorResearch/stage7b_portable"
bash scripts/setup.sh linux-cpu "$HOME/.venvs/nor-cpu"
source "$HOME/.venvs/nor-cpu/bin/activate"
python scripts/link_backup.py "$BACKUP" --workspace "$HOME/nor-work"
python scripts/verify_data.py
nor action
nor parity
```

Each run prints its output directory. No VLA download, simulator installation or sibling checkout is needed for this path. See [reproduction commands and Mac checks](REPRODUCTION.md), [data selection](DATASETS.md), [GPU and recovery instructions](EXTERNAL_DEPENDENCIES.md) and [measured coverage](reports/PORTABILITY.md). Stage 6-C was in progress at capture. Its traces support provisional checks only.
