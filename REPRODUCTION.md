# Reproduce from a clean checkout

Until review, clone from the local repository on the machine holding the branch. A remote clone will need the branch to be published first. Use a new destination, Python 3.11 and case-sensitive storage for external assets.

```bash
git clone --no-local --branch portable-runtime /home/jhkim/guest/neural-operator-research nor-clean
cd nor-clean
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
bash scripts/setup.sh linux-cpu "$HOME/.venvs/nor-clean"
source "$HOME/.venvs/nor-clean/bin/activate"
export NOR_CONFIG="$HOME/nor-direct.yaml"
BACKUP=/home/jhkim/guest/stage7b_portable
python scripts/link_backup.py "$BACKUP" --workspace "$HOME/nor-runs"
python scripts/verify_data.py
python scripts/audit.py
```

Set `PYTHON311` to an absolute interpreter path if necessary. The installer creates a new venv and installs a wheel. Repeat in a new environment after changing package code. Configuration is overwritten only at the selected YAML path. Choose a private, dedicated workspace. Use the direct configuration for raw inputs and external setup.

## Commands and inputs

A uses NumPy and PyYAML. T adds PyTorch. Linux CPU and Mac training profiles include both. Run commands from the checkout with the selected environment active. Use CPU for reference results. CUDA and MPS execution remain unverified.

|Command|Profile|Inputs and scope|
|---|---|---|
|`nor inspect`|A|Inventory, execution arrays, two state samples, geometry XML, nominal and OOD samples|
|`nor action --head pod_B_42`|T|Stage 2b best state, validation features and corresponding epoch snapshot. Saves actions.npy|
|`nor action-train --model step --steps 2`|T|Expert training chunks and masks. Writes action.pt|
|`nor pod`|T|Training and validation targets, POD checkpoint, oracle table. CPU eigensolve and SVD|
|`nor qr`, `nor adaptive`, `nor warp`, `nor integrated`|T|Stage 4 checkpoints, validation episode and saved prediction or factor snapshots|
|`nor forward-train --model causal --steps 120`|T|Stage 45 v1 data and splits. Saves selected state and scales|
|`nor linear`, `nor arx`|A|Stage 45 coefficients, all v1 rows and saved predictions|
|`nor kernel`|T|Stage 46b causal integral state and first eight development trajectories through 40 samples|
|`nor physics --model mech+mlp`|T|Stage 46b scales, 46c confirmation coefficients, states, predictions and tables|
|`nor physics --model mech+causal`|T|Same inputs. Also accepts osc+causal, mech+velocity, mech+accel and mech+force|
|`nor consistency`|T|Both mechanical state residuals, trapezoidal joint defects and TCP errors|
|`nor stage6`|A|Stage 6 manifest, trace metadata, episode index and task table|
|`nor parity`|T|Combined numerical checks including expert normalization and teacher alignment|
|`nor rlds`|A plus Linux TensorFlow CPU|First TFRecord and hub statistics. Install with `python -m pip install tensorflow-cpu==2.18.1` in a dedicated Linux CPU environment|
|`python scripts/run_libero.py --bench base --limit 1`|Linux CUDA|Prepared assets, overlays, primary heads and recovered OFT. Follow [GPU setup](EXTERNAL_DEPENDENCIES.md) first|

Training commands exercise the implementation with a bounded update count. Action training uses one episode per AdamW update, masked L1, learning rate 0.0015 and a deterministic manifest prefix. It omits historical sweeps, scheduling and distillation. The v1 fit uses 96 training rows, rank four, full batches and AdamW at 0.003. It selects on epoch one and every fifth epoch. Two steps test the optimizer. Historical training convergence and timing have not been reproduced.

## Independent regression restore

This optional test materializes about 17.50 GB of selected input data. Normal runs read ranges directly. Start with the direct configuration above.

```bash
python scripts/restore_replay.py "$HOME/nor-fixture"
export NOR_CONFIG="$HOME/nor-strict.yaml"
python scripts/link_backup.py "$BACKUP" --restored "$HOME/nor-fixture" --workspace "$HOME/nor-strict-runs"
NOR_INTEGRATION=1 python -m unittest discover -s tests -v
export NOR_CONFIG="$HOME/nor-direct.yaml"
```

Strict mode reads the pinned inventory for metadata and requires every payload to exist in the restore. It has no pack fallback. The fixture excludes raw RLDS shards, external source and most meshes. Run unit tests alone with `python -m unittest discover -s tests -v`.

## Mac validation pending

After the transfer finishes, use the local checkout containing this branch. Run in Bash with native Python 3.11. The training profile targets Apple silicon. The following sequence stops on a checksum failure.

```bash
set -e
parent="$HOME/Research/NeuralOperatorResearch"
backup="$parent/stage7b_portable"
(cd "$backup" && shasum -a 256 -c backup/SHA256SUMS)
export NOR_CONFIG="$parent/mac.yaml" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash scripts/setup.sh macos-analysis "$parent/analysis"
"$parent/analysis/bin/python" scripts/link_backup.py "$backup" --workspace "$parent/runs"
"$parent/analysis/bin/nor" inspect
"$parent/analysis/bin/nor" arx
bash scripts/setup.sh macos-training "$parent/training"
source "$parent/training/bin/activate"
nor action --device cpu
nor pod --device cpu
nor physics --model mech+mlp --device cpu
nor physics --model mech+causal --device cpu
NOR_INTEGRATION=1 python -m unittest discover -s tests -v
```

Test MPS separately. Keep fallback disabled and record failures and output differences against the CPU run. QR requires double precision and stays on CPU.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
nor action --device mps
nor action-train --device mps --steps 2
nor forward-train --device mps --steps 2
nor physics --device mps --model mech+causal
```
