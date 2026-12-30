# Reproducing the RLinf 130 operator release

Use the existing action_operator_research directory under ManiSkill/vla_adaptive_control. The local Git branch rlinf-operator-130 of Revivekirin/neural-operator-research contains the additive source and small artifacts under original/. To run from another clone, overlay those files on the same project layout with the existing run launcher, sibling libero_operator_analysis and track_b runtimes, local RLinf installation and the verified raw modified_libero_rlds shards. Do not overwrite existing experiment directories. Use an empty RLinf operator output directory for fresh results. The existing panel JSON files are authoritative. Regeneration also needs the previous Stage 6 and Bridge exclusion inventories. See [runtime notes](rlinf_operator_runtime.md).

Required local RLinf revision is 6bdb3a99864dc93bb5076e5167118ca78e97d066, installed at ~/guest/RLinf. Its .venv supplies the Python executable. The run launcher prepends the existing pinned Transformers 4.40.1 and timm 0.9.10 environment. The host python command for metadata, summaries and archives uses requests, numpy and pandas. The model downloader uses the included immutable Hub release inventories.

```bash
cd /home/jhkim/guest/ManiSkill/vla_adaptive_control/action_operator_research
set -eu
d=experiments/rlinf_operator
mkdir -p "$d/logs"
test "$(git -C ~/guest/RLinf rev-parse HEAD)" = 6bdb3a99864dc93bb5076e5167118ca78e97d066
if [ ! -d "$d/oft" ]; then
  git clone https://github.com/RLinf/openvla-oft.git "$d/oft"
  git -C "$d/oft" checkout --detach c9f0f3d31f438d98f6137936ea78a47f0b2ab087
fi
test "$(git -C "$d/oft" rev-parse HEAD)" = c9f0f3d31f438d98f6137936ea78a47f0b2ab087
python scripts/rlinf_operator_fetch.py
./run rlinf_operator_data.py
./run rlinf_operator_extract.py sft
./run rlinf_operator_extract.py grpo
./run rlinf_operator_train.py act_direct act_adaptive kd_direct kd_adaptive ce_direct ce_adaptive
python -c "import json; print(json.load(open('configs/rlinf_operator/protocol.json')))"
bash scripts/rlinf_operator_wave.sh sft grpo act_direct act_adaptive kd_direct kd_adaptive ce_direct ce_adaptive
python scripts/rlinf_operator_gate.py
./run rlinf_operator_train.py act_pod act_qr kd_pod kd_standard kd_qr ce_pod ce_standard ce_qr kd_budget ce_budget latent_adaptive
./run rlinf_operator_validate.py
./run rlinf_operator_structure.py
bash scripts/rlinf_operator_wave.sh latent_adaptive
python scripts/rlinf_operator_summary.py
python scripts/rlinf_operator_release.py
./run rlinf_operator_efficiency.py
sha256sum -c manifests/stage6c_evaluation.sha256
```

The executed job overlapped extraction of the two parents and started extensions once all first nominal records passed the gate. Reproduction above serializes phases. The eight-worker wave used one H200. To reduce memory, pass a single name at a time. The exact per-arm resume commands are `BENCH=base GPU=0 ./run rlinf_operator_eval.py act_adaptive` and `BENCH=plus GPU=0 ./run rlinf_operator_eval.py act_adaptive` with the desired model name. Keep the source weights and panel immutable between invocations. The actor verifies scene identity, skips committed NPZ files and restarts incomplete episodes. The training script skips completed models and restarts interrupted models at epoch zero. Extraction skips committed batches. Timings from a resumed extraction exclude any previous work.

Optional panel regeneration uses `BENCH=base ./run rlinf_operator_panel.py` and `BENCH=plus ./run rlinf_operator_panel.py`. The generator compares any existing files with its deterministic output. For integrity verification run from the project root.

```bash
sha256sum -c experiments/rlinf_operator/features.tar.sha256 experiments/rlinf_operator/release.tar.sha256
sha256sum --quiet -c experiments/rlinf_operator/features.files.sha256
sha256sum --quiet -c experiments/rlinf_operator/release.files.sha256
```

The two archives form one independent increment. features.tar contains the observation panel and complete extracted tensors. release.tar contains code, reports, metadata, a Git bundle relative to the prior portable-runtime commit, trained heads, logs and raw simulator traces. Verify both before restoring into a separate working copy. Pinned upstream RLinf weights, third-party environments and source RLDS are external dependencies. The compact XY caches can be rebuilt by the training script from the feature archive. The original backups remain separate.
