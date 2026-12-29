# Direct OFT action-head research · Stage 0

The reusable boundary is the last 56 action-token features before the original continuous L1 head. The baseline head can be replayed exactly without loading the 7B backbone. No replacement head has been trained. The candidate-scaling controller is outside this path.

[Environment](reports/environment_audit.md) · [Checkpoints](reports/checkpoint_audit.md) · [Data](reports/data_inventory.md) · [Budget](reports/gpu_budget.md) · [Manifest](manifests/research_manifest.json) · [Registry](tables/experiment_registry.csv)

## Stage 1 extraction

Start in this directory on the verified host. The launcher resolves the sibling LIBERO runtime, Track B OFT fork and RLinf virtual environment. Preserve the previous projects as inputs. Run the following to verify local weights, resume missing decisions by episode and inspect the cached targets.

```bash
python scripts/verify_weights.py
GPU=0 ./run extract.py --split train
GPU=0 ./run extract.py
GPU=0 ./run ../tests/head_replay.py
./run index_cache.py
./run ../tests/cache.py
```

A complete cache returns before loading the policy. The full-bank checks require all 70 files and the three rollout records. Run the following when rebuilding rollout evidence.

```bash
GPU=2 BENCH=base ./run smoke.py
GPU=1 BENCH=plus ./run smoke.py
```

For a fresh full reconstruction without a prior extraction log, record the first full run with the S0-EXTRACT command in the registry before smoke checks and indexing. Preserve the original experiments/cache0.log on resume. It supplies the complete baseline timing trace. Split or sharded reruns cannot replace that benchmark log. Use separate copies for new timing campaigns.

The extractor supports --split train, val, test or all, --limit N and deterministic --shard i --shards n. Use disjoint shards only. CPU loading uses torch.load with weights_only=True. [ActionDecisions](datasets/cache.py) indexes a single split and returns target, unpooled hidden states and optional robot context. Its normalized field is the distillation target. Never pass the target or decoded commands into a direct head as input. For an environment rollout a replacement predict_action implementation must accept [B,56,4096] and return [B,8,7] normalized values. Keep the official decoder and action processor in place.

The pipeline currently targets the audited frozen bank. Additional demonstration formats, new task IDs and other checkpoints need their own source mapping and label verification. Metadata-only public inventory refresh is optional via python scripts/catalog.py. Large cache files remain on this host.

## Stage 1-A · expert demonstrations

[Audit and measured rates](reports/expert_dataset_audit.md) · [Manifest](manifests/expert_dataset_manifest.json) · [Split counts](tables/expert_dataset_summary.csv) · [Human demonstrations](tables/expert_episodes.csv) · [Cache digests](tables/expert_features.csv)

Use the protocol-specific loader from this project directory. Train only on the corresponding training split. A returns original policy outputs. B returns expert actions. C and D are frozen evaluation views and support test only.

```python
from datasets.protocols import decisions
d = decisions("B", "train")
sample = d[0]
x = sample["hidden"]       # BF16 [8,7,4096]
y = sample["normalized"]   # float32 [8,7]
valid = sample["valid"]    # bool [8]
```

For supervised loss select valid positions before reduction. Sample counts are 149/27 decisions for A train/val and 28,012/3,480/3,426 for B train/val/test. Use decisions("C","test") for nominal and decisions("D","test") for Plus. Evaluate new action heads through fresh closed-loop runs on those scene IDs when testing control performance.

### Rebuild on the verified host

The pinned dataset metadata is committed as manifests/expert/source.json. The fetcher verifies existing files and downloads only missing shards. Full features and TFRecords stay local. The commands below reproduce the pipeline. Keep the original timing logs and diagnostics/expert_throughput.json with the research record. Run in a separate project copy for an independent measurement.

```bash
python scripts/expert_fetch.py
./run expert_index.py
./run expert_probe.py
./run expert_alignment.py
./run expert_replay.py
./run expert_prefix.py
GPU=0 ./run expert_extract.py --pilot
# After checking pilot parity and reset diagnostics, run four authorized workers.
for gpu in 0 1 2 3; do
  GPU=$gpu ./run expert_extract.py --rotate $((24*gpu)) &
done
wait
./run ../tests/expert_cache.py
python scripts/expert_manifest.py
./run ../tests/protocols.py
```

A single worker with GPU=0 ./run expert_extract.py also covers all missing shards. --rotate changes the starting shard. File locks prevent workers from processing the same shard concurrently. To resume after interruption, run the extractor again, then verify. Existing .pt files are skipped until the independent verification pass. A corrupted episode requires moving its file out of the cache and rerunning extraction. The pilot always regenerates its four samples. Timing reconstruction for the original run uses the exact redirected commands listed in tables/expert_registry.csv.

## Stage 1-B · scalable supervised releases

Start with the [data report](reports/stage1_data_collection.md), [release manifest](manifests/s1b_v1/release.json), [learning curve sets](tables/s1b_releases.csv), [shard progress](tables/feature_extraction_progress.csv) and [registry](tables/s1b_registry.csv).

```python
from datasets.stage1b import ExpertRelease
train = ExpertRelease("train_nonoverlap")
validation = ExpertRelease("validation")
sample = train[0]
x = sample["hidden"]            # BF16 [8,7,4096]
y = sample["normalized"]        # expert target
valid = sample["valid"]         # mask before reducing loss
reference = sample["oft_normalized"]  # separate, frozen baseline
```

The versioned loader serves early, train10k, train_nonoverlap, train30k, train100k, early_val, validation and expert_test. Additional rows are overlapping expert windows. Use the non-overlap set for a clean full-episode comparison. Shuffling within episodes or grouping samplers by episode can reduce random file I/O. Use a new release directory for changed preprocessing.

Run from this project root. After an interruption use only devices authorized for the current session.

```bash
bash scripts/b_resume.sh 0 1 2 3
# A single worker also covers the remaining shards
bash scripts/b_resume.sh 0
# Verify an existing release without loading any model
sha256sum --quiet -c manifests/s1b_v1/handoff.sha256
```

The [backup script](scripts/b_backup.sh) takes a new destination directory on durable storage. It verifies the copied files. The export is the Stage 2 feature dataset and training handoff. Full raw RLDS, prior simulator recordings, 7B weights and external runtimes are separate dependencies for regeneration.
