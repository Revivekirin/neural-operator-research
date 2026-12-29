# Stage 1-B · direct action-head datasets

**Use train_nonoverlap for the main supervised comparison.** It contains 28,012 chunks from every training episode and covers 40 tasks. The larger releases sample the same trajectories at more decision times. An improvement from 28,012 to 100,000 measures denser supervision under this construction. It cannot establish generalization to new tasks or independent demonstrations.

[Dataset loader](../datasets/stage1b.py) · [Versioned releases](../manifests/s1b_v1/release.json) · [Per-suite counts](../tables/s1b_releases.csv) · [Shard status](../tables/feature_extraction_progress.csv) · [Failure ledger](../tables/feature_failures.csv) · [Run registry](../tables/s1b_registry.csv)

## Sampling and evaluation boundaries

We kept the split from [Stage 1-A](expert_dataset_audit.md). All 1,357 training episodes enter the largest non-overlapping set before extra time offsets are sampled. We ordered episodes by round-robin over suite and task, with the existing hash order inside each task. Earlier sets are exact prefixes of later sets. The first 40 episodes contain one example per task. Windows never cross episodes. For each episode the original stride-eight grid covers every step once. Terminal partial chunks repeat the final target and use a false mask after termination.

| Release | Episodes | Chunks | Added overlapping chunks |
|---|---:|---:|---:|
| early | 100 | 2,266 | 0 |
| train10k | 464 | 9,994 | 0 |
| train_nonoverlap | 1,357 | 28,012 | 0 |
| train30k | 1,357 | 30,000 | 1,988 |
| train100k | 1,357 | 100,000 | 71,988 |
| early_val | 40 | 872 | 0 |
| validation | 168 | 3,480 | 0 |
| expert_test | 168 | 3,426 | 0 |

The [additional sampling plan](../manifests/s1b_v1/plan.json) allocates complete windows proportionally across the available per-episode offsets 2, 4 and 6 modulo 8, with deterministic evenly spaced selection. Each (episode, start) is unique. For 30k we take one additional window per training episode and a second in the first 631 episodes. For 100k we add all remaining selected offsets. The 100k set has 219,331 unique action steps and 795,235 valid step occurrences. For exposure-matched comparisons, control the optimizer update budget and account for repeated labels. The 58 previous benchmark trajectories stayed in their original cache. Their files were read for integrity checks only. No Plus input, action or metric entered selection or fitting. B validation and B test contain unchanged time grids. Training on additional frozen-policy rollouts would change the target distribution, so no new rollouts were needed.

## What each example contains

Decision t indexes the recorded pre-command observation. hidden is the unpooled BF16 action-token tensor [8,7,4096]. normalized, raw and decoded identify the expert target, original simulator command and quantile-clipped reconstruction. oft_normalized, oft_decoded and oft_planned identify the original OFT head output, unnormalized action and simulator-ready gripper conversion. OFT fields are reference predictions on expert observations. They are neither additional expert labels nor a separate executed rollout. Store gripper and arm conventions from the [alignment audit](expert_dataset_audit.md). Additional fields include episode_id, suite, zero-based task_id, language, proprio, q, unnorm, boundary, seconds and valid. Times are reconstructed from the recorded sequence at 20 Hz. Ignore masked times. They are not hardware timestamps.

The base cache is reused by checksum, with predictions stored in per-episode sidecars. Dense files store both sets of outputs. [Stage 0 indexing](../scripts/index_cache.py) and [replay](../tests/head_replay.py) now enumerate only their three original split directories to avoid treating sidecars as frozen trajectories. The underlying evaluation data was left unchanged.

## Early Stage 2 handoff

The first four cached episodes (135 chunks) were checked first. The [early manifest](../manifests/s1b_v1/early.json) and [early validation manifest](../manifests/s1b_v1/early_val.json) were published before the remaining extraction. A direct supervised MLP started on GPU 0 while GPU 1 replayed the remaining cached head inputs. It consumed each time slot's 28,672 features through LayerNorm, Linear to 128, SiLU and Linear to 7. Seed 42, AdamW, learning rate 0.0003, batch 256 valid time slots, five epochs, absolute loss, gradient clipping at 1. Training covered 17,797 valid time slots. Validation covered 6,836. The validation MAE across normalized channels changed from 0.39657 at initialization to 0.09785 after epoch five. The original OFT head had MAE 0.01871. The final checkpoint was reloaded and reproduced the same MAE. The early model is a pipeline check. No claim about control success follows from it. [Metrics](../experiments/s1b_v1/early_training.json) · [Weights](../checkpoints/s1b_early_mlp_v1.pt)

## Recovery and portability

Run from the project directory. The original run used the four H200s explicitly authorized by the user on Dec 29. Device availability is shared. The allocation end time on Dec 30 was not independently established. Use only currently authorized devices. Before a release is sealed, the following command resumes missing files and verifies completed ones.

```bash
bash scripts/b_resume.sh 0 1 2 3
```

For a single GPU use bash scripts/b_resume.sh 0. To process a specific uncommitted shard use GPU=0 ./run b_dense.py --shard 17. The launcher rotates starting shards by 24. Nonblocking file locks allow work stealing. Temporary tensors are renamed only when saved. Each read-only shard manifest is created after verification. On restart, completed manifests are skipped and saved episodes of an incomplete shard are rechecked. Run python scripts/b_progress.py to refresh the progress table. After sealing, the resume command verifies the handoff instead of replacing files. A broken checksum in a sealed version requires restoring the exact file from backup or rebuilding as a new release.

The filesystem under the project is a container overlay. Local checks cannot guarantee persistence beyond the allocation. The user indicated that a separate backup must be made later. No external copy was made. To export when a durable path is available, set BACKUP_DIR to a new directory there and run the following.

```bash
python scripts/b_verify.py
bash scripts/b_backup.sh "$BACKUP_DIR"
```

The export contains all feature tensors, split indexes, manifests, code, diagnostics and the early checkpoint for offline Stage 2 use. It excludes raw TFRecords, the 7B weights, external environments and original simulator NPZs. Preserve or reacquire these separately for full regeneration. The loader needs PyTorch with memory-mapped checkpoint support.

## Measured throughput and verification

The base L1 pass over 34,918 frozen representations, including expert validation and test for reference output generation only, averaged 582.5 chunks/s over the recorded shard times. GPU 0 processed 260 additional pilot starts in 9.70 s. The 96 training shards cover 71,988 additional starts, including those 260 reused pilot starts. Their interval from first shard start to last shard completion was 419.62 s, about 171.56 verified chunks/s. Rates by worker were 42.44–43.99 chunks/s excluding model startup. The pilot and full rates include different overheads. [Timing and parity](../diagnostics/s1b_rates.json)

Shared-device monitoring sampled a median 95% utilization, with 33,787 MiB peak device usage including a concurrently loaded parity model. Individual extraction workers reported at most 16.28 GB Torch allocations. The cgroup averaged about 6.26 CPU cores over the sampled interval, with at least 20.59 TB free on the shared filesystem. No CPU renderer was in the loop. Input work included TFRecord verification, dual JPEG decode, image transforms and filesystem writes. [Telemetry](../experiments/s1b_v1/monitor.jsonl)

All 36 base and 96 additional shard manifests were verified. The initial cache was validated against its Stage 1-A digest and the dense labels against the original TFRecords. The second verification pass checked each added window against the corresponding valid action sequence in the earlier non-overlapping cache. The head was reapplied to saved BF16 features and its normalized outputs were checked for exact equality. [Six extra time points across four suites](../diagnostics/s1b_pilot_parity.json) also matched independent official single-observation predictions exactly. These six checks do not establish universal batch invariance. The stored bytes were flushed for new features and 49,925,125,777 bytes were reread across all 4,813 feature and sidecar files. No missing or failed samples were observed. [Storage results](../experiments/s1b_v1/storage.json)

The [handoff checksums](../manifests/s1b_v1/handoff.sha256) also cover code and supporting evidence. The release is fixed to this checkpoint and preprocessing. Back up the listed files before the container is retired.
