# Stage 1-A · expert acquisition and alignment

**Scope.** Use expert actions to train a direct replacement for the OFT continuous head. All features come from the frozen combined checkpoint at revision 638918f3d1c2e43a39a8a20772bdb8b91835e4b7. This stage carries out extraction and alignment only. No model was trained.

## Source and compatibility

Searches of the two guest workspaces, local caches, workspace assets and benchmark roots found unrelated h5py tests and robosuite demos. The private hoon Hub cache was inaccessible. [OFT's LIBERO instructions](https://github.com/moojink/openvla-oft/blob/e4287e94541f459edc4feabc4e181f537cd569a8/LIBERO.md) identify [OpenVLA modified LIBERO RLDS](https://huggingface.co/datasets/openvla/modified_libero_rlds/tree/6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551) as the fine-tuning data. The [archived dataset card](../manifests/expert/README.md) declares MIT. Retain attribution and applicable notices on redistribution. Before fetching payloads, the metadata showed 10,230,693,345 bytes including metadata, four v1.0.0 schemas with both views, proprioception and 7-axis actions, and episode counts matching the checkpoint. The estimated combined footprint was about 27 GB with approximately 19 TiB shared filesystem space free. Personal quota was unavailable. Only this processed version was acquired.

All 96 TFRecords passed size and SHA-256 checks using the [pinned source inventory](../manifests/expert/source.json). Extracted 40 tasks, 1,693 demonstration episodes, 273,465 steps. Source paths reference regenerated no-op-filtered HDF5 demonstrations. Every episode terminates with reward 1. Order, language against task name, sequence lengths, first, last and terminal flags, finite arrays and unique trajectory hashes were checked. All four suites reproduce the checkpoint's episode and step counts and both 1st and 99th percentiles for every action and proprioceptive dimension exactly. The largest mean discrepancy was 0.000026. [Statistics](../diagnostics/expert_stats.json)

## Labels and observations

- The first-person wrist and external agentview JPEGs are 256×256 RGB. RLDS already uses the policy orientation. Each pilot image had lower MAE against a 180-degree rotated simulator image than against raw simulator orientation. Layouts differ, so this is an orientation check. Decode each JPEG once, apply antialiased Lanczos3 to 224, round and clip, run official 90% area center crop and image processor, and concatenate front then wrist. No second rotation or JPEG encoding is performed.
- Use the source language and official OFT prompt. State is world TCP position, axis-angle rotation and two finger positions. Store seven arm joint angles separately. Feed quantile-normalized proprioception using the suite-specific *_no_noops key. No simulator goal or future state enters the feature extractor.
- The [official regeneration script](https://github.com/moojink/openvla-oft/blob/e4287e94541f459edc4feabc4e181f537cd569a8/experiments/robot/libero/regenerate_libero_dataset.py#L136-L176) records the settled pre-command observation and the action, then steps the simulator. The local OSC_POSE implementation adds translation to current world position and left-multiplies an axis-angle rotation increment. Normalized command maxima are 0.05 m and 0.5 rad per axis. These are controller targets. Measured position increments can lag.
- The [OFT transform](https://github.com/moojink/openvla-oft/blob/e4287e94541f459edc4feabc4e181f537cd569a8/prismatic/vla/datasets/rlds/oxe/transforms.py#L827-L841) maps gripper g to 1 − clip(g,0,1). Simulation uses −1 open and +1 closed. The training target uses 1 open and 0 closed. Decode via −sign(2g−1). All gripper values round-trip exactly. Arm normalization uses clip(2(a−q01)/(q99−q01+1e−8)−1,−1,1). 26,845 of 1,640,790 arm scalars differed from raw after clipping by more than 1e−6. Retain raw, normalized and decoded arrays separately. All decoded targets were checked against the original OFT inverse and the expected clipped values.
- At decision t use observations at t and commands t through t+7, advancing by eight within each episode. Right-pad by repeating the last action and mask all 5,879 padded positions. Valid commands reconstruct each original episode exactly. [Loader](../scripts/expert_io.py)

## Time alignment and replay limits

The first demonstration in each suite was checked against 300 distinct official reset candidates in total. After ten idle actions the nearest joint-vector gaps were 0.00666–0.01986 rad. No candidate met the joint threshold 0.0001 rad and both camera MAE thresholds of 5. The records omit the original full MuJoCo state, object poses and velocities. Consequently there is no verified full expert rollout or replay success rate. [Reset checks](../diagnostics/expert_replay.json)

On 32 demonstrations mean cosine between commanded translation and observed next-step motion was 0.950 at zero shift and 0.956 using the previous command. This small peak is consistent with servo lag and autocorrelation. We therefore tested command timing directly. We restored measured initial arm and finger positions, zeroed arm velocities, retained a different official layout, and stepped the first 12 raw expert commands at 20 Hz. In each suite zero offset had the smallest mean TCP error. The negative shift repeats the first command at the left boundary. These are robot-only checks.

| Suite | Previous action (mm) | Same index (mm) | Next action (mm) |
|---|---:|---:|---:|
| Spatial | 6.93 | 0.34 | 7.23 |
| Object | 5.40 | 0.80 | 5.13 |
| Goal | 5.21 | 0.24 | 5.60 |
| Long | 2.35 | 0.14 | 2.72 |

[Command lags](../tables/expert_alignment.csv) · [Prefix errors including rotation](../tables/expert_prefix.csv)

## Pilot and full extraction

Before the full pass, one demonstration from each suite supplied 73 decision frames. For each first observation we called the original OFT evaluator and intercepted its action-head input. Replaying the original L1 head gave zero maximum absolute error. The single-item extraction path also matched the official hidden states exactly. The optimized path batches up to 12 same-prompt observations per episode, uses the original vision, projector, token masking, multimodal embeddings and final Llama hidden layer, and omits vocabulary logits. Pilot batch versus singleton hidden cosine was at least 0.9999999. The maximum absolute normalized output difference on these four comparisons was 0.0234375 in BF16. Batch-dependent differences are retained. These predictions were used only for parity checks. The labels in B come exclusively from the TFRecords. [Pilot results](../diagnostics/expert_pilot.json)

The user authorized all four shared H200s concurrently. The last authorized date is December 30, 2026. Exact cutoff time and timezone remain unknown. No scheduler variables or allocation management tools established a more precise limit. The work finished on December 29 UTC. No jobs were scheduled.

| Measurement | Result |
|---|---:|
| Verified payload | 10,230,648,737 bytes in 114.17 s, 89.61 MB/s |
| Pilot, including validation and writes after load | 73 chunks in 3.89 s |
| Remaining extraction, 4 workers | 34,845 chunks in approximately 207.42 s |
| Throughput per worker | 44.62–45.59 chunks/s |
| Aggregate estimate excluding initialization | 167.99 chunks/s |
| Peak Torch allocations per worker | up to 16.28 GB |
| Full expert cache | 16,053,139,999 bytes |

Timing uses elapsed worker loops and log completion timestamps. The pilot files were reused in the full pass. [Timing evidence](../diagnostics/expert_throughput.json) · [Commands](../tables/expert_registry.csv)

## Split and protocol guarantees

The publisher supplies one train split. Within each of 40 tasks we sorted unique episode hashes of float32 states, joints and raw actions. The first rounded 10% go to expert test, the next equal count to validation and the remainder to training. Splitting precedes selection of training samples. No exact initial joint matches with the existing 58 evaluation scenes were found. This partial check cannot establish scene independence from every upstream source. The frozen OFT was fine-tuned on this dataset. B test measures episode holdout for newly trained heads, with possible backbone exposure. Use C and D for separate simulator evaluation and keep their state IDs reserved.

| Protocol | Episodes | Chunks | Labels or use |
|---|---:|---:|---|
| [A](../tables/A_distillation.csv) | 10 train, 2 val | 149 / 27 | Frozen action distillation |
| [B](../tables/expert_episodes.csv) | 1,357 train, 168 val, 168 test | 28,012 / 3,480 / 3,426 | Expert actions only |
| [C](../tables/C_nominal.csv) | 20 test | 409 | Original nominal scenes |
| [D](../tables/D_plus.csv) | 38 test | 834 | Official Plus variants |

The [protocol loader](../datasets/protocols.py) rejects training access to C and D. The prior frozen index hash is unchanged. The independent cache verifier reread each TFRecord and every persisted episode, checked input state and target alignment, finite BF16 [N,8,7,4096] tensors, boundaries and masks, and computed [cache digests](../tables/expert_features.csv). Hidden-state parity against the full backbone was sampled in the pilot. The complete cache check did not rerun the backbone. No reference motion, simulator proxy or Frozen-policy action was substituted for expert targets.

[Per-suite summary](../tables/expert_dataset_summary.csv) · [Dataset manifest](../manifests/expert_dataset_manifest.json) · [Reproduction instructions](../README.md)
