# Data lineage

The snapshot inventory keys paths relative to the guest directory. Resolve research registry paths from ManiSkill/vla_adaptive_control/action_operator_research. Restore paths before reading the original index. Look up dataset_dependencies.json, tensor_inventory.csv and evaluation_registry.csv in its research_index.

1. Expert RLDS inputs, split manifests and extracted features reside under datasets/rlds, manifests/s1b_v1 and feature_cache. Keep BF16 token order, valid prefix masks, q01/q99 action scaling, gripper convention and teacher outputs. Overlapping dense windows share episodes.
2. datasets/execution_operator preserves simulator/controller states, commanded sequences and telemetry. Stage 45 has 432 trajectories and 48 paired probes. See diagnostics/stage45/schema.json.
3. datasets/execution_operator_v2 has 8,928 responses at 372 states across 62 resets. The development arrays contain 2,768 train, 640 validation, 1,152 evaluation and 432 v1 transfer paths. Confirmation adds 288 paths. Reserved cases remain outside model selection. Use the rows.json files and manifests to distinguish rate shifts and physical shifts.
4. experiments and diagnostics hold raw trajectories, histories, prediction arrays and failure cases. Absolute task counts require model, seed, schedule and reset identity. backup/retained_files.csv includes auxiliary checkpoint-directory files. The full inventory is authoritative for intermediate arrays and release archives.
