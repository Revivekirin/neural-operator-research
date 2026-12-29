# Data lineage

The snapshot inventory keys paths relative to the guest directory. Resolve research registry paths from ManiSkill/vla_adaptive_control/action_operator_research. Restore paths before reading the original index. Look up dataset_dependencies.json, tensor_inventory.csv and evaluation_registry.csv in its research_index.

1. Expert RLDS inputs, split manifests and extracted features reside under datasets/rlds, manifests/s1b_v1 and feature_cache. Keep BF16 token order, valid prefix masks, q01/q99 action scaling, gripper convention and teacher outputs. Overlapping dense windows share episodes.
2. datasets/execution_operator preserves simulator/controller states, commanded sequences and telemetry. Stage 45 has 432 trajectories and 48 paired probes. See diagnostics/stage45/schema.json.
3. datasets/execution_operator_v2 has 8,928 responses at 372 states across 62 resets. The development arrays contain 2,768 train, 640 validation, 1,152 evaluation and 432 v1 transfer paths. Confirmation adds 288 paths. Reserved cases remain outside model selection. Use the rows.json files and manifests to distinguish rate shifts and physical shifts.
4. experiments and diagnostics hold raw trajectories, histories, prediction arrays and failure cases. Absolute task counts require model, seed, schedule and reset identity. backup/retained_files.csv includes auxiliary checkpoint-directory files. The full inventory is authoritative for intermediate arrays and release archives.

## Runtime data contract

Use [configs/local.example.yaml](configs/local.example.yaml) or `python scripts/link_backup.py /path/to/stage7b_portable --workspace /path/to/new-workspace`. Set `NOR_CONFIG` to choose another file. The default is `~/.config/neural-operator-research/local.yaml`. Relative locations resolve against the YAML directory. Keep backup, optional restored directory and workspace separate. Only use trusted snapshots and a private workspace.

The loader verifies the pinned SHA-256 of backup/retained_files.csv, indexes 571,295 paths in a local SQLite file and checks each consumed file against its recorded digest. Inventory counts include auxiliary files. Inspection checks representative payloads. Verify a transfer separately with the full SHA256SUMS file. Outputs go under workspace/runs, live simulations under workspace/libero-* and external dependencies under workspace/external.

* `nor.loaders.chunks` follows the release manifest, preserves BF16 hidden order and checks prefix masks. Set teacher=True for matching OFT labels. `nor.loaders.rlds.episodes` reads extracted TFRecords. Normalization clips six channels using q01 and q99 and transforms the gripper separately.
* `nor.loaders.execution` accepts v1, v2 and confirmation. The v2 valid prefix uses L, with 40, 80 or 160 time points. H specifies the command period. Padding is excluded from metrics.
* `Store.paths` yields guest-relative inventory keys. `Store.read(name)` uses the action research root. Use `Store.read(key, "")` for a full key. For example, use `Store.paths(GEOMETRY)` with GEOMETRY from nor.loaders and extract selected assets with `Store.extract(keys, destination)`. The same interface reads raw predictions, checkpoint files and episodes. NPZ readers disable pickle and native heads use CPU-mapped weights-only loading.
* `nor stage6` reconstructs pilot and confirmation. `nor inspect` separately checks one nominal and one OOD Stage 6-C episode, including the initial joint sample. No final 6-C rate is inferred.
