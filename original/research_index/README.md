# Action operator research index

Start with the [research report](research_report.md). The [architecture equations](architecture_equations.md), [mapping registry](mathematical_mappings.md), [taxonomy](research_taxonomy.md) and [implementation audit](implementation_discrepancies.md) contain the technical details. The [claims](research_claims.csv), [coverage matrix](scientific_coverage_matrix.csv), [limitations](research_limitations.md) and [next priorities](next_experiment_priorities.md) separate evidence from hypotheses.

## Snapshot and counting rules

29 December 2026 UTC. The stable scan began around 07:58. Stage 4-6-A was subsequently verified and incorporated. The pending inventory was refreshed at 08:15 UTC. Counts below use retained evidence at this root. All active paths are excluded from the finalized payload. The index includes metadata about them. No experiments were launched. This is a logical local inventory. It provides no external backup or guarantee of an independently restorable environment.

|Unit|Count|How counted|
|---|---:|---|
|Finalized fitted configurations|498|491 gradient-based including 36 readout controls, plus 7 closed-form ridge. Excludes two analytical rules and frozen OFT.|
|Configurations with a saved fitted model|462|498 less 36 metric-only readout interventions. Shared warm-ups are initializations.|
|Model registry|501|500 protocol rows and one frozen OFT|
|Local checkpoint paths / unique file hashes|2,065 / 2,064|Epoch and selected PyTorch checkpoints plus classical NPZ bundles and 32 bottleneck files. Excludes dyn arrays, prediction samples and external OFT.|
|Closed-loop trace files / trial identities|3,556 / 3,296|Checkpoint, benchmark, suite, task, initial-state bytes, control Hz and replan stride. 260 exact-design repeats. 100 suite/task/initial identities before model and schedule replication.|
|Additional source / smoke records|70 / 3|Frozen collection and parity reruns. Including these gives 3,308 distinct checkpoint, scene-key, initial-hash and schedule combinations.|
|Stage 6 OOD executions|2,164|Included above. 1,444 pilot and 720 confirmation.|
|4-6-B provisional logs|72|Separate pending snapshot, no final performance or complete-stage claim.|
|6-C provisional episode rows|3,153|Separate earlier capture from diagnostics/stage6c/episodes.csv. Includes 798 nominal and 2,355 Plus. Files continued to arrive.|

The fit count decomposes as 1 early + 63 Stage 2b + 32 bottleneck + 36 readout + 123 conditioned + 83 adaptive + 66 integrated + 94 dynamics. Stage 6-C and 4-6-B remain open. No dedicated geometry collection release was identified. Physical geometry, controller state and camera inputs are distinct from cached spatial vision tokens.

## How to trace a result

* Join experiment_registry.csv, model_registry.csv and training_protocol_registry.csv by id. Map the dataset to dataset_inventory.csv then dataset_dependencies.json. Blank fields mean unavailable or inapplicable. Parent keys resolve within the named family or earlier 2b model. Stage 45 seed zero marks analytical code. Tensor inventory lists checkpoint tensor roles. Empty tensor_checks.txt means no count mismatches were printed.
* evaluation_registry.csv preserves 94,203 source-table observations and summaries with original fields in JSON record, including paired and confidence columns where reported. Source row numbers include header row 1. These are overlapping views. Aggregate rows may have no single checkpoint. Use paired_ids, raw record, episodes.csv, frozen_and_smoke.csv and diagnostic_sources.csv for lineage. Separate exploratory analyses from prespecified contrasts using manifests/stage6_evaluation.json. Membership of a confirmation panel alone does not make a contrast confirmatory.
* episodes.csv carries raw success, task name, scene key, reset hash and trace. Use tables/C_nominal.csv and manifests/stage6_evaluation.json for numeric IDs. Stage 2b live uses task 0 state 7. repeat_trials.csv and reuse.csv document reruns and checkpoint reuse. cross_stage_comparability.csv screens same-seed pairs sharing encoder or decoder and includes published Stage 6 contrasts. A matched recipe does not establish identical parameterization. Check architecture, parent and information set. No cross-unit ranking is justified.
* For releases, SHA-256 covers the UTF-8 concatenation of sorted unique member lines consisting of lowercase digest, two spaces, project-relative path and newline. Size sums those paths. Individual payload digests are in backup_inventory.csv. Never sum overlapping release sizes. Sources and layers are linked logically. Original RLDS, hidden cache, teacher outputs and dense windows have distinct roles.
* pending_assets.csv includes temporary files and assets outside the stable scan. pending_runs.csv and pending_episodes.csv are time-specific observations. Pending logs can predate or postdate other inventories. Do not promote them on file existence alone.

## Preservation and verification

The stable inventory spans **78,516,211,821 unique bytes** inside the project and **111,247,581,272 unique bytes** with indexed external files, including original weights, LIBERO assets and the assets ZIP. It contains 495,411 paths, 469,828 distinct SHA-256 digests. Index files themselves are excluded from these totals. Dependencies and gaps are in backup_dependencies.json. Preserve source and uncommitted files, manifests, raw inputs, selected and intermediate weights, environment, original traces and logs first. Derived caches and predictions can be regenerated at substantial cost. Preserve a single content-addressed copy if possible. Figures and diagnostics support the claims. Retain pending files in place until verification. Never infer restorability from Git HEAD alone.

From action_operator_research, verify the index and optionally all referenced payloads with GNU coreutils. The second command reads the full corpus.

~~~sh
sha256sum --quiet -c research_index/archive_checksums.sha256
ionice -c3 nice -n19 sha256sum --quiet -c research_index/payload_checksums.sha256
~~~

archive_checksums.sha256 covers the index, including the payload manifest, excluding itself. payload_checksums.sha256 uses paths relative to the project and includes sibling dependencies. It excludes pending artifacts. capture.txt and pending_capture.txt record local process observations. Back up the relative layout and symlink targets separately.

The included Python files document collection and checks. In a separate working copy with the same dependencies, the order is scan.py, external.py, freeze.py, build.py, tensors.py, v2.py, merge.py, audit.py, enrich.py and finish.py, using Python 3.11 from ../../../RLinf/.venv. Scripts write index tables. Do not run them over a retained snapshot. Reconcile stage status and prose manually on future captures. They read artifacts without loading policy inference or simulator evaluation loops. Snapshot and external CSVs are scan provenance. backup_inventory.csv is authoritative.
