# Maps and evidence

|Track|Definition and boundary|Source in original/|Runtime area|
|---|---|---|---|
|A|G(Z)(t) produces eight normalized 7-channel commands every 50 ms from frozen OFT action tokens. Hidden shape is 8 × 7 × 4096. Direct, recurrent, DeepONet, POD, QR, warped, adaptive and integrated heads share the frozen feature interface.|models/s2.py, token_preserving_operator.py, conditioned_operator.py, adaptive_operator.py, integrated_operator.py under models, scripts/s2_train.py and s4*|src/action_operator and shared bases in src/operators|
|B|F(x₀, controller, u, time grid)(t) predicts physical motion. The 51-component reset and 7-channel commands with clock features drive 23 relative channels. v1 uses 8 samples, v2 uses 40, 80 or 160. ARX, linear, local, GRU, MLP, full and prefix branches have different information sets.|models/execution_dynamics, models/physics_causal_operator, scripts/s45_classic.py and s46b_classic.py|src/forward_dynamics and baselines|
|C|For state corrections ŷ = y_phys + S r. Velocity, acceleration and bounded force corrections enter before integration. Frozen or refreshed mechanics, OSC and learned residuals require controller timing and initial telemetry.|models/mechanical_causal_operator, models/physics_causal_operator, scripts/s46b* and s46c*|src/physics_operator|
|D|No trained geometry operator or independent calibrated geometry release identified. Preserve camera and reset observations, meshes, transforms and geometry diagnostics as inputs only.|reports/data_inventory.md, archived diagnostics/stage6/geometry.csv and LIBERO assets|src/geometry_operator reserved|
|Historical|ManiSkill field, adaptive control, earlier OFT and multitask fits have distinct evidence and environments.|restored neural_operator_archive, vla_adaptive_control siblings|separate archive|

## Technical record

Read original/research_index/architecture_equations.md for layer widths, coefficient dimensions, units, projection identities and classical recurrences. Read stage46c_methods.md in that directory for the 10 ms time grid, coordinates, placement equations, optimization, SVD and oracle definitions. The earlier taxonomy uses different letters. Here A/B/C in head names indicate teacher distillation, direct expert supervision and teacher initialization followed by expert fitting respectively. Rollout panels, seeds, and benchmark variants are independent labels. Nominal, pilot, confirmation and secondary evaluation must stay separate.

Join the new MODEL_REGISTRY, TRAINING_PROTOCOLS and RESEARCH_COVERAGE by id. SYMBOLS locates definitions. SOURCE_PATH_MAPPING identifies identical candidate files by SHA-256. The original index remains a dated record. Completed 46b and 46c rows supersede earlier provisional descriptions. Parameter counts follow each source table including baseline costs where applicable. The 46b and 46c selection field gives the update number. Empty fields mean unavailable or inapplicable. Stage 4-6-C includes 45 fits with 24 extended training prefixes. Avoid counting these as independent initializations. Five mechanics settings are controls. Consult original/reports/stage46c_mechanical_robustness.md for comparisons to OSC and physical controls, cross-dataset checks and recursion.

## Executable source map

[The source registry](research_index/SOURCE_PATH_MAPPING.csv) records guest-relative research names, frozen Git paths and hashes. Prefix the original column with `ManiSkill/vla_adaptive_control/action_operator_research/` for Stage 7-B. Each Python file below original/models maps to the identical suffix below src/operators. Imports use the installed nor namespace.

|Portable module|Frozen sources under original/|Scope|
|---|---|---|
|src/operators/s2.py|models/s2.py|Step, chunk, coordinate and matched MLP, GRU, DeepONet ranks 2/4/8 and fixed POD|
|src/operators/{token_preserving_operator,conditioned_operator,adaptive_operator,integrated_operator}.py|Same filenames in models/|Token branch, QR, deformations, time warp and integrated outputs|
|src/operators/execution_dynamics/__init__.py|models/execution_dynamics/__init__.py|Causal and full-sequence dynamics|
|src/operators/physics_causal_operator/__init__.py|models/physics_causal_operator/__init__.py|Causal residual and integral kernels|
|src/operators/mechanical_causal_operator/{__init__,physics}.py|Same filenames in models/mechanical_causal_operator/|Mechanical simulation, OSC and correction placement|
|src/action_operator|scripts/s2_train.py, scripts/s2_report.py, scripts/s42_oracle.py and model loaders|Cached replay, masked projection, frame comparisons and bounded training|
|src/forward_dynamics|scripts/s45_classic.py, scripts/s45_fit.py|Scale fitting, linear and ARX recurrences and neural fit|
|src/physics_operator|scripts/s46b_common.py, scripts/s46b_mech.py, scripts/s46c_eval.py|Rescaling and confirmation replay|
|datasets/loaders|scripts/expert_io.py, scripts/s45_data.py, scripts/s46b_data.py|Raw decoding and release validation|
|evaluation|scripts/s46b_eval.py, scripts/s6_summary.py, scripts/s6_report.py|Joint consistency and trace aggregation|
|src/common, src/cli.py, experiments|New runtime code|Inventory, device selection, outputs and dispatch|
|scripts/run_libero.py|run, scripts/s6c_eval.py, scripts/s6c_registry.py|Compatibility adapter for isolated Linux GPU runs|
