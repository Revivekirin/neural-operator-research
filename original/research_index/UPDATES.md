# Execution dynamics additions to the research index

This supplement extends the [historical inventory](README.md) without rewriting its checksummed snapshot or any prior evaluation manifests. The provisional 4-6-B counts in that snapshot are superseded for this line of research by the [completed forward study](../reports/stage46b_physics_operator.md) and its [93 records](../tables/stage46b_training.csv). Separate Stage 6 work is outside this update.

## Stage 4-6-C | Mechanical causal operator robustness

- [Study and interpretation](../reports/stage46c_mechanical_robustness.md), [exact equations and coverage](stage46c_methods.md), [frozen protocol and weights](../manifests/stage46c_confirmation.json).
- [Data compatibility](../tables/stage46c_transfer_audit.csv), [temporal spectra and reconstruction](../tables/stage46c_residual_subspace.csv), [factor dependence](../diagnostics/stage46c/dependence.csv), [physics updates](../tables/stage46c_physics_ablation.csv).
- [Convergence](../tables/stage46c_convergence.csv), [all validation histories](../diagnostics/stage46c/history.csv), [residual placement](../tables/stage46c_residual_placement.csv), [seed-level evaluation](../tables/stage46c_generalization.csv), [means](../tables/stage46c_means.csv), [consistency](../tables/stage46c_physical_consistency.csv), [recursive composition](../tables/stage46c_recursion.csv).

There are 45 neural fits with 15 designs and three seeds, including 24 exact training-prefix replications extended to 800 updates. The 225 checkpoint-directory files consist of selected weights, three intermediate or terminal weights and one metadata bundle per fit. Five robot configurations, one controller-aware linear predictor and the privileged simulator reference are separate controls. The confirmation set has now been evaluated. It cannot serve as an unseen holdout in a later study.
