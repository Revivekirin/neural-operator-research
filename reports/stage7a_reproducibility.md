# Reproduction checks

All numerical results below used CPU in the existing Linux RLinf venv with CUDA hidden. scripts/smoke_restore.sh extracted fresh files from packs, verifying hashes. scripts/smoke.py ran on that separate tree. See restore.log. This verifies selected saved inputs under that environment. It does not establish a clean-machine installation.

|Test|Observed result|
|---|---|
|Original OFT L1RegressionActionHead|Strict state load and first validation chunk. BF16 max absolute difference 0.0078125, mean 0.002107 against CUDA. Thresholds 0.03 and 0.005.|
|Stage 2b pod_B_42|96 × 8 × 7 validation predictions. FP32 vs stored BF16 maximum 0.002290, mean 0.000412. Thresholds 0.05 and 0.005.|
|Basis|Recomputed train-only top-four projection matched exactly. Singular values within 1.2e-7 of one. Saved basis times coefficients matched stored predictions within 1e-5.|
|v1|Loaded 480 rows including paired probes. ARX two-lag recurrence matched stored predictions exactly.|
|v2|Loaded 4,992 development/transfer and 288 confirmation records. Loaded six mechanical residual checkpoints. Five seed-42 predictions at each of 40, 80 and 160 steps per family matched within 1.8e-7 maximum absolute error.|
|Published evidence|Recomputed stage46c_means.csv from 180 nominal trajectories per seed across three seeds per model. MLP 2.12605359 mm, causal 2.16698034 mm. All 1,120 stage6_task_results.csv rows matched on successes, denominators and rates from hashed records using scripts/task_rates.py.|
|Simulator|Restored s00 free, approach and free again. s44_collect.restore checked integration state, gripper, clock and saved OSC fields excluding the control-frequency field by design. No rendering or GPU policy run.|

An initial subset lacked prismatic. A first simulator attempt selected the installed LIBERO package and failed on its asset path. The full test subset includes the OFT overlay and prioritizes config_base. The final run passed. A missing optional LIBERO datasets directory warning remains. The project uses its own RLDS tree. No claim about macOS, MPS, fresh installs, training convergence replay or independent simulator rollouts follows from these tests.

A separate synthetic increment restored a new Stage 4-6-D fixture byte for byte and reproduced the existing completeness counts. No actual Stage 4-6-D result was added.
