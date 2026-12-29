# Stage 3 · Protocol C nominal closed-loop evaluation

**Gate passed on this panel.** Original OFT solved 18/20. We require a trainable baseline retaining all original successes and a completed DeepONet evaluation. Qualifying baselines include gru_C_42, coord_C_42, step_C_42, coord_B_42, step_B_42, gru_A_42, coord_A_42, step_A_42. DeepONet rank 4 C solved 19/20 and retained 18/18. No OOD run was launched. The small fixed panel and single checkpoint seed do not establish superiority.

## Repeatability

Compared with the prior Stage 3 run, 260/260 outcomes, 260/260 executed command sequences, 260/260 TCP pose sequences and 260/260 matched prediction tensors were identical. This repeats the same seeds. Timing is measured independently. See the [paired comparison](../experiments/s3_repeat/comparison.csv).

## Matched results

Protocol C denotes the 20 pre-existing [nominal episodes](../tables/C_nominal.csv). Training A uses distillation, B uses expert labels, C fine-tunes distilled weights on expert labels. All replacements use seed 42 and frozen Stage 2-B validation choices. Per-step MLP was the best additional validation baseline. Neither the source-trained backbone nor the nominal tasks are novel.

Counts by suite are out of five. Retained is out of 18 original successes. Gained is out of 2 original failures. Times are median / p95 milliseconds over all replans including cold calls.

| Model | Total /20 | Spatial | Object | Goal | Long | Retained | Gained | Head ms | Query ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 18 | 5 | 4 | 4 | 5 | 18 | 0 | 0.296 / 0.526 | 82.577 / 127.901 |
| gru_C_42 | 20 | 5 | 5 | 5 | 5 | 18 | 2 | 0.097 / 0.100 | 81.173 / 118.571 |
| coord_C_42 | 19 | 5 | 5 | 4 | 5 | 18 | 1 | 0.113 / 0.116 | 78.824 / 110.314 |
| deep4_C_42 | 19 | 5 | 5 | 4 | 5 | 18 | 1 | 0.119 / 0.123 | 81.440 / 116.349 |
| step_C_42 | 19 | 5 | 5 | 4 | 5 | 18 | 1 | 0.062 / 0.065 | 81.892 / 114.725 |
| gru_B_42 | 18 | 5 | 5 | 3 | 5 | 17 | 1 | 0.098 / 0.101 | 81.088 / 106.077 |
| coord_B_42 | 18 | 5 | 4 | 4 | 5 | 18 | 0 | 0.113 / 0.117 | 79.556 / 103.929 |
| deep4_B_42 | 19 | 5 | 5 | 4 | 5 | 18 | 1 | 0.119 / 0.123 | 81.608 / 110.886 |
| step_B_42 | 20 | 5 | 5 | 5 | 5 | 18 | 2 | 0.062 / 0.064 | 80.992 / 103.197 |
| gru_A_42 | 18 | 5 | 4 | 4 | 5 | 18 | 0 | 0.098 / 0.101 | 79.506 / 109.773 |
| coord_A_42 | 18 | 5 | 4 | 4 | 5 | 18 | 0 | 0.113 / 0.116 | 81.255 / 106.697 |
| deep4_A_42 | 19 | 5 | 5 | 4 | 5 | 18 | 1 | 0.119 / 0.123 | 81.407 / 109.861 |
| step_A_42 | 20 | 5 | 5 | 5 | 5 | 18 | 2 | 0.062 / 0.065 | 82.395 / 109.326 |

## Direct execution and verification

The Stage 2-B four-suite frozen OFT backbone uses agent and wrist RGB, instruction and proprioception. At t = 0, 8, 16, … the [adapter](../adapters/s3_direct.py) receives BF16 [1,56,4096]. Only the selected head executes inside the query. The current evaluator installs a pre-hook that raises if the original L1 network runs during a replacement rollout. It removes the hook before offline comparisons. It returns [1,8,7] normalized actions. Official OFT suite-specific Q01/Q99 unnormalization and gripper conversion produce simulator commands. Execution stops on success or the official horizon. A fresh observation supplies the next chunk. The saved full token tensors are held in GPU memory until episode end. Only after closing the environment do all 13 heads predict on those same tensors. Shadow predictions cannot influence control.

Seed 7, base LIBERO tasks 0–4 per suite, state 0, 256-pixel cameras, 224 preprocessing, ten idle steps, 20 Hz simulation and eight open-loop commands match the previous bank. Intermediate RGB rendering is skipped on observations never consumed by the policy. FULL_RGB=1 restores every frame on a fresh run. Every original command matched the archived full-render bank exactly. Every model matched initial and settled state, instruction and all first-query predictions. Across 5,117 replans and 260 episodes, maximum absolute command error under independent decoding was 0. No output scaling, correction or action selection was used.

Head time uses CUDA events enclosing the selected decoder. Query time uses a synchronized wall clock from observation preparation through backbone, head, token capture, official decode and command formatting. Simulation, rendering and shadow evaluation are excluded. Concurrent workers share four H200s. These values describe this workload and include scheduling contention.

## Failure diagnosis

Phase labels use task predicates and simulator grasp contacts. A contact test can miss handle interactions. It does not identify the causal instant. Cosines compare decoded translation and rotation against the original head on the same replacement states, excluding zero vectors. Flip is disagreement on the gripper command. The two MAEs compare the same pair on original versus own rollouts over full predicted chunks. Their difference reflects different visited states and episode lengths. TCP separation uses common clock steps.

| Model | Scene | Phase | Original succeeded | XYZ cosine | Rotation cosine | Flip % | Ref MAE | Own MAE | Max TCP gap cm |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| original | libero_goal 3 | no detected grasp | False | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original | libero_object 3 | non-target grasp | False | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| coord_C_42 | libero_goal 3 | target grasp detected at timeout | False | 0.9821 | 0.9394 | 9.5395 | 0.0481 | 0.0344 | 27.9043 |
| deep4_C_42 | libero_goal 3 | target grasp detected at timeout | False | 0.9889 | 0.9428 | 1.9737 | 0.0329 | 0.0315 | 3.7877 |
| step_C_42 | libero_goal 3 | no detected grasp | False | 0.9961 | 0.9831 | 0.0000 | 0.0105 | 0.0113 | 2.6871 |
| gru_B_42 | libero_goal 0 | articulation unresolved | True | 0.9983 | 0.9325 | 0.0000 | 0.0135 | 0.0177 | 14.8530 |
| gru_B_42 | libero_goal 3 | no detected grasp | False | 0.9961 | 0.9377 | 0.9868 | 0.0238 | 0.0206 | 21.5339 |
| coord_B_42 | libero_goal 3 | no detected grasp | False | 0.9700 | 0.9438 | 15.7895 | 0.0496 | 0.0457 | 3.8042 |
| coord_B_42 | libero_object 3 | no detected grasp | False | 0.9825 | 0.9241 | 19.2857 | 0.0396 | 0.0533 | 32.5560 |
| deep4_B_42 | libero_goal 3 | released before completion | False | 0.9842 | 0.9446 | 1.9737 | 0.0336 | 0.0310 | 7.3644 |
| gru_A_42 | libero_goal 3 | no detected grasp | False | 0.9957 | 0.9712 | 2.6316 | 0.0227 | 0.0222 | 5.9044 |
| gru_A_42 | libero_object 3 | no detected grasp | False | 0.9963 | 0.9564 | 1.7857 | 0.0229 | 0.0268 | 31.6693 |
| coord_A_42 | libero_goal 3 | no detected grasp | False | 0.9699 | 0.9287 | 15.7895 | 0.0500 | 0.0451 | 3.8569 |
| coord_A_42 | libero_object 3 | no detected grasp | False | 0.8866 | 0.9622 | 2.1429 | 0.0395 | 0.0278 | 34.1098 |
| deep4_A_42 | libero_goal 3 | released before completion | False | 0.9851 | 0.9551 | 1.6447 | 0.0321 | 0.0304 | 2.5017 |

Failures clustered in 3 scenes. The table compares the same head pair on two state distributions. A small mean error can coexist with different contact timing. A grasp signal at timeout does not imply continuous possession. The phase labels and command agreement alone cannot establish the cause.

DeepONet C failed on libero_goal task 3 (target grasp detected at timeout). Original success was False. Translation cosine was 0.9889 with 1.97% gripper disagreement, 33 gripper transitions and 3.79 cm maximum TCP separation. Matched MAE was 0.03291 on original states and 0.03152 on its own states.


### Goal 3 bowl grasp timing

State 0 is the settled observation. The intervals below include both endpoints and count steps at 20 Hz. A positive simulator contact test can be transient. The goal requires the bowl inside the top drawer.

| Model | Bowl grasp detected at states | Final state | Goal achieved |
|---|---|---:|---|
| original | none | 300 | False |
| gru_C_42 | 194-263, 266-268 | 271 | True |
| coord_C_42 | 289-300 | 300 | False |
| deep4_C_42 | 294, 299-300 | 300 | False |
| step_C_42 | none | 300 | False |

### Feature compression

On the 409 original queries, archived hidden-state replay reproduced every replacement's online matched predictions with maximum absolute difference 0. As a feature compression diagnostic, we found the nearest query from another scene by Euclidean distance in flattened raw features or projected features. Mean absolute differences between neighbors' frozen normalized predictions were 0.1395 raw and 0.1246–0.1276 after encoding. The projection preserves some action-related neighborhood structure. This descriptive check cannot rule out lost contact details, isolate compression from learning, or attribute a failure to a decoder family.

![Matched trajectories](../figures/stage3_goal3.png)

## Artifacts and reproduction

[Summary](../tables/stage3_nominal.csv) · [Episodes](../tables/stage3_episodes.csv) · [Gripper events](../tables/stage3_gripper_events.csv) · [Failures](../tables/stage3_failures.csv) · [Compression](../tables/stage3_compression.csv) · [Checkpoint SHA-256](../tables/stage2b_checkpoints.csv)

The trace column points to NPZ files. Read with numpy.load. TCP positions in meters, xyzw quaternions, finger qpos, grasp and goal arrays include the settled initial state and every transition. sent contains the executed commands. boundary gives zero-based replan indices. decoded and planned are full unnormalized and gripper-converted plans. normalized contains the executing output. matched has axes [heads, queries, 8, 7] with names in heads. head_ms and query_ms are recorded per query. Gripper events are command transitions from the initial open state. meta contains task, objects, predicates, timing and outcome.

The Stage 2-B runtime, base LIBERO assets and checkpoints are required. The launcher uses file locks and skips completed traces. Choose an unused S3_RUN name to force fresh inference. The current run is stored in experiments/s3_repeat. New summaries replace the shared tables, report and figure.

    S3_RUN=s3_fresh WORKERS=16 bash scripts/s3_run.sh

For report-only reproduction with existing traces and compression table

    export S3_RUN=s3_repeat
    python scripts/s3_summary.py
    python scripts/s3_report.py
    sha256sum -c --quiet experiments/s3_repeat/traces.sha256
