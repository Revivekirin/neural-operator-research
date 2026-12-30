# RLinf operator training · First release

## What was actually trained

Seventeen heads consumed fresh action-position features from the SFT parent. The two native policies run as controls. The first six trained heads were continuous Direct and Adaptive, token Direct and Adaptive with SFT distillation, and token Direct and Adaptive with expert cross-entropy. After these and both native controls completed their first simulator episode with matched reset hashes, the [deployment gate](../scripts/rlinf_operator_gate.py) permitted the remaining variants. The latent operator also ran closed loop. The eight other extensions are offline controls.

All runs used seed 42, permutation seed 880, 2,000 complete train chunks, 400 validation chunks, 16 epochs, batch 64 with the last partial batch retained, 512 AdamW updates, learning rate .001, weight decay .001 and gradient norm cap 1. No checkpoint selection used simulator outcomes. The final epoch was retained even if a score was poor. Each head saw 32,000 presentations. Training uses cached features, so the backbone was never updated. All operator parameters are newly initialized. The historical SFT policy provides the frozen representation and the original LM head is retained only for the latent variant. There is no claim that all fitted heads reproduce SFT predictions at initialization.

| Path | Training objective | Readout and controls |
|---|---|---|
| A continuous | Mean L1 on normalized expert actions | Existing compact step encoder, Direct or rank-4 POD, QR and conditioned Adaptive. The 8×7 outputs pass through the original RLinf statistics and simulator gripper convention. There is no extra pre-decoder clamp |
| B categorical | Separate T=1 SFT distribution cross-entropy (kd) and expert token cross-entropy (ce) | Each of Direct, fixed POD, standard DeepONet, QR and Adaptive predicts temporal factors for 7×16 features, followed by a shared affine map to 256 valid scores per position. The bias is a time-independent intercept. Normalize each categorical distribution separately |
| C latent | Expert token cross-entropy | Adaptive predicts 16 residual coefficients per axis and step. The frozen top 16 right singular vectors of the vocabulary-centered valid LM weights lift them to the 4096-D final states. Zero output initialization recovers native hidden states. Training evaluates the algebraically factored frozen valid-token projection in FP32. Deployment passes the modified states through the actual BF16 LM head and takes the valid slice. It never feeds sampled labels into later positions |

POD bases use training targets only. They use continuous commands for A, vocabulary-centered SFT logits for kd, and centered expert one-hot vectors for ce. Adaptive applies a bounded condition-dependent deformation of the initial basis. Standard learns a time trunk. QR orthogonalizes the learned trunk. The shared encoder consumes the 56 prediction positions from one native call. Direct uses the identity time grid. Categorical Direct has 290,352 parameters compared to 234,108 for Adaptive. A second conventional Direct MLP with a width-57 bottleneck has 234,089 parameters and was trained under both label sources as a capacity control. These two budget controls are offline only. The main continuous comparison differs by 2,064 trainable values.

## Validation

| Model | Trainable | Normalized MAE | Expert token accuracy | KL from SFT |
|---|---:|---:|---:|---:|
| Continuous Direct | 177,640 | .12975 | — | — |
| Continuous Adaptive | 175,576 | .12903 | — | — |
| Continuous QR | 175,280 | .12808 | — | — |
| KD Direct | 290,352 | .14311 | 35.06% | .1876 |
| KD Adaptive | 234,108 | .14750 | 35.06% | .2092 |
| KD budget Direct | 234,089 | .1552 | 34.90% | .2897 |
| CE Direct | 290,352 | .1578 | 34.62% | .4394 |
| CE Adaptive | 234,108 | .1702 | 34.65% | .4819 |
| CE budget Direct | 234,089 | .1840 | 34.48% | .5740 |
| Latent Adaptive | 229,756 | .1304 | 35.67% | .1446 |

[Complete 17-model table](../tables/rlinf_operator_training.csv). MAE includes the continuous gripper before thresholding. Six-axis arm MAE and binary agreement are separate columns. Reconstruction, token agreement and success measure different properties. Continuous Adaptive's full MAE advantage over Direct is small and reverses on the six arm coordinates alone. KD Adaptive has lower teacher KL than the bottleneck Direct but higher KL than the wider Direct. These controls do not support broad architecture superiority.

The original training log's first four categorical validation MAEs used reversed bin order. This affected that diagnostic only. The trainer was fixed. A separate validation pass reloaded all weights, recomputed every MAE with the native inverse, verified expert round trips within one half-bin and replaced the checkpoint metrics with identical weight tensors. The deployed decoder always used the native order. Use the final CSV and serialized metrics over the early log. The latent table uses BF16 projection on validation, while its training history records the factored FP32 objective.

Each checkpoint contains the exact head state, parent revision, history and final measurements. Teacher logits serve as labels only under KD. Every evaluation reads the current simulator observation. No teacher logits, expert targets, or stored actions are available to the deployed replacement.

[Heads](../models/rlinf_operator/heads.py) · [Training](../scripts/rlinf_operator_train.py) · [Independent validation](../scripts/rlinf_operator_validate.py) · [Trained models](../experiments/rlinf_operator/trained/) · [Reproduction](rlinf_operator_reproduction.md)

## Measured efficiency

Extracting 2,400 observations per parent in 200 batches of 12 took 73.24 s for SFT and 73.13 s for GRPO. Both shared one H200. The timer includes forward processing, host transfer and tensor writes after model initialization and the inference smoke checks. Peak allocated GPU memory was about 16,864 MiB per process. The [efficiency CSV](../tables/rlinf_operator_efficiency.csv) lists fitted head parameters, total resident parameters including the bypassed decoder, active policy parameters, training memory and throughput. The SFT and GRPO policies each loaded 7,541,237,184 parameters without the GRPO critic. Head fitting used a separate process with cached features and no loaded backbone. Throughput includes epoch validation. The extension runs overlapped simulation, so training speeds are descriptive.

After rollout completion, one isolated H200 worker ran three warmups and ten timed inferences per configuration using the same training observation. Order was randomized within each parent. A forward hook confirmed one transformer call per query. The mask audit inspected the live 440×440 attention mask and its causal upper triangle. Reapplying the native projection to the 56 captured states reproduced all stored vocabulary scores exactly for the singleton from each parent. Both native tokenizers matched the independent inverse across all 256 valid IDs.

| Configuration | Median head ms | Median full query ms |
|---|---:|---:|
| SFT | .128 | 28.22 |
| GRPO | .128 | 28.30 |
| Continuous Direct | .304 | 27.93 |
| Continuous Adaptive | .649 | 28.25 |
| KD Direct | .346 | 28.14 |
| KD Adaptive | .682 | 28.43 |
| CE Direct | .350 | 28.19 |
| CE Adaptive | .695 | 28.51 |
| Latent Adaptive | .783 | 28.53 |

Head time uses CUDA events at the 56-position tensor. Native head timing measures just the LM projection there. The native end-to-end path projects the full prompt and returns policy bookkeeping as well. Full synchronized query times cover processing the image and text through the decoded simulator command, excluding simulator work. Categorical operators add some latency here. The largest measured full-query median among all 19 configurations was 28.73 ms. The modest differences on one observation do not establish a deployment speedup. The live simulation records contain 5,762 nominal and 1,522 PLUS policy calls, with much higher concurrency.
