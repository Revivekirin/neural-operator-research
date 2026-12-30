# Temporal structure on frozen RLinf features

All figures here use 400 episode-disjoint validation chunks, 22,400 time-axis token decisions per model. Each pair saw the same raw image, instruction and offset. Train-only bases were fit separately to 2,000 chunks per checkpoint. The GRPO features are diagnostic only. They are never an input to the new heads. The 130-task upstream data are not available as a fully identified split.

At T=1, valid-token entropy averaged 2.8932 nats for SFT and 1.8984 for GRPO. For SFT distribution p and GRPO distribution q, mean KL(p‖q) was 1.2495, KL(q‖p) was 0.6071 and JS was 0.1377 nats. Argmax token agreement was 71.43%. Decoding both argmax sequences gave a mean absolute difference of 0.06934 on normalized values, 0.04532 over six decoded arm coordinates in mixed controller units and 3.31% binary gripper disagreement. These describe checkpoint differences on expert observations. They do not isolate an RL mechanism or explain failures causally.

## Temporal rank

Each chunk is an 8×1792 matrix with seven action axes and 256 entries per axis. Logits are centered within each token vocabulary independently before reshaping. Probabilities use the valid T=1 softmax without centering. The effective rank is exp of the entropy of singular values normalized by their sum. Energy uses squared singular values. Reported measures average over chunks.

| Checkpoint | Space | Mean effective rank | First-mode energy | Rank-4 oracle relative error | Rank-4 train POD error | POD KL |
|---|---|---:|---:|---:|---:|---:|
| SFT | Centered logits | 2.264 | 96.89% | 2.67% | 3.01% | .00175 |
| GRPO | Centered logits | 2.275 | 96.33% | 2.23% | 2.69% | .00317 |
| SFT | Probability | 2.184 | 96.89% | 2.07% | 2.89% | .00922 |
| GRPO | Probability | 2.472 | 95.83% | 3.37% | 4.58% | .02715 |

For each rank 1, 2, 4, 6 and 8, the oracle uses the leading left singular subspace of that held-out matrix. The fixed POD uses leading eigenvectors of the training sum of temporal Gram matrices. Relative error is the pooled Frobenius residual divided by the pooled input norm. For distribution metrics, logit reconstructions pass through softmax. Probability projections can leave the simplex, so they are floored at 10⁻¹² and renormalized after measuring their linear projection error. KL is measured from the original distribution to its reconstruction. Both calculations ignore invalid vocabulary entries.

**Interpretation.** Temporal compression is feasible on these observations. A large static component across time can account for much of this energy. A rank-4 projection receives the true output and only tests representability. Predicting coefficients from hidden states is harder. For example, SFT rank-4 centered-logit POD had .00175 reconstruction KL, while the trained fixed-POD distillation head had .2167 KL. A low projection error gives no guarantee of accurate coefficient prediction or robust control.

[Spectra and checkpoint comparison](../tables/rlinf_operator_spectra.json) · [All reconstructions](../tables/rlinf_operator_reconstruction.csv) · [Analysis script](../scripts/rlinf_operator_structure.py)
