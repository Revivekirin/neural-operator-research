# Data inventory

The earlier experiments/cpu bank under ../libero_operator_analysis contains 155 NPZ episodes, about 9.7 GiB. All refer to simulated rollouts. There are 70 frozen, 20 GRU dynamics, 20 DeepONet dynamics, 20 fixed gain, 10 canonical-prompt, 10 faster replanning and 5 nominal replay runs. The latter 85 revisit evaluation scenes with changed controls or prompts. They remain excluded. The old EGL bank was also excluded. Each selected source file was SHA-256 checked against the prior episode manifest before replay. The [index](../tables/features.csv) records both source and cache hashes.

No usable LIBERO demonstration archive was located in the checked guest workspaces, the two benchmark dataset roots or the accessible user Hub cache. The robosuite handover HDF5 asset and the prior ManiSkill episodes have unrelated labels. The private /home/hoon cache could not be inspected. The upstream [RLDS demonstrations](https://huggingface.co/datasets/openvla/modified_libero_rlds) are a future data source. No dataset download or RLDS ingestion was attempted.

| Frozen split | Episodes | Decision frames | Executed action steps |
|---|---:|---:|---:|
| Train | 10 | 149 | 1,149 |
| Validation | 2 | 27 | 206 |
| Test | 58 | 1,243 | 9,780 |
| Total | 70 | 1,419 | 11,135 |

Training uses Spatial 0 and Object 0 states 1–5. Validation uses state 6. Test uses the prior state-index-0 original and Plus cases, including both successes and failures. A Plus state index can select a different underlying pose. The indexer rejects overlap of original task and state index between splits. These are scene splits with some shared tasks. Keep test features out of fitting, feature normalization and model selection. Training labels are policy predictions and can replicate policy mistakes.

## Cache schema

One file per episode in feature_cache/{train,val,test}. For N decisions, hidden is BF16 [N,8,7,4096]. Each [8,7,4096] record can be viewed as [56,4096] or [8,28672]. Preserve token order. The old [8,4096] pooled data lost the seven-token structure. It served as a consistency check. The new recording also includes the following.

- normalized, chunk and planned have size [N,8,7] and contain head output, suite-decoded action and simulator-ready command respectively. The old saved arrays and all three regenerated stages matched exactly.
- boundary is the zero-based controlled step. Read RGB and proprioception from row 10 + boundary, after settling and before applying the new chunk. All eight predicted actions exist even if success truncates execution. valid marks executed positions. Use all predictions for head distillation and mask missing transitions when scoring execution.
- proprio is the eight raw OFT observation coordinates before normalization. history [N,8,30] contains q7, dq7, TCP3, fingers2, preceding command7 and XYZW quaternion4. The first history includes idle transitions. The original head only requires hidden. Extra robot inputs change the hypothesis.
- meta retains exact prompt, task and state IDs, suite, category, normalization key, seed context from the protocol and outcome. Source RGB, simulator state, object poses and contacts remain in the indexed NPZ. Keep outcome and simulator-only fields out of the model.

The 654,512,362-byte cache is local and excluded from git. The manifest and index accompany it. A copy of the source code alone requires access to the prior bank and runtime for reconstruction.
