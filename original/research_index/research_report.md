# From predicted action chunks to executed motion

**The clearest result is a separation between action prediction and policy success.** With the same step branch, QR improved the recorded normalized validation MAE from 0.02822 to 0.02302. The two policies solved exactly the same 23 of 40 confirmation scenes. For physical prediction a local linear baseline beat the causal rank-four network on the held source, while their order reversed under a frequency shift. These findings concern different mappings and different units.

Read the [taxonomy](research_taxonomy.md), [mathematical definitions](mathematical_mappings.md), [network diagrams and equations](architecture_equations.md) and [diagnostic audit](implementation_discrepancies.md) as technical chapters of this report. Paths in the text begin at the project root. Each table below identifies its underlying records.

## Observation and sampling units

|Release|Source units|Windows or branches|Purpose|
|---|---:|---:|---|
|Frozen OFT train / val / test|10 / 2 / 58 trajectories|149 / 27 / 1,243|Teacher replay and input auditing|
|Early / early validation|100 / 40 demos|2,266 / 872|Early slot MLP|
|train10k / train_nonoverlap|464 / 1,357 demos|9,994 / 28,012|Subset and principal training set|
|train30k / train100k|same 1,357 demos|30,000 / 100,000|Extra shifted windows|
|validation / expert_test|168 / 168 demos|3,480 / 3,426|Selection and separate held release|
|Execution v1|4 source tasks, 24 phase snapshots|432 + 48 probes|Forward prediction and causality|
|Execution v2|62 resets, 372 snapshots|8,928|Expanded physical conditions|
|4-6-B working cache|60 v2 sources + 4 v1|4,992|Active, including 2,768 train and 640 validation|

Sources are tables/features.csv, diagnostics/head_replay.json, tables/s1b_releases.csv, tables/expert_episodes.csv, manifests/execution_operator*.json and diagnostics/stage46b/rows.json. The frozen run index contains 32 Original and 38 Plus episodes. Its recorded head replay max error was zero. This verifies cached-head parity on sampled inputs. It supplies no policy improvement estimate.

The expert source is openvla/modified_libero_rlds v1.0.0, upstream train, 96 shards. The pipeline assigns hashes of states, joints and actions within task to disjoint release IDs. The three principal releases together have 1,693 unique keys. Task correlation remains. See manifests/expert_dataset_manifest.json and scripts/expert_io.py lines 77–94. At 20 Hz, start every eight steps, repeat right boundary and mask padding. Dense windows start off that grid and are fully valid. Expert arm target equals clip(2(a−q01)/(q99−q01+10⁻⁸)−1,−1,1). Gripper target equals 1−clip(a,0,1). The base cache has 273,465 valid steps, 5,879 masked positions and 26,845 clipped arm values (tables/expert_dataset_summary.csv). Across shifted releases count unique steps separately from their repeated loss contributions.

## Training and selection

|Protocol|Recorded configurations|Target and budget|
|---|---:|---|
|DISTILL|51|OFT output on expert inputs, 20 epochs|
|EXPERT|302|Expert targets including early and readout controls|
|DISTILL_EXPERT|51|Distillation best checkpoint followed by ten expert epochs|
|SUPERVISED_DYNAMICS|94|87 neural fits and seven analytical ridge fits|
|OTHER|2|Zero and velocity, no fitting|
|PHYSICS_RESIDUAL|0|No completed loss of this kind identified|

See training_protocol_registry.csv and the individual sources it links. Original A/B/C training suffixes correspond to the first three protocols above. A nominal Protocol C rollout may use any of them. The C-stage row counts only the second optimizer phase. Add its linked parent to obtain the full cost.

For residual e and validity m the common loss is Σ mᵢ|eᵢⱼ|/(7Σmᵢ), summed over batch, time and channel. AdamW with 256 windows takes 110 updates per main epoch. Rate at epoch t is η₀[.55+.45 cos(π(t−1)/(E−1))], with η₀=.0015 or .00045 for fine-tuning. Best validation MAE includes epoch zero. The initial early MLP instead trains on 17,797 valid steps, 350 updates and keeps the last epoch. See scripts/b_train.py lines 23–65, s2_train.py lines 64–159, s41_train.py lines 49–108, s42_train.py lines 52–110 and s43_train.py lines 35–117.

Stage 4-0 replaces absolute errors by squares for MSE or averages coefficient residual squares on oracle/ridge targets. It keeps final weights. Coordinate controls run three epochs with AdamW or SGD momentum .9. Inherited/restarted controls share eight earlier warm-up steps per seed. Stage 4-1 reg adds .01 mean((TᵀT−I)²), warp adds .001 mean(tanh² z) in 4-2. In 4-3 held masks slots 1,3,5 zero-based. Coarse averages adjacent XYZ residuals before taking absolute values and requires both valid. Evaluation also measures full validation labels.

Stage 4-5 standardizes x with training SD floor .02, divides u by SD floored .1 except age and period, and divides each output block by its training RMS. Neural training minimizes mean squared normalized error over samples, times and 23 channels with full-batch AdamW .003 for 120 steps and gradient norm clip 1. Select minimum free-rollout validation MSE at step 1 or each fifth step. One-step training consumes previous truth. AR backpropagates through predictions. Classical increments fit previous truth, with free and teacher scores kept separate. See scripts/s45_fit.py lines 13–89 and s45_classic.py lines 7–88.

## Results by estimand

|Expert validation MAE, three seeds|Standard|QR|POD|Direct|
|---|---:|---:|---:|---:|
|Step|.028224|.023022|.023000|.022720|
|Token|.030980|.023600|.023536|.023088|

Source [encoder × decoder](../tables/stage4_encoder_decoder.csv), mode B. The direct head is competitive. The earlier slotwise step baseline attained .021330 in one seed, against .019173 for frozen OFT ([2b summary](../tables/stage2b_summary.csv), [reference](../experiments/s2/reference.json)). Different branch definitions and seed counts limit comparisons.

The reset intervention reduced validation RMSE from .06150 to .05442 with an initially equivalent orthogonal readout ([bottleneck](../tables/stage4_bottleneck.csv), reset_fixed and reset_orth). For step_conditioned_4_42_B on 3,331 complete windows the actual RMSE was .03928, the predicted-frame projection .02030 and target-assisted search .01034 ([oracle](../tables/stage4_adaptive_oracle.csv)). The last two consume labels. Neither is an executable policy score.

Rank-four fixed integration attained 1.232 mm XYZ command RMSE from coarse supervision versus 1.253 mm for natural cubic reconstruction ([transfer means](../diagnostics/stage4_integrated/transfer_means.csv)). A discrete lift reproduced the fixed output. At rank four adaptive nominal execution recorded 20/20 at 20 Hz stride eight, 18/20 at 20 Hz stride four and 15/20 at 10 Hz stride four ([rollouts](../tables/stage4_integrated_rollouts.csv)). These changes mix replanning and controller effects.

|Forward mean trajectory TCP RMSE, mm|Function|Frequency|State|Combined|
|---|---:|---:|---:|---:|
|Local linear|1.557|4.155|3.160|3.854|
|Causal k=4|2.123|4.051|4.480|5.180|

Source [seed summary](../tables/stage45_seed_summary.csv), ntrain 96, pred, all. Each response contributes √meanₜ||ΔTCPₜ||². Models average these values, with three neural seeds and one deterministic fit. Frequency-only SD across causal seeds is .222 mm, larger than the .104 mm gap. State means involve 48 responses from one source. Teacher-forced rows, simulated command demand and tracking error are separate quantities.

## Closed-loop generalization

Stage 3 repeat gave OFT 18/20, expert step 20/20 and expert GRU 18/20 ([nominal](../tables/stage3_nominal.csv)). In Stage 6 the same nominal panel recurs. The confirmation panel has 20 different base tasks from pilot, two variants per task. Evaluation uses seed 7, environment seed 0, initial index 0, ten settling steps and native commands at 20 Hz ([manifest](../manifests/stage6_evaluation.json)). The 40 reserve scenes are outside these estimates.

|Confirmation contrast at stride 8|Success|Left only / right only|Difference|Conservative 95% bounds|Exact paired p|
|---|---|---|---:|---|---:|
|Step QR vs standard|23 vs 23|0 / 0|0 pp|−10.4 to 10.4 pp|1|
|Token QR vs standard|22 vs 26|0 / 4|−10 pp|−25.7 to 8.5 pp|.125|
|Conditioned vs step QR|26 vs 23|3 / 0|7.5 pp|−12.0 to 22.4 pp|.25|

Source [contrasts](../tables/stage6_contrasts.csv), H1 and H3, and [counts](../tables/stage6_ood.csv). OFT solved 28/38 pilot and 25/40 confirmation. The conditioned extension is secondary to the primary roster. scripts/s6_summary.py lines 12–30 and 67–81 reports paired scene and task bootstrap sensitivity with 10,000 draws and conservative binomial bounds on discordance and conditional wins. Zero discordances cause degenerate empirical bootstrap intervals. The conservative intervals retain uncertainty under independent scene assumptions. Task clustering and multiplicity constrain interpretation. Incomplete 6-C results are excluded.

See [claims](research_claims.csv), [limitations](research_limitations.md) and [priorities](next_experiment_priorities.md) for evidence grades and the missing controls.
