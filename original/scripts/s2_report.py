import csv, statistics, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parents[1]


def rows(k):
    with (R / "tables" / f"stage2b_{k}.csv").open() as f:
        return list(csv.DictReader(f))


def avg(rs, k):
    return statistics.mean(float(r[k]) for r in rs)


train = rows("training")
summary = rows("summary")
oracle = rows("oracle")
live = rows("rollouts")
names = ["step", "chunk", "gru", "matched", "coord", "pod", "deep2", "deep4", "deep8"]
labels = [
    "Per-step MLP",
    "Chunk MLP",
    "GRU direct",
    "Matched direct",
    "Coordinate MLP",
    "Fixed POD 4",
    "DeepONet 2",
    "DeepONet 4",
    "DeepONet 8",
]
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for name, label in zip(names, labels):
    rr = [r for r in train if r["mode"] == "B" and r["name"] == name]
    vals = np.array(
        [[float(r["mae"]) for r in rr if int(r["epoch"]) == e] for e in range(1, 21)]
    )
    axes[0].plot(range(1, 21), vals.mean(1), label=label)
axes[0].set(
    xlabel="Epoch",
    ylabel="Masked validation MAE",
    title="Expert supervision",
    xticks=[1, 5, 10, 15, 20],
)
axes[0].legend(fontsize=8, ncol=2)
axes[0].axhline(0.0191732, color="gray", linestyle=":")
lines = []
for rank in [2, 4, 8]:
    z = [r for r in oracle if "_B_" in r["key"] and int(r["rank"]) == rank]
    a, b = [[r for r in z if r["basis"] == kind] for kind in ["learned", "pod"]]
    lines.append(
        [
            avg(a, "actual_rmse"),
            avg(a, "rmse"),
            avg(b, "rmse"),
            avg(a, "effective_rank"),
            avg(a, "condition"),
        ]
    )
for j, label in enumerate(["Prediction", "Learned basis oracle", "POD oracle"]):
    axes[1].bar(
        np.arange(3) + (j - 1) * 0.23, np.array(lines)[:, j], width=0.23, label=label
    )
axes[1].set(
    title="DeepONet under expert supervision",
    ylabel="Masked validation RMSE",
    xlabel="Nominal rank",
    xticks=[0, 1, 2],
    xticklabels=["2", "4", "8"],
)
axes[1].legend(fontsize=9)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(R / "figures/stage2b.png", dpi=170)
out = []
emit = out.append


def fmt(n, m, t):
    r = next(
        r for r in summary if r["name"] == n and r["mode"] == m and r["target"] == t
    )
    return f"{float(r['mean']):.5f}" + (f" ± {float(r['sd']):.5f}" if r["sd"] else "")


emit("""# Stage 2-B · Frozen OpenVLA-OFT action-head replacement

The lowest expert validation MAE among new heads came from per-step C (one seed). Within the common GRU encoder group, fixed POD 4 led under both B and C. The original frozen head retained the lowest error overall. Increasing nominal DeepONet rank from 4 to 8 barely changed prediction error across three seeds.

All 63 fits used 28,012 non-overlapping chunks from 1,357 episodes across 40 tasks. Selection used 3,480 validation chunks from 168 disjoint episodes. The backbone had source LIBERO exposure. These are head-level holdouts. No expert test, independent test cache or LIBERO-Plus samples entered training, selection or this analysis.

The original OFT MLPResNet has 151,117,831 frozen head parameters and zero trainable parameters. It reshapes seven vectors into 28,672 inputs per step and uses width 4,096 with two residual blocks. Replaying every validation observation from cached tokens gave zero maximum absolute difference. Its expert MAE was **0.019173**.

Mean ± sample SD across seeds 42, 43, 44 where available. Single values use seed 42. A distills OFT actions, B learns expert actions, C starts from the same seed's best A weights and learns expert actions. A selects by OFT validation MAE. B and C select by expert validation MAE. All errors below use normalized actions.

| Head | Encoder | Decoder | Total | A to OFT | A to expert | B to expert | C to expert |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for n, l in zip(names, labels):
    r = next(r for r in train if r["name"] == n)
    emit(
        f"| {l} | {r['encoder']} | {r['decoder']} | {r['total']} | "
        + " | ".join(
            fmt(n, m, t)
            for m, t in [
                ("A", "oft"),
                ("A", "expert"),
                ("B", "expert"),
                ("C", "expert"),
            ]
        )
        + " |"
    )
emit("""
![Validation curves and reconstruction errors](../figures/stage2b.png)

The dotted line shows frozen OFT. The B curves average the available seeds at each epoch. For step_C_42, translation MAE was 0.02084, rotation MAE 0.02454 and gripper MAE 0.01153. Frozen OFT scored 0.02015, 0.02086 and 0.01120 respectively. Rotation accounts for most of the remaining gap. The original scored lower on all four suites.

## Controlled comparisons

Frozen moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10 at 638918f3d1c2e43a39a8a20772bdb8b91835e4b7 supplies BF16 action-token features. All learned heads accept 8 × 7 × 4096. Each uses shared token LayerNorm, a 4096 → 32 projection and SiLU. Concatenating seven ordered slots gives 224 → 128, LayerNorm and SiLU per step. CUDA autocast uses BF16 for the projection block. Subsequent modules use FP32.

Per-step uses a local 128 → 128 → 7 MLP. Chunk uses a flattened 1024 → 128 encoder and 56 direct outputs. These comparisons change context. All other heads share a GRU architecture with 128 hidden units and final state z. Initial encoder weights match within seed for A and B. Each fit updates its own encoder. Decoder effects include encoder adaptation. OFT comparisons also change compression, capacity and training history.

GRU direct outputs 56 values linearly. Matched direct uses 128 → 26 → 56 with SiLU, close to DeepONet 4 in decoder parameters. Coordinate MLP evaluates [z, τ] → 128 → 128 → 7. For relative time t = 0, 0.05, …, 0.35 seconds, τ = 2t/0.35 − 1. DeepONet evaluates Y = T C, with a tanh trunk 1 → 32 → 32 → K and branch 128 → 7K. All axes share the temporal basis. Fixed POD uses four uncentered temporal eigenvectors from complete training chunks pooled across axes for the corresponding teacher. C retains A's fixed POD basis. Terminal samples participate in all masked losses.

## Approximation on expert validation under B

| K | Actual RMSE | Learned oracle | POD oracle | Effective rank | Condition |
|---:|---:|---:|---:|---:|---:|""")
for rank, line in zip([2, 4, 8], lines):
    emit(f"| {rank} | " + " | ".join(f"{a:.6g}" for a in line) + " |")
emit("""
For each valid prefix, solve least squares in float64 with the pseudoinverse of the corresponding rows of T. The POD comparator uses the same number of training-derived modes. These optimistic L2 fits have access to targets. MAE for these fits is descriptive. Effective rank is exp(entropy) of normalized singular values. Condition numbers use the full eight-step matrix. An ill-conditioned eight-column matrix can interpolate using large coefficients. Low oracle error alone does not establish that the branch learns usable coefficients. No orthogonal decomposition is assumed for nonlinear decoders or MAE.

[Oracle diagnostics by axis](../tables/stage2b_oracle.csv) · [Both validation targets](../tables/stage2b_prediction.csv) · [Expert by suite](../tables/stage2b_suite_expert.csv) · [Epoch logs](../tables/stage2b_training.csv)

Under B, nominal rank 8 has effective rank near 2.26. Its average condition number exceeds 400,000. Although the learned basis admits near-exact interpolation on the eight grid points, the branch predictions remain near rank 4 performance. The capacity control matters too. The 4,864-parameter rank 4 decoder outperforms the 4,866-parameter direct bottleneck at seed 42, while the 7,224-parameter direct decoder performs better. A single comparison cannot isolate a general benefit of the operator.

## Live integration

The official base evaluator ran task 0, state index 7, seed 7 on both suites. Spatial places a black bowl on a plate. Object places alphabet soup in a basket. Each cell gives predicate outcome and steps after ten idle steps. Checks cover initial and settled states against the original, command decoding, query count, predicate termination and horizon. Smoke outcomes never select weights.

| Checkpoint | Spatial | Object |
|---|---|---|""")
for key in sorted({r["key"] for r in live}):
    rr = [
        next(r for r in live if r["key"] == key and r["suite"] == suite)
        for suite in ["libero_spatial", "libero_object"]
    ]
    emit(
        "| "
        + key
        + " | "
        + " | ".join(
            ("success" if r["success"] == "True" else "timeout") + " " + r["steps"]
            for r in rr
        )
        + " |"
    )
emit(f"""
Maximum command discrepancy was {max(float(r["max_command_error"]) for r in live):.3g}. [Rollout records](../tables/stage2b_rollouts.csv) and experiments/s2/live_*.npz preserve outcomes, normalized plans and sent commands. Each scene ran once per listed head. These counts cannot estimate benchmark success rates.

## Training and handoff

A and B train for 20 epochs each (2,200 updates, 560,240 chunks, 4,386,620 valid steps). C adds 10 epochs (1,100 updates, 280,120 chunks, 2,193,310 steps) with fresh optimizer state. Add the A parent's selected epoch × 110 updates for total lineage. Epoch zero participates in selection. Each epoch shuffles with a seeded generator. AdamW uses default betas and weight decay 0.01, batch 256, global norm clip 1 and epoch cosine decay from 0.0015 (C 0.00045) to 10%. Elapsed fit time summed over workers was {sum(float(r["seconds"]) for r in train if r["epoch"] == "0"):.1f} seconds including validation and writes, excluding data loading. Workers shared H200s with other processes.

Loss is sum of absolute errors divided by seven times valid steps. Epoch logs record online training MAE, validation MAE, per-slot and per-axis errors, translation (0–2), rotation (3–5), gripper (6), gripper threshold disagreement at 0.5, final minibatch pre-clip gradient norm and parameter displacement. Epoch zero uses zero norm placeholders and empty train loss. The simulator applies suite Q01/Q99 decoding and −sign(2g−1) for gripper. Axis order is x, y, z, rx, ry, rz, g.

All 63 best weights passed validation replay. [Exact paths, parent IDs and hashes](../tables/stage2b_checkpoints.csv) list every integration candidate. Only rows in the live table have simulator evidence. Load models.s2.restore(path) on CUDA and pass the returned module as action_head in the official evaluator. predict_action accepts [B,56,4096] BF16 and returns [B,8,7] normalized. Keep parameters in FP32. Original uses Policy().head. Each checkpoints/stage2b/KEY contains epoch0, epoch1, midpoint, final and best .pt files with model weights only. Fixed predictions, masks, labels and applicable coefficients and bases for 96 validation indices are in diagnostics/training_snapshots/KEY_EE.pt. The CSV records basis spectra. Store an external backup before losing this overlay.

## Reproduction

Run in action_operator_research with the Stage 1-B environment and caches. Completed fits and live pairs are skipped. Use a fresh output tree to retrain. Interrupted fits restart from seeded initialization. Shared GPU timing and floating-point results may vary.

    bash scripts/s2_run.sh

The launcher starts live checks concurrently. To reevaluate one model or rerun verification after all jobs finish, use

    BENCH=base GPU=0 ./run s2_live.py deep4_B_42
    GPU=0 ./run s2_reference.py
    GPU=0 ./run s2_tests.py
    GPU=0 ./run s2_check.py
    python scripts/s2_report.py

Package a new result tree once with bash scripts/s2_pack.sh. Verify the transferred archive with sha256sum -c stage2b_results.tar.sha256. After unpacking, run sha256sum -c manifests/stage2b/outputs.sha256. This results archive excludes the backbone, environment and feature cache. The Stage 1-B handoff is a separate dependency.
""")
(R / "reports/stage2b_training.md").write_text("\n".join(out))
