from s3_summary import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rows(name):
    return list(csv.DictReader((R / "tables" / f"stage3_{name}.csv").open()))


a = rows("nominal")
f = rows("failures")
ep = rows("episodes")
c = rows("compression")
out = []
add = out.append
assert len(a) == 13 and len(ep) == 260
assert all(Path(r["trace"]).parent == E.relative_to(R) / "episodes" for r in ep)
by_model = {r["model"]: r for r in a}
base = int(by_model["original"]["success"])
competent = [k for k, r in by_model.items()
             if k.startswith(("gru_", "step_", "coord_")) and int(r["retained"]) == base]
deep = by_model["deep4_C_42"]
passed = base > 0 and competent and int(deep["episodes"]) == len(cases)
add(f"""# Stage 3 · Protocol C nominal closed-loop evaluation

**Gate {'passed' if passed else 'failed'} on this panel.** Original OFT solved {base}/20. We require a trainable baseline retaining all original successes and a completed DeepONet evaluation. Qualifying baselines include {', '.join(competent) or 'none'}. DeepONet rank 4 C solved {deep['success']}/20 and retained {deep['retained']}/{base}. No OOD run was launched. The small fixed panel and single checkpoint seed do not establish superiority.
""")
if (E / "comparison.csv").exists():
    with (E / "comparison.csv").open() as fp:
        pairs = list(csv.DictReader(fp))
    assert len(pairs) == len(ep)
    counts = [sum(r[k] == "True" for r in pairs)
              for k in ("same_outcome", "same_commands", "same_tcp", "same_matched")]
    add(f"""## Repeatability

Compared with the prior Stage 3 run, {counts[0]}/260 outcomes, {counts[1]}/260 executed command sequences, {counts[2]}/260 TCP pose sequences and {counts[3]}/260 matched prediction tensors were identical. This repeats the same seeds. Timing is measured independently. See the [paired comparison](../{E.relative_to(R)}/comparison.csv).
""")
add(f"""## Matched results

Protocol C denotes the 20 pre-existing [nominal episodes](../tables/C_nominal.csv). Training A uses distillation, B uses expert labels, C fine-tunes distilled weights on expert labels. All replacements use seed 42 and frozen Stage 2-B validation choices. Per-step MLP was the best additional validation baseline. Neither the source-trained backbone nor the nominal tasks are novel.

Counts by suite are out of five. Retained is out of {base} original successes. Gained is out of {20-base} original failures. Times are median / p95 milliseconds over all replans including cold calls.

| Model | Total /20 | Spatial | Object | Goal | Long | Retained | Gained | Head ms | Query ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
for r in a:
    add(
        "| "
        + " | ".join(
            [
                r[k]
                for k in [
                    "model",
                    "success",
                    "spatial",
                    "object",
                    "goal",
                    "long",
                    "retained",
                    "gained",
                ]
            ]
            + [
                f"{float(r[k + '_p50_ms']):.3f} / {float(r[k + '_p95_ms']):.3f}"
                for k in ["head", "query"]
            ]
        )
        + " |"
    )
add(f"""
## Direct execution and verification

The Stage 2-B four-suite frozen OFT backbone uses agent and wrist RGB, instruction and proprioception. At t = 0, 8, 16, … the [adapter](../adapters/s3_direct.py) receives BF16 [1,56,4096]. Only the selected head executes inside the query. The current evaluator installs a pre-hook that raises if the original L1 network runs during a replacement rollout. It removes the hook before offline comparisons. It returns [1,8,7] normalized actions. Official OFT suite-specific Q01/Q99 unnormalization and gripper conversion produce simulator commands. Execution stops on success or the official horizon. A fresh observation supplies the next chunk. The saved full token tensors are held in GPU memory until episode end. Only after closing the environment do all 13 heads predict on those same tensors. Shadow predictions cannot influence control.

Seed 7, base LIBERO tasks 0–4 per suite, state 0, 256-pixel cameras, 224 preprocessing, ten idle steps, 20 Hz simulation and eight open-loop commands match the previous bank. Intermediate RGB rendering is skipped on observations never consumed by the policy. FULL_RGB=1 restores every frame on a fresh run. Every original command matched the archived full-render bank exactly. Every model matched initial and settled state, instruction and all first-query predictions. Across {sum(int(r['queries']) for r in ep):,} replans and {len(ep)} episodes, maximum absolute command error under independent decoding was {max(float(r['max_decode_error']) for r in ep):.3g}. No output scaling, correction or action selection was used.

Head time uses CUDA events enclosing the selected decoder. Query time uses a synchronized wall clock from observation preparation through backbone, head, token capture, official decode and command formatting. Simulation, rendering and shadow evaluation are excluded. Concurrent workers share four H200s. These values describe this workload and include scheduling contention.

## Failure diagnosis

Phase labels use task predicates and simulator grasp contacts. A contact test can miss handle interactions. It does not identify the causal instant. Cosines compare decoded translation and rotation against the original head on the same replacement states, excluding zero vectors. Flip is disagreement on the gripper command. The two MAEs compare the same pair on original versus own rollouts over full predicted chunks. Their difference reflects different visited states and episode lengths. TCP separation uses common clock steps.

| Model | Scene | Phase | Original succeeded | XYZ cosine | Rotation cosine | Flip % | Ref MAE | Own MAE | Max TCP gap cm |
|---|---|---|---|---:|---:|---:|---:|---:|---:|""")
for r in f:
    add(
        "| "
        + " | ".join(
            [
                r["model"],
                r["suite"] + " " + r["task"],
                r["phase"],
                r["original_success"],
            ]
            + [
                f"{float(r[k]) * scale:.4f}"
                for k, scale in [
                    ("own_xyz_cos", 1),
                    ("own_rot_cos", 1),
                    ("own_grip_disagree", 100),
                    ("ref_mae", 1),
                    ("own_mae", 1),
                    ("tcp_max_delta_m", 100),
                ]
            ]
        )
        + " |"
    )
add(f"""
Failures clustered in {len(set(r['key'] for r in f))} scenes. The table compares the same head pair on two state distributions. A small mean error can coexist with different contact timing. A grasp signal at timeout does not imply continuous possession. The phase labels and command agreement alone cannot establish the cause.
""")
for r in f:
    if r["model"] == "deep4_C_42":
        add(f"""DeepONet C failed on {r['suite']} task {r['task']} ({r['phase']}). Original success was {r['original_success']}. Translation cosine was {float(r['own_xyz_cos']):.4f} with {100*float(r['own_grip_disagree']):.2f}% gripper disagreement, {r['events']} gripper transitions and {100*float(r['tcp_max_delta_m']):.2f} cm maximum TCP separation. Matched MAE was {float(r['ref_mae']):.5f} on original states and {float(r['own_mae']):.5f} on its own states.
""")
add("""
### Goal 3 bowl grasp timing

State 0 is the settled observation. The intervals below include both endpoints and count steps at 20 Hz. A positive simulator contact test can be transient. The goal requires the bowl inside the top drawer.

| Model | Bowl grasp detected at states | Final state | Goal achieved |
|---|---|---:|---|""")
for r in ep:
    if r["suite"] == "libero_goal" and r["task"] == "3" and r["training"] in ("C", "frozen"):
        add(f"| {r['model']} | {r['target_grasp_states'] or 'none'} | {r['steps']} | {r['success']} |")
add(f"""
### Feature compression

On the 409 original queries, archived hidden-state replay reproduced every replacement's online matched predictions with maximum absolute difference {max(float(r["cached_max_abs"]) for r in c):.3g}. As a feature compression diagnostic, we found the nearest query from another scene by Euclidean distance in flattened raw features or projected features. Mean absolute differences between neighbors' frozen normalized predictions were {float(c[0]["raw_nn_mae"]):.4f} raw and {min(float(r["context_nn_mae"]) for r in c):.4f}–{max(float(r["context_nn_mae"]) for r in c):.4f} after encoding. The projection preserves some action-related neighborhood structure. This descriptive check cannot rule out lost contact details, isolate compression from learning, or attribute a failure to a decoder family.

![Matched trajectories](../figures/stage3_goal3.png)

## Artifacts and reproduction

[Summary](../tables/stage3_nominal.csv) · [Episodes](../tables/stage3_episodes.csv) · [Gripper events](../tables/stage3_gripper_events.csv) · [Failures](../tables/stage3_failures.csv) · [Compression](../tables/stage3_compression.csv) · [Checkpoint SHA-256](../tables/stage2b_checkpoints.csv)

The trace column points to NPZ files. Read with numpy.load. TCP positions in meters, xyzw quaternions, finger qpos, grasp and goal arrays include the settled initial state and every transition. sent contains the executed commands. boundary gives zero-based replan indices. decoded and planned are full unnormalized and gripper-converted plans. normalized contains the executing output. matched has axes [heads, queries, 8, 7] with names in heads. head_ms and query_ms are recorded per query. Gripper events are command transitions from the initial open state. meta contains task, objects, predicates, timing and outcome.

The Stage 2-B runtime, base LIBERO assets and checkpoints are required. The launcher uses file locks and skips completed traces. Choose an unused S3_RUN name to force fresh inference. The current run is stored in {E.relative_to(R)}. New summaries replace the shared tables, report and figure.

    S3_RUN=s3_fresh WORKERS=16 bash scripts/s3_run.sh

For report-only reproduction with existing traces and compression table

    export S3_RUN={E.name}
    python scripts/s3_summary.py
    python scripts/s3_report.py
    sha256sum -c --quiet {E.relative_to(R)}/traces.sha256
""")
(R / "reports/stage3_closed_loop.md").write_text("\n".join(out))
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
r = next(r for r in cases if r["suite"] == "libero_goal" and r["task"] == "3")
labels = {
    "original": "Original OFT",
    "gru_C_42": "GRU C",
    "deep4_C_42": "DeepONet 4 C",
    "step_C_42": "Per-step MLP C",
    "coord_C_42": "Coordinate MLP C",
}
for i, (k, label) in enumerate(labels.items()):
    z = read(k, r)
    t = np.arange(len(z["tcp"])) / 20
    color = f"C{i}"
    axes[0].plot(t, z["tcp"][:, 2], label=label, color=color)
    axes[1].plot(t, np.abs(np.diff(z["fingers"], axis=1)).ravel(), color=color)
    contacts = t[target_grasps(z)]
    axes[2].plot([0, t[-1]], [i, i], color=color, alpha=0.22)
    axes[2].plot(contacts, np.full(len(contacts), i), "|", ms=12, color=color)
    axes[2].plot(t[-1], i, "o" if z["meta"]["success"] else "x", color=color)
axes[2].set_yticks(range(len(labels)), labels.values())
axes[2].set_ylim(len(labels)-0.5, -0.5)
axes[2].set_title("Bowl grasp detections (vertical marks)  ·  Episode end (circle = success, × = timeout)", fontsize=10)
axes[0].legend(ncol=3, fontsize=9)
axes[0].set_title("Goal 3 · Open the top drawer and put the bowl inside")
for ax, label in zip(axes, ["TCP height (m)", "Finger gap (m)", ""]):
    ax.set_ylabel(label)
    ax.grid(alpha=0.2)
axes[-1].set_xlabel("Simulated seconds after settling")
fig.savefig(R / "figures/stage3_goal3.png", dpi=155)
