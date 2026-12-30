"""Write the closed-loop report from verified paired records."""

import pandas as pd
from pathlib import Path
from collections import OrderedDict

names = OrderedDict(
    sft="Native SFT",
    grpo="Native GRPO",
    act_direct="Continuous Direct",
    act_adaptive="Continuous Adaptive",
    kd_direct="KD Direct",
    kd_adaptive="KD Adaptive",
    ce_direct="CE Direct",
    ce_adaptive="CE Adaptive",
    latent_adaptive="Latent Adaptive",
)
base, plus = [
    pd.read_csv("tables/rlinf_operator_" + k + ".csv") for k in ["nominal", "ood"]
]
assert len(base) == 180 and len(plus) == 63
lines = [
    "# RLinf closed-loop evaluation",
    "",
    "Nine policies completed 243 simulator episodes from 27 matched resets. All outcomes are newly collected. The nominal panel includes five tasks per suite with a single state per task. The OOD panel covers seven LIBERO-PLUS categories with one Spatial case each. The benchmark is a feasibility pilot. This design cannot estimate general category success rates.",
    "",
    "| Policy | Long /5 | Goal /5 | Object /5 | Spatial /5 | Nominal /20 | PLUS /7 |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for k, n in names.items():
    a = base[base.arm == k]
    b = plus[plus.arm == k]
    lines.append(
        "| "
        + n
        + " | "
        + " | ".join(
            map(
                str,
                [
                    *a.groupby("suite").success.sum().tolist(),
                    a.success.sum(),
                    b.success.sum(),
                ],
            )
        )
        + " |"
    )
lines += [
    "",
    "## Individual perturbation outcomes",
    "",
    "Cells are binary success indicators. KD denotes SFT distribution distillation and CE denotes expert token cross-entropy. The two paths use the same categorical head families.",
    "",
    "| Category | " + " | ".join(names) + " |",
    "|---|" + "---:|" * len(names),
]
for i, g in plus.groupby("scene"):
    lines.append(
        "| "
        + g.category.iloc[0]
        + " | "
        + " | ".join(str(g[g.arm == k].success.iloc[0]) for k in names)
        + " |"
    )
lines += [
    "",
    "## Paired interpretation",
    "",
    "On nominal scenes, continuous Adaptive gained two successes and lost one relative to continuous Direct. The difference was +5 percentage points with a descriptive 95% paired bootstrap interval of [−10, 20]. Against GRPO it gained three and lost four, for −5 points [−30, 20]. Against SFT it gained seven and lost none. The GRPO checkpoint gained nine and lost one against SFT. KD Direct and Adaptive had identical totals but one success unique to each. CE Adaptive lost one relative to CE Direct. Each bootstrap resamples paired scenes 20,000 times. The panel is small, one training seed was used, and correlations across related tasks and multiple comparisons limit inference.",
    "",
    "The strongest result is that a compact continuous replacement can drive the historical SFT backbone in closed loop. The nominal difference between the continuous and categorical families is larger than the Direct–Adaptive contrast here. The output space, loss, parameter count, supervision and decoding differ together. It is unsafe to ascribe this difference solely to continuous output or operator structure. The budget-matched categorical controls were trained and validated offline. Their closed-loop results are unknown. The latent variant benefits from the frozen pretrained decoder. Native GRPO represents an upstream policy update with its own data, training budget and objectives. These runs do not isolate the causal effect of GRPO versus expert supervision, or the effect of backbone updates.",
    "",
    "## Common protocol",
    "",
    "The [nominal](../configs/rlinf_operator/base.json) and [PLUS](../configs/rlinf_operator/plus.json) panels were fixed before rollout. The generator excludes prior evaluation and Bridge reset hashes, including the 68-case reserve. It uses a fixed sampling seed and excludes prior PLUS variant IDs from the recorded Stage 6 and reserve manifests. Each episode resets the simulator with the stored official initial state, waits ten open-gripper actions and executes eight commands per query until first successful task predicate or the suite cap. The caps are Long 520, Goal 300, Object 280 and Spatial 220. All PLUS cases use 220. All initial state identities, BDDL digests, post-warm-up simulation hashes and first image hashes were checked across policies. Only images at decision boundaries are consumed. Intermediate rendering is suppressed. The noise wrapper still advances its random draws. Tests check done against the simulator predicate after each action. A failed run must reach its horizon. No historical outcome is concatenated with these data.",
    "",
    "The PPT used three nominal suites and a different reset panel and horizon, and did not apply the same official PLUS resets. Our numbers cannot be appended as though the old and new tests were paired. Use the newly measured SFT and GRPO controls for these comparisons.",
    "",
    "[Nominal records](../tables/rlinf_operator_nominal.csv) · [PLUS records](../tables/rlinf_operator_ood.csv) · [Nominal paired effects](../tables/rlinf_operator_nominal_paired.csv) · [PLUS paired effects](../tables/rlinf_operator_ood_paired.csv) · [Raw simulator files](../experiments/rlinf_operator/evaluation/)",
]
Path("reports/rlinf_operator_closed_loop.md").write_text("\n".join(lines) + "\n")
