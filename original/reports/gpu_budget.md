# GPU budget · 29–30 December 2026

At 05:15 UTC on Dec 29, the calendar window has about 42 h 45 min left **if** the allocation ends at midnight UTC after Dec 30. No scheduler deadline or guaranteed GPU-hours were visible. Dec 29 and Dec 30 are the only authorized dates. Adjust to the actual local cutoff if earlier. No jobs were scheduled beyond this stage.

Four H200s reported 143,771 MiB each. All had other activity at first inspection and about 142,234 MiB free. Utilization changed during measurement. Three independent processes used GPUs 0, 1 and 2 for extraction and two short rollout checks. No exclusive access or linear parallel scaling is assumed. CPU affinity covers 128 logical CPUs with a cgroup budget equivalent to 125 cores. Memory limit is 2,108,828,942,336 bytes. The filesystem reported 19 TiB free of 42 TiB shared. Per-user quota could not be determined. quota, squeue and qstat were unavailable and no SLURM or PBS allocation variables were present. Shell CPU time and file size were unlimited.

## Actual throughput

| Work | Measured result |
|---|---|
| Batch-one BF16 extraction worker | 14.75 s startup including imports and weights, 16.13 GB peak Torch allocations |
| Synchronized policy query with full hidden copy | 53.58 ms median and 62.07 ms p95 |
| Replay with source checks, RGB reads, parity and writes | 1,419 queries in 96.60 s summed episode times, 14.69 queries/s excluding startup |
| L1-only replay from cache | 1,419 decisions in 0.79 s after loading weights, 0.38 GB peak allocations |
| Spatial Original 0 | 78 steps in 30.01 s, 2.60 controlled steps/s |
| Plus Camera | 72 in 29.50 s, 2.44 steps/s |
| Plus Robot | 220 in 70.14 s, 3.14 steps/s |

Loop times include reset and ten settling actions. Environment creation and shutdown bring total episode wall times to 34.01, 33.24 and 71.95 s. These are end-to-end software-rendered results under shared load. They do not imply 20 Hz real-time operation. The model sees 20 Hz simulation timestamps. Raw timings are under experiments and diagnostics. The manifest aggregates these runs.

## Recommended schedule, one worker baseline

1. **Dec 29 morning** • Completed the frozen feature cache and original head replay. Retain these outputs. Reserve 1–2 h to identify and align independent demonstration episodes or register new training states. Verify RGB orientation, gripper sign, suite quantiles and action timing on a small sample first.
2. **Dec 29 afternoon** • If compatible observations are ready, prioritize full hidden extraction. 100,000 decisions at 14.69/s take 1.89 worker-hours and about 46 GB of cache. Reserve 3–4 h for a first block including I/O and checks. This estimate applies to recorded observations only. Additional source formats need an adapter.
3. **Dec 29 evening through Dec 30 morning** • If demonstrations are unavailable, collect additional nominal training scenes on separate state IDs with the original head. At a planning rate of 2 controlled steps/s, 200 episodes averaging 170 steps need 4.72 worker-hours plus setup, storage and retries. Reserve 6–8 h. Cache unpooled features during collection to avoid a second forward pass. No such collection has launched.
4. **Dec 30** • Prioritize a small direct replacement parity test and matched closed-loop evaluation if a head is ready. Reserve 3–4 h for 3 methods × 20 scenes at the same planning rate. Leave at least 4 h before cutoff for integrity checks and copying irreplaceable features to authorized durable storage. If inputs or time are limited, preserve features first. Offline model comparisons can continue after the allocation.

Only 149 training decisions are ready. A large architecture sweep is premature. The independent demonstration source, policy-label quality, quota and exact cutoff remain open.
