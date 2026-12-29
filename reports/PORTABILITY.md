# Stage 7-C portability coverage

## Baseline and audit

The baseline commit 94843cab57c8c39dab0165a8c58911744b396b0d contained 471 tracked paths. The 422 files under original/ included 169 Python and 55 shell files plus the run wrapper. The public module directories contained reference notes. There was no installable distribution, portable loader, environment installer or isolated dispatcher. The source mapping and Stage 7-B inventory agree on all 422 file hashes. The nine model files and core scripts, adapters, tests and configs are present. Dataset audit JSON, completion markers and the handoff, Stage 2b input/output and Stage 6/6-C evaluation checksum sidecars are external. Inventory evidence, archival indexing utilities, sibling benchmarks, native overlays and weights remain external.

Run `python scripts/audit.py` to regenerate [the audit](reference_audit.json). It checks the 639 model IDs against experiment and coverage registries and compares declared checkpoint digests with inventory entries or the OFT recovery manifest. This is metadata coverage. Numerical checks load the selected models listed below. The audit records missing paths within its selected directories and line numbers for portability review. Its overlapping text matches cover 39 files with CUDA, BF16 or fused calls, 26 Linux-specific matches, seven sibling references, two path matches and 35 serialization matches.

The old launcher used a sibling RLinf interpreter, tracker overlays, OSMesa, Linux locks and environment-specific paths. The archived main pip inspection includes editable RLinf and a direct ManiSkill Git install at 33967b9e3ead1f841eec57cc9f31d0d8b8cf0907, distinct from the patched historical checkout. Base inspection contains 35 direct records, rlinf has two for pip and packaging, and libero and overlay have zero. The installer omits host paths and Conda explicit lists. Platform files pin direct numerical dependencies. Transitive dependencies can vary. The [source map](../RESEARCH_MAP.md) identifies module and compatibility boundaries.

## Linux CPU regression

A fresh local Git clone of 446a352 built and installed a wheel in a new Python 3.11.14 environment with NumPy 1.26.4, PyYAML 6.0.3, SciPy 1.17.1 and torch 2.11.0+cpu. User site and CUDA were disabled and PYTHONPATH cleared. A separately extracted set of 7,456 files totaling 17,497,447,892 bytes supplied the payloads. The strict loader used the backup for inventory metadata. No original project directory or external implementation was needed. All six tests passed. See [machine-readable metrics](linux_cpu_parity.json) and [commands](../REPRODUCTION.md).

|Check|Measured result|Acceptance|
|---|---|---|
|Feature release|300 valid steps in first validation episode, aligned teacher 38 × 8 × 7|Prefix masks, shapes and BF16 order. Normalized and decoded actions within 2e-7 absolute|
|v1 and v2|480 v1, 4,992 development and 288 confirmation rows|Finite arrays, valid lengths, 48 paired probes. Scale absolute tolerance 1e-12 and relative 1e-10|
|POD head|96 × 8 × 7, mean absolute 0.000412 and maximum 0.002290|For action replay and frame checks, mean below 0.005 and maximum below 0.05|
|POD and oracle|Projector maximum error 0, masked RMSE 0.02360918935|Projector absolute and relative 1e-5, oracle absolute below 1e-7|
|QR and adaptive|Gram errors 5.63e-8 and 2.04e-7|Below 1e-5. First 38 chunks for each Stage 4 method|
|Time warp and integrated|Maximum errors 0.002467 and 0.002489|Action thresholds and strictly increasing sampled warp|
|Linear and ARX|Maximum errors 0 across 480 × 8 × 23|Absolute 1e-7|
|Integral kernel|Maximum error 2.98e-8 or less|Absolute 1e-5 plus relative 1e-4|
|Mechanical + MLP|Maximum 2.17e-7 or less, TCP 2.12605 mm, joint defect 0.87316 mrad|Prediction absolute 1e-5 plus relative 1e-4. Summary absolute and relative 1e-5|
|Mechanical + causal|Maximum 2.86e-7 or less, TCP 2.16698 mm, joint defect 0.55200 mrad|Same mechanical thresholds|
|OSC, velocity, acceleration and force|Maximum below 2.75e-7 for each|Same mechanical thresholds|
|Stage 6|1,444 pilot and 720 confirmation traces, 1,120 task rows|Exact counts and absolute rate error below 1e-8|

Each of six physics methods uses seeds 42, 43 and 44 and compares all 288 paths per seed. Metrics use the 180 test paths. The two-step action run produced masked L1 of 0.36660 then 0.34698. The two-step causal run saved the epoch-one validation selection of 0.95583. These are smoke checks. The separate direct-pack Linux TensorFlow CPU 2.18.1 check decoded a 214-step libero_10 episode.

## Boundaries

* Python, NumPy and torch use seed 42 by default. CPU action inference uses FP32 projection instead of the original CUDA BF16 projection. BF16 caches retain their stored values. No fused optimizer or CUDA timing synchronization is required. QR, SVD and masked pseudoinverses are precision sensitive. Compare projectors to tolerate equivalent sign choices. CPU is the reference device.
* The nine model modules preserve tensor keys. Tests exercise every Stage 2b head shape, prefix causality, mask handling, corruption rejection and selected saved states. They do not replay every checkpoint, full sweep, online feature collector or simulator.
* Linux base snapshot and registry preparation passed offline. The OFT manifest plan was read without fetching weights. Network clones, historical checkouts, live recovery, PLUS setup, CUDA installation, rendering and closed-loop evaluation remain unverified. The external adapter uses trusted frozen code. It is separate from numerical replay.
* Mac access was unavailable. Analysis, CPU training and MPS are pending. No Intel Mac training or Mac VLA support is claimed. MPS cannot run the double-precision reference QR path. See the dedicated validation sequence in REPRODUCTION.md.
