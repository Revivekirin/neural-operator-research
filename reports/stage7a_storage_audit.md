# Storage and preservation

|Measure|Bytes|
|---|---:|
|Audited logical bytes across 592,585 paths|198,404,993,012|
|Allocated source blocks for those paths|199,814,537,216|
|Preserved regular files before deduplication|197,587,700,247|
|Unique payload in 11 packs|193,979,171,298|
|Duplicate bytes avoided|3,608,528,949|
|Duplicate archive bytes within savings|4,614,115|
|15 original project release archives|22,900,569,602|
|Full feature cache across 4,814 paths|49,925,125,777|

See backup/size.json for final transfer bytes including manifests, bundles and candidate. Budget 220 GB for the snapshot or 450 GB including a full restore and working space. The overlay reported 42 TiB total and 19 TiB free. File block counts can include shared storage. The project parent occupied about 188 GiB including Git and caches. Source counts cover the ManiSkill tree and sibling RLinf working sources, excluding .git, sibling RLinf logs and .venv, package download and bytecode caches. The original historical Python 3.10 environment and system libraries are described, not copied. Host drivers and external user paths must be reconstructed.

The 571,211 preserved paths reference 539,648 distinct file digests. All 495,411 paths in the earlier inventory matched. The project checkpoint directory has 6,881 captured paths including metadata. There are 9,985 paths under project datasets including loader code. Inventory stage tags are path-based estimates. Use release manifests and the model registry for scientific lineage. All pack hashes were independently reread. Every release matched its supplied SHA-256. The byte packs retain the original archives as unique files, so archive-member overlap with live files can remain. No extra member savings are claimed.

123 links are recorded with targets. Excluded items include live writes, pending aggregates, incomplete files, lock paths, certificate bundles, selected dependency headers and one Transformers testing helper flagged by credential screening. See the status field. RLinf uv.lock remains in the Git bundle. Rebuild external Python packages for complete support files. The helper is outside the tested inference path. Ignore original absolute paths when restoring on another computer. No private credential is required by the offline replay.

## Review only

backup/duplicates.csv lists exact duplicates and canonical paths. Candidate future review items include empty download parts, stale locks after all workers exit, bytecode and downloader caches, and the 35 GiB of verification trees under /tmp/stage7.TugZZYto. Keep manifests, intermediate weights, raw traces and all original releases until independent restore and ownership review. Nothing was deleted.
