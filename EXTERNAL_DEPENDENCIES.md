# Runtime graph and pinning

The project run wrapper sets AO_ROOT, changes into libero_operator_analysis, selects its .runtime/config_base or config_plus namespace, injects overlay, Track B Transformers, extra packages and OFT, then executes the sibling RLinf/.venv interpreter. Do not combine benchmark namespaces. The installed Transformers 4.57.6, timm 1.0.32 and rlinf-libero are shadowed. The effective stack uses the OFT fork 4.40.1 and timm 0.9.10. The version of ManiSkill installed in that environment (33967b9e3ead1f841eec57cc9f31d0d8b8cf0907) differs from the historical checkout.

* Cached action training needs PyTorch and the expert manifests. Extraction and live inference additionally use the combined moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10 revision 638918f3d1c2e43a39a8a20772bdb8b91835e4b7 under libero_operator_analysis/.runtime/hub. Keep the checkpoint and RLDS outside Git.
* Simulator collection needs robosuite 1.4.1, MuJoCo 3.3.7, configuration, BDDL, initial states, XML, assets and controllers. Dynamics training uses NumPy, SciPy, Torch and prepared arrays. Evaluation of cached outputs can run without policy weights.
* Use external pinned checkouts for the two benchmarks, OFT and its Transformers fork. Consider submodules only after resolving licensing, overlays and asset provisioning. Keep Linux Python packages pinned separately. Retain ManiSkill with the supplied patch and RLinf as historical sources. RLinf hosts the interpreter, its full training framework is unnecessary for cached action inference.
* The two complete repositories have verified HEAD bundles. Shallow working trees are stored by path with no history. Restore the full checkout layout before applying path-specific wrappers. Apply the ManiSkill patch only to a clean matching checkout. The restored working files already include both edits. The sibling RLinf untracked presentation is unrelated to the execution graph. See backup/dependency_manifest.json for statuses, importers, assets, submodules, licenses and upstream URLs.

|Path|Commit|Branch|Tracked edits|
|---|---|---|---|
|ManiSkill|62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3|research/physical-ai|evaluate.py and make_env.py|
|RLinf|6bdb3a99864dc93bb5076e5167118ca78e97d066|main|none observed|
|ManiSkill/vla_adaptive_control/track_b/.runtime/RLinf|6bdb3a99864dc93bb5076e5167118ca78e97d066|detached|none observed|
|ManiSkill/vla_adaptive_control/track_b/.runtime/oft|e4287e94541f459edc4feabc4e181f537cd569a8|main|none observed|
|ManiSkill/vla_adaptive_control/track_b/.runtime/transformers|bc339d9ad707454c0c115970db43c260067c61ab|main|none observed|
|ManiSkill/vla_adaptive_control/libero_operator_analysis/.runtime/base|8f1084e3132a39270c3a13ebe37270a43ece2a01|master|none observed|
|ManiSkill/vla_adaptive_control/libero_operator_analysis/.runtime/plus|4976dc30028e805ff8094b55501d532c48fec182|main|none observed|

## Prepare a Linux evaluation host

Use Linux x86-64, Python 3.11, a CUDA 13 capable driver, a dedicated BF16 GPU, OSMesa and case-sensitive storage. The CUDA installation and live rollouts are pending validation. Install the recorded direct dependencies from environments/linux-cuda.txt plus torch 2.11.0+cu130 and torchvision 0.26.0+cu130 via the setup script. Availability of every historical wheel is unconfirmed. Preserve failed pins for review.

```bash
bash scripts/setup.sh linux-cuda "$HOME/.venvs/nor-gpu"
source "$HOME/.venvs/nor-gpu/bin/activate"
export NOR_CONFIG="$HOME/nor-direct.yaml"
python scripts/prepare_external.py --bench base
python scripts/run_libero.py --bench base --prepare-only
python scripts/restore_weights.py
```

The last command prints the OFT recovery plan. Only for live evaluation, download the omitted files and select an assigned GPU. The example uses device 0 on an idle host.

```bash
python scripts/restore_weights.py --download
python scripts/restore_weights.py --check-only
CUDA_VISIBLE_DEVICES=0 python scripts/run_libero.py --bench base --limit 1
python scripts/prepare_external.py --bench plus
CUDA_VISIBLE_DEVICES=0 python scripts/run_libero.py --bench plus --limit 1
```

One scene runs the seven primary heads including OFT. Choose base for nominal and plus for OOD. Each invocation creates an isolated tree containing copies of the frozen scripts, models, adapters, restored manifests with digest sidecars and six learned heads. The launcher checks hub hashes before invoking the original evaluator. This trusted compatibility process inherits the historical pickle-loading behavior for simulator state. Never use arbitrary checkpoints. It uses filesystem locks, CPU rendering and the assigned GPU. It does not resume server experiments.

The default offline preparation verifies backup/dependency_manifest.json and materializes retained working files for the selected benchmark, OFT, its Transformers source, policy adapter, hub metadata and overlays. The config and links are rebased into the workspace. The Python search order follows original/run with the policy directory, config shim, benchmark, overlay, fork, retained site packages and deps, then OFT. The layers include timm 0.9.10, tokenizers 0.19.1, PEFT 0.11.1, sentencepiece 0.1.99 and TensorFlow CPU 2.18.1. Host .pth files are excluded. These native overlays target Linux CPython 3.11. Snapshot files preserve the exact deployed overlay behavior. The PLUS assets are already retained.

For a separate upstream comparison, `python scripts/prepare_external.py --mode clone --bench base` fetches the three selected commits by hash into a fresh workspace/clone. Use a separate workspace for a second clone set. For historical inspection, `python scripts/prepare_external.py --mode history` checks out the two bundles into workspace/history and checks and applies the retained ManiSkill patch. These optional trees are outside the runtime import path.

The downloader verifies backup/redownload_manifest.json, enforces revision-specific URLs and checks file lengths and SHA-256 before publishing. The default group is moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10 at 638918f3d1c2e43a39a8a20772bdb8b91835e4b7. Optional groups `--group rlinf` and `--group zip` recover only excluded files for historical weights and the PLUS distribution archive. Retained metadata comes from the backup. No download runs during installation, preparation or cached experiments.
