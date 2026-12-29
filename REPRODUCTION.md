# Reconstruct in separate environments

Start with backup/LOCAL_RESTORE.md in the snapshot. Use Python 3.11 and case-sensitive storage. The freeze, pip inspect JSON, Conda YAML and explicit lists in environments describe the observed host. The main venv is independent of the rlinf Conda prefix. Its interpreter resolves through /home/hoon/.local/share/uv. Create a fresh interpreter and venv on the new machine. Conda file URLs and Linux wheels are host-specific. The main environment is a venv and has no Conda export. Use inspect metadata for editable/direct URL provenance.

|Purpose|Reconstruction|
|---|---|
|Analysis and visualization|On a Mac, create a separate venv with python3.11 -m venv analysis. Install NumPy 1.26.4, compatible SciPy, pandas and matplotlib from macOS wheels. The CSV and JSON checks need only Python.|
|Operator training|Start with CPU PyTorch, NumPy and SciPy. Use smoke.py to check arithmetic on Linux. macOS and MPS are unverified. CUDA allocation, fused optimizers, BF16 autocast and synchronization in s2_train require a future device adapter. Preserve masks and compare projection matrices before porting.|
|Physical simulation|Use Linux, main.freeze.txt and pinned packages from EXTERNAL_DEPENDENCIES.md. Use the restored config namespace before installed LIBERO. Set MUJOCO_GL and PYOPENGL_PLATFORM to osmesa. Use ldconfig entries in environment_manifest.json for OSMesa, GL, EGL and Vulkan. Prior EGL frames were invalid.|
|VLA inference|Linux Python 3.11.14, Torch 2.11.0+cu130, CUDA 13, four observed H200s. Rebuild the extra site directories using overlay and libero metadata if necessary. Use the exact run wrapper and launchers in a writable restored copy with trusted weights. Do not use the old server paths in config.yaml.|
|Historical|Use neural_operator_archive/REPRODUCTION.md. The documented maniskill310 Python 3.10.22, ManiSkill 3.0.1, SAPIEN 3.0.3 environment is unavailable here. The main venv contains SAPIEN 3.0.1. The earlier RLinf environment is separately recorded.|

LAUNCHERS.csv lists executable lines with file and line numbers. Read complete launch scripts for working directory, loops and variables. They are preserved recipes. Past interactive shell history and exact invocations absent from experiment records cannot be reconstructed. Use the snapshot smoke suite to avoid relaunching experiments.
