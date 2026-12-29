"""Run the frozen primary Stage 6-C panel in an isolated output tree."""

import os, sys, shutil, tempfile, subprocess, argparse
from pathlib import Path
from nor.common.data import Store, PROJECT, under, require, sha
from prepare_external import L, T, R

p = argparse.ArgumentParser()
p.add_argument("--bench", choices=["base", "plus"], default="base")
p.add_argument("--limit", type=int, default=1)
p.add_argument("--prepare-only", action="store_true")
a = p.parse_args()
s = Store()
outer = under(s.work, "external")
cwd = under(outer, L)
r = under(outer, R)
t = under(outer, T)
config = r / ("config_" + a.bench)
require((config / "config.yaml").exists(), "Run prepare_external.py first")
plan = s.json("manifests/stage6c_evaluation.json")
require(
    0 < a.limit <= len(plan["nominal" if a.bench == "base" else "ood"]),
    "Invalid scene count",
)
run = Path(tempfile.mkdtemp(dir=s.work, prefix="libero-"))
root = run / PROJECT
print(root, flush=True)
paths = [
    "manifests/" + stage + "_evaluation." + ext
    for stage in ("stage6", "stage6c")
    for ext in ("json", "sha256")
]
for key in plan["primary"]:
    if key == "original":
        continue
    head = plan["heads"][key]
    require(s.record(PROJECT + head["path"])[3] == head["sha256"], "Wrong checkpoint")
    paths.append(head["path"])
s.extract([PROJECT + name for name in paths], run)
for d in ["models", "scripts", "adapters"]:
    shutil.copytree(Path(__file__).resolve().parents[1] / "original" / d, root / d)
for d in ["episodes", "locks"]:
    (root / "experiments/s6c" / d).mkdir(parents=True)
subprocess.run(
    [sys.executable, "-B", "-c", "import s6c_registry"],
    cwd=root / "scripts",
    check=True,
)
if a.prepare_only:
    sys.exit(0)
require(
    sys.platform == "linux" and sys.version_info[:2] == (3, 11), "Use Linux Python 3.11"
)
import torch

require(
    torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    "Assign a BF16 CUDA device",
)
for name, digest in plan["weights"].items():
    require(sha(under(cwd, name)) == digest, "Wrong hub asset " + name)
search = [
    cwd,
    config,
    r / a.bench,
    r / "overlay",
    t / "transformers/src",
    t / "venv/lib/python3.11/site-packages",
    r / "deps",
    t / "oft",
]
env = dict(
    os.environ,
    AO_ROOT=str(root),
    BENCH=a.bench,
    GPU=os.getenv("CUDA_VISIBLE_DEVICES", "0"),
    PANEL6C="primary",
    LIMIT6C=str(a.limit),
    LIBERO_CONFIG_PATH=str(config),
    PYTHONPATH=os.pathsep.join(map(str, search)),
    MUJOCO_GL="osmesa",
    PYOPENGL_PLATFORM="osmesa",
    NUMBA_CACHE_DIR=str(run / "numba"),
    HF_HOME=str(run / "hf"),
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    USE_TF="0",
    LP_NUM_THREADS="4",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
    TF_NUM_INTRAOP_THREADS="1",
    TF_NUM_INTEROP_THREADS="1",
    PYTHONNOUSERSITE="1",
)
env.pop("PYTHONOPTIMIZE", None)
subprocess.run(
    [sys.executable, "-Bu", root / "scripts/s6c_eval.py"], cwd=cwd, env=env, check=True
)
