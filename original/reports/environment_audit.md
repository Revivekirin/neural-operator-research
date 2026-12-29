# Stage 0 environment audit · 2026-12-29 UTC

The working checkout is /home/jhkim/guest/ManiSkill. The separate /home/hoon/guest/ManiSkill tree contains Track B and general_operator_analysis. Its vla_adaptive_control directory lacks the two later projects. The active tree has all four. Both have a sibling RLinf and conda_envs/rlinf. This project uses the working tree and ../../../RLinf/.venv. The [manifest](../manifests/research_manifest.json) records exact revisions and versions. The experiments are local and require the sibling runtime and data to remain available.

| Existing source | Use in this project |
|---|---|
| track_b | OFT checkout, Transformers fork and inference packages. Its WidowX policies have a different control interface |
| general_operator_analysis | Prior function analysis and Panda data, 70 MiB of experiments. No LIBERO labels |
| multitask_operator_control | 459 MiB of experiments. Its GRU and basis implementations are future references only |
| libero_operator_analysis | Verified combined model, policy loader, RGB observations, action targets, official tasks and states. The scaling controller is excluded |
| RLinf | Inspected the Spatial GRPO YAML, model YAML, and official and RLinf OFT action models. The sibling and Track B clones share a revision |

The [launcher](../run) changes to the earlier LIBERO working directory for its relative paths. Outputs are rooted at AO_ROOT in this project. It selects a single official benchmark namespace per process to avoid conflicting imports from RLinf. The OFT fork precedes installed Transformers. Python 3.11.14, Torch 2.11.0+cu130, MuJoCo 3.3.7, robosuite 1.4.1, timm 0.9.10, NumPy 1.26.4 and TensorFlow CPU 2.18.1 ran together. OSMesa uses four software rendering threads per process. Prior EGL trials had invalid frames and are excluded. Use only the trusted pinned files with the wrapper, which allows legacy deserialization of simulator states.

## Reset and termination checks

The official [Plus benchmark](https://github.com/sylvestf/LIBERO-plus/blob/4976dc30028e805ff8094b55501d532c48fec182/libero/libero/benchmark/__init__.py) uses category-specific state paths. Language and view suffixes resolve to base state files. Some layout changes use libero_newobj. The environment wrapper parses the view and robot suffix, including the robot model variant. The state index and filename variant number are distinct. The pilot uses task index 317 with initstate_382 and state index 0. Calling reset followed by set_init_state restores the flat state, forwards MuJoCo and refreshes observables. The recorded post-warm-up state also matched in all three runs.

The [smoke test](../scripts/smoke.py) calls official OFT run_episode with the original task language, environment seed 0, random seeds 7, two 256-square cameras, 10 idle commands and eight-action replanning at 20 Hz simulation time. It verifies every done against check_success. Spatial, Object, Goal and Long limits are 220, 280, 300 and 520 controlled steps. Only Spatial was rerun in Stage 0. The Plus README specifies one trial per variant.

| Spatial case | Controlled steps | End | Exact prior commands including idle |
|---|---:|---|---|
| Original 0 | 78 | predicate | yes |
| Plus Camera 609 | 72 | predicate | yes |
| Plus Robot 317 | 220 | limit with false predicate | yes |

The unsuccessful robot episode passes the termination test. All three trials replay the original head. The new operator has no training or success claim yet.
