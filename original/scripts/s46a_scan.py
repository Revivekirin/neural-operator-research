from s44_collect import benchmark
from libero.libero.envs.env_wrapper import ControlEnv
import numpy as np

for suite in ["libero_object", "libero_spatial", "libero_goal", "libero_10"]:
    s = benchmark.get_benchmark(suite)()
    for i in range(10):
        print(suite, i, s.get_task(i).name)
    e = ControlEnv(
        bddl_file_name=s.get_task_bddl_file_path(0),
        has_offscreen_renderer=False,
        use_camera_obs=False,
        hard_reset=False,
        initialization_noise={"type": "gaussian", "magnitude": 0.02},
    )
    e.seed(4601)
    o = e.reset()
    b = e.env
    for j in range(10):
        o = e.step([0.0] * 6 + [-1.0])[0]
    print(
        b.obj_of_interest,
        b.parsed_problem["goal_state"],
        o["robot0_eef_pos"],
        b.robots[0].controller.ee_ori_mat,
    )
    for k, v in b.objects_dict.items():
        print(
            k,
            b.sim.data.body_xpos[b.obj_body_id[k]],
            v.bottom_offset,
            v.top_offset,
            v.horizontal_radius,
        )
    e.close()
