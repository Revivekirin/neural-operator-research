"""Robot-only alignment probe. Layout, velocities and task outcomes are not expert replay."""

from expert_io import *
from libero.libero import benchmark
from libero.libero.envs.env_wrapper import ControlEnv
from scipy.spatial.transform import Rotation
import csv

rows = []
for path in shards(True):
    e = next(episodes(path))
    s = benchmark.get_benchmark(e["suite"])()
    task = Path(e["source"]).name.removesuffix("_demo.hdf5")
    idx = next(i for i in range(s.n_tasks) if s.get_task(i).name == task)
    env = ControlEnv(
        bddl_file_name=s.get_task_bddl_file_path(idx),
        use_camera_obs=False,
        has_offscreen_renderer=False,
        hard_reset=False,
    )
    env.seed(0)
    for lag in [0, -1, 1]:
        env.reset()
        o = env.set_init_state(s.get_task_init_states(idx)[0].copy())
        for _ in range(10):
            o, *_ = env.step([0] * 6 + [-1])
        r = env.robots[0]
        np.testing.assert_allclose(r.controller.output_max, [0.05] * 3 + [0.5] * 3)
        env.sim.data.qpos[r._ref_joint_pos_indexes] = e["q"][0]
        env.sim.data.qpos[r._ref_gripper_joint_pos_indexes] = e["state"][0, 6:]
        env.sim.data.qvel[r._ref_joint_vel_indexes] = 0
        env.sim.forward()
        o = env.set_init_state(env.get_sim_state())
        r.controller.update(force=True)
        r.controller.reset_goal()
        xyz = []
        angle = []
        joint = []
        for i in range(13):
            xyz.append(
                float(np.linalg.norm(o["robot0_eef_pos"] - e["state"][i, :3]) * 1000)
            )
            actual = Rotation.from_quat(o["robot0_eef_quat"])
            ref = Rotation.from_rotvec(e["state"][i, 3:6])
            angle.append(float((actual * ref.inv()).magnitude()))
            joint.append(float(np.linalg.norm(o["robot0_joint_pos"] - e["q"][i])))
            if i < 12:
                o, *_ = env.step(e["raw"][max(i + lag, 0)].tolist())
        row = [
            e["suite"],
            e["key"],
            lag,
            xyz[0],
            np.mean(xyz[1:]),
            np.mean(angle[1:]),
            np.mean(joint[1:]),
        ]
        print(row, flush=True)
        rows.append(row)
    env.close()
with (R / "tables/expert_prefix.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "suite",
            "key",
            "offset",
            "initial_mm",
            "mean_mm",
            "mean_angle_rad",
            "mean_joint_rad",
        ]
    )
    w.writerows(rows)
