import os,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from libero.libero import get_libero_path,benchmark
from libero.libero.envs import OffScreenRenderEnv


def env(task,hz):
    path=os.path.join(get_libero_path('bddl_files'),task.problem_folder,task.bddl_file)
    e=OffScreenRenderEnv(bddl_file_name=path,camera_heights=256,camera_widths=256,control_freq=hz)
    e.seed(0)
    return e,task.language


if __name__=='__main__':
    out=[]
    for hz in (20,10):
        for suite in ('libero_goal','libero_object','libero_spatial','libero_10'):
            s=benchmark.get_benchmark(suite)()
            e,_=env(s.get_task(0),hz)
            e.reset()
            o=e.set_init_state(s.get_task_init_states(0)[0].copy())
            b=e.env
            c=b.robots[0].controller
            for _ in range(hz//2):
                o,*_=e.step([0.]*6+[-1.])
            cmd=np.array([1.1,-.2,.1,.1,.4,-.15,1.])
            targets=[]
            orig=c.set_goal
            def track(*args,**kwargs):
                orig(*args,**kwargs)
                targets.append((c.goal_pos-c.ee_pos,c.goal_ori@c.ee_ori_mat.T))
            c.set_goal=track
            start=b.sim.data.time
            p=o['robot0_eef_pos'].copy()
            o,*_=e.step(cmd.tolist())
            elapsed=b.sim.data.time-start
            d,R=targets[0]
            actual=o['robot0_eef_pos']-p
            print(suite,hz,elapsed,b.sim.model.opt.timestep,len(targets),d,actual)
            np.testing.assert_allclose(d,np.clip(cmd[:3],-1,1)*.05,atol=1e-7)
            np.testing.assert_allclose(R,Rotation.from_rotvec(.5*cmd[3:6]).as_matrix(),atol=1e-6)
            assert len(targets)==1 and abs(elapsed-1/hz)<1e-8 and c.use_delta
            np.testing.assert_allclose(c.output_max,[.05]*3+[.5]*3)
            np.testing.assert_allclose(c.output_min,[-.05]*3+[-.5]*3)
            np.testing.assert_allclose(c.input_max,1)
            np.testing.assert_allclose(c.input_min,-1)
            out.append(dict(hz=hz,suite=suite,dt=elapsed,sim_dt=b.sim.model.opt.timestep,
                substeps=round(elapsed/b.sim.model.opt.timestep),command=cmd.tolist(),
                osc_goal_delta_m=d.tolist(),measured_tcp_m=actual.tolist(),gripper=type(b.robots[0].gripper).__name__))
            e.close()
    (Path(os.environ['AO_ROOT'])/'diagnostics/stage4_integrated/semantics.json').write_text(json.dumps(out,indent=2))
