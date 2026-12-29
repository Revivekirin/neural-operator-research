"""Replay selected online tokens on GPU after the rollout, independent of the simulator."""
import os,sys,torch,numpy as np,csv
from pathlib import Path
from s6_registry import E,R,D,sha,registry
sys.path.insert(0,str(R))
from models.s2 import restore
from models.adaptive_operator import load_head
from s6_check import write
from experiments.robot.openvla_utils import L1RegressionActionHead,load_component_state_dict

@torch.inference_mode()
def main():
    rows=[]
    for k,head in [('original',None),*registry().items()]:
        files=sorted((E/'episodes').glob(k+'__*.npz'))
        if not files:continue
        if head is None:
            net=L1RegressionActionHead(4096,4096,7)
            path=next(Path('.runtime/hub').glob('action_head*.pt'))
            net.load_state_dict(load_component_state_dict(str(path)))
            net=net.to('cuda',dtype=torch.bfloat16).eval()
        else:
            path=R/head['path']
            assert sha(path)==head['sha256']
            if 'stage2b' in str(path):net=restore(path)
            elif 'stage4_continuous' in str(path) or head.get('continuous'):
                from s6_extension import load_extension
                net=load_extension(path)
            else:net=load_head(path)
        count=0
        gap=0.
        for f in files:
            with np.load(f) as z:
                hid=torch.from_numpy(z['hidden_bf16']).view(torch.bfloat16).cuda()
                out=torch.cat([net.predict_action(h[None]) for h in hid]).float().cpu().numpy()
                diff=float(abs(z['normalized'][z['hidden_index']]-out).max())
                gap=max(gap,diff)
                count+=len(hid)
        assert gap<1e-5,(k,gap)
        rows.append(dict(model=k,episodes=len(files),tokens_replayed=count,max_abs=gap))
        print(k,count,gap)
    write(D/'replay.csv',rows)


if __name__=='__main__':main()
