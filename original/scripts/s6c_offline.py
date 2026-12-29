from s6c_registry import *
import csv,sys,torch,collections
sys.path.insert(0,str(R))
from datasets.stage1b import ExpertRelease
from models import s2,adaptive_operator,conditioned_operator,integrated_operator
ds=ExpertRelease('validation')
models={}
for k,h in registry().items():
 if k=='original':continue
 p=R/h['path']
 assert sha(p)==h['sha256']
 models[k]=dict(stage2b=s2.restore,stage4_conditioned=conditioned_operator.load_head,stage4_adaptive=adaptive_operator.load_head,stage4_integrated=integrated_operator.load_head)[p.parts[-3]](p,device='cuda').eval()
sums=collections.defaultdict(lambda:[0.,0])
with torch.inference_mode():
 for i in range(0,len(ds),64):
    rows=[ds[j] for j in range(i,min(i+64,len(ds)))]
    x,y,m,oft=[torch.stack([q[f] for q in rows]) for f in ['hidden','normalized','valid','oft_normalized']]
    for k,net in [('original',None),*models.items()]:
        pred=oft if net is None else net.predict_action(x.cuda()).cpu()
        e=(pred.float()-y.float()).abs().mean(-1)
        for j,r in enumerate(rows):
            a=sums[k,r['suite'],r['task_id']]
            a[0]+=e[j,m[j].bool()].sum().item()
            a[1]+=m[j].sum().item()
with (D/'offline.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['model','suite','base','task_mae','valid'])
 for tags,(v,n) in sums.items():w.writerow([*tags,v/n,n])
