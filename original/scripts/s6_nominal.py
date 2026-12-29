"""Complete the missing base-LIBERO cells using the Stage 3 guarded evaluator."""
import s3_eval as base
from s6_registry import E,registry,sha,R
import os
from models.conditioned_operator import load_head
p=base.Policy()
p.head.model._forward_hooks.clear()
selected=os.getenv('NOMINAL6','pod_B_42').split(',')
heads={'original':p.head}
for k in selected:
    info=registry()[k]
    path=R/info['path']
    assert sha(path)==info['sha256']
    if k=='pod_B_42':net=base.load(k)
    elif 'stage4_conditioned' in str(path):net=load_head(path)
    else:
        from s6_extension import load_extension
        net=load_extension(path)
    heads[k]=net.eval().requires_grad_(False)
out=E/'nominal'
for part in ('episodes','locks'):(out/part).mkdir(parents=True,exist_ok=True)
base.run_panel(p,heads,out,selected)
