import s3_eval as base
from s42_panel import E,C,refs,old,new,sha,json
from models.adaptive_operator import load_head

manifest=json.loads((E/'panel.json').read_text())
p=base.Policy()
p.head.model._forward_hooks.clear()
heads={'original':p.head,**{k:base.load(k) for k in refs[1:]}}
from s41_panel import C as previous
for k in old:
    path=previous/k/'best.pt'
    assert sha(path)==json.loads((base.R/'experiments/s41/panel.json').read_text())[k]
    heads[k]=load_head(path).requires_grad_(False)
for k in new:
    path=C/k/'best.pt'
    assert sha(path)==manifest[k]
    heads[k]=load_head(path).requires_grad_(False)
base.run_panel(p,heads,E,new)
