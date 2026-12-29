"""Register the requested pre-existing identity control separately from the frozen panel."""
from s6_registry import *
import torch
k='step_identity_4_42_B'
p=R/'checkpoints/stage4_adaptive'/k/'best.pt'
history=json.loads((p.parent/'history.json').read_text())
best=min(history,key=lambda h:h['mae'])
ck=torch.load(p,weights_only=True,map_location='cpu')
assert tuple(ck['config'])==('step','identity',4,42) and ck['epoch']==best['epoch']
assert sha(p)==json.loads((R/'experiments/s42/panel.json').read_text())[k]
item={k:dict(path=str(p.relative_to(R)),epoch=best['epoch'],sha256=sha(p),mae=best['mae'],scope='requested identity control, not original primary')}
out=D/'registered_identity.json'
if out.exists():assert json.loads(out.read_text())==item
else:out.write_text(json.dumps(item,indent=2))
