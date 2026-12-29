from pathlib import Path
import hashlib,json,csv
R=Path(__file__).resolve().parents[1]
E=R/'experiments/s6'
D=R/'diagnostics/stage6'
M=R/'manifests/stage6_evaluation.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
digest=sha(M)
assert digest==M.with_suffix('.sha256').read_text().split()[0]
plan=json.loads(M.read_text())
def registry():
    h=dict(plan['heads'])
    for p in sorted(D.glob('registered_*.json')):
        h.update(json.loads(p.read_text()))
    return h

if __name__=='__main__':
    import torch
    heads={}
    for k in plan['adaptive']:
        path=R/'checkpoints/stage4_adaptive'/k/'best.pt'
        h=json.loads((path.parent/'history.json').read_text())
        i=min(h,key=lambda r:r['mae'])['epoch']
        assert torch.load(path,weights_only=True,map_location='cpu')['epoch']==i
        heads[k]=dict(path=str(path.relative_to(R)),epoch=i,sha256=sha(path),mae=h[i]['mae'])
    out=D/'registered_adaptive.json'
    if out.exists():assert heads==json.loads(out.read_text())
    else:out.write_text(json.dumps(heads,indent=2))
