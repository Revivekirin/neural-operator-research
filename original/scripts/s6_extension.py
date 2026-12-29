"""Frozen Stage 6 continuous rule, restricted to trained full-grid expert heads."""
from s6_registry import R,D,plan,json,sha
import torch

def load_extension(path):
    from models.integrated_operator import load_head
    return load_head(path)


if __name__=='__main__':
    out=D/'registered_continuous.json'
    if out.exists():
        for r in json.loads(out.read_text()).values():
            assert sha(R/r['path'])==r['sha256']
    else:
        candidates=[]
        for kind in ('adaptive','fixed'):
            folder=R/'checkpoints/stage4_integrated'/f'{kind}_4_42_full'
            if (folder/'history.json').exists():
                candidates.append(folder)
        folder=min(candidates,key=lambda p:p.name)
        path=folder/'best.pt'
        h=json.loads((folder/'history.json').read_text())
        best=min(h,key=lambda r:r['mae'])
        ck=torch.load(path,weights_only=True,map_location='cpu')
        kind=folder.name.split('_')[0]
        assert len(h)==21 and tuple(ck['config'])==(kind,4,42) and ck['epoch']==best['epoch']
        assert sha(path)==json.loads((R/'experiments/s43/panel.json').read_text())[kind+'_4']
        model=f'step_integrated_{kind}_4_42_B'
        row=dict(continuous=True,path=str(path.relative_to(R)),sha256=sha(path),epoch=best['epoch'],mae=best['mae'],
                 candidates=sorted(p.name for p in candidates),rule=plan['continuous_rule'])
        with out.open('x') as f:json.dump({model:row},f,indent=2)
