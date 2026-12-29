from pathlib import Path
from hashlib import sha256
import json
R=Path(__file__).resolve().parents[1]
C=R/'checkpoints/stage4_integrated'
E=R/'experiments/s43'
D=R/'diagnostics/stage4_integrated'
panel=['fixed_4','adaptive_4','fixed_2','adaptive_2','pod_4','raw_4']
tests=[(k,20,8) for k in panel]+[('adaptive_4',20,4),('adaptive_4',10,4)]


def ck(k):
    return C/(k+'_42_full')/'best.pt'


if __name__=='__main__':
    probes=json.loads((D/'semantics.json').read_text())
    assert len(probes)==8 and all(r['substeps']==500//r['hz'] for r in probes)
    paths={}
    for k in panel:
        assert (ck(k).parent/'history.json').exists(),k
        paths[k]=sha256(ck(k).read_bytes()).hexdigest()
    E.mkdir(exist_ok=True)
    p=E/'panel.json'
    if p.exists():
        assert json.loads(p.read_text())==paths
    p.write_text(json.dumps(paths,indent=2))
