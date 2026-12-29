from pathlib import Path
import json,hashlib

R=Path(__file__).resolve().parents[1]
E=R/'experiments/s42'
C=R/'checkpoints/stage4_adaptive'
refs=['original','step_B_42','gru_B_42']
old=[f'step_{d}_4_42_B' for d in ('pod','qr','direct')]
new=[f'step_{d}_{k}_42_B' for k in (4,2) for d in ('warp','raw','conditioned')]
new+=['step_identity_4_42_B']
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    for k in new:
        assert (C/k/'history.json').exists(),k
    E.mkdir(exist_ok=True)
    manifest={k:sha(C/k/'best.pt') for k in new}
    path=E/'panel.json'
    if path.exists():
        assert manifest==json.loads(path.read_text()),'Use a fresh rollout directory for changed weights'
    path.write_text(json.dumps(manifest,indent=2))
