from pathlib import Path
import json,hashlib

R=Path(__file__).resolve().parents[1]
E=R/'experiments/s41'
C=R/'checkpoints/stage4_conditioned'
refs=['original','step_B_42','gru_B_42']
new=[f'{e}_{d}_4_42_B' for d in ('qr','standard','pod','direct') for e in ('step','token')]
new+=['gru_standard_4_42_B','gru_qr_4_42_B']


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
