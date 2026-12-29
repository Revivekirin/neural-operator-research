from s42_panel import R,C,sha
from pathlib import Path
import csv,json,sys
sys.path.insert(0,str(R))
import torch
from models.adaptive_operator import deform,warp,cubic,load_head

D=R/'diagnostics/stage4_adaptive'
PREV=R/'checkpoints/stage4_conditioned'
TAB=R/'tables'
ADAPT=('warp','raw','conditioned','identity')


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def paths():
    for path in sorted(C.glob('*/history.json')):
        yield path.parent
    for r in csv.DictReader((TAB/'stage4_conditioned.csv').open()):
        enc,dec,k,seed,mode=r['key'].split('_')
        if enc not in ('step','token') or k!='4':continue
        if not ((mode=='B' and (dec in ('standard','qr','pod','direct') or (enc=='token' and dec=='tuned')))
                or (mode=='C' and enc=='step' and dec in ('qr','pod','direct','standard'))):continue
        path=R/r['path']
        assert sha(path)==r['sha256']
        yield path.parent


def history(path):
    hist=json.loads((path/'history.json').read_text())
    return hist,min(hist,key=lambda r:r['mae'])['epoch']


def frame(dec,snap):
    if dec not in ADAPT:
        return snap['T'].double(),None,None
    P,z=snap['base'].double(),snap['z'].double()
    if dec in ('warp','identity'):
        u=torch.arange(8,dtype=z.dtype)/7
        t=warp(u,z)
        return cubic(P,t),t-u,None
    T,d=deform(P,z,dec=='conditioned')
    return T,None,d
