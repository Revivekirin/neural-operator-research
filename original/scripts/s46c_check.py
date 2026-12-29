from s46c_fit import *
from s46c_freeze import verify
import hashlib
spec=verify()
# No learned torque must recover the nominal mechanical trajectory.
i=np.array([np.where(L==l)[0][0] for l in [40,80,160]])
coef=coeffs(D/'coeff.npz')
sub=tuple(m[i] for m in coef[:-1])+(coef[-1],)
from models.mechanical_causal_operator import torque
p,flags=torque(torch.zeros(3,160,23),tensor(X[i]),tensor(commands(U[i],H[i])),sub)
ref=np.load(D/'pred/A.npy',mmap_mode='r')[i]
error=np.abs(p.numpy()-ref)[valid[i]]
print('zero torque correction max difference',error.max())
assert error.max()<1e-4
for f in (B/'checkpoint.sha256',D/'raw.sha256'):
    for line in f.read_text().splitlines():
        h,p=line.split();assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
assert len(list(C.glob('*.pt')))==180
print('verified',len(spec['models']))
