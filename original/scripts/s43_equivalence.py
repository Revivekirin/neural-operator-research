"""Fixed linear lift on the same coarse predictions, including cross-model controls."""
from s43_analysis import read
from s43_metrics import *

torch.set_num_threads(1)
data=load(D/'targets0.pt')
valid=data['m'].numpy().all(1)
scale,offset=decode_stats()
scale,offset=scale[valid],offset[valid]
target=50*(data['e'].numpy()[valid,:,:3]*scale+offset)
pairs=[]
for r in read(R/'tables/stage4_integrated.csv'):
    if r['split']!='coarse':continue
    z=load(D/'predictions'/(r['key']+'.pt'))
    pred=50*(z['p'][valid,:,:3].double().numpy()*scale+offset)
    coarse=pred.reshape(-1,4,2,3).sum(2)
    for k in (2,4):
        lift=M(8)[:,:k]@np.linalg.pinv(M(4)[:,:k])
        y=lift@coarse
        pairs.append(dict(key=r['key'],k=k,rmse_mm=rms(y-target),
            model_diff_max_mm=float(np.max(abs(y-pred))),
            coarse_diff_max_mm=float(np.max(abs(y.reshape(-1,4,2,3).sum(2)-coarse)))))
        if r['kind']=='fixed' and int(r['rank'])==k:
            assert pairs[-1]['model_diff_max_mm']<2e-5
write(D/'discrete_lift.csv',pairs)
np.savez(D/'basis.npz',**{f'grid{n}':M(n) for n in (4,8,16)},
         lift=M(8)[:,:4]@np.linalg.inv(M(4)[:,:4]))
