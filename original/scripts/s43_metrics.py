"""Native measured labels and conservative time transfer. No 16-bin labels."""
from s43_panel import R,D,C,json
import csv,sys
import numpy as np
from scipy.interpolate import CubicSpline,interp1d
import torch
sys.path.insert(0,str(R))
from models.integrated_operator import integral,rate,DT,H
from s3_verify import S


def write(path,rows):
    with path.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def decode_stats():
    rows=json.loads((R/'manifests/s1b_v1/validation.json').read_text())['episodes']
    stats=[S[r['suite']+'_no_noops']['action'] for r in rows for _ in range(int(r['chunks']))]
    lo,hi=[np.array([s[k][:3] for s in stats])[:,None] for k in ('q01','q99')]
    return (hi-lo+1e-8)/2,lo+(hi-lo+1e-8)/2


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def M(n):
    return integral(torch.linspace(0,H,n+1,dtype=torch.double)).numpy()


def quadrature(n):
    x,w=np.polynomial.legendre.leggauss(12)
    pts=(np.arange(n)[:,None]+(x+1)/2)*H/n
    return np.einsum('j,ijk->ik',w,rate(torch.tensor(pts)).numpy())*H/(2*n)


def interpolate(x,y,t,method):
    if method=='linear':
        return interp1d(x,y,axis=1)(t)
    return CubicSpline(x,y,axis=1,bc_type='natural')(t)


def resample(d,n,method):
    # Differencing interpolated cumulative measures preserves every input bin total.
    m=d.shape[1]
    x=np.linspace(0,H,m+1)
    t=np.linspace(0,H,n+1)
    cum=np.concatenate([np.zeros_like(d[:,:1]),d.cumsum(1)],1)
    return np.diff(interpolate(x,cum,t,method),axis=1)


def temporal(key,method,bins,ref,cond=None,quad=None):
    d=bins[8]
    rows=[]
    for n,p in bins.items():
        y=ref if n==8 else ref.reshape(-1,4,2,3).sum(2) if n==4 else None
        row=dict(key=key,method=method,bins=n,seconds=H/n,complete=len(p),
            interval_rmse_mm=rms(p-y) if y is not None else '',
            cumulative_rmse_mm=rms((p-y).cumsum(1)) if y is not None else '',
            edge_rmse_mm=rms((p-y)[:,[0,-1]]) if y is not None else '',
            osc_saturation_fraction=np.mean(abs(p)>50),
            rate_diff_rms_mm_s=rms(np.diff(p*n/H,axis=1)),
            end_total_max_mm=np.max(abs(p.sum(1)-d.sum(1))),
            pair_max_mm=np.max(abs(p-bins[n*2].reshape(len(p),n,2,3).sum(2))) if n<16 else '',
            cumulative_max_mm=np.max(abs(p.cumsum(1)-bins[16].cumsum(1)[:,16//n-1::16//n])),
            condition_mean=np.mean(np.linalg.cond(cond[n])) if cond else '',
            quadrature_max_mm=quad[n] if quad else '')
        rows.append(row)
    return rows


def main():
    torch.set_num_threads(1)
    data=load(D/'targets0.pt')
    y=data['e'].numpy().astype(float)
    mask=data['m'].numpy()
    ok=mask.all(1)
    assert ok.sum()==3331
    scale,offset=decode_stats()
    ref=50*(y[:,:,:3]*scale+offset)
    summaries,curves,times,transfer=[],[],[],[]
    for p in sorted((D/'predictions').glob('*.pt')):
        key=p.stem
        z=load(p)
        prior=key.startswith('prior_')
        if prior:
            _,_,kind,k,seed,_=key.split('_')
            split='full'
        else:
            kind,k,seed,split=key.split('_')
            curves.extend(dict(key=key,**h) for h in json.loads((C/key/'history.json').read_text()))
        pred=z['p'].numpy().astype(float)
        cmd=50*(pred[:,:,:3]*scale+offset)
        err=(pred-y)[mask]
        rec=dict(key=key,kind=kind,rank=k,seed=seed,split=split,origin='prior' if prior else '4-3',
            epoch=z['epoch'],path=z['source'],sha256=z['hash'],mae=np.abs(err).mean(),
            rmse=rms(err),xyz_mae=np.abs(err[:,:3]).mean(),xyz_rmse_mm=rms((cmd-ref)[mask]),
            clipped_xyz_rmse_mm=rms((np.clip(cmd,-50,50)-np.clip(ref,-50,50))[mask]),
            rot_mae=np.abs(err[:,3:6]).mean(),grip_mae=np.abs(err[:,6]).mean())
        if split=='held':
            ids=np.array([0,2,4,6,7])
            held=np.array([1,3,5])
            use=mask[:,held] & mask[:,held+1]
            for method in ('model','linear','natural_cubic','hold'):
                values=cmd[:,held] if method=='model' else cmd[:,held-1] if method=='hold' else interpolate(
                    (ids+.5)*DT,cmd[:,ids],(held+.5)*DT,method)
                diff=values-ref[:,held]
                transfer.append(dict(key=key,experiment='held',method=method,
                     cells=use.sum(),rmse_mm=rms(diff[use]),mae_mm=np.abs(diff[use]).mean()))
        if split=='coarse':
            coarse=cmd[ok].reshape(-1,4,2,3).sum(2)
            for method in ('model','linear','natural_cubic'):
                a=cmd[ok] if method=='model' else resample(coarse,8,method)
                diff=a-ref[ok]
                transfer.append(dict(key=key,experiment='4to8',method=method,
                    cells=len(a)*8,rmse_mm=rms(diff),mae_mm=np.abs(diff).mean(),
                    coarse_rmse_mm=rms(diff.reshape(-1,4,2,3).sum(2))))
        if 'T' in z:
            T=z['T'].numpy().astype(float)[ok]
            c=z['coeff'].numpy().astype(float)[ok]
            A=M(8).T@T
            B={n:M(n)@A for n in (4,8,16)}
            bins={n:50*((b@c)*scale[ok]+offset[ok]*(8/n)) for n,b in B.items()}
            rec['equiv_fp32_max']=np.max(abs((T@c)-pred[ok,:,:3]))
            rec['equiv_fp64_max']=np.max(abs(B[8]@c-T@c))
            assert rec['equiv_fp32_max']<1e-6 and rec['equiv_fp64_max']<1e-12
            quad={n:np.max(abs(50*((quadrature(n)-M(n))@A@c)*scale[ok])) for n in bins}
            times+=temporal(key,'analytic',bins,ref[ok],B,quad)
            for method in ('linear','natural_cubic'):
                times+=temporal(key,'constant_rate' if method=='linear' else 'cumulative_cubic',
                                {n:resample(cmd[ok],n,method) for n in bins},ref[ok])
        summaries.append(rec)
    write(R/'tables/stage4_integrated.csv',summaries)
    write(R/'tables/stage4_temporal_consistency.csv',times)
    write(D/'transfer.csv',transfer)
    write(D/'curves.csv',curves)
    write(D/'stage6_candidates.csv',[r for r in summaries if r['origin']=='4-3' and r['split']=='full'])
    print(len(summaries),len(times),len(transfer))


if __name__=='__main__':
    main()
