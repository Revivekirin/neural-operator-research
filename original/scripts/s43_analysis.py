from s43_metrics import *


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def aggregate(rows,groups,metrics):
    from collections import defaultdict
    buckets=defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in groups)].append(r)
    result=[]
    for group,rr in sorted(buckets.items()):
        row=dict(zip(groups,group))
        row['n']=len(rr)
        for k in metrics:
            x=[float(r[k]) for r in rr if r.get(k,'')!='']
            row[k]=np.mean(x) if x else ''
            row[k+'_sd']=np.std(x,ddof=1) if len(x)>1 else ''
        result.append(row)
    return result


def main():
    models=read(R/'tables/stage4_integrated.csv')
    assert len(models)==105
    summary=aggregate(models,['origin','split','kind','rank'],['mae','rmse','xyz_mae','xyz_rmse_mm','clipped_xyz_rmse_mm'])
    write(D/'means.csv',summary)
    transfer=read(D/'transfer.csv')
    index={r['key']:r for r in models}
    for r in transfer:
        r.update({k:index[r['key']][k] for k in ('kind','rank','seed')})
    tr=aggregate(transfer,['experiment','kind','rank','method'],['mae_mm','rmse_mm','coarse_rmse_mm'])
    write(D/'transfer_means.csv',tr)
    # Quantify the difference between plausible 16-bin measures with the same eight totals.
    scale,offset=decode_stats()
    valid=load(D/'targets0.pt')['m'].numpy().all(1)
    diff=[]
    for r in models:
        if r['split']!='full' or r['kind'] not in ('fixed','adaptive'):continue
        z=load(D/'predictions'/(r['key']+'.pt'))
        a=M(8).T@z['T'][valid].numpy().astype(float)
        c=z['coeff'][valid].numpy().astype(float)
        dense=50*((M(16)@a@c)*scale[valid]+.5*offset[valid])
        original=50*((M(8)@a@c)*scale[valid]+offset[valid])
        linear=resample(original,16,'linear')
        spline=resample(original,16,'natural_cubic')
        diffs=np.linspace(0,H,161)
        v=50*((rate(torch.tensor(diffs)).numpy()@a@c)*scale[valid]+offset[valid]/DT)
        diff.append(dict(key=r['key'],fine_vs_hold_mm=rms(dense-linear),fine_vs_spline_mm=rms(dense-spline),
            rate_start_rms_mm_s=rms(v[:,0]),rate_end_rms_mm_s=rms(v[:,-1]),
            rate_slope_rms_mm_s2=rms(np.diff(v,axis=1)/(H/160))))
    write(D/'fine_disagreement.csv',diff)
    # Per-position error on native validation targets, never padded targets.
    mask=load(D/'targets0.pt')['m'].numpy()
    ref=load(D/'targets0.pt')['e'].numpy()[:,:,:3]
    positions=[]
    for r in models:
        z=load(D/'predictions'/(r['key']+'.pt'))
        d=50*(z['p'].numpy()[:,:,:3]-ref)*scale
        for i in range(8):
            v=d[mask[:,i],i]
            positions.append(dict(key=r['key'],slot=i,start_s=i*DT,end_s=(i+1)*DT,
                n=len(v),rmse_mm=rms(v),mae_mm=np.abs(v).mean()))
    write(D/'pointwise.csv',positions)


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
