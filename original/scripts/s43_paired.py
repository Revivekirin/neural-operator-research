"""Paired episode bootstrap conditional on the three trained seeds."""
from s43_metrics import *


def main():
    data=load(D/'targets0.pt')
    m=data['m'].numpy()
    y=data['e'].numpy()[:,:,:3]
    scales,offset=decode_stats()
    ref=50*(y*scales+offset)
    rows=json.loads((R/'manifests/s1b_v1/validation.json').read_text())['episodes']
    eid=np.repeat(np.arange(len(rows)),[int(r['chunks']) for r in rows])
    assert len(rows)==168 and len(eid)==len(y)
    ok=m.all(1)
    held=np.array([1,3,5])
    keep=np.array([0,2,4,6,7])
    weights=np.random.default_rng(43).multinomial(len(rows),np.ones(len(rows))/len(rows),size=5000)
    report=[]
    for split in ('held','coarse'):
        for kind in ('fixed','adaptive'):
            for k in (2,4):
                def scores(v):
                    if split=='coarse':
                        error=(v-ref[ok]).reshape(-1,3)
                        labels=np.repeat(eid[ok],8)
                    else:
                        mask=m[:,held+1]
                        error=(v-ref[:,held])[mask]
                        labels=np.broadcast_to(eid[:,None],mask.shape)[mask]
                    sse=np.bincount(labels,weights=(error**2).sum(1),minlength=len(rows))
                    n=3*np.bincount(labels,minlength=len(rows))
                    return np.sqrt((weights@sse)/(weights@n))
                gaps=[]
                for seed in (42,43,44):
                    p=load(D/'predictions'/f'{kind}_{k}_{seed}_{split}.pt')['p'].numpy()
                    cmd=50*(scales*p[:,:,:3]+offset)
                    if split=='coarse':
                        model=cmd[ok]
                        baseline=resample(model.reshape(-1,4,2,3).sum(2),8,'natural_cubic')
                    else:
                        model=cmd[:,held]
                        baseline=interpolate((keep+.5)*DT,cmd[:,keep],(held+.5)*DT,'natural_cubic')
                    gaps.append(scores(model)-scores(baseline))
                gap=np.mean(gaps,axis=0)
                lo,hi=np.percentile(gap,[2.5,97.5])
                report.append(dict(split=split,kind=kind,k=k,bootstrap_mean_mm=gap.mean(),p025_mm=lo,p975_mm=hi))
    write(D/'bootstrap.csv',report)


if __name__=='__main__':
    main()
