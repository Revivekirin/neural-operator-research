"""Paired analyses. Never pool seed replicas as independent observations."""
from s6_check import *
from collections import defaultdict
from scipy.stats import spearmanr,binomtest
import statistics


def read(p):
    with p.open() as f:return list(csv.DictReader(f))


def ci(x,keys=None):
    # Paired bootstrap resampling the same scene for all models and seeds.
    x=np.asarray(x,float)
    if keys is not None:
        labels,idx=np.unique(keys,return_inverse=True)
        counts=np.bincount(idx)
        totals=np.bincount(idx,weights=x)
    else:
        totals=x
        counts=np.ones_like(x)
    draw=np.random.default_rng(60717).integers(len(totals),size=(10000,len(totals)))
    return np.percentile(totals[draw].sum(1)/counts[draw].sum(1),[2.5,97.5])


def stats(x,keys):
    lo,hi=ci(x)
    tl,th=ci(x,keys)
    return dict(estimate=np.mean(x),lo=lo,hi=hi,task_lo=tl,task_hi=th)


def nominal(k):
    roots=['s3_repeat','s41','s42','s43','s6/nominal']
    for root in roots:
        directory=R/'experiments'/root/'episodes'
        stored='adaptive_4_20_8' if root=='s43' and weights[k].get('continuous') else k
        paths=[directory/f"{stored}__{r['key']}.npz" for r in nominal_rows]
        if all(p.exists() for p in paths):
            outcomes=[]
            for r,path in zip(nominal_rows,paths):
                z=raw(path)
                assert z['meta']['key']==r['key']
                if stored!=k:
                    assert z['meta']['model']=='adaptive_4' and z['meta']['checkpoint']==weights[k]['sha256']
                else:assert z['meta']['model']==k
                reference=raw(R/'experiments/s3_repeat/episodes'/f"original__{r['key']}.npz")
                np.testing.assert_array_equal(reference['initial'],z['initial'])
                np.testing.assert_allclose(reference['post'],z['post'],rtol=0,atol=1e-9)
                outcomes.append(check(path,True))
                nom_audit.append(dict(model=k,scene=r['key'],trace=str(path.relative_to(R)),sha256=sha(path),success=outcomes[-1]))
            return sum(outcomes)
    return ''


def subset_rows(groups,info,outcome,records,label):
    for g in sorted(set(groups)):
        ii=[i for i,t in enumerate(groups) if t==g]
        x=outcome[ii]
        lo,hi=ci(x)
        records.append(dict(**info,**{label:g},success=int(x.sum()),n=len(x),rate=x.mean(),lo=lo,hi=hi))


def contrast(h,l,r,series,store=True):
    a,b=series[l],series[r]
    gap=a-b
    summary=dict(panel=panel,interval=interval,hypothesis=h,left=l,right=r,n=len(a),
        both=int((a*b).sum()),wins=int((gap>0).sum()),losses=int((gap<0).sum()),neither=int(((1-a)*(1-b)).sum()),
        **stats(gap,tasks))
    discord=summary['wins']+summary['losses']
    summary['mcnemar_exact_p']=binomtest(summary['wins'],discord,.5).pvalue if discord else 1.
    # Simultaneous 97.5% Clopper-Pearson bounds on total discordance and
    # conditional win share give a conservative 95% confidence set for p10-p01.
    total=binomtest(discord,len(a)).proportion_ci(confidence_level=.975)
    sign=binomtest(summary['wins'],discord).proportion_ci(confidence_level=.975) if discord else (0.,1.)
    limits=[p*(2*q-1) for p in total for q in sign]
    summary.update(exact_bound_lo=min(limits),exact_bound_hi=max(limits))
    if store:
        comparisons.append(summary)
        for i,k in enumerate(keys):
            pairs.append(dict(panel=panel,interval=interval,hypothesis=h,left=l,right=r,scene=k,
                      category=cats[i],task=tasks[i],left_success=int(a[i]),right_success=int(b[i]),difference=int(gap[i])))
    return summary


if __name__=='__main__':
    offline={r['key']:float(r['mae']) for r in read(tables/'stage2b_prediction.csv') if r['target']=='expert'}
    offline.update({r['key']:float(r['mae']) for r in read(tables/'stage4_conditioned.csv') if r['mode']=='B'})
    offline.update({k:float(r['mae']) for k,r in weights.items() if 'mae' in r})
    nominal_rows=read(tables/'C_nominal.csv')
    rows=read(D/'episodes.csv')
    nom_audit=[]
    nom={k:nominal(k) for k in sorted({r['model'] for r in rows})}
    data=defaultdict(dict)
    for r in rows:
        data[r['panel'],int(r['stride']),r['model']][r['key']]=r
    geom={(r['model'],int(r['stride']),r['key']):r for r in read(D/'geometry.csv')}
    summary,category,taskrows,comparisons,pairs,seeds,mechanism,assoc,temporal=[],[],[],[],[],[],[],[],[]
    multi=[]
    panels={}
    for panel in ('pilot','confirm'):
        keys=[q['key'] for q in plan[panel]]
        tasks=[cases[k]['suite']+'/'+cases[k]['original'] for k in keys]
        cats=[cases[k]['category'] for k in keys]
        for interval in (8,4):
            series={}
            for (pn,st,k),rr in sorted(data.items()):
                if (pn,st)!=(panel,interval) or set(rr)!=set(keys):continue
                x=np.array([int(rr[i]['success']) for i in keys])
                series[k]=x
                seed=next((s for s in (42,43,44) if str(s) in k.split('_')),'')
                info=dict(panel=panel,interval=interval,model=k,seed=seed,training='frozen' if k=='original' else 'B')
                desc=dict(**info,success=int(x.sum()),n=len(x),**stats(x,tasks),nominal20=nom[k],val_mae=offline[k],
                    queries=sum(int(r['queries']) for r in rr.values()),
                    median_episode_head_ms=np.median([float(r['head_ms']) for r in rr.values()]),
                    median_episode_query_ms=np.median([float(r['query_ms']) for r in rr.values()]),
                    checkpoint_sha256=weights[k]['sha256'])
                summary.append(desc)
                subset_rows(cats,info,x,category,'category')
                subset_rows(tasks,info,x,taskrows,'task')
                g=[geom[k,st,i] for i in keys if (k,st,i) in geom]
                fields=['condition','effective_rank','coeff_norm','basis_change','span_rank']
                mechanism.append(dict(**info,success=int(x.sum()),val_mae=offline[k],
                    **{a:np.mean([float(r[a]) for r in g]) if g else '' for a in fields},
                    events=sum(int(r['events']) for r in rr.values()),
                    events_per_100_steps=100*sum(int(r['events']) for r in rr.values())/sum(int(r['steps']) for r in rr.values()),
                    failures=json.dumps(Counter(r['phase'] for r in rr.values() if r['success']=='0'))))
            if not series:continue
            panels[panel,interval]=series
            tests=[]
            for enc in ('step','token'):
                for s in (42,43,44):
                    qr=f'{enc}_qr_4_{s}_B'
                    for label,dec in [('H1','standard'),('H2','pod'),('control','direct')]:
                        tests.append((label,qr,f'{enc}_{dec}_4_{s}_B'))
            for k in plan['adaptive']:
                tests.append(('H3',k,'step_qr_4_42_B'))
            for k in series:
                if k in plan['adaptive'] or weights[k].get('continuous'):
                    tests.append(('adaptive_direct',k,'step_direct_4_42_B'))
                    tests.append(('adaptive_mlp',k,'step_B_42'))
                    tests.append(('adaptive_pod',k,'step_pod_4_42_B'))
                if weights[k].get('continuous'):
                    tests.append(('H4_grid',k,'step_qr_4_42_B'))
                if k not in plan['additional']:
                    if k!='original':tests.append(('reference',k,'original'))
                    if k not in ['original','step_B_42']:tests.append(('H6',k,'step_B_42'))
            tests.append(('warp_vs_identity','step_warp_4_42_B','step_identity_4_42_B'))
            for h,l,r in tests:
                if l in series and r in series:contrast(h,l,r,series)
            if interval==8:
                for family in plan['primary'][6:]:
                    names=[family.replace('_42_',f'_{s}_') for s in (42,43,44)]
                    if not all(k in series for k in names):continue
                    a=np.array([series[k] for k in names])
                    seeds.append(dict(panel=panel,family=family.replace('_42_','_'),n_scenes=a.shape[1],
                        seed42=a[0].sum(),seed43=a[1].sum(),seed44=a[2].sum(),seed_sd=a.mean(1).std(ddof=1),
                        disagree_scenes=int((np.ptp(a,axis=0)>0).sum()),**stats(a.mean(0),tasks)))
                for enc in ('step','token'):
                    for h,ref in [('H1','standard'),('H2','pod')]:
                        names=[(f'{enc}_qr_4_{s}_B',f'{enc}_{ref}_4_{s}_B') for s in (42,43,44)]
                        if all(k in series for pair in names for k in pair):
                            delta=np.array([series[l]-series[r] for l,r in names])
                            multi.append(dict(panel=panel,hypothesis=h,encoder=enc,seed42=delta[0].sum(),
                                seed43=delta[1].sum(),seed44=delta[2].sum(),**stats(delta.mean(0),tasks)))
                for label,names in [('primary_B',plan['primary'][1:]),('factorial',plan['primary'][6:])]:
                    if not all(k in series for k in names):continue
                    mae=[offline[k] for k in names]
                    hits=np.stack([series[k] for k in names])
                    from scipy.stats import rankdata
                    draw=np.random.default_rng(60717).integers(len(keys),size=(10000,len(keys)))
                    ra=rankdata(mae)
                    rb=rankdata(hits[:,draw].sum(-1).T,axis=1)
                    ra=ra-ra.mean()
                    rb=rb-rb.mean(1,keepdims=True)
                    denom=np.linalg.norm(rb,axis=1)*np.linalg.norm(ra)
                    valid=denom>0
                    rho=(rb[valid]@ra)/denom[valid]
                    assoc.append(dict(panel=panel,scope=label,models=len(names),rho=spearmanr(mae,hits.mean(1)).statistic,
                        lo=np.percentile(rho,2.5),hi=np.percentile(rho,97.5),valid_draws=len(rho)))
        if (panel,4) in panels:
            full=panels[panel,8]
            short=panels[panel,4]
            change={k:short[k]-full[k] for k in short if k in full}
            for k,v in change.items():
                contrast('H4_stride',k+'@4',k+'@8',{k+'@4':short[k],k+'@8':full[k]})
                if 'step_qr_4_42_B' not in change:continue
                temporal.append(dict(panel=panel,model=k,delta_4_minus_8=int(v.sum()),**stats(v,tasks),
                    **{'relative_'+a:b for a,b in stats(v-change['step_qr_4_42_B'],tasks).items()}))
    for path,results in [(tables/'stage6_ood.csv',summary),(tables/'stage6_paired_outcomes.csv',pairs),
        (tables/'stage6_category_results.csv',category),(tables/'stage6_task_results.csv',taskrows),
        (tables/'stage6_seed_results.csv',seeds),(tables/'stage6_mechanism.csv',mechanism),
        (tables/'stage6_contrasts.csv',comparisons),(D/'seed_contrasts.csv',multi),(D/'nominal.csv',nom_audit),
        (D/'association.csv',assoc),(D/'temporal.csv',temporal)]:
        if results:write(path,results)
    print('complete cells',len(summary),'traces',sum(r['n'] for r in summary),'available',len(rows))
