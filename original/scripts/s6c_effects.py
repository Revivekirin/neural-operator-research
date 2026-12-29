"""Secondary descriptive effects. Never use for scene or checkpoint selection."""
from s6c_stats import *
from scipy.stats import rankdata
def main():
 df=pd.read_csv(D/'episodes.csv')
 robot=pd.read_csv(T/'stage6c_robot_init.csv')
 rng=np.random.default_rng(60630)
 tasks=pd.read_csv(T/'stage6c_task_mechanism.csv')
 out=[];srows=[];props=[];ass=[]
 for panel,f in df.groupby('panel'):
    wide=f.pivot(index='key',columns='model',values='success')
    valid=wide.dropna(subset=models)
    if valid.empty:continue
    h=valid[models[1:]].values
    m=rankdata([registry()[k]['mae'] for k in models[1:]])
    m-=m.mean()
    rho=[]
    for i in range(100):
        q=rankdata(h[rng.integers(len(h),size=(100,len(h)))].mean(axis=1),axis=1)
        q-=q.mean(1,keepdims=True)
        v=np.linalg.norm(q,axis=1)>0
        rho.extend((q[v]@m/np.linalg.norm(m)/np.linalg.norm(q[v],axis=1)).tolist())
    if rho:ass.append(dict(panel=panel,n=len(h),rho=spearmanr(h.mean(0),m).statistic,lo=np.quantile(rho,.025),hi=np.quantile(rho,.975),valid=len(rho)))
    for a,b in [(adapt,pod),(adapt,qr),(adapt,direct),(adapt,original),(qr,standard)]:
        meta=f[f.model==a].set_index('key')
        v=meta.loc[valid.index,['suite','base','category','difficulty','horizon']].copy()
        v['delta']=valid[a]-valid[b]
        tp=v.groupby(['suite','base']).delta.mean()
        x=tasks[(tasks.model==original)&(tasks.panel==panel)].set_index(['suite','base'])
        for prop in ['horizon','tcp_m','variation','contact_steps','grasp_onsets','first_grip','stagnation','recovery','task_mae']:
            y=pd.concat([x[prop],tp],axis=1).dropna()
            if len(y)>2 and y.nunique().min()>1:props.append(dict(panel=panel,left=a,right=b,property=prop,n=len(y),rho=spearmanr(y.iloc[:,0],y.delta).statistic))
        for group in [['category'],['category','difficulty'],['suite']]:
            for g,z in v.groupby(group,dropna=False):
                wins=int((z.delta==1).sum());loss=int((z.delta==-1).sum())
                qs=rng.multinomial(len(z),[wins/len(z),loss/len(z),1-(wins+loss)/len(z)],10000)
                lo,hi=np.quantile((qs[:,0]-qs[:,1])/len(z),[.025,.975])
                out.append(dict(panel=panel,left=a,right=b,dimension='/'.join(group),level=str(g),n=len(z),wins=wins,losses=loss,delta=z.delta.mean(),lo=lo,hi=hi,p=test(wins,loss)))
        if b in (pod,qr,direct) and a==adapt:
            pairs=[(a.replace('_42_',f'_{i}_'),b.replace('_42_',f'_{i}_')) for i in (42,43,44)]
            if any(k not in wide for pair in pairs for k in pair):continue
            z=pd.concat([wide[i]-wide[j] for i,j in pairs],axis=1).dropna().values
            if not len(z):continue
            values=[]
            for i in range(100):
                sample=z[rng.integers(len(z),size=(100,len(z)))].mean(1)
                values.extend(np.take_along_axis(sample,rng.integers(3,size=(100,3)),axis=1).mean(1))
            lo,hi=np.quantile(values,[.025,.975])
            srows.append(dict(panel=panel,left=a,right=b,n=len(z),seed42=z[:,0].sum(),seed43=z[:,1].sum(),seed44=z[:,2].sum(),mean=z.mean(),lo=lo,hi=hi))
 d=pd.DataFrame(out)
 d['holm']=holm(d);put(d,'subgroups')
 put(pd.DataFrame(ass),'mae_correlation')
 put(pd.DataFrame(props),'effect_associations')
 if srows:put(pd.DataFrame(srows),'seed_contrasts')
 if robot.tcp_displacement.notna().any():
    robot['tcp_bin']=pd.cut(robot.tcp_displacement,[-1,.025,.05,.1,np.inf],labels=['0-25mm','25-50mm','50-100mm','>100mm'])
    put(ci(robot.groupby(['model','tcp_bin'],observed=True).success.agg(n='size',success='sum',rate='mean').reset_index()),'robot_bins')
if __name__=='__main__':main()
