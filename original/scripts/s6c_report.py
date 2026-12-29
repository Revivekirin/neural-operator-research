from s6c_stats import *
from scipy.stats import rankdata
from datetime import datetime,timezone
def table(names,rows):
 return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [names,['---']*len(names),*rows])+'\n'
def read(k):return pd.read_csv(T/('stage6c_'+k+'.csv'))
def pct(a):return f'{100*a:.1f}'
def pp(a):return f'{100*a:+.1f}'
def ref(s,t):return s.replace('libero_','').replace('10','Long')+' '+str(t)
def boot(x):
 rng=np.random.default_rng(60630)
 return np.quantile([rng.choice(x,len(x)).mean() for _ in range(10000)],[.025,.975])
df=pd.read_csv(D/'episodes.csv')
tasks=read('task_mechanism')
c=read('contrasts')
r=read('robot_init')
names=dict(zip(models,['OFT','MLP','Direct','POD','QR','Adaptive','Standard']))
for k in plan['controls']+plan['seeds']:names[k]=k
out=R/'reports'
parts=['# Stage 6-C · 독립 장면 평가']
done=len(df[df.model.isin(models)])
parts.append(f"검증한 주 비교 {done:,} / 12,565개, 남은 주 비교 {12565-done:,}개. 전체 검증 {len(df):,}개. 주 비교는 동결 원본과 Expert B 시드 42다. 새 학습은 하지 않았다. 추가 대조와 시드 43·44는 탐색용이다. 시드별 표에서 n=0인 항목은 미실행이다.")
parts.append(table(['그룹','대상','검증','잔여'],[[g,p,len(df[(df.panel==p)&df.model.isin(plan[g])]),len(plan[p])*len(plan[g])-len(df[(df.panel==p)&df.model.isin(plan[g])])] for g in ['primary','controls','seeds'] for p in ['nominal','ood']]))
parts.append('''## 설계와 검증

기존 Stage 6의 2,164개 궤적과 4,854개 짝 결과를 대조하고 기존 표를 보존했다. 새 분석은 [기존 과제 상세](../tables/stage6_task_detail.csv)와 [기존 변형별 표](../tables/stage6_task_perturbation.csv)에 있다. 과거 결과는 아래 독립 평가에 합산하지 않았다. 독립성의 단위는 새 장면이다. 기존 40개 기본 과제와 훈련 데이터에 등장한 과제가 포함된다.

[매니페스트](../manifests/stage6c_evaluation.json)의 공식 기본 40개 과제별로 초기 상태 인덱스 10 이상을 무작위 순열로 섞어 중복 없는 10개씩 선택했다. Plus에서는 선행 평가와 예비 ID를 제외하고 과제·범주별로 공식 난이도 층의 현재 선택 수가 적은 순으로 무작위 동률을 해소했다. 난이도 누락값은 미상으로 남겼다. 시드는 각 벤치마크 60629다. 각 조합당 5개를 목표로 했으며 조명 변형 Spatial 8, Object 1, Goal 1, Long 7은 각각 4, 4, 4, 3개만 남아 있다. 과제 ID는 0부터 시작한다. 변형 비율이 이전 평가와 달라 원시 평균끼리 직접 비교하기 어렵다.

공식 라이브러리의 태스크, 지시문, BDDL과 초기 상태 해시를 확인했다. OFT 평가 코드와 동일하게 20 Hz, 대기 10스텝, 8스텝 재계획, 256→224 입력, 공식 역정규화와 그리퍼 이진화, 성공 술어 및 Spatial 220, Object 280, Goal 300, Long 520스텝 제한을 적용했다. 미사용 중간 영상 계산은 Stage 6 방식으로 생략했다. 공식 전체 리더보드와 표본 구성이 다르다. 각 NPZ는 임시 파일에서 원자적으로 이동했다. 종료 술어와 명령 재구성, 상태·재계획·행동 배열 길이, 유한값, 동일 장면의 안정화 상태 및 첫 특징을 검증했다. 선택된 56×4096 BF16 특징은 평가 전용이다.

## 성공 수와 과제별 평균

micro는 평가 에피소드 비율, macro는 평가된 과제별 비율의 단순평균이다. 개별 성공률 구간은 이항 Clopper–Pearson 95%다. 주 비교는 동일한 장면을 함께 재표집한 10,000회 백분위 구간과 기본 과제 단위 재표집 구간을 함께 보고한다. 시드는 60630이다. 장면이 같은 과제나 초기 상태를 공유해 의존할 수 있다. 과제 구간을 함께 고려한다.''')
for p in ['nominal','ood']:
 b=read(p)
 parts.append('### '+p+'\n\n'+table(['모델','성공','micro %','macro %','95%'],[[names[q.model],f'{q.success}/{q.n}',pct(q.rate),pct(q.macro),pct(q.lo)+'–'+pct(q.hi)] for q in b.itertuples()]))
parts.append('## Adaptive의 사전 지정 OOD 비교\n\n양측 정확 McNemar 검정 5개를 Holm 보정했다. 승패는 두 모델 중 하나만 성공한 장면 수다. 차이 단위는 %p다. 유의하지 않은 결과로 동등성을 판정할 수 없다.')
parts.append(table(['대조','승/패','차이','장면 95%','과제 95%','보정 p'],[[names[q.right],f'{q.wins}/{q.losses}',pp(q.delta),pp(q.scene_lo)+' ~ '+pp(q.scene_hi),pp(q.task_lo)+' ~ '+pp(q.task_hi),f'{q.holm:.4g}'] for q in c[c.primary].itertuples()]))
for p in ['nominal','ood']:
 b=read(p).set_index('model')
 keys=[k for k in models[1:] if k in b.index]
 rho=spearmanr([registry()[k]['mae'] for k in keys],b.loc[keys].rate).statistic
 parts.append(f'{p}에서 시드 42 교체 헤드 {len(keys)}개의 검증 MAE와 성공률 간 Spearman ρ는 {rho:.3f}다. 모델 수가 적어 탐색적이다.')
parts.append('## 같은 초기 상태에 대한 변형 효과\n\n같은 기본 과제에서 초기 상태 배열의 해시가 일치하고 양쪽 실행이 존재할 때만 연결했다. 변형별 평균 차이는 OOD에서 nominal을 뺀 값이다. 한 nominal을 여러 변형과 연결할 수 있어 독립 시행으로 합산하지 않았다. 물체 구성이 달라진 장면은 대응되지 않을 수 있다.')
d=read('matched_nominal')
parts.append(table(['모델','쌍','고유 nominal','차이 %p'],[[names[k],len(v),v.pair.nunique(),pp(v.delta.mean())] for k,v in d.groupby('model')]))
parts.append('''## 실행과 보존

H200 종료 시각을 제공하는 스케줄러나 환경 변수가 확인되지 않았다. 서버 내부 파일을 외부로 전송하지 않았다. GPU당 최대 6개 워커로 시작했고 각 워커는 원본 백본 하나를 여러 헤드에 공유했다. [상세 기록](../diagnostics/stage6c/episodes.csv)에서 peak_mib는 PyTorch 최대 예약 메모리다. 원시 파일과 모델 및 매니페스트 체크섬을 보존한다. 기존 OFT, LIBERO, Plus, Python 환경 및 검증 데이터는 별도 의존성이다.

    cd /home/jhkim/guest/ManiSkill/vla_adaptive_control/action_operator_research
    sha256sum -c manifests/stage6c_evaluation.sha256
    python scripts/s6c_registry.py
    tmux attach -t stage6c

미완료 작업에 한해 기존 워커 종료 후 아래 명령을 사용한다. 원본 실행은 1개 워커씩 먼저 가동한 뒤 GPU당 5개를 추가했다. 재개 시 여유 메모리에 따라 실행 수가 제한된다.

    tmux new-session -d -s stage6c-retry -c "$PWD" 'N6C=6 bash scripts/s6c_launch.sh retry'
    python scripts/s6c_previous.py
    GPU=0 ./run s6c_offline.py
    bash scripts/s6c_finish.sh

[과제별 해석](stage6c_task_generalization.md) · [과제별 그림 모음](../figures/stage6c/task_heatmaps/atlas.pdf) · [전체 비교](../tables/stage6c_contrasts.csv) · [시드 상세](../tables/stage6c_seed_results.csv)''')
(out/'stage6c_expanded_evaluation.md').write_text('\n\n'.join(parts))
body=['# Stage 6-C · 과제별 일반화','[그림 모음](../figures/stage6c/task_heatmaps/atlas.pdf) · [모든 과제와 변형](../tables/stage6c_task_perturbation.csv) · [과제별 짝 비교](../tables/stage6c_task_paired.csv) · [모델 및 과제별 측정값](../tables/stage6c_task_mechanism.csv)']
body.append('아래 표는 같은 장면에서 두 모델의 결과가 달랐던 과제와 범주를 함께 표시한다. +는 앞 모델만 성공한 횟수, −는 뒤 모델만 성공한 횟수다. 관측 차이는 표현 구조 외에 학습과 폐루프 분포의 영향도 받는다. 과제별 검정은 전체 과제·모델 쌍·패널에 Holm 보정을 적용했다. 각 범주가 3~5개로 작아 범주별 차이는 탐색용이다.')
x=df[df.panel=='ood']
for a,b in [(adapt,original),(adapt,pod),(adapt,qr),(adapt,direct),(qr,standard)]:
 z=x[x.model==a].merge(x[x.model==b][['key','success']],on='key',suffixes=('','_ref'))
 z['diff']=z.success-z.success_ref
 body.append('## '+names[a]+' − '+names[b])
 body.append(table(['범주','장면','승','패','차이 %p'],[[g,len(f),(f['diff']>0).sum(),(f['diff']<0).sum(),pp(f['diff'].mean())] for g,f in z.groupby('category')]))
 rows=[]
 for (s,t),f in z.groupby(['suite','base']):
    w=f['diff']
    if not w.abs().sum():continue
    delta=', '.join(f'{c} +{(q["diff"]>0).sum()} −{(q["diff"]<0).sum()}' for c,q in f.groupby('category') if q['diff'].abs().sum())
    rows.append([ref(s,t),labels[s,t],f'{(w>0).sum()}/{(w<0).sum()}',len(f),delta])
 body.append(table(['과제','기본 지시문','승/패','n','불일치'],rows))
body.append('## 로봇 초기 상태\n\n[세부 궤적 지표](../tables/stage6c_robot_init.csv)에서 초기 변위는 같은 초기 배열의 nominal 실행과 비교한다. TCP 거리는 m, 관절 벡터 차이의 노름은 rad다. 20스텝 누적 이동 5mm 미만을 정체로, 그 뒤 누적 3cm 초과 이동을 재이동으로 정의했다. 재이동은 목표 달성을 보장하지 않는다.')
body.append(table(['모델','성공','TCP 변위 중앙값','관절 차이 중앙값','정체','재이동','재파지'],[[names[k],f'{v.success.sum()}/{len(v)}',f'{v.tcp_displacement.median():.3f}',f'{v.joint_displacement.median():.3f}',v.stagnant.sum(),v.resumed.sum(),v.regrasp.sum()] for k,v in r.groupby('model')]))
body.append('''## 행동과 표현 진단

실행 시간은 시뮬레이션 스텝을 20으로 나눈 값이다. TCP 경로는 거리의 합, 행동 변화량은 그리퍼를 제외한 6축 명령의 연속 차이 노름 평균이다. 선속도와 회전 명령이 섞인 기술 지표다. 접촉 스텝은 시뮬레이터 전체 접촉이 존재한 시점이며 로봇과 목표 물체 사이의 접촉만을 뜻하지 않는다. 파지는 물체별 검사로 측정했다. 목표 재파지는 In/On 술어에서 대상이 확인되는 경우에만 의미가 있다. 그리퍼 시점은 첫 명령 전환 스텝이며 전환이 없으면 결측이다. 성공하면 일찍 종료되므로 실행 시간과 경로 길이는 결과에도 영향을 받는다.

과제 MAE는 기존 전문가 validation의 유효 시점에서 다시 계산했다. oracle 및 부분공간 내 RMSE, 조건수와 기저 투영행렬 변화량은 기존 모델별 진단으로 과제별로 새로 측정한 값이 아니다. [탐색적 순위 상관](../tables/stage6c_associations.csv)은 같은 모델 내 과제별 지표와 성공률 사이의 관계다. 과제 속성의 인과 효과나 필수 접촉 난이도를 직접 추정하지 않는다.''')
ass=read('associations')
props=['task_mae','horizon','tcp_m','variation','first_grip','stagnation','recovery','contact_steps','grasp_onsets']
body.append(table(['OOD ρ',*props],[[names[k],*[f'{q.iloc[0]:.2f}' if len(q:=a[a.property==prop].rho) else 'N/A' for prop in props]] for k,a in ass[ass.panel=='ood'].groupby('model')]))
(out/'stage6c_task_generalization.md').write_text('\n\n'.join(body))
extra=['## 보충 진단']
q=read('mae_correlation')
extra.append(table(['패널','주 교체 모델의 MAE와 성공률 ρ','장면 재표집 95%'],[[a.panel,f'{a.rho:.3f}',f'{a.lo:.3f} ~ {a.hi:.3f}'] for a in q.itertuples()]))
extra.append('순위 상관의 구간은 모델 6개를 고정하고 대응 장면만 재표집했다. 검증 오차가 작을수록 성공률이 높다면 음의 관계가 예상된다. 모델 목록이 바뀔 때의 불확실성은 포함하지 않는다.')
w=tasks[tasks.panel=='ood'].groupby('model').first()
extra.append(table(['주 모델','oracle RMSE','in-span RMSE','조건수','투영 변화량','OOD 성공'],[[names[k],*[f'{w.loc[k,j]:.4f}' if pd.notna(w.loc[k,j]) else 'N/A' for j in ['oracle_rmse','in_span_rmse','condition','projector_fro']],int(df[(df.model==k)&(df.panel=='ood')].success.sum())] for k in models]))
extra.append('투영 변화량은 기존 오프라인 진단의 기준 기저 대비 값이다. 고정 기저도 기준과 다르면 0보다 클 수 있다. Adaptive는 POD보다 oracle 오차가 작으나 부분공간 내 오차는 다소 크다. 두 성분이 함께 바뀌므로 성공 차이를 기저의 표현력만으로 설명하기 어렵다.')
if len(r):
 z=r[r.model==original].dropna(subset=['tcp_displacement'])
 if len(z):extra.append(f'로봇 초기 상태에서 동일 초기 배열을 연결한 {len(z)}장면 기준 관절 차이 중앙값은 리셋 직후 {z.reset_joint_displacement.median():.4f} rad, 대기 10스텝 뒤 {z.joint_displacement.median():.4f} rad다. 첫 제어 직전 TCP 변위 중앙값은 {z.tcp_displacement.median()*1000:.1f} mm다. [변위별 결과](../tables/stage6c_robot_bins.csv)에서 변위는 실제 측정값으로 공식 난이도와 별개다.')
extra.append('각 과제에서 OFT의 측정값과 해당 과제의 짝 성공률 차이 간 순위 상관을 계산했다. 아래 표의 양수는 해당 측정값이 클수록 앞 모델의 상대 성과가 높았음을 뜻한다. 목표에 필요한 접촉량과 같은 잠재 속성을 직접 측정하지 않았다. [세부 상관](../tables/stage6c_effect_associations.csv)과 [공식 난이도·범주별 대조](../tables/stage6c_subgroups.csv)는 탐색용이다. 변형 하위집단 검정은 한 가족으로 Holm 보정했다.')
q=read('effect_associations')
extra.append(table(['OOD 차이',*props],[[names[a]+' − '+names[b],*[f'{s.iloc[0]:.2f}' if len(s:=h[h.property==prop].rho) else 'N/A' for prop in props]] for (a,b),h in q[q.panel=='ood'].groupby(['left','right'])]))
if (T/'stage6c_seed_contrasts.csv').exists():
 h=read('seed_contrasts')
 extra.append('동일한 장면에 세 시드가 모두 있는 경우만 사용했다. 시드별 순승 수와 장면·시드 축을 각각 재표집한 평균 차이 및 95% 구간이다. 세 시드만으로 훈련 변동의 분포를 정밀하게 추정하기는 어렵다.')
 extra.append(table(['패널','Adaptive 대조','장면','42','43','44','평균 %p','95%'],[[a.panel,names[a.right],a.n,int(a.seed42),int(a.seed43),int(a.seed44),pp(a.mean),pp(a.lo)+' ~ '+pp(a.hi)] for a in h.itertuples()]))
(out/'stage6c_task_generalization.md').write_text('\n\n'.join(body+extra))
if done==12565:
 summary='''**주 비교에서 Adaptive는 일반 384/400, OOD 997/1,395였다.** 고정 POD와는 OOD에서 36승 38패였다. 고정 QR과는 53승 37패였으나 다섯 가지 사전 비교 중 Holm 보정 후 5% 기준을 통과한 경우는 없다. 원본 및 모든 주 교체 헤드의 일반 성공률은 95.5~96.5%였다. 이 결과는 일반 제어 능력을 유지한다는 기술적 근거로 볼 수 있다. 동등성이나 비열등성 검정은 하지 않았다.

로봇 초기 상태에서 주 모델은 각각 200개 중 56~61개를 해결했다. 특정 기저를 선택하면 공통 취약성이 해소된다는 증거는 부족하다. QR은 표준보다 오프라인 MAE가 낮았으나 OOD에서는 981개 대 994개로 방향이 바뀌었다. 오프라인 최적화 지표만으로 폐루프 성능을 예측하기 어렵다.'''
 assert c[c.primary].holm.min()>.05
 parts.insert(2,summary)
 body.insert(2,'''**Adaptive와 POD의 전체 차이는 2개에 불과했지만 과제별 방향은 달랐다.** 시드 42의 40개 과제 중 Adaptive의 성공 수가 더 많았던 과제는 13개, 적었던 과제는 15개, 같았던 과제는 12개였다. 전체에서 Adaptive는 센서 노이즈에서 POD보다 5개, 언어에서 3개 더 성공했고 배경에서 5개, 카메라와 조명에서 각각 4개 적게 성공했다.

관측 후 차이가 큰 사례를 골라 살펴봤다. Long 6의 흰 머그와 초콜릿 푸딩을 배치하는 과제에서 Adaptive 26/35, POD 23/35, OFT 19/35, QR 18/35였다. POD 대비 추가 성공 수는 언어, 로봇 초기 상태, 센서 노이즈에서 각각 1개였다. 반대로 Spatial 5의 라메킨 위 검은 그릇을 접시로 옮기는 과제에서는 Adaptive 19/35, POD 22/35였다. 배경, 언어, 센서 노이즈에서 각각 1개 적었다. 카메라와 로봇 초기 상태에서는 주 모델 모두 0/5였다. 각각의 차이를 기저 설계의 효과로 일반화하기 어렵다.''')
 parts.append('추가 대조와 훈련 시드 실행은 주 비교 보존 후 같은 작업 경로에서 `PANEL6C=additional N6C=6 bash scripts/s6c_launch.sh extra`로 재개한다. 아카이브 이름이 존재하면 `ARCHIVE6C=stage6c_recheck.tar bash scripts/s6c_finish.sh`로 새 이름을 지정한다.')
 (out/'stage6c_expanded_evaluation.md').write_text('\n\n'.join(parts))
 (out/'stage6c_task_generalization.md').write_text('\n\n'.join(body+extra))
