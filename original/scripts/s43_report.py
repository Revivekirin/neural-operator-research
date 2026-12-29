"""Append the verified rollout tables to the Stage 4-3 interpretation."""
from s43_analysis import read
from s43_metrics import R,D,np
rows=read(R/'tables/stage4_integrated_rollouts.csv')
assert len(rows)==8 and all(int(r['episodes'])==20 for r in rows)
out=[]
out.append('|모델|Hz|재계획 간격|성공|추론 횟수|평균 목표 크기 mm|평균 TCP 이동 mm|병진 포화 스텝|')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|')
for r in rows:
    out.append(f"|{r['model']}|{r['hz']}|{r['replan_s']} s|{r['success']}/20|{r['queries']}|{float(r['mean_target_norm_mm']):.2f}|{float(r['mean_tcp_step_mm']):.2f}|{r['saturated_steps']}/{r['steps']}|")
out.append(f"""
총 160개 신규 에피소드에서 {sum(int(r['queries']) for r in rows):,}회 추론했다. 실행 명령과 독립 디코딩의 최대 차이는 {max(float(r['max_decode_error']) for r in rows):.3g}이었다. 시간은 매 제어기 목표 갱신 시점에 검증했고, 측정된 OSC 목표 변위와 입력 클리핑 공식의 일치도 확인했다. 평균 크기는 스텝별 3차원 벡터 노름의 평균이다. 포화 스텝은 병진 축 중 하나 이상에서 OSC 입력 절댓값이 1을 넘은 경우다.

![제어기 목표와 TCP 이동](../diagnostics/stage4_integrated/execution.png)
""")
for variant in ('20_4','10_4'):
    rr=[r for r in read(D/'interventions.csv') if r['variant']==variant]
    assert len(rr)==20
    print(variant,'initial',max(float(r['tcp_initial_mm']) for r in rr),'first',max(float(r['first_plan_max']) for r in rr),
          'grip',sum(int(r['gripper_pair_disagreements']) for r in rr),'rot',sum(int(r['rotation_clip']) for r in rr))
p=R/'reports/stage4_integrated.md'
text=p.read_text().split('|모델|Hz|')[0]
marker='## 6. 판정과 재현'
_,sep,tail=p.read_text().partition(marker)
p.write_text(text.rstrip()+'\n\n'+'\n'.join(out)+'\n'+sep+tail)
