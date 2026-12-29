"""Render the two Stage 6 reports after the final trace/replay checks."""
from s6_summary import *
from s6_recover import B,identity
from datetime import datetime,timezone

def pct(x):return f'{float(x)*100:+.1f}'
def bounds(r,a='lo',b='hi'):return f"[{pct(r[a])}, {pct(r[b])}]"
def dec(x):return f'{float(x):.3f}'
def table(header,rows):
    lines=['| '+' | '.join(map(str,r))+' |' for r in [header,['---']*len(header),*rows]]
    return '\n'.join(lines)+'\n'

complete=read(tables/'stage6_resume_registry.csv')
assert len(complete)==2164 and all(r['status']=='VERIFIED COMPLETE' for r in complete)
integrity=read(tables/'stage6_integrity.csv')
replay=read(D/'replay.csv')
rawrows=read(D/'episodes.csv')
old=read(B/'stage6_ood.csv')
before=sum(int(r['preserved']) for r in integrity)
new=sum(int(r['newly_completed']) for r in integrity)
prev=sum(int(r['n']) for r in old)
now=datetime.now(timezone.utc)
newtimes=[(R/r['trace']).stat().st_mtime for r in integrity if r['newly_completed']=='1']
elapsed=max(newtimes)-datetime(2026,12,29,6,58,29,tzinfo=timezone.utc).timestamp()
out=R/'reports'
(out/'stage6_recovery.md').write_text(f"""# Stage 6 복구 및 무결성 기록

**완료.** OOD {len(complete):,}개를 검증했다. 복구 전 {before}개를 그대로 보존했고 {new:,}개를 추가 실행했다. 잔여 0개, 남은 평가 시간 0분이다. 복구 전후의 모든 기존 궤적 SHA-256이 일치한다. [개별 작업 상태](../tables/stage6_resume_registry.csv) · [무결성 표](../tables/stage6_integrity.csv)

## 중단 상태와 재개

2026-12-29 06:56 UTC에 H200 4장의 사용량은 모두 0 MiB, 사용률은 0%였다. Stage 6 부모와 워커, 관련 nohup 실행, 이전 tmux 세션 및 활성 에피소드 잠금이 없었다. 마지막 로그는 06:54 UTC에 멈췄고 재확인 중 파일 수는 변하지 않았다. 복구해 이어 받은 실행 중 워커는 0개였다. 기존 워커나 다른 사용자의 프로세스에 종료 신호를 보내지 않았다.

기존 매니페스트 SHA-256은 `{digest}`이며 재생성하지 않았다. 최초 상태는 완료 789개, 비활성 잠금이 남은 중단 24개, 미시작 1,235개였다. 이 2,048개에는 보존된 시간 간격 검사 114개와 요청한 identity 대조 78개가 포함된다. 이후 가용해진 Stage 4-3의 사전 선택 규칙으로 116개가 등록돼 미시작은 최종 범위 기준 1,351개다. 손상, 중복, 실행 중은 각각 0개였다. 중단은 작업을 선점한 흔적이 있으나 완성 파일과 현재 잠금 소유자가 없는 경우로 정의했다. 중단 원인을 서버 로그만으로 확정할 수 없다.

기존 성공률 표 {len(old)}개 행은 {prev}개 궤적을 반영했다. 나머지 {before-prev}개는 집계 대기 상태였다. 기존 쌍별 표 {len(read(B/'stage6_paired_outcomes.csv')):,}개 행과 모든 집계 수가 원시 기록과 일치했다. [이전 버전](../diagnostics/stage6/before_recovery/)에 표, 체크섬, 실행 코드, 잠금 목록과 로그를 보존했다. 파일럿의 14×38개 기존 궤적은 재실행하지 않았다. 별도 nominal 재개 대상은 기존 83개, 중단 4개, 미시작 253개였고 257개를 더 실행해 340개를 검증했다. 다른 단계에서 이미 검증된 nominal 대조는 [출처별 표](../diagnostics/stage6/nominal.csv)에 표시했다.

06:58:29 UTC에 tmux에서 재개했다. 다른 프로세스와 시작 시점이 겹쳐 워커 6개가 가중치 로드 중 GPU 메모리 부족으로 종료됐다. 여유 메모리를 재확인한 후 워커를 보충했다. 최초 부모 로그의 worker status 1은 이 시작 오류를 포함한다. 최종 완료 여부는 보충 워커 종료 후 별도로 검사했다. 동일 에피소드의 파일 잠금과 완료 파일 검사를 동시에 사용했다. 각 궤적은 임시 파일 기록 뒤 원자적으로 이름을 바꿨다. 새 OOD 궤적의 마지막 저장까지 {elapsed/60:.1f}분, 시작 비용 포함 {new/elapsed:.2f}개/초였다. [진행 로그](../experiments/s6/logs/monitor.log)에 120초 이동 처리량과 당시의 잔여 시간 추정이 있다.

스케줄러 도구, 작업 환경 변수, 컨테이너 메타데이터와 프로젝트 GPU 기록에서 확정된 종료 시각을 확인할 수 없었다. 사용자가 별도 조회 경로가 없다고 확인했다. 12월 29~30일은 프로젝트에 기록된 사용 기간이다. 정확한 마감은 미확인이다. 학습은 시작하지 않았다.

## 검증과 보존

- 공식 초기 상태 해시, BDDL, 태스크·명령·체크포인트 식별자와 상태 배열, 유효한 성공 술어, 종료 또는 시간 제한, 재계획 경계, 명령 복원, TCP 및 그리퍼 기록을 검사했다. 같은 장면의 안정화 상태와 첫 BF16 특징은 모델 및 재계획 간격 간 일치했다.
- 파일럿 원본 38개 전부 기존 실행 명령과 일치했다. 재디코딩 최대 절대 오차는 {max(float(r['max_decode_error']) for r in rawrows):.3g}이다. 선택한 온라인 특징 {sum(int(r['tokens_replayed']) for r in replay):,}개 묶음의 가중치 재실행 최대 오차는 {max(float(r['max_abs']) for r in replay):.3g}이다. [재실행 상세](../diagnostics/stage6/replay.csv) · [원천 파일 해시](../diagnostics/stage6/sources.sha256)
- 서버에서 `tmux attach -t stage6-recovery`로 세션에 재접속한다. 분리는 Ctrl-b 다음 d다. `python scripts/s6_progress.py`로 현황을 조회한다. 세션이 종료됐고 대기 작업이 남은 경우에만 아래 재개 명령을 사용한다. 완료 상태에서는 GPU 평가를 새로 시작하지 않는다.

    cd /home/jhkim/guest/ManiSkill/vla_adaptive_control/action_operator_research
    tmux new-session -d -s stage6-retry -c "$PWD" 'bash scripts/s6_restart.sh >>experiments/s6/logs/retry.log 2>&1'
    tmux attach -t stage6-retry

기존 런타임에서 평가가 끝난 뒤 아래 명령으로 검증과 집계를 재현한다. 집계는 선택한 체크포인트 재실행에 GPU가 필요하다. 패키징은 새 파일명으로만 수행한다.

    GPU=0 bash scripts/s6_finish.sh
    python scripts/s6_report.py
    S6_ARCHIVE=stage6_recheck.tar python scripts/s6_pack.py
    sha256sum -c stage6_recheck.tar.sha256

서버 내부의 [stage6_results.tar](../stage6_results.tar)와 [SHA-256](../stage6_results.tar.sha256)을 함께 백업한다. 원시 OOD와 nominal 궤적, 사용한 교체 헤드, 매니페스트, 코드, 표, 검증 자료를 포함한다. 대용량 OFT 원본, LIBERO 자산과 Python 환경은 외부 의존성이며 원천 해시를 제공한다. 별도 외부 저장소 전송은 수행하지 않았다.
""")

results=read(tables/'stage6_ood.csv')
models={r['model']:r for r in results if r['panel']=='confirm' and r['interval']=='8'}
pilot={r['model']:r for r in results if r['panel']=='pilot' and r['interval']=='8'}
continuous=next(k for k in models if weights[k].get('continuous'))
order=plan['primary']+plan['adaptive']+[identity,continuous]
assert set(order)==set(models)
body=['''# Stage 6 · LIBERO-Plus 폐루프 일반화

**독립 확인용 40개 장면에서는 QR의 일관된 성공률 개선이 관찰되지 않았다.** 시점별 QR과 표준은 같은 23개 장면에서 성공했다. 토큰 보존 QR은 표준이 성공한 26개 중 22개에서 성공했고 추가로 해결한 장면은 없었다. 파일럿에서는 같은 비교가 QR 29/38, 표준 27/38이었다. 4개의 불일치만으로 QR의 일반적 열세를 단정하기도 어렵다.

## 설계

[고정 매니페스트](../manifests/stage6_evaluation.json)의 파일럿 38개와 독립 확인용 40개를 분리했다. 확인용은 네 suite에서 파일럿과 다른 기본 과제 5개씩, 과제별 2개 변형이다. 파일럿은 탐색용이다. 독립성은 평가 과제 분할에 관한 것이며 OFT와 헤드 훈련에서 과제 자체가 미노출됐음을 뜻하지 않는다. 예비 40개는 실행하지 않았다. 추가 실험으로 훈련한 모델은 없다.

주 비교는 사전 지정한 14개 모델이다. 원본은 동결, 교체 모델은 Expert B다. 고정 시드 42, 검증 MAE로 epoch를 선택했다. Stage 4-2의 conditioned와 warp, 복구 요청의 identity 대조, 사전 정의된 Stage 4-3 후보 중 사전순으로 선택된 adaptive 4 full은 후속 비교다. Stage 4-3의 기저 복원은 병진 3축에 적용되고 회전과 그리퍼는 별도 출력층에서 나온다. 이들을 주 모델 순위 선택에 쓰지 않았다.

공식 Plus 태스크 명령과 초기 상태 0, 시드 7, 환경 시드 0, 20 Hz, 대기 10스텝, 256→224 카메라 입력, 8개 명령마다 새 관측으로 재계획했다. 제어 중 원본 헤드 대체 실행을 차단했다. 보정 또는 후보 선택은 없다. 정책이 읽지 않는 중간 RGB 렌더를 생략하고 유리 흐림 효과의 난수와 픽셀 계산을 동등성 검사 후 일괄 처리했다. 시뮬레이터 결과이며 실물 로봇 시험은 아니다.

## 모델별 성공 수

[전체 표와 지연시간](../tables/stage6_ood.csv)에서 지연시간은 에피소드별 중앙값의 중앙값이다. GPU를 공유했으므로 독립 속도 비교로 해석하지 않는다. 표의 확인용 구간은 장면 재표집 백분위 구간이다.
''']
body.append(table(['모델','검증 MAE','nominal /20','파일럿 /38','확인 /40','확인 95% (%)'],
    [[k,f"{float(models[k]['val_mae']):.5f}",models[k]['nominal20'] or '미측정',pilot[k]['success'],models[k]['success'],
      f"{float(models[k]['lo'])*100:.1f}–{float(models[k]['hi'])*100:.1f}"] for k in order]))
body.append('''## 가설별 짝 비교

차이는 앞 모델에서 뒤 모델을 뺀 퍼센트포인트다. 승/패는 둘 중 한 모델만 성공한 장면 수다. 부트스트랩은 동일 장면의 모든 모델과 시드를 함께 재표집했다. 시드 60717로 10,000번 반복했다. 기본 과제를 묶은 민감도 구간은 [비교 표](../tables/stage6_contrasts.csv)에 있다. 장면 수가 작고 불일치가 없으면 백분위 구간은 0으로 축소될 수 있다. 보완 구간은 불일치율과 조건부 승률 각각의 97.5% Clopper–Pearson 구간을 결합한 보수적 95% 범위다. 이는 독립 장면 모형을 가정한다. 정확 McNemar p는 양측이며 다중 비교 보정 전이다. 개별 차이의 유의성보다 효과 방향과 불확실성을 우선 해석한다.

![짝 비교](../diagnostics/stage6/paired.png)
''')
contrasts=read(tables/'stage6_contrasts.csv')
def compact(q):
    return q.replace('_4_42_B','').replace('_B_42',' MLP').replace('step_integrated_adaptive','integrated')
for panel in ('confirm','pilot'):
    body.append('### '+('독립 확인용' if panel=='confirm' else '탐색 파일럿')+'\n')
    filt=[q for q in contrasts if q['panel']==panel and q['interval']=='8' and
          (q['hypothesis'] in ('H1','H2','H3','warp_vs_identity','adaptive_direct','H4_grid') or
           q['hypothesis']=='H6' and ('_qr_' in q['left'] or q['left'] in plan['adaptive']+[continuous])) and
          '_43_' not in q['left'] and '_44_' not in q['left']]
    body.append(table(['비교','승/패','차이','장면 95%','보완 95%','p'],[
      [compact(q['left'])+' − '+compact(q['right']),q['wins']+'/'+q['losses'],pct(q['estimate']),
       bounds(q),bounds(q,'exact_bound_lo','exact_bound_hi'),dec(q['mcnemar_exact_p'])] for q in filt]))
body.append('''## 훈련 시드 민감도

시드 43·44는 사전 배정된 8개 조합의 파일럿에서만 추가했다. 동일한 38개 장면을 반복했으므로 독립 표본 114개로 합산하지 않는다. 표준편차는 세 시드 성공률의 표본 표준편차다.
''')
body.append(table(['조합','42','43','44','SD (pp)','시드 간 불일치 장면'],[[q['family'],q['seed42'],q['seed43'],q['seed44'],f"{float(q['seed_sd'])*100:.1f}",q['disagree_scenes']] for q in read(tables/'stage6_seed_results.csv')]))
body.append(table(['QR 비교','시드별 성공 수 차이','평균 차이 (pp)','장면 95%'],[[q['encoder']+' vs '+('Standard' if q['hypothesis']=='H1' else 'POD'),', '.join(q['seed'+str(s)] for s in (42,43,44)),pct(q['estimate']),bounds(q)] for q in read(D/'seed_contrasts.csv')]))
body.append('''## H4 · 재계획 간격 민감도

같은 파일럿에서 실행 간격만 8에서 4스텝으로 줄였다. 20 Hz 제어 주기와 고유 출력 격자는 유지했다. 차이의 차이는 각 변화량에서 시점별 QR의 변화량을 뺀 값이다. 임의 시간 격자나 제어 빈도 변화에 대한 강건성은 별도 검증이 필요하다.
''')
body.append(table(['모델','8스텝','4스텝','변화 (pp)','QR 대비 변화 (pp)','상대 95%'],[
    [q['model'],pilot[q['model']]['success'],int(pilot[q['model']]['success'])+int(q['delta_4_minus_8']),pct(q['estimate']),pct(q['relative_estimate']),bounds(q,'relative_lo','relative_hi')] for q in read(D/'temporal.csv')]))
body.append('''## H5 · 행동 예측 오차와 성공률

같은 시드의 Expert B 모델에 대해 검증 MAE와 성공률의 Spearman 상관을 계산했다. MAE가 작을수록 성능이 좋다는 가설은 음의 상관을 예측한다. 구간은 모델 목록을 고정하고 장면을 재표집한 값이다. 모든 모델 성공률이 같아 상관이 정의되지 않는 표본은 제외했다.
''')
body.append(table(['패널','모델군','모델 수','ρ','95%','유효 반복'],[[q['panel'],q['scope'],q['models'],dec(q['rho']),dec(q['lo'])+' ~ '+dec(q['hi']),q['valid_draws']] for q in read(D/'association.csv')]))
body.append('''## 범주별 확인용 성공 수

각 범주 표본이 4~8개로 작다. [범주별 전체 결과](../tables/stage6_category_results.csv)와 [기본 과제별 결과](../tables/stage6_task_results.csv)를 제공한다.
''')
categories={(q['model'],q['category']):q for q in read(tables/'stage6_category_results.csv') if q['panel']=='confirm' and q['interval']=='8'}
body.append(table(['모델','로봇 초기 /8','배치 /8','카메라 /8','센서 /4','지시 /4','배경 /4','빛 /4'],[[k]+[categories[k,g]['success'] for g in plan['categories']] for k in order]))
body.append('''[장면별 짝 결과](../tables/stage6_paired_outcomes.csv) · [시드](../tables/stage6_seed_results.csv) · [온라인 기저·계수, 실패 단계와 그리퍼](../tables/stage6_mechanism.csv) · [개별 궤적](../diagnostics/stage6/episodes.csv) · [복구 절차와 재현 명령](stage6_recovery.md)

기저 지표는 시점별 값을 에피소드 안에서 평균한 다음 장면을 동일 가중했다. span_rank는 한 에피소드에서 관측한 기저를 가로로 연결한 수치 랭크의 평균이다. 개별 기저의 유효 랭크와 구분해야 한다. 직접 출력은 항등기저로 표현할 수 있다. 기저가 없는 헤드에는 수치를 채우지 않았다. 접촉 기반 실패 단계는 원인 판정이 아니다.
''')
notes=D/'interpretation.md'
if notes.exists():body.insert(2,notes.read_text())
(out/'stage6_generalization.md').write_text('\n'.join(body))
