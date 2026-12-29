# Stage 6 복구 및 무결성 기록

**완료.** OOD 2,164개를 검증했다. 복구 전 789개를 그대로 보존했고 1,375개를 추가 실행했다. 잔여 0개, 남은 평가 시간 0분이다. 복구 전후의 모든 기존 궤적 SHA-256이 일치한다. [개별 작업 상태](../tables/stage6_resume_registry.csv) · [무결성 표](../tables/stage6_integrity.csv)

## 중단 상태와 재개

2026-12-29 06:56 UTC에 H200 4장의 사용량은 모두 0 MiB, 사용률은 0%였다. Stage 6 부모와 워커, 관련 nohup 실행, 이전 tmux 세션 및 활성 에피소드 잠금이 없었다. 마지막 로그는 06:54 UTC에 멈췄고 재확인 중 파일 수는 변하지 않았다. 복구해 이어 받은 실행 중 워커는 0개였다. 기존 워커나 다른 사용자의 프로세스에 종료 신호를 보내지 않았다.

기존 매니페스트 SHA-256은 `c632e88a0361e4603ac862fa23d207ae9a4c38b56284609c4f2b707cad1cecbd`이며 재생성하지 않았다. 최초 상태는 완료 789개, 비활성 잠금이 남은 중단 24개, 미시작 1,235개였다. 이 2,048개에는 보존된 시간 간격 검사 114개와 요청한 identity 대조 78개가 포함된다. 이후 가용해진 Stage 4-3의 사전 선택 규칙으로 116개가 등록돼 미시작은 최종 범위 기준 1,351개다. 손상, 중복, 실행 중은 각각 0개였다. 중단은 작업을 선점한 흔적이 있으나 완성 파일과 현재 잠금 소유자가 없는 경우로 정의했다. 중단 원인을 서버 로그만으로 확정할 수 없다.

기존 성공률 표 16개 행은 612개 궤적을 반영했다. 나머지 177개는 집계 대기 상태였다. 기존 쌍별 표 1,218개 행과 모든 집계 수가 원시 기록과 일치했다. [이전 버전](../diagnostics/stage6/before_recovery/)에 표, 체크섬, 실행 코드, 잠금 목록과 로그를 보존했다. 파일럿의 14×38개 기존 궤적은 재실행하지 않았다. 별도 nominal 재개 대상은 기존 83개, 중단 4개, 미시작 253개였고 257개를 더 실행해 340개를 검증했다. 다른 단계에서 이미 검증된 nominal 대조는 [출처별 표](../diagnostics/stage6/nominal.csv)에 표시했다.

06:58:29 UTC에 tmux에서 재개했다. 다른 프로세스와 시작 시점이 겹쳐 워커 6개가 가중치 로드 중 GPU 메모리 부족으로 종료됐다. 여유 메모리를 재확인한 후 워커를 보충했다. 최초 부모 로그의 worker status 1은 이 시작 오류를 포함한다. 최종 완료 여부는 보충 워커 종료 후 별도로 검사했다. 동일 에피소드의 파일 잠금과 완료 파일 검사를 동시에 사용했다. 각 궤적은 임시 파일 기록 뒤 원자적으로 이름을 바꿨다. 새 OOD 궤적의 마지막 저장까지 17.5분, 시작 비용 포함 1.31개/초였다. [진행 로그](../experiments/s6/logs/monitor.log)에 120초 이동 처리량과 당시의 잔여 시간 추정이 있다.

스케줄러 도구, 작업 환경 변수, 컨테이너 메타데이터와 프로젝트 GPU 기록에서 확정된 종료 시각을 확인할 수 없었다. 사용자가 별도 조회 경로가 없다고 확인했다. 12월 29~30일은 프로젝트에 기록된 사용 기간이다. 정확한 마감은 미확인이다. 학습은 시작하지 않았다.

## 검증과 보존

- 공식 초기 상태 해시, BDDL, 태스크·명령·체크포인트 식별자와 상태 배열, 유효한 성공 술어, 종료 또는 시간 제한, 재계획 경계, 명령 복원, TCP 및 그리퍼 기록을 검사했다. 같은 장면의 안정화 상태와 첫 BF16 특징은 모델 및 재계획 간격 간 일치했다.
- 파일럿 원본 38개 전부 기존 실행 명령과 일치했다. 재디코딩 최대 절대 오차는 0이다. 선택한 온라인 특징 4,328개 묶음의 가중치 재실행 최대 오차는 0이다. [재실행 상세](../diagnostics/stage6/replay.csv) · [원천 파일 해시](../diagnostics/stage6/sources.sha256)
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
