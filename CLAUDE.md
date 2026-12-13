# 작업 지침 (wanzhangs/RealEstate)

이 저장소는 **공개**이고 GitHub Pages(wanzhangs.github.io/RealEstate)로 게시된다. 커밋되는 모든 파일은 누구나 볼 수 있다.

## 보안: 인증키는 절대 커밋하지 않는다 (2026-12-13 사고 후 지침)

사고: 재개발 업사이드 단계가 오류 메시지(요청 URL 포함)를 `data/redev_value/status.json`에 그대로 써서
`DATA_GO_KR_KEY` 값이 커밋됐다. 이력은 재작성했다. 같은 일이 반복되지 않도록:

1. **서버용 키**(`DATA_GO_KR_KEY`, `KAKAO_REST_KEY`, `VWORLD_KEY`)는 GitHub Secrets / 환경변수로만 다룬다.
   config.yaml, data/, docs/, 테스트 픽스처 어디에도 값을 쓰지 않는다.
   (`KAKAO_JS_KEY`는 도메인 제한된 브라우저 공개키라 리포트 HTML에 들어가는 것이 정상)
2. **커밋되는 파일에 오류·예외 메시지·URL을 쓸 때는 반드시 `aptscreen.util.redact()`를 거친다.**
   requests 예외 문자열에는 `serviceKey=...`가 포함된 요청 URL이 들어 있다. `str(e)`를 그대로 저장하지 않는다.
3. 진단 파일(`status.json`, `diag_*.json`)에는 원인 요약만 남기고, 상세 traceback은 Actions 로그(비밀값 자동 마스킹)에 출력한다.
4. 워크플로의 커밋 단계는 `scripts/check_secrets.sh`를 실행한다. 스테이징된 변경분에 서버용 키 값(원문·URL 인코딩)이 있으면
   커밋을 중단한다. 새 워크플로를 만들거나 커밋 단계를 바꿀 때도 이 검사와 키 환경변수를 유지한다.
5. `tests/test_security.py`가 커밋된 data/·docs/ 파일에서 마스킹 안 된 `serviceKey=`·`key=` 값을 찾는다. 실패하면 커밋하지 않는다.
6. 키가 새로 노출되면: 파일에서 지우고, `git filter-branch`로 해당 커밋들만 재작성해 `--force-with-lease`로 push한다.
   (사용자 결정: 키 재발급은 하지 않음. GitHub에 남는 고아 커밋은 GitHub 지원 요청으로만 완전 삭제 가능)

## 작업 방식
- 실행은 GitHub Actions(daily: 매일 05:23·12:41 KST, full-rescreen: 매주 일요일 03:17 KST)에서 하고 결과는 봇이 커밋·push한다.
- 후보 이력(`data/screen/candidates_history.csv`)은 append-only — 행을 지우지 않는다.
- 오래 걸리는 외부 조회(OSM 도로, 경기도 버스)는 결과를 data/screen/*.csv 에 누적하고 실행마다 한도까지만 이어서 한다.
- 리포트의 모든 표는 머리글 클릭으로 오름/내림차순 정렬된다. 새 표를 추가할 때 `<thead>`/`<tbody>`를 갖추면 공통 정렬이 자동 적용된다.
  후보군·동네 요약 표는 머리글 아래 칸에 조건(`~8억`, `60~`, `>=700`, 텍스트)을 넣어 거른다 (`filterRow()`).
- 후보군 등급은 1(최상)~4(최하). 가중치 점수·추천 슬라이더는 폐지했다 (다시 넣지 않는다).
- 수동 입력이 필요한 데이터(호가 등)는 개선하지 않는다. 무료·공개 API로 자동화되는 것만 추가한다.
- 대단지 보정: OpenStreetMap 건물(이름 태그에 단지명, 없으면 세대수 비례 반경 안 아파트 건물 = '근사')로 동별 위치를 받아
  '중간 동' 기준 거리로 역·학교 등급을 매긴다 (data/screen/bldg_geo.csv).
- **브이월드(api.vworld.kr)는 GitHub Actions(해외 IP)에서 연결이 끊긴다** (502·연결 종료). Actions에서 돌아야 하는 기능에 쓰지 않는다.
  공시지가·공시가격이 필요하면 공공데이터포털(apis.data.go.kr) 경유 API를 쓴다.
- 비공개 로그 없이도 원인을 볼 수 있게, Actions 작업 로그는 공개 API로 받을 수 있다:
  `curl -sL https://api.github.com/repos/wanzhangs/realestate/actions/jobs/<job_id>/logs`

## 누적 파일 보호 (2026-12-13 사고 후 지침)
사고: 대기열에서 기다리던 일일 실행이 오래된 커밋으로 체크아웃한 뒤 `pull --rebase -X theirs`로 push해,
후보 이력(773→590행)·버스·도로 판정·건축물대장이 예전 버전으로 덮어써졌다. 복구했다. 재발 방지:
- 워크플로 첫 checkout은 `ref: main`(시작 시점 최신)으로 한다.
- push는 반드시 `scripts/safe_push.sh`로 한다. 원격이 앞서 있으면 원격 기준으로 다시 쌓고,
  누적 파일(`aptscreen/appendmerge.py`의 APPEND 목록)은 키 기준 합집합으로 병합한다. `-X theirs`/`--force`로 덮어쓰지 않는다.
- 새 누적 파일을 만들면 APPEND 목록에 키와 함께 추가한다.
