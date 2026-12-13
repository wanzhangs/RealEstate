#!/usr/bin/env bash
# 커밋 직전 검사: 서버용 비밀키 값이 스테이징된 변경분에 들어 있으면 커밋을 막는다.
# (KAKAO_JS_KEY 는 도메인 제한된 브라우저용 공개키라 리포트에 들어가는 것이 정상 -> 검사 제외)
set -euo pipefail
diff=$(git diff --cached -U0 || true)
bad=0
for name in DATA_GO_KR_KEY KAKAO_REST_KEY VWORLD_KEY; do
  val="${!name:-}"
  [ -z "$val" ] && continue
  enc=$(python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1],safe=""))' "$val")
  if grep -qF -- "$val" <<<"$diff" || grep -qF -- "$enc" <<<"$diff"; then
    echo "::error title=비밀키 유출 차단::$name 값이 커밋 대상 파일에 들어 있어 커밋을 중단합니다. (파일: $(git diff --cached --name-only | xargs grep -lF -- "$val" 2>/dev/null | tr '\n' ' '))"
    bad=1
  fi
done
if [ "$bad" = 1 ]; then git reset -q; exit 1; fi
echo "비밀키 유출 검사 통과"
