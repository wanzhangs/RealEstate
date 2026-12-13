#!/usr/bin/env bash
# 결과 커밋을 push. 원격 main 이 그사이 앞서 있으면 원격을 기준으로 다시 쌓되,
# 누적 파일(이력·버스·도로·건축물대장)은 행 손실 없이 합집합으로 병합한다 (aptscreen/appendmerge.py).
# 일반 생성 파일은 이번 실행 결과를 쓴다. (예전 'pull --rebase -X theirs' 는 오래된 체크아웃이 누적 파일을 덮어쓴 사고가 있었음)
set -euo pipefail
for i in 1 2 3; do
  git fetch -q origin main
  if git merge-base --is-ancestor origin/main HEAD; then
    git push origin HEAD:main && exit 0
  else
    ours=$(git rev-parse HEAD)
    msg=$(git log -1 --format=%B)
    tmp=$(mktemp -d)
    git diff --name-only "$ours~1" "$ours" -- data docs > "$tmp/files" || true
    while read -r f; do [ -f "$f" ] && mkdir -p "$tmp/$(dirname "$f")" && cp "$f" "$tmp/$f"; done < "$tmp/files"
    git reset -q --hard origin/main
    while read -r f; do [ -f "$tmp/$f" ] && cp "$tmp/$f" "$f"; done < "$tmp/files"
    python -m aptscreen.appendmerge "$ours" origin/main
    git add data docs
    bash scripts/check_secrets.sh
    git diff --cached --quiet || git commit -q -m "$msg"
    git push origin HEAD:main && exit 0
  fi
  sleep 5
done
echo "::error::push 실패 (3회)"; exit 1
