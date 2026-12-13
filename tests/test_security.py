"""공개 저장소 보안: 커밋되는 파일에 인증키가 남지 않게 (CLAUDE.md 보안 지침)."""
import re
from pathlib import Path

from aptscreen.util import redact

ROOT = Path(__file__).resolve().parents[1]
LEAK = re.compile(r"(serviceKey|[?&]key)=(?!\*\*\*)[A-Za-z0-9%+/=_-]{16,}", re.I)


def test_redact_hides_keys():
    s = redact("403 for url: https://apis.data.go.kr/x?serviceKey=abcDEF123%2B456&LAWD_CD=11440 and ?key=ZZZZZZZZZZZZZZZZZZ")
    assert "abcDEF123" not in s and "ZZZZ" not in s and "LAWD_CD=11440" in s


def test_no_keys_in_committed_outputs():
    hits = []
    for d in ("data", "docs"):
        for p in (ROOT / d).rglob("*"):
            if p.suffix.lower() in {".json", ".csv", ".md", ".html", ".txt", ".jsonl"} and p.is_file() and p.stat().st_size < 30_000_000:
                m = LEAK.search(p.read_text(encoding="utf-8", errors="ignore"))
                if m:
                    hits.append(f"{p.relative_to(ROOT)}: {m.group(0)[:40]}")
    assert not hits, hits
