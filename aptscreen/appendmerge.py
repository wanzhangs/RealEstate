"""누적(append-only) 파일 병합: 두 버전(예: 원격 main 과 이번 실행 결과)을 행 손실 없이 합친다.

워크플로 커밋 단계에서 push 전에 원격이 앞서 있으면 사용 (scripts/safe_push.sh).
일반 파일은 이번 실행 결과를 쓰고, 아래 누적 파일만 키 기준 합집합으로 합친다.
"""
from __future__ import annotations

import io
import subprocess
import sys

import pandas as pd

APPEND = {
    "data/screen/candidates_history.csv": "lot_id",
    "data/screen/bus_stops.csv": "lot_id",
    "data/screen/school_roads.csv": "key",
    "data/building.csv": "lot_id",
    "data/screen/bldg_geo.csv": "lot_id",
    "data/screen/bunyang.csv": "key",
}
ORDER = {"1군": 1, "2군": 2, "3군": 3}


def _read(text: str | None) -> pd.DataFrame:
    if not text:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(text), dtype=str, encoding="utf-8").fillna("")


def merge_history(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    if a.empty or b.empty:
        return b if a.empty else a
    rows = []
    for lid, g in pd.concat([a, b], ignore_index=True).groupby("lot_id", sort=False):
        g = g.sort_values("last_seen")
        last = g.iloc[-1].to_dict()
        last["first_seen"] = min(x for x in g["first_seen"] if x) if any(g["first_seen"]) else ""
        first_row = g.sort_values("first_seen").iloc[0]
        last["first_tier"] = first_row["first_tier"]
        last["best_tier"] = min([t for t in g["best_tier"] if t], key=lambda t: ORDER.get(t, 9), default=last["tier"])
        toks = []
        for log in g["tier_log"]:
            for t in str(log).split():
                if t not in toks:
                    toks.append(t)
        last["tier_log"] = " ".join(sorted(toks, key=lambda t: t.split(":")[0]))
        rows.append(last)
    return pd.DataFrame(rows)[list(a.columns)]


def merge(path: str, ours: str | None, theirs: str | None) -> str | None:
    a, b = _read(theirs), _read(ours)          # b(이번 실행)를 뒤에 -> 같은 키면 이번 실행 값 우선
    if a.empty and b.empty:
        return ours
    if path.endswith("candidates_history.csv"):
        m = merge_history(a, b)
    else:
        key = APPEND[path]
        cols = list(dict.fromkeys(list(a.columns) + list(b.columns)))
        m = pd.concat([a.reindex(columns=cols), b.reindex(columns=cols)], ignore_index=True).fillna("")
        m = m.drop_duplicates(key, keep="last")
    return m.to_csv(index=False)


def _git_show(ref: str, path: str) -> str | None:
    r = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True)
    return r.stdout.decode("utf-8-sig") if r.returncode == 0 else None


def main(ours_ref: str, theirs_ref: str) -> None:
    """ours_ref(이번 실행 커밋)와 theirs_ref(원격 main)의 누적 파일을 합쳐 작업 트리에 쓴다."""
    for p in APPEND:
        out = merge(p, _git_show(ours_ref, p), _git_show(theirs_ref, p))
        if out is not None:
            with open(p, "w", encoding="utf-8-sig", newline="") as f:
                f.write(out)
            n_o = len(_read(_git_show(ours_ref, p)))
            n_t = len(_read(_git_show(theirs_ref, p)))
            print(f"병합 {p}: 이번 {n_o} + 원격 {n_t} -> {len(_read(out))}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
