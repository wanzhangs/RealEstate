"""청약홈 분양가 (한국부동산원_청약홈 분양정보 조회 서비스, 공공데이터포털 활용신청 · DATA_GO_KR_KEY).

- getAPTLttotPblancDetail : APT 분양 공고 (단지명·주소·입주예정월)
- getAPTLttotPblancMdl    : 공고별 주택형 (전용 HOUSE_TY, 공급금액 최고 LTTOT_TOP_AMOUNT, 만원)
결과는 data/screen/bunyang.csv 에 누적 (키: 공고번호|주택형, append-only). 실행마다 한도(공고 수)까지만 이어서 받는다.
용도: 신축 단지의 '분양가 대비 현재 시세' — 입주장으로 눌린 가격인지, 분양가 아래로 내려왔는지 판단.
"""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import requests

from .util import redact

BASE = "https://api.odcloud.kr/api/ApplyhomeInfoDetailSvc/v1"
AREAS = ["서울", "경기", "인천"]
COLS = ["key", "house_no", "name", "sido", "addr", "pblanc_de", "mvn_ym", "house_ty", "area_m2", "hh", "top_amount"]


def norm_name(s: str) -> str:
    """단지명 비교용: 괄호·공백·흔한 접미어 제거."""
    s = re.sub(r"\(.*?\)|\[.*?\]", "", str(s or ""))
    s = re.sub(r"(아파트|단지|\s|-|·|,)", "", s)
    return s.lower()


def area_of(ty: str) -> float | None:
    """HOUSE_TY '084.9800A' -> 84.98"""
    m = re.match(r"\s*0*(\d+(?:\.\d+)?)", str(ty or ""))
    return round(float(m.group(1)), 2) if m else None


class Applyhome:
    def __init__(self, key: str, session: requests.Session | None = None, timeout: int = 20):
        self.key = unquote(key) if "%" in key else key
        self.s = session or requests.Session()
        self.timeout = timeout

    def _get(self, path: str, params: dict) -> list[dict]:
        out, page = [], 1
        while True:
            r = self.s.get(f"{BASE}/{path}", params={"page": page, "perPage": 500, "serviceKey": self.key, **params}, timeout=self.timeout)
            if r.status_code in (401, 403):
                raise PermissionError(f"청약홈 API 권한 없음(HTTP {r.status_code}) — 활용신청 승인·활성화 확인")
            r.raise_for_status()
            j = r.json()
            data = j.get("data") or []
            out += data
            if not data or len(out) >= int(j.get("matchCount") or j.get("totalCount") or 0):
                return out
            page += 1

    def notices(self, area: str, since: str) -> list[dict]:
        return self._get("getAPTLttotPblancDetail", {"cond[SUBSCRPT_AREA_CODE_NM::EQ]": area, "cond[RCRIT_PBLANC_DE::GTE]": since})

    def models(self, house_no: str) -> list[dict]:
        return self._get("getAPTLttotPblancMdl", {"cond[HOUSE_MANAGE_NO::EQ]": house_no})


def fill(api: Applyhome, path: Path, since: str = "2017-01-01", per_run: int = 400, log=print, deadline: float | None = None) -> pd.DataFrame:
    """공고 목록을 받고, 아직 주택형을 안 받은 공고를 per_run 개까지 이어서 받아 path 에 누적."""
    have = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("") if path.exists() else pd.DataFrame(columns=COLS)
    done = set(have["house_no"])
    try:
        ns = [n | {"_area": a} for a in AREAS for n in api.notices(a, since)]
    except PermissionError as e:
        log(f"분양가: {e}")
        return have
    except Exception as e:  # noqa: BLE001
        log(f"분양가: 공고 목록 실패 {redact(e)}")
        return have
    todo = [n for n in ns if str(n.get("HOUSE_MANAGE_NO")) not in done][:per_run]
    log(f"분양가: 공고 {len(ns)}건 중 {len(done)}건 보유, 이번 {len(todo)}건 조회")
    new, errs = [], 0
    import time as _t
    for n in todo:
        if deadline and _t.time() > deadline:
            log(f"분양가: 시간 예산 소진 -> 다음 실행에 이어서 ({len(new)}행 받음)")
            break
        hn = str(n.get("HOUSE_MANAGE_NO"))
        try:
            ms = api.models(hn)
            errs = 0
        except Exception as e:  # noqa: BLE001
            errs += 1
            if errs >= 5:
                log(f"분양가: 주택형 조회 연속 실패 -> 다음 실행에 이어서 ({redact(e)})")
                break
            continue
        for m in ms or [{}]:
            ty = str(m.get("HOUSE_TY") or "")
            new.append({"key": f"{hn}|{ty}", "house_no": hn, "name": n.get("HOUSE_NM", ""), "sido": n["_area"],
                        "addr": n.get("HSSPLY_ADRES", ""), "pblanc_de": n.get("RCRIT_PBLANC_DE", ""),
                        "mvn_ym": n.get("MVN_PREARNGE_YM", ""), "house_ty": ty, "area_m2": area_of(ty) or "",
                        "hh": m.get("SUPLY_HSHLDCO", ""), "top_amount": m.get("LTTOT_TOP_AMOUNT", "")})
    if new:
        have = pd.concat([have, pd.DataFrame(new).astype(str)], ignore_index=True).drop_duplicates("key", keep="last")
        path.parent.mkdir(parents=True, exist_ok=True)
        have[COLS].to_csv(path, index=False, encoding="utf-8-sig")
    return have


def match(cand: pd.DataFrame, bun: pd.DataFrame) -> dict[str, list[dict]]:
    """단지(lot_id) -> 주택형별 분양가 [{area_m2, top_amount, pblanc_de}]. 이름(정규화) 일치 + 공고 주소에 시군구 이름 포함."""
    if bun is None or not len(bun):
        return {}
    b = bun[pd.to_numeric(bun["top_amount"], errors="coerce") > 0].copy()
    b["nn"] = b["name"].map(norm_name)
    out = {}
    for _, r in cand.iterrows():
        nn = norm_name(r.get("name"))
        if len(nn) < 3:
            continue
        sg = str(r.get("sgg_name") or "").split()[-1:]
        hit = b[(b["nn"].str.contains(nn, regex=False) | b["nn"].map(lambda x: len(x) >= 3 and x in nn))
                & (b["addr"].str.contains(sg[0], regex=False) if sg else True)]
        if len(hit):
            hit = hit.sort_values("pblanc_de").drop_duplicates("area_m2", keep="last")
            out[str(r["lot_id"])] = [{"area_m2": float(a), "top_amount": float(t), "pblanc_de": d}
                                     for a, t, d in zip(hit["area_m2"], hit["top_amount"], hit["pblanc_de"]) if a]
    return out
