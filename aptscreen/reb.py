"""한국부동산원_공동주택 단지 식별정보 조회 서비스 (odcloud) — 세대수(UNIT_CNT) 조회.

GET https://api.odcloud.kr/api/AptIdInfoSvc/v1/getAptInfo?serviceKey=..&cond[ADRES::LIKE]=..
응답: {"data":[{"COMPLEX_PK","ADRES","COMPLEX_NM1..3","UNIT_CNT","USEAPR_DT","ROAD_ADRES",...}], ...}
"""
from __future__ import annotations

import difflib
import json
import re
from urllib.parse import unquote

import requests

from .util import KV, norm_name

URL = "https://api.odcloud.kr/api/AptIdInfoSvc/v1/getAptInfo"


class Reb:
    def __init__(self, key: str, kv: KV, daily_limit: int = 9000, session: requests.Session | None = None):
        self.key = unquote(key) if "%" in key else key
        self.kv = kv
        self.limit = daily_limit
        self.s = session or requests.Session()

    def search(self, addr_like: str) -> list[dict]:
        ck = "reb2:" + addr_like
        if self.kv.has(ck):
            return self.kv.get(ck)
        self.kv.hit("reb", self.limit)
        r = self.s.get(URL, params={"serviceKey": self.key, "page": 1, "perPage": 1000, "returnType": "JSON",
                                    "cond[ADRES::LIKE]": addr_like}, timeout=30)
        if r.status_code in (401, 403):
            raise RuntimeError(f"한국부동산원 API 인증 오류 {r.status_code}: {r.text[:200]}")
        r.raise_for_status()
        data = (r.json() or {}).get("data") or []
        self.kv.set(ck, data)
        return data

    def dong_rows(self, sgg_name: str, umd: str) -> list[dict]:
        """시군구+법정동 단위로 한 번만 조회 (단지마다 조회하지 않아 호출 수가 동 개수 수준으로 줄어듦)."""
        parts = (sgg_name or "").split()
        tries = []
        if len(parts) >= 2:
            tries.append(" ".join(parts[1:]) + f" {umd}")   # 수원시 영통구 매탄동 / 강남구 대치동
            tries.append(f"{parts[1]} {umd}")                # 화성시 반송동 (구 신설 전 주소)
        tries.append(umd)
        for q in dict.fromkeys(tries):
            rows = self.search(q)
            if rows:
                return rows
        return []

    def households(self, sgg_name: str, umd: str, jibun: str, name: str) -> int | None:
        if not jibun or str(jibun) == "nan":
            return None
        rows = self.dong_rows(sgg_name, umd)
        city = sgg_name.split()[1] if sgg_name and len(sgg_name.split()) > 1 else ""
        pat = re.compile(rf"{re.escape(umd)}\s+{re.escape(str(jibun))}(?![\d-])")
        cands = [r for r in rows if pat.search(r.get("ADRES") or "") and (not city or city in (r.get("ADRES") or ""))]
        if not cands:
            return None
        tgt = norm_name(name)

        def sim(r):
            return max(difflib.SequenceMatcher(None, norm_name(r.get(k) or ""), tgt).ratio()
                       for k in ("COMPLEX_NM1", "COMPLEX_NM2", "COMPLEX_NM3"))
        best = max(cands, key=sim)
        try:
            return int(float(best.get("UNIT_CNT") or 0)) or None
        except (TypeError, ValueError):
            return None
