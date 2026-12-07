"""K-apt(공동주택관리정보시스템) 세대수 조회 — 회전율(거래건수/세대수) 계산용.

공공데이터포털 '공동주택 단지 목록제공' + '공동주택 기본 정보제공(V5)'.
실제 응답 필드명은 `python -m aptscreen doctor` 로 첫 실행 때 확인하세요. (이 모듈은 필드명을 여러 후보로 시도)
세대수를 못 구하는 단지는 data/households_override.csv 로 직접 보충할 수 있고,
그래도 없으면 거래건수 기반 순위로 대체됩니다.
"""
from __future__ import annotations

import difflib
import json
import xml.etree.ElementTree as ET
from urllib.parse import unquote

import requests

from .util import KV, norm_name

HH_KEYS = ("kaptdaCnt", "hoCnt", "householdCnt")


def parse_items(text: str) -> list[dict]:
    """JSON 또는 XML 응답에서 item 리스트를 뽑는다."""
    text = text.strip()
    if text.startswith("<"):
        root = ET.fromstring(text)
        return [{c.tag: (c.text or "").strip() for c in it} for it in root.findall(".//item")]
    data = json.loads(text)
    body = (data.get("response") or data).get("body") or {}
    items = body.get("items")
    if isinstance(items, dict):
        items = items.get("item", [])
    if isinstance(items, dict):
        items = [items]
    return items or []


class Kapt:
    def __init__(self, key: str, kv: KV, cfg: dict, session: requests.Session | None = None):
        self.key = unquote(key) if "%" in key else key
        self.kv = kv
        self.cfg = cfg
        self.limit = cfg["quota"]["kapt_daily"]
        self.s = session or requests.Session()

    def _get(self, url: str, params: dict) -> list[dict]:
        ck = url + json.dumps(params, sort_keys=True)
        if self.kv.has(ck):
            return self.kv.get(ck)
        self.kv.hit("kapt", self.limit)
        r = self.s.get(url, params={"serviceKey": self.key, **params}, timeout=30)
        r.raise_for_status()
        items = parse_items(r.text)
        self.kv.set(ck, items)
        return items

    def list_sigungu(self, sgg: str) -> list[dict]:
        out, page = [], 1
        while True:
            items = self._get(self.cfg["kapt"]["list_url"], {"sigunguCode": sgg, "pageNo": page, "numOfRows": 1000})
            out.extend(items)
            if len(items) < 1000:
                return out
            page += 1

    def households(self, kapt_code: str) -> int | None:
        items = self._get(self.cfg["kapt"]["info_url"], {"kaptCode": kapt_code})
        if not items:
            return None
        it = items[0]
        for k in HH_KEYS:
            if str(it.get(k, "")).strip().isdigit():
                return int(it[k])
        return None

    # ---- 실거래 단지 <-> K-apt 단지 매칭 (같은 읍면동 안에서 이름 유사도)
    def match_households(self, sgg: str, complexes: list[dict]) -> dict[str, int]:
        """complexes: [{apt_seq, name, umd}] -> {apt_seq: households}"""
        listing = self.list_sigungu(sgg)
        by_umd: dict[str, list[tuple[str, str]]] = {}
        for it in listing:
            umd = (it.get("as3") or it.get("umdNm") or "").strip()
            by_umd.setdefault(umd, []).append((it.get("kaptCode", ""), norm_name(it.get("kaptName", ""))))
        out: dict[str, int] = {}
        for c in complexes:
            cands = by_umd.get(c["umd"], [])
            target = norm_name(c["name"])
            best, score = None, 0.0
            for code, nm in cands:
                r = 1.0 if nm == target else difflib.SequenceMatcher(None, nm, target).ratio()
                if r > score:
                    best, score = code, r
            if best and score >= 0.8:
                hh = self.households(best)
                if hh:
                    out[c["apt_seq"]] = hh
        return out
