"""카카오맵 REST API (로컬 + 도보 경로) 클라이언트. 모든 응답을 sqlite 에 캐시.

무료 쿼터(2026-12 확인): 주소/키워드/카테고리/좌표변환 각 10만건/일, 도보 경로 1,000건/일.
첫 번째로 카카오맵을 활성화한 앱에만 무료 쿼터가 붙으므로 앱은 하나만 쓸 것.
"""
from __future__ import annotations

import json

import requests

from .util import KV, QuotaExceeded

BASE = "https://dapi.kakao.com"


class Kakao:
    def __init__(self, key: str, kv: KV, limits: dict, session: requests.Session | None = None):
        self.key = key
        self.kv = kv
        self.limit = limits
        self.s = session or requests.Session()

    def _get(self, path: str, params: dict, bucket: str):
        ck = path + "?" + json.dumps(params, sort_keys=True, ensure_ascii=False)
        if self.kv.has(ck):
            return self.kv.get(ck)
        self.kv.hit(bucket, self.limit.get(bucket, 90000))
        r = self.s.get(BASE + path, params=params, headers={"Authorization": f"KakaoAK {self.key}"}, timeout=15)
        if r.status_code == 429:
            raise QuotaExceeded(f"kakao/{bucket}")
        if r.status_code in (401, 403):
            raise RuntimeError(f"카카오 인증/권한 오류 {r.status_code}: REST API 키, 카카오맵 '사용 설정 ON' 여부를 확인하세요. {r.text[:200]}")
        r.raise_for_status()
        data = r.json()
        self.kv.set(ck, data)
        return data

    # ---- 주소/장소
    def geocode(self, query: str) -> dict | None:
        d = self._get("/v2/local/search/address.json", {"query": query, "size": 1}, "kakao")
        docs = d.get("documents") or []
        if not docs:
            return None
        doc = docs[0]
        addr = doc.get("address") or {}
        road = doc.get("road_address") or {}
        return {
            "x": float(doc["x"]),
            "y": float(doc["y"]),
            "b_code": addr.get("b_code") or road.get("b_code") or "",
            "address": doc.get("address_name", ""),
        }

    def keyword(self, query: str, x: float | None = None, y: float | None = None, radius: int | None = None) -> list[dict]:
        p: dict = {"query": query, "size": 5}
        if x is not None and y is not None:
            p.update({"x": x, "y": y, "sort": "distance"})
            if radius:
                p["radius"] = radius
        return self._get("/v2/local/search/keyword.json", p, "kakao").get("documents") or []

    def category(self, code: str, x: float, y: float, radius: int, pages: int = 1) -> list[dict]:
        out = []
        for page in range(1, pages + 1):
            d = self._get(
                "/v2/local/search/category.json",
                {"category_group_code": code, "x": x, "y": y, "radius": radius, "sort": "distance", "size": 15, "page": page},
                "kakao",
            )
            out.extend(d.get("documents") or [])
            if (d.get("meta") or {}).get("is_end", True):
                break
        return out

    def b_code(self, x: float, y: float) -> str:
        d = self._get("/v2/local/geo/coord2regioncode.json", {"x": x, "y": y}, "kakao")
        for doc in d.get("documents") or []:
            if doc.get("region_type") == "B":
                return doc.get("code", "")
        return ""

    def jibun_at(self, x: float, y: float) -> dict | None:
        """좌표의 지번 주소 -> {umd, jibun} (coord2address). 도로·하천 등 지번 없으면 None."""
        d = self._get("/v2/local/geo/coord2address.json", {"x": round(x, 6), "y": round(y, 6)}, "kakao")
        for doc in d.get("documents") or []:
            a = doc.get("address") or {}
            if a.get("main_address_no"):
                j = ("산" if a.get("mountain_yn") == "Y" else "") + str(a["main_address_no"]) + (f"-{a['sub_address_no']}" if a.get("sub_address_no") not in (None, "", "0") else "")
                return {"umd": a.get("region_3depth_name", ""), "jibun": j}
        return None

    # ---- 도보 경로 (1,000건/일)
    def walk(self, x1: float, y1: float, x2: float, y2: float) -> tuple[int, int] | None:
        """(거리 m, 시간 초) 또는 경로 없음이면 None."""
        d = self._get(
            "/v2/routing/walk",
            {"start_x": round(x1, 6), "start_y": round(y1, 6), "end_x": round(x2, 6), "end_y": round(y2, 6)},
            "kakao_walk",
        )
        if d.get("status") not in (None, "OK"):
            return None
        props = (d.get("route") or {}).get("properties") or {}
        if "totalDistance" not in props:
            return None
        return int(props["totalDistance"]), int(props.get("totalTime", 0))
