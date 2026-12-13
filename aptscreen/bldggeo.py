"""단지 안 건물(동)별 위치로 역·초등학교 거리를 다시 잰다 (대단지 대표점 오차 보완).

브이월드 데이터 API(무료, VWORLD_KEY): 도로명주소 건물 레이어(LT_C_SPBD)를 단지 필지(PNU)로 조회 -> 건물 폴리곤 중심점.
- 역: 카카오 지하철역(SW8) 좌표, 학교: 선정 단계에서 찾은 초등학교 좌표
- 동별 직선거리의 최소·중간·최대를 구하고, 측정된 도보거리(대표점 기준)에 '중간 동/대표점' 비율을 곱해 중간 동 도보거리를 추정
결과는 data/screen/bldg_geo.csv 에 누적(실행마다 한도까지). 실패한 단지는 대표점 값 그대로.
"""
from __future__ import annotations

import statistics

import requests

from .util import KV, haversine_m

URL = "https://api.vworld.kr/req/data"
LAYER = "LT_C_SPBD"


def _centroid(geom: dict) -> tuple[float, float] | None:
    """GeoJSON Polygon/MultiPolygon 바깥 고리 꼭짓점 평균 (작은 건물이라 충분)."""
    t, c = geom.get("type"), geom.get("coordinates")
    rings = []
    if t == "Polygon" and c:
        rings = [c[0]]
    elif t == "MultiPolygon" and c:
        rings = [p[0] for p in c if p]
    pts = [pt for r in rings for pt in r]
    if not pts:
        return None
    return sum(p[1] for p in pts) / len(pts), sum(p[0] for p in pts) / len(pts)   # (lat, lon)


class VWorldBldg:
    def __init__(self, key: str, kv: KV | None, domain: str = "", daily_limit: int = 30000):
        self.key, self.kv, self.domain, self.limit = key, kv, domain, daily_limit
        self.s = requests.Session()
        self.err = ""

    def buildings(self, pnu: str) -> list[tuple[float, float]] | None:
        ck = f"vwb:{pnu}"
        if self.kv is not None and self.kv.has(ck):
            return self.kv.get(ck)
        if self.kv is not None:
            self.kv.hit("vworld", self.limit)
        q = {"service": "data", "request": "GetFeature", "data": LAYER, "key": self.key, "format": "json",
             "crs": "EPSG:4326", "geometry": "true", "attribute": "true", "size": 1000, "page": 1,
             "attrFilter": f"pnu:=:{pnu}"}
        if self.domain:
            q["domain"] = self.domain
        r = self.s.get(URL, params=q, timeout=30)
        r.raise_for_status()
        js = (r.json() or {}).get("response") or {}
        st = js.get("status")
        if st == "NOT_FOUND":
            out = []
        elif st != "OK":
            self.err = str(js.get("error") or st)[:200]
            return None
        else:
            feats = (((js.get("result") or {}).get("featureCollection") or {}).get("features")) or []
            out = [c for c in (_centroid(f.get("geometry") or {}) for f in feats) if c]
        if self.kv is not None:
            self.kv.set(ck, out)
        return out


def spread(rep: tuple[float, float], dongs: list[tuple[float, float]], target: tuple[float, float]) -> dict | None:
    """대표점·동별 위치에서 target 까지 직선거리 요약."""
    if not dongs or target is None or None in target:
        return None
    ds = sorted(haversine_m(a, b, target[0], target[1]) for a, b in dongs)
    return {"min": ds[0], "mid": statistics.median(ds), "max": ds[-1], "rep": haversine_m(rep[0], rep[1], target[0], target[1])}
