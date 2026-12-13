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

    keys: list = []          # 응답 속성 이름 표본 (진단용)

    def _get(self, params: dict) -> dict | None:
        q = {"service": "data", "request": "GetFeature", "data": LAYER, "key": self.key, "format": "json",
             "crs": "EPSG:4326", "geometry": "true", "attribute": "true", "size": 1000, "page": 1, **params}
        if self.domain:
            q["domain"] = self.domain
        r = self.s.get(URL, params=q, timeout=30)
        r.raise_for_status()
        js = (r.json() or {}).get("response") or {}
        st = js.get("status")
        if st == "NOT_FOUND":
            return {"features": []}
        if st != "OK":
            self.err = str(js.get("error") or st)[:200]
            return None
        return {"features": (((js.get("result") or {}).get("featureCollection") or {}).get("features")) or []}

    def buildings(self, lat: float, lon: float, name: str, jibun: str, r_m: float = 250) -> list[tuple[float, float]] | None:
        """대표점 주변 사각형(BOX)의 건물 중 이 단지 건물만: 건물명에 단지명이 들어 있거나 지번(본번-부번)이 같은 건물."""
        ck = f"vwb2:{lat:.5f},{lon:.5f}"
        if self.kv is not None and self.kv.has(ck):
            feats = self.kv.get(ck)
        else:
            if self.kv is not None:
                self.kv.hit("vworld", self.limit)
            dy, dx = r_m / 111000, r_m / (111000 * 0.8)
            res = self._get({"geomFilter": f"BOX({lon - dx:.6f},{lat - dy:.6f},{lon + dx:.6f},{lat + dy:.6f})"})
            if res is None:
                return None
            feats = [{"p": {k: v for k, v in (f.get("properties") or {}).items() if isinstance(v, (str, int, float))},
                      "c": _centroid(f.get("geometry") or {})} for f in res["features"]]
            if self.kv is not None:
                self.kv.set(ck, feats)
        if feats and not self.keys:
            self.keys = sorted(feats[0]["p"].keys())[:30]
        tok = [t for t in _tokens(name) if len(t) >= 2]
        bon, _, bu = str(jibun).partition("-")
        out = []
        for f in feats:
            if not f["c"]:
                continue
            p = f["p"]
            nm = " ".join(str(v) for k, v in p.items() if "nm" in k.lower() or "name" in k.lower())
            lot = [str(v).lstrip("0") for k, v in p.items() if any(x in k.lower() for x in ("lnbr", "bun", "jibun", "mnnm", "slno"))]
            win = {t[i:i + 4] for t in tok for i in range(max(1, len(t) - 3))} if tok else set()
            if (tok and (any(t in nm for t in tok) or any(w in nm for w in win))) or (bon and bon.lstrip("0") in lot and (not bu or bu.lstrip("0") in lot or "" in lot)):
                out.append(tuple(f["c"]))
        return out


def _tokens(name: str) -> list[str]:
    import re
    s = re.sub(r"\(.*?\)|아파트|[0-9]+단지|[0-9]+차", " ", str(name))
    return [t for t in re.split(r"[\s·,]+", s) if t]


def spread(rep: tuple[float, float], dongs: list[tuple[float, float]], target: tuple[float, float]) -> dict | None:
    """대표점·동별 위치에서 target 까지 직선거리 요약."""
    if not dongs or target is None or None in target:
        return None
    ds = sorted(haversine_m(a, b, target[0], target[1]) for a, b in dongs)
    return {"min": ds[0], "mid": statistics.median(ds), "max": ds[-1], "rep": haversine_m(rep[0], rep[1], target[0], target[1])}
