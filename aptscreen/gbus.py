"""경기도 버스 API(공공데이터포털)로 '강남역·시청역 직행 광역버스'가 서는 정류장을 찾는다.

- 정류소 조회(15080666): getBusStationAroundListv2 (좌표 반경 500m 정류소), getBusStationViaRouteListv2 (경유 노선)
- 버스노선 조회: getBusRouteStationListv2 (노선의 정류소 목록·좌표)
노선 유형(routeTypeCd): 11 직행좌석, 14 광역급행(M), 16 경기순환, 21 직행좌석(농어촌) ...
모든 응답은 KV(sqlite)에 캐시 -> 노선 정류소 목록은 한 번만 받음.
"""
from __future__ import annotations

import time
from urllib.parse import unquote

import requests

from .util import KV, QuotaExceeded, haversine_m

BASE = "https://apis.data.go.kr/6410000"


def _list(body: dict, key: str) -> list[dict]:
    v = (body or {}).get(key)
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


class GBus:
    def __init__(self, key: str, kv: KV, daily_limit: int = 9000, session: requests.Session | None = None):
        self.key = unquote(key) if "%" in key else key
        self.kv = kv
        self.limit = daily_limit
        self.s = session or requests.Session()

    def _get(self, path: str, params: dict, list_key: str) -> list[dict]:
        ck = "gbus:" + path + "?" + "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        if self.kv.has(ck):
            return self.kv.get(ck)
        r = None
        for i in range(3):          # 일시적 지연·끊김은 재시도
            self.kv.hit("gbus", self.limit)
            try:
                r = self.s.get(f"{BASE}/{path}", params={"serviceKey": self.key, "format": "json", **params}, timeout=20)
                break
            except requests.RequestException:
                if i == 2:
                    raise
                time.sleep(3 * (i + 1))
        if r.status_code == 429:
            raise QuotaExceeded("gbus")
        txt = r.text
        if "SERVICE_KEY_IS_NOT_REGISTERED" in txt or "SERVICE_ACCESS_DENIED" in txt or r.status_code in (401, 403):
            raise RuntimeError(f"경기도 버스 API 권한 오류({r.status_code}): 활용신청 승인 여부 확인. {txt[:200]}")
        if "LIMITED_NUMBER_OF_SERVICE_REQUESTS" in txt:
            raise QuotaExceeded("gbus")
        r.raise_for_status()
        js = r.json().get("response", {})
        code = str((js.get("msgHeader") or {}).get("resultCode", "0"))
        out = [] if code == "4" else _list(js.get("msgBody") or {}, list_key)   # 4 = 결과 없음
        if code not in ("0", "4"):
            raise RuntimeError(f"경기도 버스 API 오류 {code}: {(js.get('msgHeader') or {}).get('resultMessage')}")
        self.kv.set(ck, out)
        return out

    def around(self, lat: float, lon: float) -> list[dict]:
        return self._get("busstationservice/v2/getBusStationAroundListv2", {"x": round(lon, 6), "y": round(lat, 6)},
                         "busStationAroundList")

    def via(self, station_id) -> list[dict]:
        return self._get("busstationservice/v2/getBusStationViaRouteListv2", {"stationId": station_id}, "busRouteList")

    def route_stations(self, route_id) -> list[dict]:
        return self._get("busrouteservice/v2/getBusRouteStationListv2", {"routeId": route_id}, "busRouteStationList")


def direct_bus(gb: GBus, lat: float, lon: float, targets: list[dict], cfg: dict) -> dict | None:
    """단지 좌표 근처(최대 cfg['max_stop_m']) 정류장 중, 직행/광역 노선이 targets(강남역·시청역) 반경 target_m 안에
    서는 정류장을 찾는다. 가장 가까운 정류장 하나를 돌려줌: {stop, stop_m, routes, targets}."""
    types = {int(t) for t in cfg.get("route_types", [11, 14, 16, 21])}
    max_stop = float(cfg.get("max_stop_m", 500))
    tgt_m = float(cfg.get("target_m", 700))
    stops = []
    for s in gb.around(lat, lon):
        try:
            d = haversine_m(lat, lon, float(s["y"]), float(s["x"]))
        except (KeyError, TypeError, ValueError):
            continue
        if d <= max_stop:
            stops.append((d, s))
    stops.sort(key=lambda t: t[0])
    best = None
    for d, s in stops[: int(cfg.get("max_stops", 6))]:
        hits: dict[str, list[str]] = {}
        for rt in gb.via(s["stationId"]):
            try:
                if int(rt.get("routeTypeCd", 0)) not in types:
                    continue
            except (TypeError, ValueError):
                continue
            for st in gb.route_stations(rt["routeId"]):
                try:
                    sy, sx = float(st["y"]), float(st["x"])
                except (KeyError, TypeError, ValueError):
                    continue
                for t in targets:
                    if haversine_m(sy, sx, t["lat"], t["lon"]) <= tgt_m:
                        hits.setdefault(t["name"], [])
                        if str(rt.get("routeName")) not in hits[t["name"]]:
                            hits[t["name"]].append(str(rt.get("routeName")))
        if hits:
            cand = {"stop": s.get("stationName"), "stop_m": round(d), "targets": "·".join(sorted(hits)),
                    "routes": ", ".join(sorted({r for v in hits.values() for r in v}))}
            if best is None or cand["stop_m"] < best["stop_m"]:
                best = cand
            break   # 가까운 순으로 보므로 첫 적중이 최단
    return best
