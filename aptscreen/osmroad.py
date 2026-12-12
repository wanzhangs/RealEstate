"""단지 -> 초등학교 직선이 큰길(4차로급: trunk/primary/secondary/tertiary)을 건너는지 OpenStreetMap(Overpass)으로 판정.

키 없음. 응답은 KV 캐시. 단지 좌표가 지번 대표점이라 경계 근처는 오판 가능 -> 리포트에 '추정' 표시.
"""
from __future__ import annotations

import time

import requests

from .util import KV

URL = "https://overpass-api.de/api/interpreter"
MAJOR = "trunk|primary|secondary|tertiary"


def _ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def seg_cross(p1, p2, q1, q2) -> bool:
    return _ccw(p1, q1, q2) != _ccw(p2, q1, q2) and _ccw(p1, p2, q1) != _ccw(p1, p2, q2)


def crossings(a: tuple[float, float], b: tuple[float, float], ways: list[dict]) -> list[str]:
    """a,b = (lat, lon). ways = Overpass 'out geom' 요소. 건너는 도로 이름(없으면 way id) 목록."""
    hit = []
    for w in ways:
        g = [(p["lat"], p["lon"]) for p in w.get("geometry") or []]
        if any(seg_cross(a, b, g[i], g[i + 1]) for i in range(len(g) - 1)):
            nm = (w.get("tags") or {}).get("name") or f"way{w.get('id')}"
            if nm not in hit:
                hit.append(nm)
    return hit


class Overpass:
    def __init__(self, kv: KV, session: requests.Session | None = None, pause: float = 1.0):
        self.kv, self.s, self.pause = kv, session or requests.Session(), pause
        self.ok = True

    def major_ways(self, a, b, margin=0.0005) -> list[dict] | None:
        s, n = min(a[0], b[0]) - margin, max(a[0], b[0]) + margin
        w, e = min(a[1], b[1]) - margin, max(a[1], b[1]) + margin
        bbox = f"{s:.5f},{w:.5f},{n:.5f},{e:.5f}"
        ck = "osm:" + bbox
        if self.kv.has(ck):
            return self.kv.get(ck)
        if not self.ok:
            return None
        q = f'[out:json][timeout:25];way["highway"~"^({MAJOR})$"]({bbox});out tags geom;'
        for i in range(3):
            try:
                r = self.s.post(URL, data={"data": q}, timeout=40, headers={"User-Agent": "aptscreen/1.0"})
                if r.status_code in (429, 504):
                    time.sleep(5 * (i + 1))
                    continue
                r.raise_for_status()
                els = [{"id": x.get("id"), "tags": {"name": (x.get("tags") or {}).get("name", "")},
                        "geometry": x.get("geometry") or []} for x in r.json().get("elements", [])]
                self.kv.set(ck, els)
                time.sleep(self.pause)
                return els
            except requests.RequestException:
                time.sleep(3)
        self.ok = False   # 연속 실패 -> 이번 실행에선 더 묻지 않음 (도로 판정 없이 거리만으로 등급)
        return None

    def roads_between(self, a, b) -> list[str] | None:
        ways = self.major_ways(a, b)
        return None if ways is None else crossings(a, b, ways)
