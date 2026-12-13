"""공통 유틸: 거리, 이름 정규화, 디스크 캐시(sqlite), 일일 쿼터, 설정 로더."""
from __future__ import annotations

import copy
import datetime as dt
import json
import math
import os
import re
import sqlite3
from pathlib import Path

import yaml

KST = dt.timezone(dt.timedelta(hours=9))
_MISSING = object()


class QuotaExceeded(RuntimeError):
    """일일 호출 한도에 도달. 캐시는 보존되므로 내일 같은 명령을 다시 실행하면 이어서 진행."""

    def __init__(self, api: str):
        super().__init__(f"일일 호출 한도 도달: {api} (내일 같은 명령을 다시 실행하면 이어서 진행됩니다)")
        self.api = api


# ---------------------------------------------------------------- 기하/문자열
def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def norm_name(s: str | None) -> str:
    """단지명 비교용 정규화. '1단지' 같은 숫자는 보존."""
    s = re.sub(r"\(.*?\)", "", s or "")
    s = re.sub(r"[\s\-·.,_]", "", s).lower()
    return re.sub(r"아파트$", "", s)


def norm_ym(s: str) -> str:
    """'2022-01' / '202201' / '2022.1' -> '202201'"""
    digits = re.findall(r"\d+", str(s))
    if len(digits) == 1 and len(digits[0]) == 6:
        return digits[0]
    return f"{int(digits[0]):04d}{int(digits[1]):02d}"


def ym_range(start: str, end: str) -> list[str]:
    s, e = norm_ym(start), norm_ym(end)
    a = int(s[:4]) * 12 + int(s[4:]) - 1
    b = int(e[:4]) * 12 + int(e[4:]) - 1
    return [f"{x // 12:04d}{x % 12 + 1:02d}" for x in range(a, b + 1)]


def current_ym() -> str:
    d = dt.datetime.now(KST)
    return f"{d.year:04d}{d.month:02d}"


def shift_ym(ym: str, months: int) -> str:
    n = int(ym[:4]) * 12 + int(ym[4:]) - 1 + months
    return f"{n // 12:04d}{n % 12 + 1:02d}"


# ---------------------------------------------------------------- 캐시 + 쿼터
class KV:
    """호출 결과 캐시와 일일 쿼터 카운터를 한 파일(sqlite)에 보관."""

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("create table if not exists kv(k text primary key, v text)")
        self.db.execute(
            "create table if not exists quota(day text, name text, n integer, primary key(day, name))"
        )
        self.db.commit()

    def get(self, key: str, default=_MISSING):
        row = self.db.execute("select v from kv where k=?", (key,)).fetchone()
        if row is None:
            if default is _MISSING:
                return None
            return default
        return json.loads(row[0])["v"]

    def has(self, key: str) -> bool:
        return self.db.execute("select 1 from kv where k=?", (key,)).fetchone() is not None

    def set(self, key: str, value) -> None:
        self.db.execute(
            "insert or replace into kv(k, v) values(?, ?)",
            (key, json.dumps({"v": value}, ensure_ascii=False)),
        )
        self.db.commit()

    def used_today(self, name: str) -> int:
        day = dt.datetime.now(KST).date().isoformat()
        row = self.db.execute("select n from quota where day=? and name=?", (day, name)).fetchone()
        return row[0] if row else 0

    def hit(self, name: str, limit: int) -> None:
        """실제 HTTP 호출 직전에 호출. 한도에 도달했으면 QuotaExceeded."""
        day = dt.datetime.now(KST).date().isoformat()
        n = self.used_today(name)
        if n >= limit:
            raise QuotaExceeded(name)
        self.db.execute(
            "insert or replace into quota(day, name, n) values(?, ?, ?)", (day, name, n + 1)
        )
        self.db.commit()


# ---------------------------------------------------------------- 환경/설정
def load_env(path: str | Path = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


DEFAULTS = {
    "workplace": {"name": "삼성전자 화성캠퍼스 DSR", "address": "경기도 화성시 삼성전자로 1", "lat": None, "lon": None},
    "region": {"radius_km": 30, "sigungu_margin_km": 8, "extra_sigungu": [], "shuttle_max_km": 60},
    "period": {"start": "2021-01"},
    "downturn": {"start": "2022-01", "end": "2023-06"},
    "liquidity": {
        "exclude_direct": True,
        "min_households": 500,
        "min_trades_window": 8,
        "min_active_month_ratio": 0.5,
        "out_below": 0.5, "grade_cuts": [0.85, 0.70, 0.50],
        "min_trades_recent": 6, "new_min_months": 18, "min_peers": 5,
        "keep_unknown_households": True,
    },
    "school": {"inside_m": 150, "adjacent_m": 300},
    "station": {"max_walk_m": 800, "straight_prefilter_m": 800, "detour_factor": 1.3},
    "shuttle": {"max_m": 800, "samsung_dest_keywords": ["화성", "DSR"], "required": False},
    "weights": {"liquidity": 0.35, "station": 0.20, "school": 0.10, "shuttle": 0.20, "commute": 0.15},
    "top_n": 10,
    "tiers": {
        "station_m": [800, 1200, 1600],      # 도보 10분/15분/20분 -> 등급 1/2/3, 그 밖 4
        "school_m": [300, 600],              # 큰길 안 건너고 300m 이내 = 1(단지 품음), 길 하나 건넘 = 2, 600m 이내 = 3
        "households": [800, 700, 500],       # 800+ 1 / 700+ 2 / 500+ 3 / 미만·미확인 = 제외
        "dsr_km": [10, 20, 30],              # 회사(DSR) 직선거리 -> 0/1/2, 그 밖 3
        "core_km": [10, 20, 30],             # 시청·강남·판교 중 가장 가까운 곳 -> 0/1/2, 그 밖 3
        "bus_detour": 1.3,
        "osm_per_run": 400, "geo_per_run": 300,  # 실행마다 이어서 판정할 단지 수
        "fill_budget_s": 360,                    # 판정 단계(도로·버스·동별 위치)마다 최대 6분                   # 정류장 직선거리 x 이 값 = 도보 추정
        "tier1_max_grade": 2,                # 1군: 모든 항목 등급 <= 2 (등급은 1=최상 ~ 4=최하)
        "tier2_max_threes": 2,               # 2군: 4등급 없음 + 3등급 항목 수 <= 2
    },
    "bus": {"enabled": True, "targets": ["강남역", "시청역"], "route_types": [11, 14, 16, 21],
            "max_stop_m": 500, "max_stops": 6, "target_m": 700},
    "quota": {
        "molit_daily": 9000,
        "kakao_daily": 90000,
        "kakao_walk_daily": 950,
        "kapt_daily": 90000,
        "gbus_daily": 9000,
    },
    "kapt": {
        "enabled": True,
        "list_url": "https://apis.data.go.kr/1613000/AptListService3/getSigunguAptList3",
        "info_url": "https://apis.data.go.kr/1613000/AptBasisInfoServiceV5/getAphusBassInfoV5",
    },
    "molit": {"url": "https://apis.data.go.kr/1613000/RTMSDataSvcAptTradeDev/getRTMSDataSvcAptTradeDev"},
    "paths": {"cache": "cache", "data": "data", "output": "output", "reports": "reports"},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path = "config.yaml") -> dict:
    p = Path(path)
    user = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _merge(DEFAULTS, user or {})


_SECRET_RE = re.compile(r"((?:serviceKey|key|apikey|api_key|KakaoAK)\s*[=:]\s*)[^&\s\"']+", re.I)


def redact(text) -> str:
    """오류 메시지·URL에서 인증키 값을 가린다 (공개 저장소에 커밋되는 파일용)."""
    return _SECRET_RE.sub(r"\1***", str(text))
