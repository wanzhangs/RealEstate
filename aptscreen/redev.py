"""재개발·재건축(정비사업) 진척 현황.

출처: 국토교통부_전국 도시정비사업 통합 데이터 (data.go.kr 15160169, 연 1회 갱신)
  항목: 시도, 시군구, 구역명칭, 현 사업추진단계, 사업유형, 사업시행자, 공급 예정 세대수
  공공데이터포털이 파일을 오픈API(api.odcloud.kr)로 자동 변환해 제공 → 기존 DATA_GO_KR_KEY 로 호출.
  단, 이 데이터에 대한 '활용신청'을 따로 해야 함 (안 했으면 401/403 → 리포트에 '미연결' 표시).

좌표가 없는 데이터라 카카오 장소검색(구역명)으로 위치를 찾고, 못 찾으면 구역명 속 '○○동' 중심으로 근사한다.
관심 단지와의 연결:
  - 본 단지: 같은 시군구의 재건축 구역 이름이 단지명과 겹치거나, 찾은 위치가 단지에서 200m 이내
  - 인근: 단지에서 반경(기본 1.5km) 안의 구역
"""
from __future__ import annotations

import datetime as dt
import math
import re
from pathlib import Path

import pandas as pd
import requests

from .util import KST, KV, QuotaExceeded, norm_name

NS = "15160169/v1"
SPEC_URL = f"https://infuser.odcloud.kr/oas/docs?namespace={NS}"
API_BASE = "https://api.odcloud.kr/api"
FALLBACK_PATH = f"/{NS}/uddi:4d7f16a9-b0fd-4d07-b266-d0ad82aeaf34"   # 2026-05-18 판

COLS = ["zone", "sido", "sigungu", "kind", "stage", "prog", "group", "operator", "supply", "lat", "lon", "loc_src", "loc_name"]

# 추진단계 → (진척 0~1, 묶음). 문자열 포함 여부로 판정 (위에서부터)
STAGES = [
    (("이전고시", "청산", "해산"), 1.0, "준공"),
    (("준공",), 1.0, "준공"),
    (("착공", "이주", "철거", "공사"), 0.9, "착공·이주"),
    (("관리처분",), 0.75, "관리처분"),
    (("사업시행", "시행인가", "시행계획"), 0.6, "사업시행인가"),
    (("조합설립", "조합", "시행자지정", "사업시행자 지정", "신탁", "지정개발"), 0.45, "조합설립"),
    (("추진위",), 0.3, "추진위"),
    (("구역지정", "정비구역", "정비계획"), 0.2, "구역지정"),
    (("예정", "기본계획", "후보", "신속통합", "입안"), 0.1, "예정·계획"),
]


class RedevUnavailable(RuntimeError):
    pass


def stage_of(s: str) -> tuple[float | None, str]:
    s = str(s or "").replace(" ", "")
    if not s or s.lower() == "nan":
        return None, "미상"
    for keys, p, g in STAGES:
        if any(k.replace(" ", "") in s for k in keys):
            return p, g
    return None, s[:10]


SIDO = {"서울": "서울특별시", "경기": "경기도", "인천": "인천광역시", "부산": "부산광역시", "대구": "대구광역시", "광주": "광주광역시",
        "대전": "대전광역시", "울산": "울산광역시", "세종": "세종특별자치시", "강원": "강원특별자치도", "충북": "충청북도", "충남": "충청남도",
        "전북": "전북특별자치도", "전남": "전라남도", "경북": "경상북도", "경남": "경상남도", "제주": "제주특별자치도"}


def sido_full(s: str) -> str:
    s = str(s or "").strip()
    for k, v in SIDO.items():
        if s.startswith(k):
            return v
    return s


def city_key(sido: str, sigungu: str) -> tuple[str, str]:
    """('경기도','용인시') / ('서울특별시','강남구') — 시군구의 첫 단위로 비교 (용인시 수지구 ↔ 용인시)."""
    sg = str(sigungu or "").replace(sido_full(sido), "").strip().split()
    return sido_full(sido), (sg[0] if sg else "")


def wl_city_key(sgg_name: str) -> tuple[str, str]:
    p = str(sgg_name or "").split()
    return (sido_full(p[0]) if p else ""), (p[1] if len(p) > 1 else "")


def hav(lat1, lon1, lat2, lon2) -> float:
    r = math.pi / 180
    a = math.sin((lat2 - lat1) * r / 2) ** 2 + math.cos(lat1 * r) * math.cos(lat2 * r) * math.sin((lon2 - lon1) * r / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(a))


# ------------------------------------------------------------------ 수집
def fetch(key: str, session: requests.Session | None = None) -> pd.DataFrame:
    from urllib.parse import unquote
    key = unquote(key) if "%" in key else key   # 인코딩 키/디코딩 키 모두 허용 (다른 API 와 동일)
    s = session or requests.Session()
    path = FALLBACK_PATH
    try:   # 매년 새 판이 올라오면 uddi 가 바뀌므로 명세에서 최신 경로를 찾음 (키 불필요)
        spec = s.get(SPEC_URL, timeout=20).json()
        paths = [p for p in (spec.get("paths") or {}) if "uddi:" in p]
        if paths:
            path = paths[-1]
    except Exception:  # noqa: BLE001
        pass
    rows, page = [], 1
    while True:
        r = s.get(API_BASE + path, params={"page": page, "perPage": 1000, "returnType": "JSON", "serviceKey": key}, timeout=30)
        if r.status_code in (401, 403):
            raise RedevUnavailable(f"국토부 '전국 도시정비사업 통합 데이터' 오픈API 활용신청이 필요하거나 아직 반영 전입니다 "
                                  f"(data.go.kr 15160169, HTTP {r.status_code}: {r.text[:80]})")
        if r.status_code >= 400:
            raise RedevUnavailable(f"정비사업 API 오류 {r.status_code}: {r.text[:150]}")
        d = r.json()
        if "data" not in d:
            raise RedevUnavailable(f"정비사업 API 응답 이상: {str(d)[:150]}")
        rows += d["data"]
        if not d["data"] or len(rows) >= int(d.get("totalCount") or 0) or page > 20:
            break
        page += 1
    return normalize(rows)


def _pick(r: dict, *names):
    for n in names:
        for k in r:
            if k.replace(" ", "") == n.replace(" ", ""):
                return r[k]
    return None


def normalize(rows: list[dict]) -> pd.DataFrame:
    out = []
    for r in rows:
        stg = str(_pick(r, "현 사업추진단계", "현사업추진단계", "사업단계") or "").strip()
        p, g = stage_of(stg)
        sup = _pick(r, "공급 예정 세대수", "공급예정세대수")
        try:
            sup = int(float(str(sup).replace(",", ""))) if sup not in (None, "") else None
        except ValueError:
            sup = None
        out.append({"zone": str(_pick(r, "구역명칭", "정비구역명") or "").strip(), "sido": sido_full(_pick(r, "시도") or ""),
                    "sigungu": str(_pick(r, "시군구", "시군명") or "").strip(), "kind": str(_pick(r, "사업유형") or "").strip(),
                    "stage": stg, "prog": p, "group": g, "operator": str(_pick(r, "사업시행자") or "").strip(), "supply": sup})
    return pd.DataFrame(out, columns=COLS[:9])


# ------------------------------------------------------------------ 위치
_SUFFIX = re.compile(r"(주택)?(재개발|재건축|도시환경|주거환경개선|주거환경)?(정비)?(사업)?(정비)?(구역|지구)?$")


def _core(zone: str) -> str:
    z = re.sub(r"\(.*?\)", "", zone).strip()
    for _ in range(2):
        z = _SUFFIX.sub("", z).strip() or z
    return z


def locate(kakao, z: dict) -> tuple[float | None, float | None, str, str]:
    """(lat, lon, 방법, 찾은 이름). 시군구 첫 단위가 주소에 들어 있는 결과만 인정."""
    _, city = city_key(z["sido"], z["sigungu"])
    core = _core(z["zone"])
    qs = [f"{z['sigungu']} {z['zone']}", f"{city} {core} {'재건축' if '재건축' in z['kind'] else '재개발'}", f"{city} {core}"]
    if "재건축" in z["kind"]:
        qs.append(f"{city} {core}아파트")
    seen = set()
    for q in qs:
        if q in seen:
            continue
        seen.add(q)
        for d in kakao.keyword(q):
            if city and city not in d.get("address_name", ""):
                continue
            return float(d["y"]), float(d["x"]), "장소검색", d.get("place_name", "")
    m = re.search(r"([가-힣]{1,4}\d*(?:\.\d)?동)", z["zone"])
    if m:
        g = kakao.geocode(f"{z['sido']} {z['sigungu']} {m.group(1)}")
        if g:
            return g["y"], g["x"], "동 중심", m.group(1)
    return None, None, "", ""


# ------------------------------------------------------------------ 갱신
def path_of(cfg: dict) -> Path:
    return Path(cfg["paths"]["data"]) / "redev.csv"


def refresh(cfg: dict, key: str, kakao, wl: pd.DataFrame, max_age_days: int = 7, force: bool = False,
            session: requests.Session | None = None) -> dict:
    """관심 단지가 있는 시·구의 정비구역만 저장(data/redev.csv). 7일에 한 번만 다시 받음 (원 데이터는 연 1회 갱신)."""
    p = path_of(cfg)
    st = {"ok": False, "msg": "", "at": "", "n": 0}
    meta = p.with_suffix(".json")
    import json
    if p.exists() and meta.exists() and not force:
        old = json.loads(meta.read_text(encoding="utf-8"))
        if old.get("ok") and old.get("at"):
            age = (dt.datetime.now(KST).date() - dt.date.fromisoformat(old["at"][:10])).days
            if age < max_age_days:
                return old
    try:
        raw = fetch(key, session)
    except RedevUnavailable as e:
        st["msg"] = str(e)
        if meta.exists():   # 예전에 받아 둔 게 있으면 그대로 쓰고 메시지만 남김
            old = json.loads(meta.read_text(encoding="utf-8"))
            if old.get("ok"):
                old["msg"] = "최근 갱신 실패(예전 자료 사용): " + str(e)
                return old
        meta.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        return st
    cities = {wl_city_key(s) for s in wl["sgg_name"].dropna().unique()}
    raw = raw[[city_key(a, b) in cities for a, b in zip(raw["sido"], raw["sigungu"])]].copy()
    locs = []
    for z in raw.to_dict("records"):
        try:
            locs.append(locate(kakao, z) if kakao else (None, None, "", ""))
        except QuotaExceeded:
            locs.append((None, None, "", ""))
    raw[["lat", "lon", "loc_src", "loc_name"]] = pd.DataFrame(locs, index=raw.index) if locs else None
    raw = raw.reindex(columns=COLS)
    raw.to_csv(p, index=False, encoding="utf-8-sig")
    st.update(ok=True, at=dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M"), n=len(raw),
              located=int(raw["lat"].notna().sum()), msg="")
    meta.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    return st


# ------------------------------------------------------------------ 단지 연결
def _name_hit(zone: str, names: list[str]) -> bool:
    zc = norm_name(_core(zone))
    zc = re.sub(r"(재건축|아파트|단지)$", "", zc)
    if len(zc) < 2:
        return False
    for n in names:
        nn = norm_name(n)
        if len(nn) >= 2 and (zc in nn or nn in zc):
            return True
    return False


def link(cfg: dict, lots: list[dict], near_km: float = 1.5) -> tuple[list[dict], dict]:
    """lots(리포트용 dict)에 'rd' 를 붙이고, 지도용 구역 목록과 상태를 돌려줌."""
    import json
    p = path_of(cfg)
    meta = p.with_suffix(".json")
    st = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {"ok": False, "msg": "아직 수집 전"}
    if not p.exists() or p.stat().st_size < 5:
        return [], st
    z = pd.read_csv(p, encoding="utf-8-sig")
    z = z.astype(object).where(z.notna(), None)
    zones = z.to_dict("records")
    for i, r in enumerate(zones):
        r["i"] = i
    for l in lots:
        names = [l.get("name") or ""] + str(l.get("names") or "").split(" · ")
        ck = wl_city_key(l.get("sgg_name") or "")
        self_z, near = None, []
        for r in zones:
            if city_key(r["sido"], r["sigungu"]) != ck:
                continue
            d = hav(l["lat"], l["lon"], r["lat"], r["lon"]) if (l.get("lat") and r.get("lat")) else None
            exact = r.get("loc_src") == "장소검색"
            if "재건축" in str(r["kind"]) and (_name_hit(r["zone"], names) or (exact and d is not None and d <= 0.2)):
                if self_z is None or (r["prog"] or 0) > (self_z["prog"] or 0):
                    self_z = r
                continue
            if d is not None and d <= near_km:
                near.append({"i": r["i"], "d": round(d, 2)})
        near.sort(key=lambda x: x["d"])
        l["rd"] = {"self": self_z["i"] if self_z else None, "near": near[:10]}
    return zones, st


def lot_score(rd: dict, zones: list[dict]) -> float:
    """정비 점수 0~1 (리포트에서 기본 가중치 0). 본 단지 재건축은 진척도, 아니면 인근 구역(조합설립 이후) 진척도 합 / 2."""
    if not rd:
        return 0.0
    if rd.get("self") is not None:
        return float(zones[rd["self"]].get("prog") or 0.1)
    s = sum((zones[n["i"]].get("prog") or 0) * (1 - n["d"] / 3) for n in rd.get("near", [])
            if (zones[n["i"]].get("prog") or 0) >= 0.45)
    return min(1.0, s / 2)
