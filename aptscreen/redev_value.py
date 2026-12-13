"""재개발 구역 업사이드 추정 (프린세스복식 '공시가 x 배수' 프리미엄을 보완한 모델).

구역 안 빌라(연립다세대) 실거래마다
  종전자산 추정 = 대지권면적 x 같은 법정동 토지(대지) 실거래 단가 x k + 건물 잔존가치
  조합원(우선공급)가 = 인근 신축 84㎡ 시세 x 할인율
  분담금 = 조합원가 - 종전자산 추정
  총투입 = 매수가 + 분담금 + 취득세 + 기회비용(금리 x 잔여기간)
  업사이드 = 신축 시세 - 총투입,  비중 = 업사이드 / 총투입,  연환산 = (1+비중)^(1/잔여기간) - 1
을 보수/기준/낙관 3개 시나리오로 계산.

자료: 국토부 연립다세대 매매 실거래(대지권면적 포함)·토지 매매 실거래(DATA_GO_KR_KEY),
      (브이월드 공시지가는 GitHub Actions 해외 IP 차단으로 쓰지 않음 -> 토지 실거래 단가로 대체),
      아파트 매매 실거래 캐시(신축 시세), 정비구역(data/redev.csv), 도심복합 구역 시드(data/gongju_zones.csv).
한계: 구역 경계가 없어 '구역 중심 반경 r 안 지번'으로 근사. 권리산정기준일·현금청산 여부는 구역별 확인 필요.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
import requests

from .util import KV, QuotaExceeded, redact, current_ym, haversine_m, shift_ym, ym_range

RH_URL = "https://apis.data.go.kr/1613000/RTMSDataSvcRHTrade/getRTMSDataSvcRHTrade"
LAND_URL = "https://apis.data.go.kr/1613000/RTMSDataSvcLandTrade/getRTMSDataSvcLandTrade"
VW = "https://api.vworld.kr/ned/data"

DEFAULT = {
    "enabled": True,
    "months": 24,                 # 구역 내 빌라 실거래 조회 기간
    "zone_radius_m": 300,         # 구역 중심에서 이 반경 안 지번 = 구역 내로 간주 (경계 자료 없음)
    "near_watch_km": 5.0,         # 관심 단지 이 거리 안 구역만 (전 구역은 호출량이 큼)
    "max_zones": 60,
    "stages": ["구역지정", "추진위", "조합설립", "사업시행인가", "관리처분"],   # 착공 이후는 입주권 시장이라 제외
    "kinds": ["재개발"],          # kind 에 이 글자가 있는 구역 (재건축은 아파트 시세로 이미 추적)
    "k_land": [0.75, 0.85, 0.95], # 보수/기준/낙관: 감정가(토지분) ≈ 동네 대지 실거래 단가 x k
    "member_discount": [0.85, 0.80, 0.75],   # 조합원가 = 신축 시세 x 이 값
    "new_price_adj": [0.95, 1.0, 1.05],      # 신축 시세 가정
    "bldg_won_per_m2": 1_500_000, "bldg_life": 40,
    "acq_tax": 0.011, "fin_rate": 0.04,
    "princess_mult": {"apt": 1.85, "house": 2.50},
    "new_build_years": 7,         # 신축 = 준공 n년 이내
}
YEARS = {"구역지정": 9, "추진위": 8, "조합설립": 6.5, "사업시행인가": 5, "관리처분": 3.5, "착공·이주": 2.5}


def _num(v):
    try:
        return float(str(v).replace(",", "").strip())
    except (TypeError, ValueError):
        return np.nan


def pnu(b_code: str, jibun: str) -> str | None:
    """법정동코드 10자리 + 산(1/2) + 본번 4 + 부번 4."""
    j = str(jibun or "").strip()
    if not b_code or len(b_code) != 10 or not j:
        return None
    san = "2" if j.startswith("산") else "1"
    j = j.lstrip("산").strip()
    a, _, b = j.partition("-")
    if not a.isdigit() or (b and not b.isdigit()):
        return None
    return f"{b_code}{san}{int(a):04d}{int(b or 0):04d}"


# ------------------------------------------------------------------ 클라이언트
class RHTrade:
    """연립다세대 매매 실거래 (XML). 결과는 cache/molit_rh/<sgg>/<ym>.jsonl."""

    def __init__(self, key: str, kv: KV, cache_dir: str | Path, url: str = RH_URL, daily_limit: int = 9000):
        import xml.etree.ElementTree as ET
        self.ET = ET
        self.key = unquote(key) if "%" in key else key
        self.kv, self.url, self.limit = kv, url, daily_limit
        self.root = Path(cache_dir) / "molit_rh"
        self.s = requests.Session()

    def _items(self, sgg: str, ym: str) -> list[dict]:
        out, page = [], 1
        while True:
            self.kv.hit("molit", self.limit)
            r = self.s.get(self.url, params={"serviceKey": self.key, "LAWD_CD": sgg, "DEAL_YMD": ym,
                                             "pageNo": page, "numOfRows": 1000}, timeout=30)
            r.raise_for_status()
            root = self.ET.fromstring(r.content)
            if root.tag == "OpenAPI_ServiceResponse":
                msg = (root.findtext(".//returnAuthMsg") or "") + (root.findtext(".//errMsg") or "")
                if "LIMITED" in msg.upper():
                    raise QuotaExceeded("molit_rh")
                raise RuntimeError(f"연립다세대 실거래 API 오류: {msg} (활용신청 확인)")
            items = root.findall(".//item")
            for el in items:
                t = lambda k: (el.findtext(k) or "").strip()  # noqa: E731
                y, m, d = t("dealYear"), t("dealMonth"), t("dealDay")
                out.append({"sgg": sgg, "umd_cd": t("umdCd"), "umd": t("umdNm"), "jibun": t("jibun"), "name": t("mhouseNm"),
                            "land_ar": _num(t("landAr")), "area": _num(t("excluUseAr")), "price": _num(t("dealAmount")),
                            "floor": t("floor"), "build_year": t("buildYear"),
                            "date": f"{int(y):04d}-{int(m):02d}-{int(d):02d}" if y and m and d else "",
                            "cancelled": bool(t("cdealType")), "direct": t("dealingGbn") == "직거래"})
            if not items or len(out) >= int(root.findtext(".//totalCount") or 0):
                return out
            page += 1

    def month(self, sgg: str, ym: str, recent: bool) -> list[dict]:
        memo = self.__dict__.setdefault("_memo", {})
        if (sgg, ym) in memo:
            return memo[(sgg, ym)]
        memo[(sgg, ym)] = self._month(sgg, ym, recent)
        return memo[(sgg, ym)]

    def _month(self, sgg: str, ym: str, recent: bool) -> list[dict]:
        p = self.root / sgg / f"{ym}.jsonl"
        if p.exists() and not recent:
            return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x]
        rows = self._items(sgg, ym)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        return rows


class LandTrade(RHTrade):
    """토지 매매 실거래 (XML). 대지(지목 '대') 거래의 ㎡당 단가. 결과는 cache/molit_land/<sgg>/<ym>.jsonl."""

    def __init__(self, key: str, kv: KV, cache_dir: str | Path, daily_limit: int = 9000):
        super().__init__(key, kv, cache_dir, LAND_URL, daily_limit)
        self.root = Path(cache_dir) / "molit_land"

    def _items(self, sgg: str, ym: str) -> list[dict]:
        out, page = [], 1
        while True:
            self.kv.hit("molit", self.limit)
            r = self.s.get(self.url, params={"serviceKey": self.key, "LAWD_CD": sgg, "DEAL_YMD": ym,
                                             "pageNo": page, "numOfRows": 1000}, timeout=30)
            r.raise_for_status()
            root = self.ET.fromstring(r.content)
            if root.tag == "OpenAPI_ServiceResponse":
                msg = (root.findtext(".//returnAuthMsg") or "") + (root.findtext(".//errMsg") or "")
                if "LIMITED" in msg.upper():
                    raise QuotaExceeded("molit_land")
                raise RuntimeError(f"토지 실거래 API 오류: {msg}")
            items = root.findall(".//item")
            for el in items:
                t = lambda k: (el.findtext(k) or "").strip()  # noqa: E731
                out.append({"sgg": sgg, "umd": t("umdNm"), "jimok": t("jimok"), "use": t("landUse"),
                            "area": _num(t("dealArea")), "price": _num(t("dealAmount")),
                            "share": t("shareDealingType"), "cancelled": bool(t("cdealType")), "direct": t("dealingGbn") == "직거래"})
            if not items or len(out) >= int(root.findtext(".//totalCount") or 0):
                return out
            page += 1


def land_unit_prices(rows: list[dict]) -> tuple[dict, dict]:
    """대지(지목 '대')·지분거래 아님·30~1000㎡ 거래의 원/㎡ 중위: (법정동별, 시군구별)."""
    ok = [r for r in rows if r["jimok"] == "대" and not r["cancelled"] and not r["share"] and r["area"] == r["area"]
          and 30 <= (r["area"] or 0) <= 1000 and r["price"]]
    by_umd, by_sgg = {}, {}
    for r in ok:
        u = r["price"] * 1e4 / r["area"]
        by_umd.setdefault((r["sgg"], r["umd"]), []).append(u)
        by_sgg.setdefault(r["sgg"], []).append(u)
    med = lambda d, n: {k: float(np.median(v)) for k, v in d.items() if len(v) >= n}  # noqa: E731
    return med(by_umd, 3), med(by_sgg, 5)


class VWorld:
    """브이월드 NED 속성조회: 개별공시지가(원/㎡), 공동주택가격. 키는 VWORLD_KEY, 도메인은 VWORLD_DOMAIN."""

    def __init__(self, key: str, kv: KV, domain: str = "", daily_limit: int = 30000):
        self.key, self.kv, self.domain, self.limit = key, kv, domain, daily_limit
        self.s = requests.Session()

    def _get(self, op: str, params: dict) -> list[dict]:
        ck = f"vw:{op}:" + json.dumps(params, sort_keys=True)
        if self.kv.has(ck):
            return self.kv.get(ck)
        self.kv.hit("vworld", self.limit)
        q = {"key": self.key, "format": "json", "numOfRows": 1000, "pageNo": 1, **params}
        if self.domain:
            q["domain"] = self.domain
        r = self.s.get(f"{VW}/{op}", params=q, timeout=30)
        r.raise_for_status()
        js = r.json()
        out = []
        for v in js.values():   # {"indvdLandPrices": {"field": [...]}} 형태 (이름이 달라도 field 목록을 찾음)
            if isinstance(v, dict) and "field" in v:
                f = v["field"]
                out = f if isinstance(f, list) else [f]
            elif isinstance(v, dict) and v.get("error"):
                raise RuntimeError(f"브이월드 오류: {v}")
        if "response" in js and isinstance(js["response"], dict) and js["response"].get("status") == "ERROR":
            raise RuntimeError(f"브이월드 오류: {js['response'].get('error')}")
        self.kv.set(ck, out)
        return out

    errors: list = []

    def safe(self, fn, *a):
        try:
            return fn(*a)
        except (requests.RequestException, RuntimeError, ValueError) as e:
            if len(self.errors) < 5:
                self.errors.append(redact(f"{fn.__name__}: {str(e)[:200]}"))
            return np.nan

    def land_price(self, pnu_: str, year: int) -> float:
        """원/㎡. 해당 연도가 없으면 전년도."""
        for y in (year, year - 1):
            rows = self._get("getIndvdLandPriceAttr", {"pnu": pnu_, "stdrYear": str(y)})
            v = [_num(r.get("pblntfPclnd")) for r in rows]
            v = [x for x in v if x and not math.isnan(x)]
            if v:
                return float(v[0])
        return np.nan

    def apt_price_per_m2(self, pnu_: str, year: int) -> float:
        """공동주택(연립·다세대 포함) 공시가격 / 전용면적 중위 (원/㎡). 호수를 모르므로 필지 전체 중위."""
        for y in (year, year - 1):
            rows = self._get("getApartHousingPriceAttr", {"pnu": pnu_, "stdrYear": str(y)})
            v = [(_num(r.get("pblntfPc")), _num(r.get("prvuseAr"))) for r in rows]
            v = [p / a for p, a in v if p and a and not math.isnan(p) and not math.isnan(a) and a > 0]
            if v:
                return float(np.median(v))
        return np.nan


# ------------------------------------------------------------------ 구역
def load_zones(data_dir: Path) -> pd.DataFrame:
    z = []
    p = data_dir / "redev.csv"
    if p.exists():
        r = pd.read_csv(p, encoding="utf-8-sig")
        r["src"], r["base_date"] = "정비사업", ""
        z.append(r)
    g = data_dir / "gongju_zones.csv"
    if g.exists():
        q = pd.read_csv(g, encoding="utf-8-sig", dtype=str).fillna("")
        q = q[q["zone"].str.strip() != ""]
        if len(q):
            q["kind"] = "도심복합(재개발)"
            q["group"] = q.get("stage", "")
            q["prog"] = np.nan
            for c in ("lat", "lon"):
                q[c] = pd.to_numeric(q.get(c), errors="coerce")
            q["src"] = "도심복합"
            z.append(q)
    return pd.concat(z, ignore_index=True) if z else pd.DataFrame()


def sgg_codes(sigungu: pd.DataFrame, sido: str, sgg: str) -> list[str]:
    pre = f"{sido} {sgg}".strip()
    return [str(c) for c, n in zip(sigungu["code"], sigungu["name"]) if str(n).startswith(pre)]


def new_build_price(apt: pd.DataFrame, sggs: list[str], cfg: dict, year: int) -> tuple[float, int]:
    """인근(같은 시군구) 준공 n년 이내 전용 80~86㎡ 최근 12개월 매매 중위(만원)."""
    if apt.empty:
        return np.nan, 0
    lo = shift_ym(current_ym(), -12)
    t = apt[apt["sgg"].astype(str).isin(sggs) & apt["area"].between(80, 86) & (apt["ym"].astype(str) >= lo)]
    t = t[~t["cancelled"].astype(bool)]
    by = pd.to_numeric(t["build_year"], errors="coerce")
    for n in (cfg["new_build_years"], cfg["new_build_years"] + 5):
        s = t[by >= year - n]["price"]
        if len(s) >= 5:
            return float(s.median()), int(len(s))
    return np.nan, 0


def scenario(price, land_ar, area, build_year, land_won, newp, years, cfg) -> list[dict]:
    """한 매물(만원 단위 가격)에 대한 보수/기준/낙관 계산. 반환 금액은 만원."""
    out = []
    age = max(0.0, (pd.Timestamp.now().year - _num(build_year))) if not math.isnan(_num(build_year)) else 30.0
    bldg = area * cfg["bldg_won_per_m2"] * max(0.1, 1 - age / cfg["bldg_life"]) / 1e4 if area == area else 0.0
    for i, name in enumerate(["보수", "기준", "낙관"]):
        jj = land_ar * land_won * cfg["k_land"][i] / 1e4 + bldg          # 종전자산 추정 (만원)
        nb = newp * cfg["new_price_adj"][i]
        member = nb * cfg["member_discount"][i]
        burden = member - jj
        total = price + burden + price * cfg["acq_tax"] + price * cfg["fin_rate"] * years
        up = nb - total
        ratio = up / total if total > 0 else np.nan
        ann = (1 + ratio) ** (1 / years) - 1 if ratio == ratio and ratio > -1 else np.nan
        out.append({"sc": name, "jongjeon": jj, "member": member, "burden": burden, "total": total, "upside": up,
                    "ratio": ratio, "annual": ann})
    return out


def run(cfg: dict, kv: KV, kakao, data_dir: Path, cache_dir: Path, watch: pd.DataFrame, log=print) -> dict:
    C = {**DEFAULT, **(cfg.get("redev_value") or {})}
    if not C["enabled"]:
        return {"ok": False, "msg": "꺼짐"}
    key = os.environ.get("DATA_GO_KR_KEY")
    if not key:
        return {"ok": False, "msg": "DATA_GO_KR_KEY 없음"}
    rh = RHTrade(key, kv, cache_dir)
    ld = LandTrade(key, kv, cache_dir)
    sigungu = pd.read_csv(data_dir / "sigungu.csv", dtype={"code": str}, encoding="utf-8-sig")
    zones = load_zones(data_dir)
    if zones.empty:
        return {"ok": False, "msg": "구역 자료 없음"}
    for i in zones.index[(zones["src"] == "도심복합") & zones["lat"].isna()]:   # 시드에 좌표가 없으면 카카오 장소검색
        docs = kakao.keyword(f"{zones.at[i, 'sigungu']} {zones.at[i, 'query'] or zones.at[i, 'zone']}")
        if docs:
            zones.at[i, "lat"], zones.at[i, "lon"] = float(docs[0]["y"]), float(docs[0]["x"])
    zones = zones[zones["kind"].astype(str).str.contains("|".join(C["kinds"])) & zones["lat"].notna()]
    zones = zones[zones["group"].astype(str).isin(C["stages"]) | (zones["src"] == "도심복합")]
    if len(watch) and watch["y"].notna().any():
        wy, wx = watch["y"].astype(float).to_numpy(), watch["x"].astype(float).to_numpy()
        zones = zones.assign(near_km=[min(haversine_m(a, b, y, x) for y, x in zip(wy, wx)) / 1000 for a, b in zip(zones["lat"], zones["lon"])])
        zones = zones[(zones["near_km"] <= C["near_watch_km"]) | (zones["src"] == "도심복합")].sort_values("near_km")
    zones = zones.head(C["max_zones"])
    log(f"재개발 업사이드: 대상 구역 {len(zones)}곳")
    from .pipeline import load_trades
    year = pd.Timestamp.now().year
    yms = ym_range(shift_ym(current_ym(), -(C["months"] - 1)), current_ym())
    recent = set(yms[-3:])
    rows, zrows = [], []
    apt_memo: dict = {}
    errs: list = []
    names = dict(zip(sigungu["code"], sigungu["name"]))
    try:
        for _, z in zones.iterrows():
            sggs = sgg_codes(sigungu, str(z.get("sido", "")), str(z.get("sigungu", "")))
            if not sggs:
                continue
            k = tuple(sggs)
            if k not in apt_memo:
                a = load_trades(cache_dir, sggs)
                if len(a):
                    a["area"] = pd.to_numeric(a["area"], errors="coerce")
                apt_memo[k] = a
            apt = apt_memo[k]
            # 구역 중심과 반경 위 4점의 법정동 -> 그 동 거래만 지오코딩 (호출량 절약)
            dl = C["zone_radius_m"] / 111000
            dongs = {kakao.b_code(z["lon"] + dx / math.cos(math.radians(z["lat"])), z["lat"] + dy)
                     for dx, dy in ((0, 0), (dl, 0), (-dl, 0), (0, dl), (0, -dl))}
            dongs = {d for d in dongs if d}
            newp, nn = new_build_price(apt, sggs, C, year)
            yrs = YEARS.get(str(z.get("group")), 7.0)
            tr, lt = [], []
            try:
                for s in sggs:
                    for ym in yms:
                        tr.extend(rh.month(s, ym, ym in recent))
                        lt.extend(ld.month(s, ym, ym in recent))
            except (requests.RequestException, RuntimeError) as e:
                errs.append(redact(f"{z['zone']}: 연립다세대 실거래 {str(e)[:200]}"))
                if len(errs) >= 3 and len({x.split(': ', 1)[1] for x in errs[-3:]}) == 1:
                    log(f"  [중단] 같은 오류 반복: {e}")
                    break
                continue
            lu_umd, lu_sgg = land_unit_prices(lt)
            near = []
            for t in tr:
                if t["cancelled"] or t["direct"] or not t["price"] or not t["land_ar"]:
                    continue
                if dongs and (t["sgg"] + str(t["umd_cd"])) not in dongs:
                    continue
                g = kakao.geocode(f"{names.get(t['sgg'], '')} {t['umd']} {t['jibun']}")
                if not g or haversine_m(z["lat"], z["lon"], g["y"], g["x"]) > C["zone_radius_m"]:
                    continue
                lw = lu_umd.get((t["sgg"], t["umd"]), lu_sgg.get(t["sgg"], np.nan))   # 원/㎡
                lw_src = "동" if (t["sgg"], t["umd"]) in lu_umd else "시군구" if t["sgg"] in lu_sgg else ""
                rec = {"zone": z["zone"], "src": z["src"], "date": t["date"], "umd": t["umd"], "jibun": t["jibun"], "name": t["name"],
                       "price": t["price"], "area": t["area"], "land_ar": t["land_ar"], "build_year": t["build_year"],
                       "land_won_m2": lw, "land_src": lw_src,
                       "new84": newp, "years": yrs,
                       "after_base_date": bool(z.get("base_date")) and t["date"] > str(z.get("base_date"))}
                if lw == lw and newp == newp:
                    for sc in scenario(t["price"], t["land_ar"], t["area"], t["build_year"], lw, newp, yrs, C):
                        rec.update({f"{k}_{sc['sc']}": v for k, v in sc.items() if k != "sc"})
                near.append(rec)
            rows.extend(near)
            d = pd.DataFrame(near)
            base = d["ratio_기준"].dropna() if "ratio_기준" in d else pd.Series(dtype=float)
            zrows.append({"zone": z["zone"], "src": z["src"], "sigungu": f"{z.get('sido', '')} {z.get('sigungu', '')}".strip(),
                          "kind": z.get("kind"), "stage": z.get("group"), "years": yrs, "lat": z["lat"], "lon": z["lon"],
                          "near_km": round(float(z.get("near_km", np.nan)), 1) if z.get("near_km") == z.get("near_km") else None,
                          "n": len(d), "price_med": d["price"].median() if len(d) else np.nan,
                          "land_ar_med": d["land_ar"].median() if len(d) else np.nan, "new84": newp, "new84_n": nn,
                          "jongjeon_med": d["jongjeon_기준"].median() if "jongjeon_기준" in d else np.nan,
                          "burden_med": d["burden_기준"].median() if "burden_기준" in d else np.nan,
                          "ratio_lo": d["ratio_보수"].median() if "ratio_보수" in d else np.nan,
                          "ratio_med": base.median() if len(base) else np.nan,
                          "ratio_hi": d["ratio_낙관"].median() if "ratio_낙관" in d else np.nan,
                          "annual_med": d["annual_기준"].median() if "annual_기준" in d else np.nan,
                          "land_won_m2_med": d["land_won_m2"].median() if len(d) else np.nan,
                          "cash_risk": int(d["after_base_date"].sum()) if len(d) else 0,
                          "base_date": z.get("base_date", "")})
            log(f"  {z['zone']}: 거래 {len(d)}건, 신축84 {newp if newp == newp else '-'}만원, 업사이드(기준) {zrows[-1]['ratio_med']}")
    except QuotaExceeded as e:
        log(f"  [알림] {e} 한도 -> 받은 만큼 저장, 다음 실행에서 이어서")
    out = data_dir / "redev_value"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "trades.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(zrows).to_csv(out / "zones.csv", index=False, encoding="utf-8-sig")
    return {"ok": bool(zrows), "zones": len(zrows), "trades": len(rows), "with_upside": int(sum(1 for z in zrows if z["ratio_med"] == z["ratio_med"])),
            "errors": errs[:5]}
