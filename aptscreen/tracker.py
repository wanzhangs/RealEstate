"""관심 단지(지번 기준) 매매·전월세 원장과 지표 — git 으로 쌓고 GitHub Actions 에서 매일 갱신.

파일 (모두 텍스트 CSV, 정렬 고정 -> git diff 가 곧 '새 거래')
  data/watchlist.csv          관심 단지. lot_id = 시군구-법정동-지번 (같은 지번의 여러 단지명은 한 단지로)
  data/sale/<lot_id>.csv      매매 원장   (date, area, floor, price, cancelled, direct, name, first_seen)
  data/rent/<lot_id>.csv      전월세 원장 (date, area, floor, deposit, monthly, jeonse, contract_type, name, first_seen)
  data/listings.csv           (선택) 호가/매물 수 — 직접 입력 또는 별도 수집기가 채움
  data/summary.csv            단지별 지표 (리포트 입력)
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import pandas as pd

import warnings

from .util import KST, current_ym, shift_ym, ym_range

WL_COLS = ["lot_id", "name", "names", "sgg", "sgg_name", "umd", "jibun", "build_year", "households",
           "station", "walk_m", "school", "school_m", "shuttle_region", "dist_km", "center_km", "screen_score", "x", "y", "added"]
warnings.filterwarnings("ignore", category=FutureWarning, module=__name__)

SALE_COLS = ["date", "area", "floor", "price", "cancelled", "direct", "name", "first_seen"]
RENT_COLS = ["date", "area", "floor", "deposit", "monthly", "jeonse", "contract_type", "name", "first_seen"]
SALE_KEY = ["date", "area", "floor", "price"]
RENT_KEY = ["date", "area", "floor", "deposit", "monthly"]

# 구 신설로 시군구 코드가 바뀐 곳: 새 코드 -> 과거 데이터가 있는 옛 코드
SGG_ALIASES = {"41591": ["41590"], "41593": ["41590"], "41595": ["41590"], "41597": ["41590"],
               "41192": ["41190"], "41194": ["41190"], "41196": ["41190"]}


def today() -> str:
    return dt.datetime.now(KST).strftime("%Y-%m-%d")


def lot_id(sgg: str, umd: str, jibun: str) -> str:
    return re.sub(r"[^0-9A-Za-z가-힣-]", "_", f"{sgg}-{umd}-{jibun}")


class Paths:
    def __init__(self, cfg: dict):
        d = Path(cfg["paths"]["data"])
        self.wl, self.sale, self.rent = d / "watchlist.csv", d / "sale", d / "rent"
        self.listings, self.summary = d / "listings.csv", d / "summary.csv"


# ------------------------------------------------------------------ watchlist
def read_watchlist(cfg: dict) -> pd.DataFrame:
    p = Paths(cfg).wl
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame(columns=WL_COLS)
    df = pd.read_csv(p, dtype={"sgg": str, "jibun": str, "lot_id": str}, encoding="utf-8-sig")
    if "lot_id" not in df.columns:  # 이전 형식(apt_seq) 파일이면 비어 있는 것으로 취급
        return pd.DataFrame(columns=WL_COLS)
    return df


def init_watchlist(cfg: dict, candidates: pd.DataFrame, top: int | None = None, replace: bool = False) -> pd.DataFrame:
    """screen 결과(candidates_dedup.csv)에서 관심 단지 목록을 만든다.
    기본은 기존 목록에 없는 단지만 추가, replace=True 면 목록을 새 후보로 교체 (기존 원장 파일은 그대로 둠)."""
    wl = pd.DataFrame(columns=WL_COLS) if replace else read_watchlist(cfg)
    have = set(wl["lot_id"])
    c = candidates.sort_values("score", ascending=False)
    if top:
        c = c.head(top)
    rows = []
    for _, r in c.iterrows():
        lid = lot_id(str(r["sgg"]), r["umd"], str(r["jibun"]))
        if lid in have:
            continue
        also = r.get("also_named") if isinstance(r.get("also_named"), str) else ""
        rows.append({
            "lot_id": lid, "name": r["name"], "names": "|".join([r["name"]] + [x.strip() for x in also.split(",") if x.strip()]),
            "sgg": str(r["sgg"]), "sgg_name": r.get("sgg_name", ""), "umd": r["umd"], "jibun": str(r["jibun"]),
            "build_year": r.get("build_year"), "households": r.get("households"), "station": r.get("station_name"),
            "walk_m": r.get("walk_m"), "school": r.get("school_name"), "school_m": r.get("school_m"),
            "shuttle_region": r.get("shuttle_region"), "dist_km": round(float(r.get("dist_dsr_km", np.nan)), 1),
            "center_km": round(float(r.get("dist_center_km", r.get("dist_dsr_km", np.nan))), 1),
            "screen_score": round(float(r["score"]), 1), "x": r.get("x"), "y": r.get("y"), "added": today(),
        })
    if rows:
        wl = pd.concat([wl, pd.DataFrame(rows)], ignore_index=True)
    p = Paths(cfg).wl
    p.parent.mkdir(parents=True, exist_ok=True)
    for c in WL_COLS:
        if c not in wl.columns:
            wl[c] = np.nan
    wl[WL_COLS].to_csv(p, index=False, encoding="utf-8-sig")
    return wl


# ------------------------------------------------------------------ 원장
def _read(path: Path, cols: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path, dtype={"floor": str, "name": str, "contract_type": str, "first_seen": str},
                     encoding="utf-8-sig", keep_default_na=False, na_values=[""])
    for c in ("cancelled", "direct", "jeonse"):
        if c in df.columns:
            df[c] = df[c].astype(str).str.lower().isin(["true", "1"])
    return df


def _write(path: Path, df: pd.DataFrame, cols: list[str], key: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df[cols].sort_values(key + ["name"], kind="mergesort").reset_index(drop=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _norm_key(df: pd.DataFrame, key: list[str]) -> pd.Series:
    k = df[key].copy()
    if "area" in k:
        k["area"] = pd.to_numeric(k["area"], errors="coerce").round(2)
    if "floor" in k:
        k["floor"] = k["floor"].astype(str)
    return k.astype(str).apply("|".join, axis=1)


def merge(existing: pd.DataFrame, new: pd.DataFrame, cols: list[str], key: list[str], seen: str):
    """같은 키는 같은 거래: 기존 first_seen 유지, 나머지 필드(취소 여부 등)는 새 값으로. returns (merged, added)."""
    if new.empty:
        return existing, new
    new = new.copy()
    new["first_seen"] = seen
    ek = dict(zip(_norm_key(existing, key), existing["first_seen"])) if len(existing) else {}
    nk = _norm_key(new, key)
    new["first_seen"] = [ek.get(k, seen) for k in nk]
    added = new[~nk.isin(ek)]
    keep_old = existing[~_norm_key(existing, key).isin(set(nk))] if len(existing) else existing
    merged = pd.concat([keep_old, new[cols]], ignore_index=True)
    merged = merged.loc[~_norm_key(merged, key).duplicated(keep="last")]
    return merged, added


def _rows_for_lot(rows: list[dict], lot: pd.Series) -> list[dict]:
    pre = str(lot["sgg"])[:4]
    return [r for r in rows if str(r.get("sgg", ""))[:4] == pre and r.get("umd") == lot["umd"]
            and str(r.get("jibun")) == str(lot["jibun"])]


def _sale_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=SALE_COLS)
    df = pd.DataFrame(rows).rename(columns={"apt_name": "name"})
    df["direct"] = df.get("direct", False)
    return df[[c for c in SALE_COLS if c != "first_seen"]]


def _rent_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=RENT_COLS)
    df = pd.DataFrame(rows).rename(columns={"apt_name": "name"})
    return df[[c for c in RENT_COLS if c != "first_seen"]]


def sgg_codes(wl: pd.DataFrame, history: bool) -> list[str]:
    codes = set(wl["sgg"].astype(str))
    if history:
        for c in list(codes):
            codes.update(SGG_ALIASES.get(c, []))
    return sorted(codes)


def update(cfg: dict, sale_api, rent_api, months: list[str], seen: str, log=print) -> dict:
    """months 의 매매·전월세를 다시 받아 관심 단지 원장에 병합. returns {lot_id: (n_sale_added, n_rent_added)}."""
    wl = read_watchlist(cfg)
    P = Paths(cfg)
    hist = len(months) > 6
    codes = sgg_codes(wl, history=hist)
    sale_rows, rent_rows = [], []
    failed = []
    streak, down = 0, False      # 연속 실패가 이어지면 API 장애로 보고 남은 지역은 캐시로 (일일 실행 40분 제한 보호)
    from .util import QuotaExceeded
    for i, sgg in enumerate(codes, 1):
        for ym in months:
            for api, bucket in ((sale_api, sale_rows), (rent_api, rent_rows)):
                if api is None:
                    continue
                if not down:
                    try:
                        api.sync_month(sgg, ym, force=ym >= shift_ym(current_ym(), -2))
                        streak = 0
                    except QuotaExceeded:
                        raise
                    except Exception as e:  # noqa: BLE001  한 지역·한 달 실패가 전체를 멈추지 않게 (캐시된 값은 그대로 사용)
                        failed.append(f"{sgg}/{ym}")
                        streak += 1
                        log(f"  [건너뜀] {sgg} {ym}: {str(e)[:150]}")
                        if streak >= int(cfg.get("tracker", {}).get("max_fail_streak", 3)):
                            down = True
                            log("  [중단] 실거래 API 연속 실패 -> 서비스 장애로 보고 남은 지역은 받아둔 자료로 리포트 (다음 실행에서 이어서)")
                bucket += api.read_month(sgg, ym)
        log(f"  [{i}/{len(codes)}] {sgg} {months[0]}~{months[-1]}")
    total = len(codes) * len(months) * ((sale_api is not None) + (rent_api is not None))
    if total and len(failed) == total and not down:
        raise RuntimeError("모든 지역 수집 실패 - API 키/서비스 상태 확인 필요")
    out = {}
    for _, lot in wl.iterrows():
        f_sale, f_rent = P.sale / f"{lot['lot_id']}.csv", P.rent / f"{lot['lot_id']}.csv"
        n1 = n2 = 0
        if sale_api is not None:
            m, a = merge(_read(f_sale, SALE_COLS), _sale_frame(_rows_for_lot(sale_rows, lot)), SALE_COLS, SALE_KEY, seen)
            _write(f_sale, m, SALE_COLS, SALE_KEY)
            n1 = len(a)
        if rent_api is not None:
            m, a = merge(_read(f_rent, RENT_COLS), _rent_frame(_rows_for_lot(rent_rows, lot)), RENT_COLS, RENT_KEY, seen)
            _write(f_rent, m, RENT_COLS, RENT_KEY)
            n2 = len(a)
        out[lot["lot_id"]] = (n1, n2)
    return out


def seed_months(cfg: dict) -> list[str]:
    return ym_range(cfg["period"]["start"], current_ym())


def daily_months(n: int = 3) -> list[str]:
    return [shift_ym(current_ym(), -k) for k in range(n - 1, -1, -1)]


# ------------------------------------------------------------------ 지표
def _ym(s: pd.Series) -> pd.Series:
    return s.astype(str).str[:7]


def main_type(sale: pd.DataFrame, rent: pd.DataFrame) -> int | None:
    """대표 타입 = 매매 거래가 가장 많은 전용면적(반올림 ㎡). 매매가 없으면 전월세 기준."""
    a = sale["area"].dropna() if len(sale) else pd.Series(dtype=float)
    if a.empty:
        a = rent["area"].dropna() if len(rent) else a
    if a.empty:
        return None
    return int(a.round().value_counts().idxmax())


def monthly(df: pd.DataFrame, value: str, area_type: int) -> pd.Series:
    d = df[df["area"].round() == area_type]
    if d.empty:
        return pd.Series(dtype=float)
    return d.groupby(_ym(d["date"]))[value].median()


def window(df: pd.DataFrame, end: str, months: int) -> pd.DataFrame:
    start = (pd.Period(end, "M") - (months - 1)).strftime("%Y-%m")
    ym = _ym(df["date"])
    return df[(ym >= start) & (ym <= end)]


def type_metrics(s_all: pd.DataFrame, rent: pd.DataFrame, t: int, asof: str) -> dict:
    """한 면적타입의 지표. s_all = 취소 제외 매매."""
    s_t = s_all[s_all["area"].round() == t] if len(s_all) else s_all
    r_t = rent[rent["area"].round() == t] if len(rent) else rent
    j_t = r_t[r_t["jeonse"]] if len(r_t) else r_t
    r = {"area_type": t, "pyeong": round(t / 3.3058, 1)}
    w3 = window(s_t, asof, 3) if len(s_t) else s_t
    w = w3 if len(w3) >= 2 else (window(s_t, asof, 6) if len(s_t) else s_t)
    r["sale_med"] = w["price"].median() if len(w) else np.nan
    r["sale_n"] = len(w)
    r["sale_win"] = "3개월" if w is w3 else "6개월"
    if len(s_t):
        yago = (pd.Period(asof, "M") - 12).strftime("%Y-%m")
        wy = window(s_t, yago, 6 if r["sale_win"] == "6개월" else 3)
        r["sale_yoy"] = (r["sale_med"] / wy["price"].median() - 1) if len(wy) and pd.notna(r["sale_med"]) else np.nan
        pk = monthly(s_t[_ym(s_t["date"]) <= "2022-12"], "price", t).rolling(3, min_periods=1).median()
        r["peak"] = pk.max() if len(pk) else np.nan
        r["vs_peak"] = (r["sale_med"] / r["peak"] - 1) if pd.notna(r["peak"]) and pd.notna(r["sale_med"]) else np.nan
        last = s_t.sort_values("date").iloc[-1]
        r["last_sale_date"], r["last_sale_price"], r["last_sale_floor"] = last["date"], last["price"], last["floor"]
        r["sale_n_12m"] = len(window(s_t, asof, 12))
        r["sale_n_all"] = len(s_t)
    else:
        r.update(sale_yoy=np.nan, peak=np.nan, vs_peak=np.nan, sale_n_12m=0, sale_n_all=0)
    wj = window(j_t, asof, 6) if len(j_t) else j_t
    r["jeonse_med"] = wj["deposit"].median() if len(wj) else np.nan
    r["jeonse_n"] = len(wj)
    sale6 = window(s_t, asof, 6)["price"].median() if len(s_t) else np.nan
    if pd.isna(sale6):
        sale6 = window(s_t, asof, 12)["price"].median() if len(s_t) else np.nan
    r["jeonse_ratio"] = r["jeonse_med"] / sale6 if pd.notna(r["jeonse_med"]) and pd.notna(sale6) and sale6 else np.nan
    wm = window(r_t[~r_t["jeonse"]], asof, 6) if len(r_t) else r_t
    r["wolse_n"] = len(wm)
    r["wolse_deposit_med"] = wm["deposit"].median() if len(wm) else np.nan
    r["wolse_monthly_med"] = wm["monthly"].median() if len(wm) else np.nan
    r["rent_n_all"] = len(r_t)
    return r


def compute_summary(cfg: dict, asof: str | None = None, min_records: int = 5) -> pd.DataFrame:
    """평형(전용면적 타입)별 지표 -> data/summary_types.csv, 대표 타입(매매 최다) -> data/summary.csv.
    매매 중위: 최근 3개월(2건 미만이면 6개월) · 전세 중위: 최근 6개월 · 전세가율 = 전세 중위 / 최근 6개월 매매 중위."""
    wl = read_watchlist(cfg)
    P = Paths(cfg)
    asof = asof or dt.datetime.now(KST).strftime("%Y-%m")
    listings = pd.read_csv(P.listings, dtype={"lot_id": str}, encoding="utf-8-sig") if P.listings.exists() else pd.DataFrame()
    rows, mains = [], []
    for _, lot in wl.iterrows():
        sale = _read(P.sale / f"{lot['lot_id']}.csv", SALE_COLS)
        rent = _read(P.rent / f"{lot['lot_id']}.csv", RENT_COLS)
        sale = sale[~sale["cancelled"]] if len(sale) else sale
        if cfg["liquidity"]["exclude_direct"] and len(sale):
            sale = sale[~sale["direct"]]
        t_main = main_type(sale, rent)
        cnt = pd.concat([sale["area"].round(), rent["area"].round()]).dropna().value_counts() if (len(sale) or len(rent)) else pd.Series(dtype=int)
        types = sorted(int(t) for t, n in cnt.items() if n >= min_records or int(t) == t_main)
        li = listings[listings["lot_id"] == lot["lot_id"]] if len(listings) else listings
        for t in types:
            r = {"lot_id": lot["lot_id"], "name": lot["name"], "is_main": t == t_main, **type_metrics(sale, rent, t, asof)}
            if len(li):
                lt = li[li["area_type"].round() == t] if "area_type" in li.columns else li.iloc[0:0]
                lt = lt if len(lt) else (li[li["area_type"].isna()] if "area_type" in li.columns else li)
                if len(lt):
                    x = lt.sort_values("date").iloc[-1]
                    for c in ("ask_low", "ask_med", "n_listings", "n_jeonse_listings"):
                        r[c] = x.get(c, np.nan)
                    r["listing_date"] = x.get("date")
            rows.append(r)
            if t == t_main:
                mains.append(r)
        if t_main is None:
            mains.append({"lot_id": lot["lot_id"], "name": lot["name"], "area_type": None})
    types_df = pd.DataFrame(rows)
    types_df.to_csv(P.summary.with_name("summary_types.csv"), index=False, encoding="utf-8-sig")
    out = pd.DataFrame(mains)
    out.to_csv(P.summary, index=False, encoding="utf-8-sig")
    return out
