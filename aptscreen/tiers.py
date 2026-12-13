"""후보군 등급(가중치 대신 이산 등급 + 맨해튼 거리).

항목별 등급 1(최상)~4(최하): 환금성 · 초등학교 · 역(광역버스 보정) · 세대수 · 셔틀 · 회사(DSR) 거리 · 핵심지(시청·강남·판교) 거리.
순위 = 등급 합(이상점 (1,…,1)에서의 맨해튼 거리 + 7). 동점은 하락기 회전율(liq_pct) 높은 순.
1군: 모든 항목 <= tier1_max_grade(2) / 2군: 4등급 없음 + 3등급 <= tier2_max_threes(2) / 3군: 나머지 통과 단지.
이력(candidates_history.csv)은 지우지 않고 누적: 처음·마지막 발견일, 등급 변화, 현재 충족 여부.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .util import haversine_m

GRADES = ["g_liq", "g_school", "g_station", "g_hh", "g_shuttle", "g_dsr", "g_core"]
LABEL = {"g_liq": "환금성", "g_school": "초등학교", "g_station": "역·광역버스", "g_hh": "세대수", "g_shuttle": "셔틀",
         "g_dsr": "회사 거리", "g_core": "핵심지 거리"}
SHUTTLE = {1.0: 1, 0.7: 2, 0.3: 3}
WORST = 4


def _nan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def bins(v, edges) -> int:
    """edges 이하 구간 순서대로 1, 2, 3 … , 모두 넘으면 len(edges)+1. 값 없음 = 최하(4)."""
    if _nan(v):
        return WORST
    for g, e in enumerate(edges, 1):
        if v <= e:
            return g
    return len(edges) + 1


def walk_grade(m, cfg) -> int:
    return min(bins(m, cfg["tiers"]["station_m"]), WORST)


def station_grade(walk_m, bus_stop_m, cfg) -> int:
    """역 도보 등급과 (광역버스 정류장 도보 등급 + 1) 중 좋은 쪽."""
    g = walk_grade(walk_m, cfg)
    if not _nan(bus_stop_m):
        g = min(g, walk_grade(float(bus_stop_m) * cfg["tiers"]["bus_detour"], cfg) + 1)
    return min(g, WORST)


def school_grade(m, roads, cfg) -> int:
    near, far = cfg["tiers"]["school_m"]
    if _nan(m):
        return 4
    if _nan(roads):                       # 도로 판정 없음 -> 거리만
        return 1 if m <= cfg["school"]["inside_m"] else 2 if m <= near else 3 if m <= far else 4
    if roads == 0:
        return 1 if m <= near else 3 if m <= far else 4
    if roads == 1 and m <= far:
        return 2
    return 3 if m <= far else 4


def liq_grade(score, cfg) -> int:
    """환금성 순위(같은 시군구, 0~1 높을수록 활발) -> 1~4. OUT 기준(out_below) 미만은 선정에서 이미 빠짐."""
    if _nan(score):
        return WORST
    c = cfg["liquidity"].get("grade_cuts", [0.85, 0.70, 0.50])
    return 1 if score >= c[0] else 2 if score >= c[1] else 3 if score >= c[2] else 4   # 4 = 시군구 하위 절반 -> 등급외


def hh_grade(hh, cfg) -> int | None:
    e = cfg["tiers"]["households"]
    if _nan(hh) or hh < e[-1]:
        return None
    return 1 if hh >= e[0] else 2 if hh >= e[1] else 3


def compute(cand: pd.DataFrame, cfg: dict, building: pd.DataFrame | None = None) -> pd.DataFrame:
    from .pipeline import anchors_xy
    from .tracker import lot_id
    T = cfg["tiers"]
    df = cand.copy()
    df["lot_id"] = [lot_id(str(s), u, str(j)) for s, u, j in zip(df["sgg"], df["umd"], df["jibun"])]
    hh = pd.to_numeric(df.get("households"), errors="coerce")
    if building is not None and len(building):
        hb = building.set_index("lot_id")["hh_bldg"]
        hh = pd.to_numeric(df["lot_id"].map(hb), errors="coerce").fillna(hh)
    df["hh"] = hh
    anc = anchors_xy(cfg, None)
    wp = cfg["workplace"]
    work = [a for a in anc if abs(a["lat"] - float(wp["lat"])) < 1e-4 and abs(a["lon"] - float(wp["lon"])) < 1e-4]
    core = [a for a in anc if a not in work]
    for a in anc:
        df["d_" + a["name"]] = [round(haversine_m(y, x, a["lat"], a["lon"]) / 1000, 1) for y, x in zip(df["y"], df["x"])]
    dsr = df["d_" + work[0]["name"]] if work else df.get("dist_dsr_km")
    df["core_km"] = df[["d_" + a["name"] for a in core]].min(axis=1) if core else np.nan
    df["core_name"] = df[["d_" + a["name"] for a in core]].idxmin(axis=1).str[2:] if core else ""
    # 대단지 보정: 동별 위치를 받은 단지는 '중간 동' 기준 거리로 등급 (없으면 대표점 값)
    nanS = pd.Series(np.nan, index=df.index)
    df["walk_eff"] = pd.to_numeric(df.get("geo_walk_mid", nanS), errors="coerce").fillna(df["walk_m"])
    df["school_eff"] = pd.to_numeric(df.get("geo_sc_mid", nanS), errors="coerce").fillna(df["school_m"])
    df["g_school"] = [school_grade(m, r, cfg) for m, r in zip(df["school_eff"], df.get("school_roads", nanS))]
    df["g_station"] = [station_grade(w, b, cfg) for w, b in zip(df["walk_eff"], df.get("bus_stop_m", nanS))]
    df["g_hh"] = [hh_grade(h, cfg) for h in df["hh"]]
    liq = pd.to_numeric(df["liq_score"] if "liq_score" in df else df.get("liq_pct", nanS), errors="coerce")
    df["g_liq"] = [liq_grade(v, cfg) for v in liq]
    df["g_shuttle"] = [SHUTTLE.get(round(float(s), 1), WORST) if not _nan(s) else WORST for s in df["sam_score"]]
    df["g_dsr"] = [min(bins(d, T["dsr_km"]), WORST) for d in dsr]
    df["g_core"] = [min(bins(d, T["core_km"]), WORST) for d in df["core_km"]]
    ok = df["g_hh"].notna()
    G = df.loc[ok, GRADES].astype(int)
    df["l1"] = np.nan
    df.loc[ok, "l1"] = G.sum(axis=1)
    mx = G.max(axis=1)
    threes = (G == 3).sum(axis=1)
    df["tier"] = "제외(세대수)"
    df.loc[ok, "tier"] = np.where(mx <= T["tier1_max_grade"], "1군",
                                  np.where((mx <= 3) & (threes <= T["tier2_max_threes"]), "2군", "3군"))
    df.loc[ok & (df["g_liq"] >= 4), "tier"] = "등급외(환금성)"   # 같은 시군구 하위 절반: 표에는 남기고 1·2·3군에서 제외
    df["weak"] = [", ".join(LABEL[g] for g in GRADES if not _nan(r[g]) and r[g] >= 3) for _, r in df.iterrows()]
    df = df.sort_values(["tier", "l1", "hh", "liq_pct"], ascending=[True, True, False, False]).reset_index(drop=True)   # 같은 합이면 세대 많은 단지 먼저
    df["tier_rank"] = df.groupby("tier").cumcount() + 1
    return df


TIER_COLS = ["tier", "tier_rank", "l1", *GRADES, "liq_track", "liq_ungraded", "turnover_annual", "turnover_recent", "turnover_post", "liq_a", "liq_b", "liq_score", "first_ym", "weak", "lot_id", "name", "sgg_name", "umd", "jibun", "build_year", "hh",
             "school_name", "school_m", "school_roads", "school_road_names", "station_name", "walk_m", "walk_method",
             "walk_eff", "school_eff", "geo_n_dong", "geo_st_min", "geo_st_max", "geo_sc_min", "geo_sc_max",
             "bus_stop", "bus_stop_m", "bus_routes", "bus_targets", "shuttle_region", "sam_score", "hyn_score",
             "core_name", "core_km", "liq_pct", "max_drawdown_pct", "bunyang", "x", "y"]

HIST_COLS = ["lot_id", "name", "sgg_name", "umd", "first_seen", "last_seen", "first_tier", "tier", "best_tier", "status", "tier_log"]
ORDER = {"1군": 1, "2군": 2, "3군": 3}


def update_history(path: Path, tiers: pd.DataFrame, day: str) -> pd.DataFrame:
    """append-only: 행을 지우지 않는다. 이번에 등급이 붙은 단지는 last_seen·tier 갱신, 빠진 단지는 status=미충족."""
    h = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("") if path.exists() else pd.DataFrame(columns=HIST_COLS)
    h = h.set_index("lot_id", drop=False)
    cur = tiers[tiers["tier"].isin(ORDER)]
    seen = set()
    for _, r in cur.iterrows():
        lid, t = r["lot_id"], r["tier"]
        seen.add(lid)
        if lid in h.index:
            row = h.loc[lid]
            log = row["tier_log"]
            if row["tier"] != t or row["status"] != "충족":
                log = (log + " " if log else "") + f"{day}:{t}"
            best = min([row["best_tier"], t], key=lambda x: ORDER.get(x, 9))
            h.loc[lid, ["name", "last_seen", "tier", "best_tier", "status", "tier_log"]] = [r["name"], day, t, best, "충족", log]
        else:
            h.loc[lid] = {"lot_id": lid, "name": r["name"], "sgg_name": r.get("sgg_name", ""), "umd": r["umd"], "first_seen": day,
                          "last_seen": day, "first_tier": t, "tier": t, "best_tier": t, "status": "충족", "tier_log": f"{day}:{t}"}
    gone = [i for i in h.index if i not in seen and h.at[i, "status"] == "충족"]
    for i in gone:
        h.at[i, "status"] = "미충족"
        h.at[i, "tier_log"] = (h.at[i, "tier_log"] + " " if h.at[i, "tier_log"] else "") + f"{day}:미충족"
    h = h.reset_index(drop=True)[HIST_COLS]
    path.parent.mkdir(parents=True, exist_ok=True)
    h.to_csv(path, index=False, encoding="utf-8-sig")
    return h
