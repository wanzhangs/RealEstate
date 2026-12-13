"""스크리닝 파이프라인: 실거래 -> 단지 집계 -> 거래활발도 -> 지오코딩 -> 반경/셔틀 -> 초품아 -> 역세권 -> 점수.

싼 필터(내려받은 실거래만으로 계산)를 먼저, 호출이 드는 필터(카카오)를 나중에 둬서 API 사용량을 줄인다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .util import QuotaExceeded, current_ym, haversine_m, norm_ym, shift_ym, ym_range

TRADE_COLS = ["sgg", "ym", "apt_seq", "apt_name", "umd", "jibun", "road", "build_year", "area",
              "price", "date", "floor", "dong", "cancelled", "direct"]


# ================================================================ 입력 로더
def load_sigungu(data_dir: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "sigungu.csv", dtype=str, encoding="utf-8-sig")


def load_trades(cache_dir: str | Path, sggs: list[str]) -> pd.DataFrame:
    rows = []
    for sgg in sggs:
        for f in sorted((Path(cache_dir) / "molit" / sgg).glob("*.jsonl")):
            rows.extend(json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line)
    if not rows:
        return pd.DataFrame(columns=TRADE_COLS)
    return pd.DataFrame(rows)


def load_shuttle(data_dir: str | Path, kakao=None, log=print) -> pd.DataFrame:
    """shuttle_stops.csv: company(samsung|hynix), route, stop_name, lat, lon, dest. lat/lon 이 비면 stop_name 으로 카카오 검색."""
    p = Path(data_dir) / "shuttle_stops.csv"
    cols = ["company", "route", "stop_name", "lat", "lon", "dest"]
    if not p.exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(p, encoding="utf-8-sig")
    for c in cols:
        if c not in df:
            df[c] = np.nan
    df["company"] = df["company"].astype(str).str.strip().str.lower()
    df["dest"] = df["dest"].fillna("").astype(str)
    for i, r in df[df["lat"].isna() | df["lon"].isna()].iterrows():
        if kakao is None or not str(r["stop_name"]).strip() or str(r["stop_name"]) == "nan":
            continue
        docs = kakao.keyword(str(r["stop_name"]))
        if docs:
            df.loc[i, "lat"], df.loc[i, "lon"] = float(docs[0]["y"]), float(docs[0]["x"])
        else:
            log(f"  [경고] 셔틀 정류장 좌표를 못 찾음: {r['stop_name']}")
    return df.dropna(subset=["lat", "lon"]).reset_index(drop=True)


LEVEL = {"많음": 1.0, "보통": 0.7, "적음": 0.3, "없음": 0.0}


def load_shuttle_regions(data_dir: str | Path) -> list[dict]:
    """bonuschip 생활권 표: region, sgg_codes(;), umd_list(;), samsung(많음/보통/적음/없음), hynix(공식/빈칸)."""
    p = Path(data_dir) / "shuttle_regions.csv"
    if not p.exists():
        return []
    df = pd.read_csv(p, dtype=str, encoding="utf-8-sig").fillna("")
    return [{"region": r["region"], "codes": set(r["sgg_codes"].split(";")),
             "umds": [u for u in r["umd_list"].split(";") if u], "samsung": r["samsung"], "hynix": r["hynix"]}
            for _, r in df.iterrows()]


def match_region(regs: list[dict], sgg: str, umd: str) -> dict | None:
    hits = [r for r in regs if sgg in r["codes"] and (not r["umds"] or any(u and u in (umd or "") for u in r["umds"]))]
    if not hits:
        return None
    return sorted(hits, key=lambda r: -len(r["umds"]))[0]  # 법정동까지 지정한 행 우선


def samsung_stops(shuttle: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    if shuttle.empty:
        return shuttle
    kw = cfg["shuttle"]["samsung_dest_keywords"]
    m = shuttle["company"] == "samsung"
    if kw:
        m &= shuttle["dest"].apply(lambda d: (not d) or any(k in d for k in kw))
    return shuttle[m]


def workplace_xy(cfg: dict, kakao) -> tuple[float, float]:
    w = cfg["workplace"]
    if w.get("lat") and w.get("lon"):
        return float(w["lat"]), float(w["lon"])
    g = kakao.geocode(w["address"])
    if not g:
        docs = kakao.keyword(w["name"])
        if not docs:
            raise RuntimeError("직장 좌표를 찾지 못했습니다. config.yaml 의 workplace.lat/lon 을 직접 넣어주세요.")
        return float(docs[0]["y"]), float(docs[0]["x"])
    return g["y"], g["x"]


def center_xy(cfg: dict, kakao) -> tuple[float, float]:
    """반경 필터의 중심. config 의 center 가 없으면 직장(workplace)을 중심으로 사용."""
    c = cfg.get("center") or {}
    if not c or not (c.get("address") or c.get("lat")):
        return workplace_xy(cfg, kakao)
    if c.get("lat") and c.get("lon"):
        return float(c["lat"]), float(c["lon"])
    g = kakao.geocode(c["address"])
    if g:
        return g["y"], g["x"]
    docs = kakao.keyword(c.get("name", c["address"]))
    if not docs:
        raise RuntimeError("중심 좌표를 찾지 못했습니다. config.yaml 의 center.lat/lon 을 직접 넣어주세요.")
    return float(docs[0]["y"]), float(docs[0]["x"])


def shuttle_points(cfg: dict, kakao, sigungu: pd.DataFrame, log=print) -> pd.DataFrame:
    """셔틀 생활권(shuttle_regions.csv)을 지도에 찍을 좌표로 변환 -> data/shuttle_points.csv.
    법정동이 지정된 생활권은 법정동별, 아니면 시군구 중심으로 한 점씩."""
    names = dict(zip(sigungu["code"], sigungu["name"]))
    rows = []
    for r in load_shuttle_regions(cfg["paths"]["data"]):
        targets = []
        if r["umds"]:
            base = next((names[c] for c in sorted(r["codes"]) if c in names), "")
            targets = [(f"{base} {u}", u) for u in r["umds"]]
        else:
            targets = [(names[c], names[c].split()[-1]) for c in sorted(r["codes"]) if c in names]
        for q, label in targets:
            g = kakao.geocode(q)
            if not g:
                docs = kakao.keyword(q)
                g = {"x": float(docs[0]["x"]), "y": float(docs[0]["y"])} if docs else None
            if g:
                rows.append({"region": r["region"], "label": label, "lat": g["y"], "lon": g["x"],
                             "samsung": r["samsung"], "hynix": r["hynix"]})
            else:
                log(f"  [경고] 셔틀 생활권 좌표 실패: {q}")
    df = pd.DataFrame(rows)
    df.to_csv(Path(cfg["paths"]["data"]) / "shuttle_points.csv", index=False, encoding="utf-8-sig")
    return df


def anchors_xy(cfg: dict, kakao=None) -> list[dict]:
    """반경 기준점 목록. config 의 anchors(이름·좌표·반경·가중치)를 쓰고, 없으면 center 하나(반경 radius_km)."""
    out = []
    for a in cfg.get("anchors") or []:
        lat, lon = a.get("lat"), a.get("lon")
        if a.get("use_workplace"):
            lat, lon = workplace_xy(cfg, kakao) if kakao else (cfg["workplace"]["lat"], cfg["workplace"]["lon"])
        elif not (lat and lon) and kakao is not None:
            docs = kakao.keyword(a.get("query") or a["name"])
            if not docs:
                raise RuntimeError(f"기준점 좌표를 찾지 못했습니다: {a['name']} (config.yaml anchors 에 lat/lon 을 넣어주세요)")
            lat, lon = float(docs[0]["y"]), float(docs[0]["x"])
        out.append({"name": a["name"], "lat": float(lat), "lon": float(lon), "rings": [float(r) for r in a.get("rings", [10, 20, 30])],
                    "weight": float(a.get("weight", 1.0)), "color": a.get("color", "")})
    if not out:
        c = center_xy(cfg, kakao)
        out = [{"name": (cfg.get("center") or {}).get("name", "중심"), "lat": c[0], "lon": c[1],
                "rings": [10.0, 20.0, float(cfg["region"]["radius_km"])], "weight": 1.0, "color": ""}]
    return out


def ring_score(d: float, rings: list[float], tail_km: float = 5.0) -> float:
    """기준점 하나에 대한 접근성 0~1. 첫 링 안 1, 링 경계마다 1/n 씩 내려가 마지막 링에서 1/n, 그 뒤 tail_km 동안 0으로."""
    n = len(rings)
    pts = [(0.0, 1.0)] + [(r, 1 - k / n) for k, r in enumerate(rings)] + [(rings[-1] + tail_km, 0.0)]
    pts[1] = (rings[0], 1.0)
    if d >= pts[-1][0]:
        return 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if d <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (d - x0) / (x1 - x0)
    return 0.0


def access_of(lat: float, lon: float, anchors: list[dict]) -> dict:
    """기준점별 거리, 링 안 여부, 가중 접근성(여러 기준점에 동시에 가까울수록 높음)."""
    ds = [haversine_m(lat, lon, a["lat"], a["lon"]) / 1000 for a in anchors]
    sw = sum(a["weight"] for a in anchors) or 1
    acc = sum(a["weight"] * ring_score(d, a["rings"]) for a, d in zip(anchors, ds)) / sw
    inside = [d <= a["rings"][-1] for a, d in zip(anchors, ds)]
    return {"dists": ds, "in_ring": any(inside), "n_in": sum(inside), "access": acc, "nearest": min(ds)}


# ================================================================ 수집 대상 시군구
def select_regions(cfg: dict, kakao, sigungu: pd.DataFrame, shuttle: pd.DataFrame,
                   wp: tuple[float, float], log=print) -> pd.DataFrame:
    """wp 에 반경 기준점 목록(anchors_xy) 또는 (lat, lon) 하나를 넘긴다."""
    R, M = cfg["region"]["radius_km"], cfg["region"]["sigungu_margin_km"]
    anchors = wp if isinstance(wp, list) else [{"lat": wp[0], "lon": wp[1], "rings": [R]}]
    extra = set(cfg["region"]["extra_sigungu"])
    rows = []
    for code, name in zip(sigungu["code"], sigungu["name"]):
        g = kakao.geocode(name)
        if not g:
            log(f"  [경고] 시군구 좌표 조회 실패: {name}")
            continue
        ds = [(haversine_m(a["lat"], a["lon"], g["y"], g["x"]) / 1000, a["rings"][-1]) for a in anchors]
        d = min(x for x, _ in ds)
        reason = "radius" if any(x <= r + M for x, r in ds) else ("extra" if code in extra else "")
        rows.append({"code": code, "name": name, "dist_km": round(d, 1), "reason": reason})
    reg = pd.DataFrame(rows)
    if reg.empty:
        return reg
    # 삼성(DSR행) 셔틀이 서는 시군구는 반경 밖이어도 수집 대상에 포함 (완화 규칙)
    codes_known = set(sigungu["code"])
    for _, s in samsung_stops(shuttle, cfg).iterrows():
        b = kakao.b_code(float(s["lon"]), float(s["lat"]))[:5]
        if b in codes_known:
            m = reg["code"] == b
            reg.loc[m & (reg["reason"] == ""), "reason"] = "shuttle"
        elif b:
            log(f"  [경고] 셔틀 정류장 {s['stop_name']} 의 시군구 {b} 가 data/sigungu.csv 에 없습니다 (추가하세요)")
    for r in load_shuttle_regions(cfg["paths"]["data"]):
        if LEVEL.get(r["samsung"], 0) >= 0.7:
            m = reg["code"].isin(r["codes"]) & (reg["reason"] == "") & (reg["dist_km"] <= cfg["region"]["shuttle_max_km"])
            reg.loc[m, "reason"] = "shuttle_region"
    return reg[reg["reason"] != ""].sort_values("dist_km").reset_index(drop=True)


# ================================================================ 단지 집계
def _mode(s: pd.Series):
    s = s.dropna()
    s = s[s.astype(str) != ""]
    m = s.mode()
    return m.iat[0] if len(m) else None


def valid_trades(trades: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    v = trades[~trades["cancelled"].astype(bool)]
    if cfg["liquidity"]["exclude_direct"]:
        v = v[~v["direct"].astype(bool)]
    return v


def build_complexes(trades: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ds, de = norm_ym(cfg["downturn"]["start"]), norm_ym(cfg["downturn"]["end"])
    months = len(ym_range(ds, de))
    meta = trades.groupby("apt_seq").agg(
        name=("apt_name", _mode), sgg=("sgg", "first"), umd=("umd", _mode),
        jibun=("jibun", _mode), road=("road", _mode), build_year=("build_year", _mode),
    )
    meta["build_year"] = pd.to_numeric(meta["build_year"], errors="coerce")
    v = valid_trades(trades, cfg)
    w = v[(v["ym"] >= ds) & (v["ym"] <= de)]
    g = w.groupby("apt_seq")
    meta["n_trades"] = g.size().reindex(meta.index).fillna(0).astype(int)
    meta["active_months"] = g["ym"].nunique().reindex(meta.index).fillna(0).astype(int)
    y0 = w[w["ym"].str[:4] == ds[:4]].groupby("apt_seq").size()
    meta[f"n_trades_{ds[:4]}"] = y0.reindex(meta.index).fillna(0).astype(int)
    # 최근 12개월(지난달까지) 거래 — 하락기 이후 살아난 거래(호재) 반영용
    now = current_ym()
    rs, re_ = shift_ym(now, -12), shift_ym(now, -1)
    meta["first_ym"] = v.groupby("apt_seq")["ym"].min().reindex(meta.index)      # 첫 실거래 ≈ 입주 시점 (분양권은 별도 API라 미포함)
    lo = meta["first_ym"].map(lambda f: max(rs, shift_ym(f, 12)) if isinstance(f, str) else rs)   # 입주 후 12개월(입주장)은 제외
    vv = v.merge(lo.rename("lo"), left_on="apt_seq", right_index=True)
    r = vv[(vv["ym"] >= vv["lo"]) & (vv["ym"] <= re_)]
    gr = r.groupby("apt_seq")
    meta["n_recent"] = gr.size().reindex(meta.index).fillna(0).astype(int)
    meta["active_recent"] = gr["ym"].nunique().reindex(meta.index).fillna(0).astype(int)
    meta["recent_months"] = lo.map(lambda x: len(ym_range(x, re_)) if x <= re_ else 0)
    # 신축 트랙: 입주 13~36개월 거래 (입주장 제외)
    pl = meta["first_ym"].map(lambda f: shift_ym(f, 12) if isinstance(f, str) else None)
    ph = meta["first_ym"].map(lambda f: min(shift_ym(f, 35), re_) if isinstance(f, str) else None)
    pv = v.merge(pd.DataFrame({"pl": pl, "ph": ph}), left_on="apt_seq", right_index=True)
    pw = pv[(pv["ym"] >= pv["pl"]) & (pv["ym"] <= pv["ph"])]
    meta["n_post"] = pw.groupby("apt_seq").size().reindex(meta.index).fillna(0).astype(int)
    meta["post_months"] = [len(ym_range(a, b)) if isinstance(a, str) and isinstance(b, str) and a <= b else 0 for a, b in zip(pl, ph)]
    meta["households"] = np.nan
    meta["fail"] = None
    meta.attrs["window_months"] = months
    return meta.reset_index()


def attach_households(cx: pd.DataFrame, cfg: dict, kapt=None, data_dir="data", log=print,
                      reb=None, sgg_names: dict | None = None) -> pd.DataFrame:
    """한국부동산원(UNIT_CNT) -> K-apt -> data/households_override.csv 순으로 세대수 채움."""
    floor = cfg["liquidity"]["min_trades_window"]
    ov = Path(data_dir) / "households_override.csv"
    if reb is not None:
        maxby = int(norm_ym(cfg["downturn"]["start"])[:4]) - 1
        months = cx.attrs.get("window_months") or 18
        rec = cx["n_recent"] if "n_recent" in cx else 0
        post = cx["n_post"] if "n_post" in cx else 0
        pre = cx[((cx["n_trades"] >= floor) & (cx["build_year"] <= maxby)) | (rec >= 6) | ((cx["build_year"] > maxby) & (post >= 6))]
        log(f"  세대수 조회 대상 {len(pre)}개 단지 (동 단위 조회)")
        got = 0
        for n, (i, r) in enumerate(pre.iterrows(), 1):
            try:
                hh = reb.households((sgg_names or {}).get(r["sgg"], ""), r["umd"], r["jibun"], r["name"])
            except QuotaExceeded:
                raise
            except Exception as e:  # noqa: BLE001
                log(f"  [경고] 한국부동산원 조회 실패: {e} -> 이후 세대수 없이 진행")
                break
            if hh:
                cx.at[i, "households"] = hh
                got += 1
            if n % 200 == 0:
                log(f"  세대수 조회 {n}/{len(pre)} (매칭 {got})")
        log(f"  한국부동산원 세대수 매칭 {got}/{len(pre)}")
    if kapt is not None and cfg["kapt"]["enabled"]:
        pre = cx[(cx["n_trades"] >= floor) | ((cx["n_recent"] if "n_recent" in cx else 0) >= 6)]
        for sgg, grp in pre.groupby("sgg"):
            recs = grp[["apt_seq", "name", "umd"]].to_dict("records")
            try:
                hh = kapt.match_households(sgg, recs)
            except Exception as e:  # noqa: BLE001  (K-apt 오류는 치명적이지 않음: 거래건수 순위로 대체)
                if isinstance(e, QuotaExceeded):
                    raise
                log(f"  [경고] K-apt 조회 실패({sgg}): {e} -> 세대수 없이 진행")
                continue
            cx.loc[cx["apt_seq"].isin(hh), "households"] = cx["apt_seq"].map(hh)
            log(f"  K-apt 세대수 매칭 {sgg}: {len(hh)}/{len(recs)}")
    if ov.exists():
        o = pd.read_csv(ov, encoding="utf-8-sig")
        m = dict(zip(o["apt_seq"], o["households"]))
        cx.loc[cx["apt_seq"].isin(m), "households"] = cx["apt_seq"].map(m)
    return cx


# ================================================================ 단계별 필터
def _fail(df: pd.DataFrame, passed: pd.Series, reason: str) -> None:
    bad = df["fail"].isna() & ~passed
    df.loc[bad, "fail"] = reason


def _peer_pct(df: pd.DataFrame, val: pd.Series, mask: pd.Series, min_peers: int) -> pd.Series:
    """mask 안에서 같은 시군구끼리 val 순위(0~1, 높을수록 활발). 시군구 표본이 min_peers 미만이면 전체 순위."""
    out = pd.Series(np.nan, index=df.index)
    m = mask & val.notna()
    if not m.any():
        return out
    out[m] = val[m].groupby(df.loc[m, "sgg"]).rank(pct=True)
    small = m & df.loc[m, "sgg"].map(df.loc[m, "sgg"].value_counts()).reindex(df.index).fillna(0).lt(min_peers)
    if small.any():
        out[small] = val[m].rank(pct=True)[small]
    out[m & (val <= 0)] = 0.0          # 거래 0건은 순위를 주지 않음 (동률 평균 순위로 통과하는 것 방지)
    return out


def liquidity_stage(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """환금성(거래활발도). 같은 시군구 안 순위로 공정 비교, 두 창 중 좋은 쪽 인정, 기준 미달은 명확히 OUT.

    A = 하락기 회전율(구축) / 입주 13~36개월 회전율(신축 트랙)   B = 최근 12개월 회전율(입주 12개월 제외)
    환금성 = max(A 순위, B 순위)   ※ 세대수 미확인이면 거래 건수 순위로 대신
    OUT(데이터 문제만): 500세대 미만 · 거래 표본 부족(하락기 8건·최근 6건 모두 미만) · 신축 입주 18개월 미만(관찰)
    순위가 낮은 단지는 탈락시키지 않고 '등급외'로 표시 (liq_ungraded) — 외부 조회는 뒤로 미룸
    """
    L = cfg["liquidity"]
    months = df.attrs.get("window_months") or len(ym_range(norm_ym(cfg["downturn"]["start"]), norm_ym(cfg["downturn"]["end"])))
    maxby = int(norm_ym(cfg["downturn"]["start"])[:4]) - 1
    hh = df["households"]
    yr = lambda n, m: n / hh / (m / 12)  # noqa: E731
    df["turnover_annual"] = yr(df["n_trades"], months)
    df["active_ratio"] = df["active_months"] / months
    for c in ("n_recent", "active_recent", "recent_months", "n_post", "post_months"):
        if c not in df:
            df[c] = 0
    rm = df["recent_months"].replace(0, np.nan)
    df["turnover_recent"] = yr(df["n_recent"], rm)
    df["active_recent_ratio"] = df["active_recent"] / rm
    df["turnover_post"] = yr(df["n_post"], df["post_months"].replace(0, np.nan))
    new = df["build_year"] > maxby
    df["liq_track"] = np.where(new, "신축", "하락기")
    # 1) 데이터 문제만 OUT: 500세대 미만 · 신축 관찰(입주 18개월 미만) · 표본 부족
    since = df["first_ym"].map(lambda f: len(ym_range(f, current_ym())) - 1 if isinstance(f, str) else 0) if "first_ym" in df else 0
    _fail(df, df["households"].isna() | (df["households"] >= L["min_households"]), "small_households")
    _fail(df, ~new | (pd.Series(since, index=df.index) >= int(L.get("new_min_months", 18))), "new_observing")
    a_n = pd.Series(np.where(new, df["n_post"], df["n_trades"]), index=df.index)
    _fail(df, (a_n >= L["min_trades_window"]) | (df["n_recent"] >= int(L.get("min_trades_recent", 6))), "few_trades")
    # 2) 비교 집단 = 같은 시군구에서 표본이 충분한 단지만 (표본 부족 단지가 분모에 끼면 순위가 부풀려짐)
    base = df["fail"].isna()
    mp = int(L.get("min_peers", 5))
    unk = df["households"].isna()
    # A: 구축=하락기, 신축=입주 13~36개월 (신축끼리 비교). 세대수 미확인이면 거래 건수로
    a_val = pd.Series(np.where(new, df["turnover_post"], df["turnover_annual"]), index=df.index)
    a_cnt = pd.Series(np.where(new, df["n_post"], df["n_trades"]), index=df.index).astype(float)
    a_old = _peer_pct(df, a_val.where(~unk, np.nan), base & ~new, mp)
    a_new = _peer_pct(df, a_val.where(~unk, np.nan), base & new, mp)
    a_unk = (_peer_pct(df, a_cnt, base & ~new, mp).fillna(_peer_pct(df, a_cnt, base & new, mp))).where(unk)
    df["liq_a"] = a_old.fillna(a_new).fillna(a_unk)
    b_k = _peer_pct(df, df["turnover_recent"].where(~unk, np.nan), base, mp)
    b_u = _peer_pct(df, df["n_recent"].astype(float), base, mp).where(unk)
    df["liq_b"] = b_k.fillna(b_u)
    # 3) 환금성 = max(A,B) 를 같은 시군구 안에서 다시 순위 -> 상위 15%가 실제로 15%가 되게 (좋은 쪽 인정은 유지)
    best = df[["liq_a", "liq_b"]].max(axis=1)
    df["liq_score"] = _peer_pct(df, best, base, mp)
    df["liq_pct"] = df["liq_score"]          # 예전 열 이름 호환
    df["hh_known"] = ~unk
    df["liq_ungraded"] = df["liq_score"].isna() | (df["liq_score"] < L["out_below"])   # 시군구 하위 절반 = 등급외 (탈락 아님, 표에는 남김)
    return df


def locate(kakao, sgg_name: str, sgg: str, umd: str, jibun: str, name: str) -> dict | None:
    """지번 주소 -> 키워드 순으로 단지 좌표를 찾고, 법정동 코드가 해당 시군구와 맞는지 검증."""
    if jibun and str(jibun) != "nan":
        g = kakao.geocode(f"{sgg_name} {umd} {jibun}")
        # 구 신설(화성 2026, 부천 2024 등)로 코드가 바뀌어도 통과하도록 앞 4자리만 비교
        if g and (not g["b_code"] or g["b_code"][:4] == str(sgg)[:4]):
            return g
    for doc in kakao.keyword(f"{sgg_name} {umd} {name}"):
        if umd and umd in (doc.get("address_name") or ""):
            return {"x": float(doc["x"]), "y": float(doc["y"]), "b_code": "", "address": doc.get("address_name", "")}
    return None


def geocode_stage(df: pd.DataFrame, kakao, sgg_names: dict[str, str], wp, log=print, center=None) -> pd.DataFrame:
    center = center or wp
    anchors = center if isinstance(center, list) else None
    if anchors is not None:
        df["in_ring"], df["n_in"], df["access"] = False, 0, np.nan
    for c in ("x", "y", "dist_dsr_km", "dist_center_km"):
        df[c] = np.nan
    idx = df.index[df["fail"].isna()]
    for n, i in enumerate(idx, 1):
        r = df.loc[i]
        g = locate(kakao, sgg_names.get(r["sgg"], ""), r["sgg"], r["umd"], r["jibun"], r["name"])
        if g:
            df.loc[i, ["x", "y"]] = g["x"], g["y"]
            df.loc[i, "dist_dsr_km"] = haversine_m(wp[0], wp[1], g["y"], g["x"]) / 1000
            if anchors is not None:
                a = access_of(g["y"], g["x"], anchors)
                df.loc[i, ["dist_center_km", "access", "n_in"]] = a["nearest"], a["access"], a["n_in"]
                df.at[i, "in_ring"] = a["in_ring"]
            else:
                df.loc[i, "dist_center_km"] = haversine_m(center[0], center[1], g["y"], g["x"]) / 1000
        if n % 200 == 0:
            log(f"  지오코딩 {n}/{len(idx)}")
    _fail(df, df["x"].notna(), "geocode_failed")
    return df


def nearest_stop(lat, lon, stops: pd.DataFrame) -> tuple[str | None, float]:
    if stops.empty:
        return None, np.nan
    d = stops.apply(lambda s: haversine_m(lat, lon, float(s["lat"]), float(s["lon"])), axis=1)
    j = d.idxmin()
    return str(stops.loc[j, "stop_name"]), float(d[j])


def shuttle_stage(df: pd.DataFrame, cfg: dict, shuttle: pd.DataFrame, regs: list[dict] | None = None) -> pd.DataFrame:
    """정류장 좌표(shuttle_stops.csv)가 있으면 800m 판정, 없으면 생활권(shuttle_regions.csv) 운행빈도로 판정."""
    sm = cfg["shuttle"]["max_m"]
    for c in ("samsung_stop", "hynix_stop", "shuttle_region"):
        df[c] = None
    for c in ("samsung_m", "hynix_m"):
        df[c] = np.nan
    df["sam_score"], df["hyn_score"] = 0.0, 0.0
    if not shuttle.empty:
        sam = samsung_stops(shuttle, cfg)
        hyn = shuttle[shuttle["company"] == "hynix"]
        for i in df.index[df["x"].notna()]:
            df.loc[i, ["samsung_stop", "samsung_m"]] = nearest_stop(df.at[i, "y"], df.at[i, "x"], sam)
            df.loc[i, ["hynix_stop", "hynix_m"]] = nearest_stop(df.at[i, "y"], df.at[i, "x"], hyn)
        df["sam_score"] = df["samsung_m"].le(sm).astype(float)
        df["hyn_score"] = df["hynix_m"].le(sm).astype(float)
    elif regs:
        for i in df.index:
            r = match_region(regs, df.at[i, "sgg"], df.at[i, "umd"])
            if r:
                df.at[i, "shuttle_region"] = r["region"]
                df.at[i, "samsung_stop"] = f"{r['region']}({r['samsung']})"
                df.at[i, "sam_score"] = LEVEL.get(r["samsung"], 0.0)
                if r["hynix"]:
                    df.at[i, "hynix_stop"] = f"{r['region']}(배정)"
                    df.at[i, "hyn_score"] = 1.0
    return df


def region_stage(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    R, cap, sm = cfg["region"]["radius_km"], cfg["region"]["shuttle_max_km"], cfg["shuttle"]["max_m"]
    has_sam = df["sam_score"] >= 0.7  # 정류장 800m 이내, 또는 생활권 운행 많음/보통
    d = df["dist_center_km"] if "dist_center_km" in df else df["dist_dsr_km"]
    in_radius = df["in_ring"].astype(bool) if "in_ring" in df else (d <= R)
    relaxed = has_sam & (d <= cap)
    df["region_rule"] = np.where(in_radius, "radius", np.where(relaxed, "shuttle_relaxed", ""))
    _fail(df, in_radius | relaxed, "outside_radius_no_shuttle")
    if cfg["shuttle"]["required"]:
        _fail(df, df["sam_score"] >= cfg["shuttle"].get("min_level", 0.7), "no_samsung_shuttle")
    return df


def school_stage(df: pd.DataFrame, kakao, cfg: dict, log=print) -> pd.DataFrame:
    S = cfg["school"]
    df["school_name"], df["school_m"], df["school_tier"] = None, np.nan, None
    df["school_x"], df["school_y"] = np.nan, np.nan
    for i in df.index[df["fail"].isna()]:
        docs = kakao.category("SC4", df.at[i, "x"], df.at[i, "y"], S["adjacent_m"])
        el = [d for d in docs if d["place_name"].endswith("초등학교") or "초등학교" in (d.get("category_name") or "")]
        if el:
            d0 = min(el, key=lambda d: float(d["distance"]))
            m = float(d0["distance"])
            df.loc[i, ["school_name", "school_m", "school_x", "school_y"]] = d0["place_name"], m, float(d0["x"]), float(d0["y"])
            df.at[i, "school_tier"] = "inside" if m <= S["inside_m"] else "adjacent"
    _fail(df, df["school_tier"].notna(), "no_elementary_school")
    return df


def school_road_stage(df: pd.DataFrame, osm, log=print) -> pd.DataFrame:
    """단지 -> 초등학교 사이 큰길(4차로급) 횡단 수. osm 없거나 실패하면 NaN (거리만으로 등급)."""
    df["school_roads"], df["school_road_names"] = np.nan, None
    if osm is None:
        return df
    idx = df.index[df["fail"].isna() & df["school_x"].notna()]
    for n, i in enumerate(idx, 1):
        if not osm.ok:
            log(f"  [알림] OSM 도로 조회 연속 실패({osm.err}) -> 남은 단지는 후보군 단계에서 이어서 판정")
            break
        r = osm.roads_between((df.at[i, "y"], df.at[i, "x"]), (df.at[i, "school_y"], df.at[i, "school_x"]))
        if r is None:
            continue
        df.at[i, "school_roads"], df.at[i, "school_road_names"] = len(r), ", ".join(r)
        if n % 100 == 0:
            log(f"  학교 길 건넘 판정 {n}/{len(idx)}")
    return df


def bus_stage(df: pd.DataFrame, gbus, cfg: dict, log=print) -> pd.DataFrame:
    """역 도보 10분 밖 단지만: 강남역·시청역 직행 광역/M버스 정류장 탐색 (경기도 버스 API)."""
    B = cfg.get("bus") or {}
    for c in ("bus_stop", "bus_routes", "bus_targets"):
        df[c] = None
    df["bus_stop_m"] = np.nan
    df["bus_checked"] = gbus is None or not B.get("enabled", True)   # 확인 못 한 단지는 역 거리로 탈락시키지 않음
    if gbus is None or not B.get("enabled", True):
        return df
    import requests as _rq
    from .gbus import direct_bus
    tg = [a for a in anchors_xy(cfg, None) if a["name"] in B.get("targets", ["강남역", "시청역"])]
    ung = df["liq_ungraded"].fillna(False).astype(bool) if "liq_ungraded" in df else False
    need = df.index[df["fail"].isna() & ~(df["walk_m"] <= cfg["tiers"]["station_m"][0]) & ~ung]   # 환금성 등급외는 버스 조회 생략(한도 절약)
    log(f"  광역버스 확인 대상 {len(need)}곳")
    df.loc[df.index.difference(need), "bus_checked"] = True
    errs = 0
    for n, i in enumerate(need, 1):
        try:
            b = direct_bus(gbus, float(df.at[i, "y"]), float(df.at[i, "x"]), tg, B)
            errs = 0
        except _rq.RequestException as e:
            errs += 1
            if errs >= 10:
                log(f"  [알림] 경기도 버스 API 응답 지연 반복({str(e)[:80]}) -> 남은 단지는 후보군 단계에서 이어서 확인")
                break
            continue
        except QuotaExceeded:
            log("  [알림] 경기도 버스 API 일일 한도 -> 남은 단지는 버스 보정 없이 진행 (내일 재실행 시 이어서)")
            break
        except RuntimeError as e:
            log(f"  [알림] {e} -> 버스 보정 생략")
            break
        df.at[i, "bus_checked"] = True
        if b:
            df.loc[i, ["bus_stop", "bus_stop_m", "bus_routes", "bus_targets"]] = b["stop"], b["stop_m"], b["routes"], b["targets"]
        if n % 100 == 0:
            log(f"  광역버스 {n}/{len(need)}")
    return df


def station_fail_stage(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    from .tiers import station_grade
    g = [station_grade(w, b, cfg) for w, b in zip(df["walk_m"], df["bus_stop_m"])]
    chk = df["bus_checked"] if "bus_checked" in df else pd.Series(True, index=df.index)
    _fail(df, pd.Series([x < 4 or not c for x, c in zip(g, chk)], index=df.index), "station_and_bus_too_far")
    return df


def _estimate_walk(m_straight: float, factor: float) -> tuple[int, int]:
    d = m_straight * factor
    return int(d), int(d / 1.25)  # 4.5km/h


def station_stage(df: pd.DataFrame, kakao, cfg: dict, log=print, fail: bool = True) -> pd.DataFrame:
    St = cfg["station"]
    for c in ("station_name", "walk_method"):
        df[c] = None
    for c in ("walk_m", "walk_s"):
        df[c] = np.nan
    walk_ok = True
    for i in df.index[df["fail"].isna()]:
        x, y = df.at[i, "x"], df.at[i, "y"]
        docs = kakao.category("SW8", x, y, St["straight_prefilter_m"])
        seen, cands = set(), []
        for d in docs:  # 같은 역의 노선별 중복 제거, 가까운 3곳
            stem = d["place_name"].split()[0]
            if stem not in seen:
                seen.add(stem)
                cands.append(d)
            if len(cands) == St.get("max_candidates", 3):
                break
        best = None
        for d in cands:
            res, method = None, "kakao"
            if walk_ok:
                try:
                    res = kakao.walk(x, y, float(d["x"]), float(d["y"]))
                except QuotaExceeded:
                    walk_ok = False
                    log("  [알림] 카카오 도보 경로 일일 한도 도달 -> 남은 단지는 직선거리x계수로 추정(est). 내일 재실행하면 실측으로 갱신")
            if res is None:
                res, method = _estimate_walk(float(d["distance"]), St["detour_factor"]), "est"
            if best is None or res[0] < best[0]:
                best = (res[0], res[1], d["place_name"], method)
        if best:
            df.loc[i, ["walk_m", "walk_s", "station_name", "walk_method"]] = best
    if fail:
        _fail(df, df["walk_m"] <= St["max_walk_m"], "station_over_walk_limit")
    return df


# ================================================================ 점수
def max_drawdown_pct(trades_v: pd.DataFrame, apt_seq: str, lo="202101", hi="202312") -> float:
    t = trades_v[(trades_v["apt_seq"] == apt_seq) & (trades_v["ym"] >= lo) & (trades_v["ym"] <= hi)].copy()
    if t.empty:
        return np.nan
    t["type"] = t["area"].round().astype(int)
    main = t["type"].value_counts().idxmax()
    s = t[t["type"] == main].groupby("ym")["price"].median()
    s = s.reindex(ym_range(s.index.min(), s.index.max())).interpolate()
    s = s.rolling(3, min_periods=1).median()
    return float(((s / s.cummax()) - 1).min() * 100)


def score_stage(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    W, R = cfg["weights"], cfg["region"]["radius_km"]
    sm = cfg["shuttle"]["max_m"]
    liq = df["liq_pct"].clip(0, 1)
    stn = (1 - 0.6 * ((df["walk_m"] - 400) / 400).clip(0, 1)).clip(0.4, 1)
    sch = df["school_tier"].map({"inside": 1.0, "adjacent": 0.6}).fillna(0)
    shu = 0.7 * df["sam_score"] + 0.3 * df["hyn_score"]
    d = df["dist_center_km"] if "dist_center_km" in df else df["dist_dsr_km"]
    if "access" in df:
        com = df["access"].fillna(0).to_numpy()
    else:
        com = np.where(d <= 10, 1.0, np.where(d <= R, 1 - 0.7 * (d - 10) / max(R - 10, 1), (0.3 - 0.01 * (d - R)).clip(0, 0.3)))
    df["s_liq"], df["s_station"], df["s_school"], df["s_shuttle"], df["s_commute"] = liq, stn, sch, shu, com
    df["score"] = 100 * (W["liquidity"] * liq + W["station"] * stn + W["school"] * sch
                         + W["shuttle"] * shu + W["commute"] * com) / sum(W.values())
    return df


def dedupe_same_lot(df: pd.DataFrame) -> pd.DataFrame:
    """같은 시군구·동·지번(예: 벽적골 우성/두산/한신)은 한 단지로 보고 최고점 행만 남김, 나머지 이름은 also_named 에."""
    if df.empty:
        return df.reset_index(drop=True).assign(also_named="")
    key = df["sgg"].astype(str).str[:4] + "|" + df["umd"].astype(str) + "|" + df["jibun"].astype(str)
    names = df.groupby(key)["name"].apply(lambda s: list(s))
    out = df.loc[~key.duplicated()].copy()
    k = key[~key.duplicated()]
    out["also_named"] = [", ".join(n for n in names[x] if n != nm) for x, nm in zip(k, out["name"])]
    return out.reset_index(drop=True)


# ================================================================ 실행
def run_screen(cfg: dict, trades: pd.DataFrame, kakao, shuttle: pd.DataFrame, sigungu: pd.DataFrame,
               wp, complexes: pd.DataFrame | None = None, log=print, center=None, gbus=None, osm=None):
    """returns (master, ranked, funnel). master = 전 단지 + 탈락 사유, ranked = 통과 단지 점수순."""
    sgg_names = dict(zip(sigungu["code"], sigungu["name"]))
    cx = complexes if complexes is not None else build_complexes(trades, cfg)
    funnel = [("전체 단지(수집 지역 내 실거래 존재)", len(cx))]

    def step(label):
        funnel.append((label, int(cx["fail"].isna().sum())))
        log(f"  - {label}: {funnel[-1][1]}")

    liquidity_stage(cx, cfg)
    step("① 거래활발도 통과 (하락기 거래·회전율)")
    geocode_stage(cx, kakao, sgg_names, wp, log, center=center)
    shuttle_stage(cx, cfg, shuttle, load_shuttle_regions(cfg["paths"]["data"]))
    region_stage(cx, cfg)
    step(("② 기준점(" + "·".join(a["name"] for a in center) + ") 반경 이내 또는 셔틀 완화" if isinstance(center, list)
          else f"② 중심 반경 {cfg['region']['radius_km']}km 이내 또는 셔틀 완화") + (" + 삼성 셔틀 필수" if cfg["shuttle"]["required"] else ""))
    school_stage(cx, kakao, cfg, log)
    step(f"③ 초등학교 {cfg['school']['adjacent_m']}m 이내")
    school_road_stage(cx, osm, log)
    station_stage(cx, kakao, cfg, log, fail=False)
    bus_stage(cx, gbus, cfg, log)
    station_fail_stage(cx, cfg)
    sm = cfg["tiers"]["station_m"]
    step(f"④ 역 도보 {sm[-1]}m 이내 또는 강남·시청 직행 광역버스 정류장")

    score_stage(cx, cfg)
    ok = cx[cx["fail"].isna()].copy()
    tv = valid_trades(trades, cfg)
    ok["max_drawdown_pct"] = [max_drawdown_pct(tv, a) for a in ok["apt_seq"]]
    ranked = dedupe_same_lot(ok.sort_values("score", ascending=False))
    ranked.insert(0, "rank", ranked.index + 1)
    ranked["sgg_name"] = ranked["sgg"].map(sgg_names)
    ranked["map_link"] = ranked.apply(lambda r: f"https://map.kakao.com/link/map/{r['name']},{r['y']},{r['x']}", axis=1)
    return cx, ranked, funnel
