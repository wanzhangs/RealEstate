"""관심 단지 HTML 리포트 (docs/index.html).

탭: 지도 · 평형별 표 · 추이 · 신규 거래. 상단 필터(매매가·전세가율·세대수·평형·직장거리·지역·검색)가 모든 탭에 함께 적용된다.
지도는 Leaflet + OpenStreetMap (CDN). 파일로 열어도 동작. 차트는 Python 이 SVG 로 미리 그려 넣는다.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .tracker import RENT_COLS, SALE_COLS, Paths, _read, read_watchlist, today

E = html.escape


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def eok(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v / 10000:.2f}억"


def chart(sale: pd.DataFrame, rent: pd.DataFrame, t: int, start="2021-01", w=560, h=170) -> str:
    """한 평형의 매매 개별거래(점) + 3개월 이동중위(파랑), 전세 이동중위(주황)."""
    s = sale[sale["area"].round() == t].copy() if len(sale) else sale
    j = rent[(rent["area"].round() == t) & rent["jeonse"]].copy() if len(rent) else rent
    months = pd.period_range(start, pd.Timestamp.now().strftime("%Y-%m"), freq="M").strftime("%Y-%m").tolist()
    idx = {m: i for i, m in enumerate(months)}
    vals = pd.concat([s["price"] if len(s) else pd.Series(dtype=float), j["deposit"] if len(j) else pd.Series(dtype=float)]).dropna()
    if vals.empty:
        return '<div class="nochart">거래 없음</div>', None
    lo, hi = vals.min() * 0.9, vals.max() * 1.05
    L, R, T, B = 44, 8, 8, 20
    X = lambda m: L + (w - L - R) * idx[m] / max(len(months) - 1, 1)  # noqa: E731
    Y = lambda v: T + (h - T - B) * (1 - (v - lo) / (hi - lo or 1))  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart">']
    for k in range(4):
        v = lo + (hi - lo) * k / 3
        out.append(f'<line x1="{L}" x2="{w - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>'
                   f'<text x="{L - 4}" y="{Y(v) + 3:.1f}" class="tick" text-anchor="end">{v / 10000:.1f}</text>')
    for m in months:
        if m.endswith("-01"):
            out.append(f'<text x="{X(m):.1f}" y="{h - 5}" class="tick" text-anchor="middle">{m[:4]}</text>')
    if "2022-01" in idx and "2023-06" in idx:
        out.append(f'<rect x="{X("2022-01"):.1f}" y="{T}" width="{X("2023-06") - X("2022-01"):.1f}" height="{h - T - B}" class="downturn"/>')

    def line(series, klass):
        pts = [(X(m), Y(v)) for m, v in series.items() if m in idx and pd.notna(v)]
        if len(pts) >= 2:
            out.append(f'<polyline class="{klass}" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')

    meta = {"m": months, "x0": L, "x1": w - R, "w": w, "s": [None] * len(months), "sn": [0] * len(months),
            "j": [None] * len(months), "jn": [0] * len(months), "s3": [None] * len(months), "j3": [None] * len(months)}
    if len(s):
        s["ym"] = s["date"].astype(str).str[:7]
        g = s.groupby("ym")["price"]
        for m, v in g.median().items():
            if m in idx:
                meta["s"][idx[m]] = round(float(v))
        for m, v in g.size().items():
            if m in idx:
                meta["sn"][idx[m]] = int(v)
        r3 = g.median().rolling(3, min_periods=1).median()
        for m, v in r3.items():
            if m in idx:
                meta["s3"][idx[m]] = round(float(v))
        meta.update(drawdown(r3))
        for _, r in s[s["ym"].isin(idx.keys())].iterrows():
            out.append(f'<circle cx="{X(r["ym"]):.1f}" cy="{Y(r["price"]):.1f}" r="2" class="dot"><title>{E(str(r["date"]))} {r["floor"]}층 {eok(r["price"])}</title></circle>')
        line(s.groupby("ym")["price"].median().rolling(3, min_periods=1).median(), "sale")
    if len(j):
        j["ym"] = j["date"].astype(str).str[:7]
        gj = j.groupby("ym")["deposit"]
        for m, v in gj.median().items():
            if m in idx:
                meta["j"][idx[m]] = round(float(v))
        for m, v in gj.size().items():
            if m in idx:
                meta["jn"][idx[m]] = int(v)
        for m, v in gj.median().rolling(3, min_periods=1).median().items():
            if m in idx:
                meta["j3"][idx[m]] = round(float(v))
        line(j.groupby("ym")["deposit"].median().rolling(3, min_periods=1).median(), "jeonse")
    out.append(f'<line class="hov" x1="0" x2="0" y1="{T}" y2="{h - B}" style="display:none"/></svg>')
    return "".join(out), meta


def drawdown(r3: pd.Series, peak_from="2021-01", peak_to="2022-12", trough_to="2023-12") -> dict:
    """하락기 낙폭: 3개월 이동중위 기준 2021~2022 고점 → 그 뒤 2023년 말까지 저점."""
    r3 = r3.dropna()
    pk = r3[(r3.index >= peak_from) & (r3.index <= peak_to)]
    if pk.empty:
        return {}
    pm = pk.idxmax()
    tr = r3[(r3.index > pm) & (r3.index <= trough_to)]
    if tr.empty:
        return {}
    tm = tr.idxmin()
    return {"dd": round(float(tr[tm] / pk[pm] - 1), 4), "dd_pm": pm, "dd_pv": round(float(pk[pm])), "dd_tm": tm, "dd_tv": round(float(tr[tm]))}


def build(cfg: dict, out_path: str | Path = "docs/index.html", new_days: int = 7) -> Path:
    wl = read_watchlist(cfg)
    P = Paths(cfg)
    ft = P.summary.with_name("summary_types.csv")
    st = pd.read_csv(ft, dtype={"lot_id": str}, encoding="utf-8-sig") if ft.exists() and ft.stat().st_size > 5 else pd.DataFrame(columns=["lot_id"])
    fb = P.summary.with_name("building.csv")
    bd = pd.read_csv(fb, dtype={"lot_id": str}, encoding="utf-8-sig").set_index("lot_id").to_dict("index") if fb.exists() else {}
    year = pd.Timestamp(today()).year
    cutoff = (pd.Timestamp(today()) - pd.Timedelta(days=new_days)).strftime("%Y-%m-%d")
    # 단지 선정 때의 세부 점수(0~1)와 하락기 최대 낙폭 -> 추천 점수 재료
    comps = {}
    for cp in (P.summary.with_name("screen") / "candidates.csv", Path(cfg["paths"]["output"]) / "candidates.csv"):
        if cp.exists():
            from .tracker import lot_id as _lid
            cd = pd.read_csv(cp, dtype={"sgg": str, "jibun": str}, encoding="utf-8-sig")
            for _, r in cd.iterrows():
                comps[_lid(str(r["sgg"]), r["umd"], str(r["jibun"]))] = {
                    k: _clean(r.get(k)) for k in ("s_liq", "s_station", "s_school", "s_shuttle", "s_commute", "max_drawdown_pct")}
            break
    min_hh = cfg["liquidity"]["min_households"]
    excluded = []
    lots, charts, chm, new, latest = [], {}, {}, [], ""
    for _, lot in wl.iterrows():
        lid = lot["lot_id"]
        b0 = bd.get(lid, {})
        hh0 = _clean(b0.get("hh_bldg")) or _clean(lot["households"])
        if not hh0 or hh0 < min_hh:   # 세대수를 확인할 수 없거나 500세대 미만으로 확인된 단지는 리포트에서 제외
            excluded.append({"name": lot["name"], "hh": hh0})
            continue
        sale = _read(P.sale / f"{lid}.csv", SALE_COLS)
        rent = _read(P.rent / f"{lid}.csv", RENT_COLS)
        if len(sale):
            latest = max(latest, str(sale["date"].max()))
        sv = sale[~sale["cancelled"]] if len(sale) else sale
        types = []
        for _, r in st[st["lot_id"] == lid].iterrows():
            d = {k: _clean(r.get(k)) for k in ("area_type", "pyeong", "is_main", "sale_med", "sale_n", "sale_win", "sale_yoy", "vs_peak",
                                                "last_sale_date", "last_sale_price", "sale_n_12m", "jeonse_med", "jeonse_n", "jeonse_ratio",
                                                "wolse_n", "wolse_deposit_med", "wolse_monthly_med", "ask_med", "ask_low", "n_listings",
                                                "n_jeonse_listings", "listing_date")}
            d["area_type"] = int(d["area_type"])
            types.append(d)
            svg, cm = chart(sv, rent, d["area_type"])
            charts[f"{lid}|{d['area_type']}"] = svg
            if cm:
                chm[f"{lid}|{d['area_type']}"] = cm
                d.update({k: cm.get(k) for k in ("dd", "dd_pm", "dd_pv", "dd_tm", "dd_tv")})
        b = bd.get(lid, {})
        hh_b = _clean(b.get("hh_bldg"))
        build = _clean(lot["build_year"])
        lots.append({k: _clean(v) for k, v in {
            "far": b.get("far"), "bcr": b.get("bcr"), "hh_bldg": hh_b,
            "age": (year - int(build) + 1) if build else None,
            "id": lid, "name": lot["name"], "names": str(lot["names"]).replace("|", " · "),
            "region": str(lot["sgg_name"]).replace("경기도 ", "").replace("특별시", "").replace("광역시", ""),
            "umd": lot["umd"], "jibun": lot["jibun"], "sgg_name": lot["sgg_name"], "build": lot["build_year"],
            "hh": hh_b if hh_b else lot["households"],
            "station": lot["station"], "walk": lot["walk_m"], "school": lot["school"], "school_m": lot["school_m"],
            "shuttle": lot["shuttle_region"], "dist": lot["dist_km"], "score": lot["screen_score"],
            "center_km": lot.get("center_km"),
            "lat": lot["y"], "lon": lot["x"]}.items()} | {"types": types, "c": comps.get(lid, {})})
        for _, r in sale[(sale["first_seen"] != "seed") & (sale["first_seen"] >= cutoff)].iterrows() if len(sale) else []:
            new.append({"seen": r["first_seen"], "id": lid, "name": lot["name"], "kind": "매매" + (" 취소" if r["cancelled"] else ""),
                        "date": r["date"], "area": _clean(r["area"]), "floor": str(r["floor"]), "amt": eok(r["price"])})
        for _, r in rent[(rent["first_seen"] != "seed") & (rent["first_seen"] >= cutoff)].iterrows() if len(rent) else []:
            amt = eok(r["deposit"]) + ("" if r["jeonse"] else f" / 월 {int(r['monthly'])}만")
            ct = r["contract_type"] if isinstance(r["contract_type"], str) and r["contract_type"] else ""
            new.append({"seen": r["first_seen"], "id": lid, "name": lot["name"], "kind": ("전세" if r["jeonse"] else "월세") + (f" ({ct})" if ct else ""),
                        "date": r["date"], "area": _clean(r["area"]), "floor": str(r["floor"]), "amt": amt})
    keep = {l["id"] for l in lots}
    from . import redev as RD
    rcfg0 = cfg.get("redev") or {}
    try:
        zones, rst = RD.link(cfg, lots, rcfg0.get("near_km", 1.5))
    except Exception as e:  # noqa: BLE001  정비사업 자료 문제로 리포트 전체가 멈추지 않게
        zones, rst = [], {"ok": False, "msg": f"정비사업 연결 오류: {e}"}
    used = sorted({l["rd"]["self"] for l in lots if l.get("rd") and l["rd"]["self"] is not None} |
                  {n["i"] for l in lots for n in (l.get("rd") or {}).get("near", [])})
    for l in lots:
        l["rds"] = round(RD.lot_score(l.get("rd"), zones), 3) if zones else None
    zslim = {i: {k: _clean(zones[i].get(k)) for k in ("zone", "sigungu", "kind", "stage", "group", "prog", "operator", "supply", "lat", "lon", "loc_src")}
             for i in used}
    new = [x for x in new if x["id"] in keep]
    new.sort(key=lambda x: (x["seen"], x["date"]), reverse=True)
    w = cfg["workplace"]
    c = dict(cfg.get("center") or {})
    mp = P.summary.with_name("meta.json")   # screen 이 저장한 중심/직장 좌표 (config 에 좌표가 없을 때)
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    if not c.get("lat") and meta.get("center"):
        c.update({k: v for k, v in meta["center"].items() if v is not None})
    w = dict(w)
    if not w.get("lat") and meta.get("workplace"):
        w.update({k: v for k, v in meta["workplace"].items() if v is not None})
    rcfg = cfg.get("report") or {}
    sd = P.summary.with_name("screen")
    tiers, hist = [], []
    if (sd / "tiers.csv").exists():
        tdf = pd.read_csv(sd / "tiers.csv", dtype={"lot_id": str, "jibun": str}, encoding="utf-8-sig")
        tiers = [{k: _clean(v) for k, v in r.items()} for r in tdf.to_dict("records")]
    if (sd / "candidates_history.csv").exists():
        hdf = pd.read_csv(sd / "candidates_history.csv", dtype=str, encoding="utf-8-sig").fillna("")
        hist = hdf.to_dict("records")
    rvz = P.summary.with_name("redev_value") / "zones.csv"
    rv = [{k: _clean(v) for k, v in r.items()} for r in pd.read_csv(rvz, encoding="utf-8-sig").to_dict("records")] \
        if rvz.exists() and rvz.stat().st_size > 5 else []
    sp = P.summary.with_name("shuttle_points.csv")
    shuttle = pd.read_csv(sp, encoding="utf-8-sig").fillna("").to_dict("records") if sp.exists() else []
    stp = Path(out_path).with_name("status.json")
    status = json.loads(stp.read_text(encoding="utf-8")) if stp.exists() else {}
    data = {"generated": status.get("run_at") or today(), "status": status, "latest": latest, "newDays": new_days,
            "work": {"name": w.get("name", "직장"), "lat": w.get("lat"), "lon": w.get("lon")},
            "center": {"name": c.get("name", ""), "lat": c.get("lat"), "lon": c.get("lon")},
            "rings": rcfg.get("rings", [10, 20, 30, 40]), "shuttle": shuttle,
            "kakaoKey": os.environ.get("KAKAO_JS_KEY") or rcfg.get("kakao_js_key") or "",
            "anchors": _anchors(cfg, meta, w), "redev": {"zones": zslim, "status": rst, "nearKm": rcfg0.get("near_km", 1.5)}, "lots": lots, "new": new[:500], "excluded": excluded, "minHH": min_hh,
            "tiers": tiers, "hist": hist, "rv": rv, "tcfg": cfg.get("tiers") or {}}
    sdk = (f'<script src="https://dapi.kakao.com/v2/maps/sdk.js?appkey={data["kakaoKey"]}&autoload=false"></script>'
           if data["kakaoKey"] else "")
    tmpl = TEMPLATE.replace("__KAKAO_SDK__", sdk).replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")) \
                   .replace("__CHARTS__", json.dumps(charts, ensure_ascii=False).replace("</", "<\\/")) \
                   .replace("__CHM__", json.dumps(chm, ensure_ascii=False, separators=(",", ":")))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tmpl, encoding="utf-8")
    return out


def _anchors(cfg: dict, meta: dict, work: dict) -> list[dict]:
    """기준점: config anchors (좌표 없으면 meta.json 값). 없으면 예전 단일 중심 + report.rings."""
    from .pipeline import anchors_xy
    pal = ["#0f766e", "#1d4ed8", "#7c3aed", "#d92d20", "#b45309"]
    if cfg.get("anchors"):
        c2 = dict(cfg)
        c2["workplace"] = {**cfg["workplace"], **{k: v for k, v in work.items() if v}}
        try:
            out = anchors_xy(c2, None)
        except Exception:  # noqa: BLE001
            out = meta.get("anchors") or []
    else:
        c = meta.get("center") or cfg.get("center") or {}
        out = [{"name": c.get("name", "중심"), "lat": c.get("lat"), "lon": c.get("lon"),
                "rings": (cfg.get("report") or {}).get("rings", [10, 20, 30, 40]), "weight": 1.0, "color": ""}] if c.get("lat") else []
    rr = {a["name"]: a.get("report_rings") for a in (cfg.get("anchors") or []) if a.get("report_rings")}
    for i, a in enumerate(out):
        if rr.get(a["name"]):   # 리포트 표시·점수용 반경 (선정은 rings 그대로)
            a["rings"] = [float(x) for x in rr[a["name"]]]
        a["color"] = a.get("color") or pal[i % len(pal)]
        a["is_work"] = bool(work.get("lat")) and abs(a["lat"] - float(work["lat"])) < 1e-4 and abs(a["lon"] - float(work["lon"])) < 1e-4
    return out


TEMPLATE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>관심 단지 시세 리포트</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css">
<script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"></script>
__KAKAO_SDK__
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2433;--sub:#667085;--line:#e4e7ec;--acc:#2563eb;--sale:#2563eb;--jeonse:#f59e0b;--up:#d92d20;--down:#1570ef}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 "Pretendard","Apple SD Gothic Neo","Malgun Gothic",sans-serif}
header{padding:22px 28px 6px}h1{margin:0 0 2px;font-size:21px}.meta{color:var(--sub);font-size:13px}
.filters{position:sticky;top:0;z-index:1000;background:var(--bg);padding:10px 28px;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:10px 18px;align-items:flex-end}
.f{display:flex;flex-direction:column;font-size:11px;color:var(--sub);gap:3px}.f input[type=number]{width:72px}.f input,.f select{padding:5px 7px;border:1px solid var(--line);border-radius:7px;font:inherit;font-size:13px;color:var(--ink);background:#fff}
.f .row{display:flex;gap:4px;align-items:center;color:var(--ink);font-size:13px}.chips label{border:1px solid var(--line);border-radius:14px;padding:3px 9px;background:#fff;cursor:pointer;font-size:12px;color:var(--ink)}
.chips input{display:none}.chips input:checked+span{color:var(--acc);font-weight:600}.chips label:has(input:checked){border-color:var(--acc);background:#eef4ff}
button.reset{border:0;background:none;color:var(--acc);cursor:pointer;font:inherit;font-size:12px;padding:6px 0}
.count{margin-left:auto;font-size:13px;color:var(--sub)}.count b{color:var(--ink);font-size:16px}
nav{display:flex;gap:4px;padding:12px 28px 0}nav button{border:1px solid var(--line);border-bottom:0;background:#eef0f3;padding:8px 16px;border-radius:9px 9px 0 0;cursor:pointer;font:inherit;color:var(--sub)}
nav button.on{background:var(--card);color:var(--ink);font-weight:600}
.g{display:inline-block;min-width:18px;padding:0 4px;border-radius:4px;font-size:11px;font-weight:600;text-align:center;color:#fff}.g0{background:#16a34a}.g1{background:#65a30d}.g2{background:#d97706}.g3{background:#dc2626}.gx{background:#98a2b3}
tr.frow td{padding:2px 3px;background:#fafbfc;position:sticky;top:31px;z-index:1}tr.frow input{width:100%;min-width:42px;box-sizing:border-box;font:inherit;font-size:11.5px;padding:2px 4px;border:1px solid var(--line);border-radius:4px}
td.up{color:#dc2626}td.dn{color:#2563eb}.tchip{border:1px solid var(--line);border-radius:14px;padding:4px 11px;background:#fff;cursor:pointer;font:inherit;font-size:12.5px}.tchip.on{border-color:var(--acc);background:#eef4ff;color:var(--acc);font-weight:600}
main{padding:0 28px 40px}.tab{display:none;background:var(--card);border:1px solid var(--line);border-radius:0 12px 12px 12px;padding:14px 16px}.tab.on{display:block}
#map{height:68vh;border-radius:10px}.mapbar{display:flex;gap:16px;align-items:center;margin-bottom:8px;font-size:12px;color:var(--sub);flex-wrap:wrap}
.legend-grad{display:inline-block;width:160px;height:10px;border-radius:5px;vertical-align:middle;margin:0 6px}
.pop h4{margin:0 0 2px;font-size:14px}.pop .s{color:var(--sub);font-size:11px;margin-bottom:6px}.pop table{font-size:11.5px;width:100%}.pop th{cursor:default}.pop td,.pop th{padding:2px 5px}
.pop a{color:var(--acc);cursor:pointer;font-size:12px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{background:#fafbfc;color:var(--sub);font-weight:600;cursor:pointer;user-select:none}.scroll th{position:sticky;top:0;z-index:1}th.asc::after{content:" ▲";color:var(--acc)}th.desc::after{content:" ▼";color:var(--acc)}
.anc{display:inline-block;font-size:10px;border-radius:6px;padding:0 5px;margin-right:2px;color:#fff}td.l,th.l{text-align:left}
tbody tr:hover{background:#f9fafb}tr.first td{border-top:2px solid #d0d5dd}.up{color:var(--up)}.down{color:var(--down)}.muted{color:var(--sub)}
.main-t{font-size:10px;background:#eef4ff;color:var(--acc);border-radius:6px;padding:0 5px;margin-left:4px}
.scroll{overflow:auto;max-height:75vh}.tag{font-size:11px;padding:1px 6px;border-radius:8px;background:#eef2ff;color:#3538cd}.tag.j{background:#fff7e6;color:#b54708}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(540px,1fr));gap:14px}
.card{border:1px solid var(--line);border-radius:10px;padding:12px 14px}.card h3{margin:0;font-size:15px}.card .sub{color:var(--sub);font-size:12px;margin-bottom:6px}
.tbtn{display:flex;gap:4px;flex-wrap:wrap;margin:4px 0}.tbtn button{border:1px solid var(--line);background:#fff;border-radius:12px;padding:2px 9px;font-size:12px;cursor:pointer}
.tbtn button.on{border-color:var(--acc);color:var(--acc);font-weight:600;background:#eef4ff}
.nums{display:flex;gap:14px;font-size:12px;margin:4px 0 4px;flex-wrap:wrap}.nums b{font-size:14px}
.chart{width:100%;height:auto}.grid{stroke:#eef0f3}.tick{font-size:10px;fill:#98a2b3}.downturn{fill:#f2f4f7}
.dot{fill:var(--sale);opacity:.25}.sale{fill:none;stroke:var(--sale);stroke-width:2}.jeonse{fill:none;stroke:var(--jeonse);stroke-width:2}
.lg{font-size:11px;color:var(--sub)}.lg i{display:inline-block;width:12px;height:3px;margin:0 4px 2px 10px;vertical-align:middle}.nochart{color:var(--sub);padding:30px;text-align:center}
.note{color:var(--sub);font-size:12px;margin-top:10px}
.rec{font-size:10px;background:#fef0c7;color:#b54708;border-radius:6px;padding:1px 5px;font-weight:600}
.kdot{border-radius:50%;opacity:.9;cursor:pointer;transform:translate(-50%,-50%);position:relative;left:50%;top:50%}
.kpop{background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px 12px;box-shadow:0 4px 14px rgba(0,0,0,.15);position:relative;max-width:460px}
.kx{position:absolute;right:8px;top:4px;cursor:pointer;color:var(--sub)}.klabel{background:#fff;border-radius:6px;padding:1px 6px;font-size:12px;font-weight:600;box-shadow:0 1px 3px rgba(0,0,0,.2)}
.wpanel{display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center;background:#f9fafb;border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:12px;font-size:12px}
.wpanel label{display:flex;align-items:center;gap:6px;min-width:190px}.wpanel input[type=range]{width:90px}.wpanel b{width:26px;text-align:right}
.wpanel .tot{margin-left:auto;color:var(--sub)}.bars{display:flex;height:7px;border-radius:4px;overflow:hidden;margin:5px 0 3px;background:#eef0f3}.bars i{display:block;height:100%}
.score{font-size:18px;font-weight:700;color:#b54708;float:right}
.sbar{display:inline-flex;height:9px;border-radius:3px;overflow:hidden;vertical-align:middle;background:#eef0f3}.sbar i{display:block;height:100%}
.rlg{font-size:11px;color:var(--sub)}.rlg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 3px 0 8px;vertical-align:-1px}
.tip{position:fixed;pointer-events:none;background:#fff;border:1px solid var(--line);border-radius:8px;padding:6px 9px;font-size:12px;box-shadow:0 3px 10px rgba(0,0,0,.15);z-index:20;white-space:nowrap}.hov{stroke:#667085;stroke-dasharray:3 3}
.card{position:relative}.mapbtn{float:right;border:1px solid var(--line);background:#fff;border-radius:12px;padding:2px 10px;font-size:12px;cursor:pointer;color:var(--acc)}.mapbtn:hover{background:#eef4ff}.dd{color:var(--down,#1d4ed8)}
.fbar{display:flex;gap:10px;align-items:center;padding:6px 16px 0;font-size:12px}.ftog{border:1px solid var(--line);background:#fff;border-radius:12px;padding:3px 12px;font-size:12px;cursor:pointer;color:var(--acc)}
.filters.hide{display:none}
nav{overflow-x:auto;white-space:nowrap;position:sticky;top:0;z-index:30;background:var(--bg,#f6f7f9);padding-bottom:0}
#totop{position:fixed;right:18px;bottom:18px;z-index:40;display:none;gap:4px;background:#fff;border:1px solid var(--line);border-radius:22px;padding:4px;box-shadow:0 3px 12px rgba(0,0,0,.15)}#totop button{border:0;background:#eef0f3;border-radius:18px;padding:6px 11px;font:inherit;font-size:12.5px;cursor:pointer}#totop button.on{background:var(--acc);color:#fff}nav button{white-space:nowrap;flex:0 0 auto}
@media(max-width:760px){.mapbar{font-size:11px}#map{height:70vh}}
.rdb{font-size:10px;color:#fff;border-radius:6px;padding:0 5px;white-space:nowrap}.pop .rdx{font-size:12px;margin-top:6px;border-top:1px dashed var(--line);padding-top:5px}
.dong-top{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px;margin-bottom:14px}
.dong-top .c{border:1px solid #fde68a;background:#fffbeb;border-radius:10px;padding:8px 11px;font-size:12px;cursor:pointer}.dong-top .c b{font-size:14px}
</style></head><body>
<header><h1>관심 단지 시세 리포트</h1><div class="meta" id="meta"></div></header>
<div class="fbar"><button id="ftog" class="ftog">필터 접기 ▲</button><span id="fsum" class="muted"></span></div>
<div class="filters" id="filters">
 <div class="f">매매가 (억, 평형 기준)<div class="row"><input type="number" id="pMin" step="0.5" placeholder="최소"> ~ <input type="number" id="pMax" step="0.5" placeholder="최대"></div></div>
 <div class="f">전세가율 (%)<div class="row"><input type="number" id="rMin" step="5" placeholder="최소"> ~ <input type="number" id="rMax" step="5" placeholder="최대"></div></div>
 <div class="f">세대수 이상<div class="row"><input type="number" id="hMin" step="100" placeholder="예: 1000"></div></div>
 <div class="f">가까운 기준점까지 (km 이하)<div class="row"><input type="number" id="dMax" step="5" placeholder="전체"></div></div>
 <div class="f">반경 안 기준점 수<div class="row"><select id="nInMin"><option value="">전체</option><option value="2">2곳 이상</option><option value="3">3곳 이상</option><option value="4">4곳 모두</option></select></div></div>
 <div class="f">평형 (전용)<div class="row chips" id="tChips">
   <label><input type="checkbox" value="s" checked><span>~60㎡ (~18평)</span></label><label><input type="checkbox" value="m" checked><span>60~85㎡ (18~26평)</span></label><label><input type="checkbox" value="l" checked><span>85㎡~ (26평~)</span></label></div></div>
 <div class="f">건축 연차 (년)<div class="row"><input type="number" id="aMin" step="5" placeholder="최소"> ~ <input type="number" id="aMax" step="5" placeholder="최대"></div></div>
 <div class="f">용적률 (% 이하)<div class="row"><input type="number" id="farMax" step="10" placeholder="전체"></div></div>
 <div class="f">정비사업<div class="row"><select id="rdF"><option value="">전체</option><option value="self">본 단지 재건축 추진</option><option value="noself">본 단지 재건축 아님</option><option value="near">인근 조합설립 이후 구역 있음</option></select></div></div>
 <div class="f">지역<select id="reg"><option value="">전체</option></select></div>
 <div class="f">단지 검색<input id="q" placeholder="단지명/동" style="width:140px"></div>
 <button class="reset" id="reset">필터 초기화</button>
 <div class="count"><b id="nLots">0</b> 단지 · <b id="nTypes">0</b> 평형</div>
</div>
<nav><button data-t="tiers" class="on">후보군</button><button data-t="map">지도</button><button data-t="table">평형별 표</button><button data-t="trend">추이</button><button data-t="new">신규 거래</button></nav>
<main>
<div class="tab on" id="t-tiers"><div class="mapbar" id="tierChips"></div>
 <div class="muted" id="tierNote" style="font-size:12px;margin-bottom:8px"></div>
 <div class="scroll" style="max-height:72vh"><table id="ttbl"><thead></thead><tbody></tbody></table></div>
 <details id="dongBox" open style="margin-top:14px"><summary style="cursor:pointer;font-weight:600">동네별 요약 <span class="muted" style="font-weight:400;font-size:12px">— 1·2·3군 단지 수와 시세. 동네를 누르면 위 표가 그 동네로 걸러짐</span></summary>
 <div class="scroll" style="max-height:50vh;margin-top:6px"><table id="dsum"></table></div></details>
 <div class="rlg" id="rlg" style="margin-top:10px"></div></div>
<div id="totop"><span id="minitabs"></span><button onclick="window.scrollTo(0,0)">▲ 맨 위로</button></div>
<div id="pop" style="display:none;position:absolute;z-index:50;background:#fff;border:1px solid var(--line);border-radius:8px;box-shadow:0 6px 20px rgba(0,0,0,.15);padding:9px 11px;font-size:12.5px;max-width:560px;line-height:1.6"></div>
<div class="tab" id="t-map"><div class="mapbar">색상 <select id="colorBy"><option value="tier">후보군</option><option value="ratio">전세가율</option><option value="price">매매가</option><option value="pp">평당가</option><option value="yoy">전년비</option></select>
 <span id="lgd"></span><span>원 크기 = 세대수 · 노란 굵은 테두리 = 1군 · 점선 원 = 기준점 반경(<span id="ringName"></span>) · 보라 영역 = 셔틀 생활권 · ■ = 정비구역(색 = 단계)</span></div><div id="map"></div></div>
<div class="tab" id="t-table"><div class="scroll"><table id="tbl"><thead><tr>
 <th class="l" data-k="name">단지</th><th class="l" data-k="region">위치</th><th data-k="t">전용면적</th><th data-k="rs">군</th><th data-k="ts">등급 합</th><th data-k="sale">매매 중위</th><th data-k="pp">평당가</th><th data-k="sale_n_12m">12개월 매매</th>
 <th data-k="yoy">전년비</th><th data-k="peak">21~22 고점비</th><th class="l" data-k="last">최근 매매일</th><th data-k="lastp">최근 매매가</th><th data-k="jeonse">전세 중위</th><th data-k="ratio">전세가율</th>
 <th data-k="wolse">월세 (보증금/월)</th><th data-k="ask">호가</th><th data-k="nl">매물</th><th data-k="hh">세대</th><th data-k="build">준공 (연차)</th><th data-k="far">용적률</th><th data-k="walk">역 도보</th><th class="l" data-k="ck">반경 안 기준점 (km)</th><th class="l" data-k="rd">정비사업</th><th data-k="dist">직장 km</th></tr></thead><tbody></tbody></table></div>
 <div class="note">매매 중위 = 최근 3개월(2건 미만이면 6개월) · 전세 중위 = 최근 6개월 · 전세가율 = 전세 중위 ÷ 최근 6개월 매매 중위 · 거래 5건 이상인 평형만 · 평 = 전용면적 ÷ 3.3058 (공급 평형 아님) · 용적률·세대수 = 건축물대장 · 굵은 선 = 단지 구분, <span class="main-t">대표</span> = 매매 최다 평형</div></div>
<div class="tab" id="t-trend"><div class="mapbar">정렬 <select id="cSort"><option value="rs">군·등급 합 순</option><option value="sale">매매가 높은 순</option><option value="sale_a">매매가 낮은 순</option><option value="pp">평당가 높은 순</option><option value="pp_a">평당가 낮은 순</option><option value="ratio">전세가율 높은 순</option><option value="dd">하락기 낙폭 작은 순</option><option value="dd_a">하락기 낙폭 큰 순</option><option value="yoy">전년비 높은 순</option><option value="far_a">용적률 낮은 순</option><option value="rd">정비구역 많은 순</option><option value="name">이름순</option></select> <span class="muted">기준 평형: 59㎡ 이상 중 거래 최다 평형(없으면 대표 평형) · 차트에 마우스를 올리면 그 달의 중위가·거래 수</span></div><div class="cards" id="cards"></div></div>
<div class="tab" id="t-new"><div class="scroll"><table id="ntbl"><thead><tr><th class="l" data-k="seen">발견일</th><th class="l" data-k="name">단지</th><th data-k="sc">종합점수</th><th class="l" data-k="kind">구분</th><th class="l" data-k="date">계약일</th><th data-k="area">전용㎡</th><th>층</th><th data-k="amt">금액</th></tr></thead><tbody id="newb"></tbody></table></div>
 <div class="note">실거래는 계약 후 30일 안에 신고되므로, '발견일'은 이 리포트가 처음 본 날입니다. 취소된 매매는 다른 탭 집계에서 제외됩니다.</div></div>
</main>
<script>
const D=__DATA__;const CH=__CHARTS__;const CHM=__CHM__;
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const eok=v=>v==null?'–':(v/10000).toFixed(2)+'억', pct=(v,s=true)=>v==null?'–':((s&&v>0?'+':'')+(v*100).toFixed(s?1:0)+'%'), cl=v=>v==null?'':v>0?'up':v<0?'down':'';
const LOTS=Object.fromEntries((D.lots||[]).map(l=>[l.id,l]));const TMAP=Object.fromEntries((D.tiers||[]).map(r=>[r.lot_id,r]));
const ppOf=t=>t&&t.sale_med&&t.pyeong?t.sale_med/t.pyeong:null;const ppS=t=>{const v=ppOf(t);return v?Math.round(v).toLocaleString()+'만':'–'};
const med=a=>{a=a.filter(x=>x!=null).sort((x,y)=>x-y);if(!a.length)return null;const m=a.length>>1;return a.length%2?a[m]:(a[m-1]+a[m])/2};
// 기준점 접근성: 첫 링 안 1 → 링마다 1/n 감소 → 마지막 링 뒤 5km 에서 0, 가중 평균 (파이썬 ring_score 와 동일)
function ringScore(d,r){const n=r.length;const pts=[[0,1]].concat(r.map((x,k)=>[x,1-k/n]));pts[1]=[r[0],1];pts.push([r[n-1]+5,0]);
 if(d>=pts[pts.length-1][0])return 0;for(let i=1;i<pts.length;i++){const[x0,y0]=pts[i-1],[x1,y1]=pts[i];if(d<=x1)return x1===x0?y0:y0+(y1-y0)*(d-x0)/(x1-x0)}return 0}
function hav(a,b,c,d){const R=6371,r=Math.PI/180,x=Math.sin((c-a)*r/2)**2+Math.cos(a*r)*Math.cos(c*r)*Math.sin((d-b)*r/2)**2;return 2*R*Math.asin(Math.sqrt(x))}
(D.anchors||[]).length&&D.lots.forEach(l=>{if(l.lat==null)return;l.ad=D.anchors.map(a=>hav(l.lat,l.lon,a.lat,a.lon));
 const sw=D.anchors.reduce((s,a)=>s+a.weight,0)||1;l.acc=D.anchors.reduce((s,a,i)=>s+a.weight*ringScore(l.ad[i],a.rings),0)/sw;
 l.inA=D.anchors.map((a,i)=>l.ad[i]<=a.rings[a.rings.length-1]);l.nIn=l.inA.filter(x=>x).length;l.near=Math.min(...l.ad)});
const ancS=l=>l.ad?D.anchors.map((a,i)=>l.inA[i]?`<span class="anc" style="background:${a.color}" title="${a.name} ${l.ad[i].toFixed(1)}km">${a.name.replace('삼성전자 ','')} ${l.ad[i].toFixed(0)}</span>`:'').join(''):'';
const RZ=(D.redev||{}).zones||{};const RCOL={'예정·계획':'#98a2b3','구역지정':'#84adff','추진위':'#53b1fd','조합설립':'#7a5af8','사업시행인가':'#ee46bc','관리처분':'#f79009','착공·이주':'#f04438','준공':'#12b76a'};
const zS=z=>`${z.zone} <span class="muted">${z.kind||''}</span> <span class="rdb" style="background:${RCOL[z.group]||'#98a2b3'}">${z.group||'?'}</span>${z.supply?` <span class="muted">${z.supply.toLocaleString()}세대</span>`:''}`;
const rdS=(l,full)=>{const rd=l.rd;if(!rd)return '–';const s=rd.self!=null?RZ[rd.self]:null;const nz=(rd.near||[]).map(n=>({...RZ[n.i],d:n.d})).filter(z=>z.zone);
 const adv=nz.filter(z=>z.prog>=0.45);
 if(!full)return (s?`<span class="rdb" style="background:${RCOL[s.group]||'#98a2b3'}" title="${s.zone} · ${s.stage}">본 단지 ${s.group}</span> `:'')+(nz.length?`<span class="muted" title="${nz.map(z=>z.zone+' '+z.group+' '+z.d+'km').join('\n')}">인근 ${nz.length}${adv.length?` (조합↑ ${adv.length})`:''}</span>`:(s?'':'<span class="muted">없음</span>'));
 return (s?`<div><b>본 단지 재건축</b>: ${zS(s)} · ${s.stage}${s.operator?' · '+s.operator:''}</div>`:'')+(nz.length?`<div><b>반경 ${(D.redev||{}).nearKm}km 정비구역</b> ${nz.length}곳<br>${nz.slice(0,6).map(z=>`${zS(z)} ${z.d}km${z.loc_src==='동 중심'?'<span class="muted">(위치 근사)</span>':''}`).join('<br>')}</div>`:'')};
const RORD=['예정·계획','구역지정','추진위','조합설립','사업시행인가','관리처분','착공·이주','준공'];
const zonesOf=ls=>{const S=new Set();ls.forEach(l=>{const rd=l.rd||{};if(rd.self!=null)S.add(rd.self);(rd.near||[]).forEach(n=>S.add(n.i))});return [...S].map(i=>RZ[i]).filter(z=>z&&z.zone)};
function stageBar(zs,w=110){if(!zs.length)return '<span class="muted">없음</span>';const c={};zs.forEach(z=>c[z.group]=(c[z.group]||0)+1);const ks=RORD.filter(k=>c[k]).concat(Object.keys(c).filter(k=>!RORD.includes(k)));
 return `<span class="sbar" style="width:${w}px" title="${ks.map(k=>k+' '+c[k]).join(' · ')}\n${zs.slice(0,12).map(z=>z.zone+' ('+z.group+')').join('\n')}">${ks.map(k=>`<i style="flex:${c[k]};background:${RCOL[k]||'#98a2b3'}"></i>`).join('')}</span> <b>${zs.length}</b>`}
const selfB=l=>{const rd=l.rd||{};const z=rd.self!=null?RZ[rd.self]:null;return z?`<span class="rdb" style="background:${RCOL[z.group]||'#98a2b3'}" title="${z.zone} · ${z.stage}">본 단지 ${z.group}</span> `:''};
const sz=t=>`${t.area_type}㎡ · ${t.pyeong}평`;const farS=l=>l.far?Math.round(l.far)+'%':'–';const ageS=l=>l.build?`${l.build}년 (${l.age}년차)`:'?';
const bucket=t=>t<=60?'s':t<=85?'m':'l';
$('#meta').textContent=`마지막 갱신 ${D.generated}${D.status&&D.status.run_at?` (새 매매 ${D.status.new_sale}·전월세 ${D.status.new_rent}건)`:''} · 관심 단지 ${D.lots.length}곳${D.excluded&&D.excluded.length?` (세대수 미확인·${D.minHH}세대 미만 ${D.excluded.length}곳 제외)`:''} · 원장 최신 계약일 ${D.latest||'–'} · 출처: 국토교통부 실거래가(매매·전월세)${(D.redev||{}).status?((D.redev.status.ok)?`, 전국 도시정비사업 통합 데이터(${D.redev.status.at} 수집)`:` · 정비사업 미연결: ${D.redev.status.msg||''}`):''}`;
[...new Set(D.lots.map(l=>l.region.split(' ')[0]))].sort().forEach(r=>$('#reg').insertAdjacentHTML('beforeend',`<option>${r}</option>`));
const num=id=>{const v=parseFloat($(id).value);return isNaN(v)?null:v};
function filt(){const aMin=num('#aMin'),aMax=num('#aMax'),farMax=num('#farMax'),pMin=num('#pMin'),pMax=num('#pMax'),rMin=num('#rMin'),rMax=num('#rMax'),hMin=num('#hMin'),dMax=num('#dMax');
 const tb=new Set($$('#tChips input:checked').map(i=>i.value)),reg=$('#reg').value,q=$('#q').value.trim();const out=[];
 for(const l of D.lots){
  if(hMin!=null&&!(l.hh>=hMin))continue; if(aMin!=null&&!(l.age>=aMin))continue; if(aMax!=null&&!(l.age<=aMax))continue; if(farMax!=null&&!(l.far!=null&&l.far<=farMax))continue; if(dMax!=null&&!(l.near<=dMax))continue; if($('#nInMin').value&&!(l.nIn>=+$('#nInMin').value))continue; if(reg&&!l.region.startsWith(reg))continue; const rf=$('#rdF').value,rd=l.rd||{};if(rf==='self'&&rd.self==null)continue;if(rf==='noself'&&rd.self!=null)continue;if(rf==='near'&&!(rd.near||[]).some(n=>(RZ[n.i]||{}).prog>=0.45))continue;
  if(q&&!(l.names+' '+l.umd+' '+l.region).includes(q))continue;
  const ts=l.types.filter(t=>tb.has(bucket(t.area_type))&&(pMin==null||(t.sale_med!=null&&t.sale_med>=pMin*1e4))&&(pMax==null||(t.sale_med!=null&&t.sale_med<=pMax*1e4))
     &&(rMin==null||(t.jeonse_ratio!=null&&t.jeonse_ratio*100>=rMin))&&(rMax==null||(t.jeonse_ratio!=null&&t.jeonse_ratio*100<=rMax)));
  if(ts.length)out.push({l,ts});}
 return out}
// ---------- 지도 (카카오맵 JS 키가 있으면 카카오맵, 없으면 Leaflet)
let map=null,colorBy='tier',ML=null;
const pal=['#2c7bb6','#00a6ca','#00ccbc','#90eb9d','#ffff8c','#f9d057','#f29e2e','#e76818','#d7191c'];
function rng(key){return key==='ratio'?[0.3,0.9]:key==='price'?[2e4,20e4]:key==='pp'?[1000,8000]:[-0.1,0.3]}
const TCOL={'1군':'#16a34a','2군':'#84cc16','3군':'#f59e0b'};
function colorOf(v,key){if(key==='tier')return TCOL[v]||'#98a2b3';if(v==null)return '#98a2b3';const[a,b]=rng(key);let x=Math.max(0,Math.min(1,(v-a)/(b-a)));return pal[Math.round(x*(pal.length-1))]}
function rep(e){const m=e.ts.find(t=>t.is_main)||e.ts[0];if(colorBy==='tier')return e.tier;return colorBy==='ratio'?m.jeonse_ratio:colorBy==='price'?m.sale_med:colorBy==='pp'?e.pp:m.sale_yoy}
function legend(){if(colorBy==='tier'){$('#lgd').innerHTML=Object.entries(TCOL).map(([k,c])=>`<i style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${c};margin:0 3px 0 8px"></i>${k}`).join('')+'<i style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#98a2b3;margin:0 3px 0 8px"></i>미분류';return}const[a,b]=rng(colorBy);const f=colorBy==='price'?(v=>(v/1e4).toFixed(0)+'억'):colorBy==='pp'?(v=>(v/1e4).toFixed(1)+'억/평'):(v=>(v*100).toFixed(0)+'%');
 $('#lgd').innerHTML=`${f(a)}<span class="legend-grad" style="background:linear-gradient(90deg,${pal.join(',')})"></span>${f(b)}`}
function popup(e){const l=e.l;return `<div class="pop"><h4>${e.rec?'<span class="rec">1군</span> ':''}${l.name}${e.recScore!=null?` <span style="color:#b54708">${e.recScore.toFixed(0)}점</span>`:''}</h4>${bars(e)}<div class="s">${l.region} ${l.umd} · 준공 ${ageS(l)} · 용적률 ${farS(l)} · ${l.hh?l.hh.toLocaleString()+'세대':'세대수 ?'} · ${l.station??''} ${l.walk??''}m · 직장 ${l.dist}km<br>${ancS(l)}</div>${l.rd&&(l.rd.self!=null||(l.rd.near||[]).length)?`<div class="rdx">${rdS(l,true)}</div>`:''}
 <table><tr><th class="l">전용면적</th><th>매매</th><th>평당</th><th>전세</th><th>전세가율</th><th>전년비</th></tr>${e.ts.map(t=>`<tr><td class="l">${sz(t)}${t.is_main?'<span class="main-t">대표</span>':''}</td><td>${eok(t.sale_med)}</td><td>${ppS(t)}</td><td>${eok(t.jeonse_med)}</td><td>${pct(t.jeonse_ratio,false)}</td><td class="${cl(t.sale_yoy)}">${pct(t.sale_yoy)}</td></tr>`).join('')}</table>
 <a onclick="goTrend('${l.id}')">추이 보기 →</a></div>`}
const SH_COLOR={'많음':'#7a5af8','보통':'#a48afb','적음':'#d9d6fe'};
// --- Leaflet 구현
const CAP_BOUNDS=[[36.95,126.55],[37.80,127.45]];// 수도권 (평택~의정부, 인천~광주·하남)
const LeafletMap={init(){map=L.map('map',{zoomSnap:0.25});map.fitBounds(CAP_BOUNDS);
 const esri=n=>`https://server.arcgisonline.com/ArcGIS/rest/services/${n}/MapServer/tile/{z}/{y}/{x}`;
 const P=[['Esri 거리지도',esri('World_Street_Map'),'Tiles © Esri'],['Esri 회색지도',esri('Canvas/World_Light_Gray_Base'),'Tiles © Esri'],
  ['Esri 위성',esri('World_Imagery'),'Tiles © Esri'],['OpenStreetMap','https://tile.openstreetmap.org/{z}/{x}/{y}.png','© OpenStreetMap'],
  ['CARTO','https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png','© OpenStreetMap © CARTO']];
 const base={};P.forEach(([n,u,a])=>base[n]=L.tileLayer(u,{maxZoom:19,attribution:a}));
 let cur=0,ok=0,bad=0;const use=i=>{Object.values(base).forEach(l=>map.removeLayer(l));cur=i;ok=0;bad=0;base[P[i][0]].addTo(map)};
 P.forEach(([n],i)=>{base[n].on('tileload',()=>{ok++});base[n].on('tileerror',()=>{bad++;if(i===cur&&ok===0&&bad>=4&&cur<P.length-1)use(cur+1)})});
 use(0);
 const sh=L.layerGroup();(D.shuttle||[]).forEach(p=>L.circle([p.lat,p.lon],{radius:2200,color:SH_COLOR[p.samsung]||'#ddd',weight:1,fillColor:SH_COLOR[p.samsung]||'#ddd',fillOpacity:.18})
   .bindTooltip(`셔틀 생활권 ${p.region} (${p.label}) · 삼성 ${p.samsung}${p.hynix?' · 하이닉스 배정':''}`).addTo(sh));
 sh.addTo(map);
 const pin=(ll,ch,col,name)=>L.marker(ll,{icon:L.divIcon({className:'',html:`<div style="font-size:24px;line-height:24px;color:${col};text-shadow:0 0 3px #fff">${ch}</div>`,iconSize:[24,24],iconAnchor:[12,12]})}).addTo(map).bindTooltip(name,{permanent:true,direction:'top',offset:[0,-10]});
 const ov={'셔틀 생활권':sh};
 if(D.work.lat&&!(D.anchors||[]).some(a=>a.is_work))pin([D.work.lat,D.work.lon],'★','#d92d20',D.work.name);
 (D.anchors||[]).forEach(a=>{const g=L.layerGroup().addTo(map);const c=[a.lat,a.lon];
  L.marker(c,{icon:L.divIcon({className:'',html:`<div style="font-size:22px;line-height:22px;color:${a.color};text-shadow:0 0 3px #fff">${a.is_work?'★':'◆'}</div>`,iconSize:[22,22],iconAnchor:[11,11]})}).addTo(g).bindTooltip(a.name,{permanent:true,direction:'top',offset:[0,-10]});
  a.rings.forEach(k=>L.circle(c,{radius:k*1000,color:a.color,weight:1.2,opacity:.7,dashArray:'5 5',fill:false}).addTo(g).bindTooltip(a.name+' '+k+'km'));ov[a.name+' 반경']=g});
 const rz=L.layerGroup();Object.values(RZ).forEach(z=>{if(z.lat==null)return;L.marker([z.lat,z.lon],{icon:L.divIcon({className:'',html:`<div style="width:11px;height:11px;background:${RCOL[z.group]||'#98a2b3'};border:1.5px solid #fff;box-shadow:0 0 2px #000;opacity:.9"></div>`,iconSize:[11,11],iconAnchor:[6,6]})})
   .bindTooltip(`${z.zone} · ${z.kind} · ${z.stage}${z.supply?' · '+z.supply+'세대':''}${z.loc_src==='동 중심'?' (위치 근사)':''}`).addTo(rz)});
 if(Object.keys(RZ).length){rz.addTo(map);ov['정비구역']=rz}
 L.control.layers(base,ov,{position:'topright',collapsed:innerWidth<760}).addTo(map);this.g=L.layerGroup().addTo(map)},
 clear(){this.g.clearLayers()},
 dot(e,r,fill){const l=e.l;const m=L.circleMarker([l.lat,l.lon],{radius:r,color:e.rec?'#f59e0b':'#1d2433',weight:e.rec?3:1,fillColor:fill,fillOpacity:.88}).bindPopup(popup(e),{maxWidth:460});
  m.bindTooltip((e.rec?'★ ':'')+l.name+' · '+eok((e.ts.find(t=>t.is_main)||e.ts[0]).sale_med));this.g.addLayer(m);(this.by=this.by||{})[l.id]=m},
 fit(){map.invalidateSize();map.fitBounds(CAP_BOUNDS)},
 focus(id,l){map.setView([l.lat,l.lon],15);const m=(this.by||{})[id];if(m)m.openPopup()},
 resize(){map&&map.invalidateSize()}};
// --- 카카오맵 구현
const KakaoMap={init(){const K=kakao.maps;const c=new K.LatLng(37.42,127.05);
 map=new K.Map(document.getElementById('map'),{center:c,level:9});this.capital();map.addControl(new K.ZoomControl(),K.ControlPosition.RIGHT);map.addControl(new K.MapTypeControl(),K.ControlPosition.TOPRIGHT);
 const label=(ll,html)=>new K.CustomOverlay({position:ll,content:html,yAnchor:1.4,map});
 (D.shuttle||[]).forEach(p=>new K.Circle({map,center:new K.LatLng(p.lat,p.lon),radius:2200,strokeWeight:1,strokeColor:SH_COLOR[p.samsung]||'#ddd',fillColor:SH_COLOR[p.samsung]||'#ddd',fillOpacity:.18}));
 if(D.work.lat&&!(D.anchors||[]).some(a=>a.is_work)){const w=new K.LatLng(D.work.lat,D.work.lon);label(w,`<div class="klabel" style="color:#d92d20">★ ${D.work.name}</div>`)}
 (D.anchors||[]).forEach(a=>{const ac=new K.LatLng(a.lat,a.lon);label(ac,`<div class="klabel" style="color:${a.color}">${a.is_work?'★':'◆'} ${a.name}</div>`);
  a.rings.forEach(k=>new K.Circle({map,center:ac,radius:k*1000,strokeWeight:1.2,strokeColor:a.color,strokeOpacity:.7,strokeStyle:'dash',fillOpacity:0}))});
 Object.values(RZ).forEach(z=>{if(z.lat==null)return;new K.CustomOverlay({map,position:new K.LatLng(z.lat,z.lon),content:`<div title="${z.zone} · ${z.kind} · ${z.stage}" style="width:11px;height:11px;background:${RCOL[z.group]||'#98a2b3'};border:1.5px solid #fff;box-shadow:0 0 2px #000"></div>`})});
 this.items=[];this.pop=new K.CustomOverlay({yAnchor:1.08,zIndex:10});K.event.addListener(map,'click',()=>this.pop.setMap(null))},
 clear(){this.items.forEach(o=>o.setMap(null));this.items=[];this.pop.setMap(null)},
 dot(e,r,fill){const K=kakao.maps,l=e.l,ll=new K.LatLng(l.lat,l.lon);const d=document.createElement('div');
  d.className='kdot';d.style.cssText=`width:${2*r}px;height:${2*r}px;background:${fill};border:${e.rec?3:1}px solid ${e.rec?'#f59e0b':'#1d2433'}`;d.title=(e.rec?'★ ':'')+l.name;
  d.onclick=ev=>{ev.stopPropagation();const p=document.createElement('div');p.className='kpop';p.innerHTML='<span class="kx">×</span>'+popup(e);p.querySelector('.kx').onclick=()=>this.pop.setMap(null);['mousedown','touchstart','click','dblclick'].forEach(t=>p.addEventListener(t,ev=>ev.stopPropagation()));this.pop.setContent(p);this.pop.setPosition(ll);this.pop.setMap(map)};
  const o=new K.CustomOverlay({position:ll,content:d,map});this.items.push(o);(this.by=this.by||{})[l.id]=()=>d.onclick({stopPropagation(){}})},
 focus(id,l){map.setCenter(new kakao.maps.LatLng(l.lat,l.lon));map.setLevel(4);const f=(this.by||{})[id];if(f)f()},
 fit(){this.capital()},
 capital(){const K=kakao.maps;map.setBounds(new K.LatLngBounds(new K.LatLng(CAP_BOUNDS[0][0],CAP_BOUNDS[0][1]),new K.LatLng(CAP_BOUNDS[1][0],CAP_BOUNDS[1][1])))},
 resize(){map&&map.relayout()}};
function initMap(){if(map)return;if(D.kakaoKey&&window.kakao&&kakao.maps){ML=KakaoMap}else if(typeof L!=='undefined'){ML=LeafletMap}else return;ML.init()}
function drawMap(F){if(!ML||!map)return;ML.clear();F.forEach(e=>{if(e.l.lat==null)return;ML.dot(e,4+Math.sqrt((e.l.hh||300)/100)*2.2,colorOf(rep(e),colorBy))})}
// ---------- 표
const TS={k:'rs',asc:true};
function drawTable(F){const rows=[];F.forEach(e=>e.ts.forEach((t,i)=>rows.push({e,t,i,name:e.l.name,region:e.l.region,t_:t.area_type})));
 const key={name:r=>r.name,region:r=>r.region,t:r=>r.t.area_type,pp:r=>ppOf(r.t),sale:r=>r.t.sale_med,sale_n_12m:r=>r.t.sale_n_12m,yoy:r=>r.t.sale_yoy,peak:r=>r.t.vs_peak,last:r=>r.t.last_sale_date,lastp:r=>r.t.last_sale_price,
  jeonse:r=>r.t.jeonse_med,ratio:r=>r.t.jeonse_ratio,wolse:r=>r.t.wolse_monthly_med,ask:r=>r.t.ask_med,nl:r=>r.t.n_listings,hh:r=>r.e.l.hh,build:r=>r.e.l.build,far:r=>r.e.l.far,rs:r=>r.e.tierKey,ts:r=>r.e.l1,walk:r=>r.e.l.walk,dist:r=>r.e.l.dist,ck:r=>r.e.l.nIn!=null?r.e.l.nIn*1000-r.e.l.near:null,rd:r=>r.e.l.rds}[TS.k];
 rows.sort((a,b)=>{const c=cmpBy(key,TS)(a,b);return c||(a.name===b.name?a.t.area_type-b.t.area_type:0)});
 let prev='';$('#tbl tbody').innerHTML=rows.map(r=>{const t=r.t,l=r.e.l,first=l.id!==prev;prev=l.id;
  return `<tr class="${first&&TS.k==='name'?'first':''}"><td class="l">${first||TS.k!=='name'?`${r.e.rec?'<span class="rec">1군</span> ':''}<a href="#" onclick="goTrend('${l.id}');return false">${l.name}</a>`:''}</td><td class="l muted">${first||TS.k!=='name'?l.region+' '+l.umd:''}</td>
  <td>${sz(t)}${t.is_main?'<span class="main-t">대표</span>':''}</td><td>${first||TS.k!=='name'?'<b>'+(r.e.tier||'–')+'</b>':''}</td><td>${first||TS.k!=='name'?(r.e.l1??'–'):''}</td><td>${eok(t.sale_med)}</td><td class="muted">${ppS(t)}</td><td class="muted">${t.sale_n_12m??''}</td>
  <td class="${cl(t.sale_yoy)}">${pct(t.sale_yoy)}</td><td class="${cl(t.vs_peak)}">${pct(t.vs_peak)}</td><td class="l muted">${t.last_sale_date||'–'}</td><td>${t.last_sale_price?eok(t.last_sale_price):'–'}</td>
  <td>${eok(t.jeonse_med)} <span class="muted">${t.jeonse_n?'('+t.jeonse_n+')':''}</span></td><td><b>${pct(t.jeonse_ratio,false)}</b></td>
  <td class="muted">${t.wolse_n?eok(t.wolse_deposit_med)+' / '+Math.round(t.wolse_monthly_med)+'만':'–'}</td><td>${eok(t.ask_med)}</td><td>${t.n_listings??'–'}</td>
  <td>${l.hh?l.hh.toLocaleString():'?'}</td><td>${ageS(l)}</td><td>${farS(l)}</td><td class="muted">${l.walk??''}m</td><td class="l">${ancS(l)}</td><td class="l">${selfB(l)}${stageBar(zonesOf([l]).filter(z=>z!==RZ[(l.rd||{}).self]),80)}</td><td>${l.dist}</td></tr>`}).join('')}
sortable('#tbl',TS,drawTable);
// ---------- 추천 + 동네
const WDEF={liq:20,station:15,shuttle:15,school:5,commute:10,value:15,defense:10,jeonse:10,redev:0};
const WLAB={liq:'거래활발',station:'역',shuttle:'셔틀',school:'학교',commute:'기준점 접근성',value:'가격매력',defense:'하락방어',jeonse:'전세가율',redev:'정비사업'};
const WCOL={liq:'#2563eb',station:'#0891b2',shuttle:'#7a5af8',school:'#16a34a',commute:'#64748b',value:'#f59e0b',defense:'#dc2626',jeonse:'#db2777',redev:'#0d9488'};
let W={...WDEF};const MINA=59;
function saveW(){try{localStorage.setItem('recW',JSON.stringify({w:W,minA:MINA}))}catch(e){}}
function wpanel(){$('#wpanel').innerHTML=Object.keys(WDEF).map(k=>`<label><i style="width:9px;height:9px;border-radius:2px;background:${WCOL[k]}"></i>${WLAB[k]}<input type="range" min="0" max="40" step="5" value="${W[k]}" data-w="${k}"><b>${W[k]}</b></label>`).join('')
 +`<label>추천 기준 평형 ≥ <input type="number" id="minA" value="${MINA}" step="1" style="width:56px">㎡</label><button class="reset" id="wreset">기본값</button><span class="tot" id="wtot"></span>`;
 $$('#wpanel input[type=range]').forEach(i=>i.oninput=()=>{W[i.dataset.w]=+i.value;i.nextElementSibling.textContent=i.value;saveW();render()});
 $('#minA').oninput=e=>{MINA=+e.target.value||0;saveW();render()};$('#wreset').onclick=()=>{W={...WDEF};MINA=59;saveW();wpanel();render()};}
const clip=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
function recType(e){const big=e.ts.filter(t=>t.area_type>=MINA&&t.sale_med!=null);if(!big.length)return null;return big.sort((a,b)=>(b.sale_n_12m||0)-(a.sale_n_12m||0))[0]}
function recommend(F){F.forEach(e=>{e.rt=recType(e);e.pp=ppOf(e.rt||e.ts.find(t=>t.is_main)||e.ts[0]);const r=TMAP[e.l.id];
 e.tier=r?r.tier:null;e.l1=r?r.l1:null;e.tierKey=r&&({'1군':1,'2군':2,'3군':3})[r.tier]?({'1군':1,'2군':2,'3군':3})[r.tier]*100+(r.l1||0):null;
 e.rec=e.tier==='1군';e.recScore=null;e.tScore={};e.parts=null})}
function bars(e){return e.parts?`<div class="bars" title="${Object.keys(W).map(k=>WLAB[k]+' '+e.parts[k].toFixed(1)).join(' · ')}">${Object.keys(W).map(k=>`<i style="width:${e.parts[k]}%;background:${WCOL[k]}"></i>`).join('')}</div>`:''}
const DS={k:'sc',asc:false};
function drawDong(F){const top=[...F].filter(e=>e.rec).sort((a,b)=>b.recScore-a.recScore);
 $('#recs').innerHTML=top.map((e,i)=>{const m=e.rt||e.ts.find(t=>t.is_main)||e.ts[0];return `<div class="c" onclick="goTrend('${e.l.id}')"><span class="score">${e.recScore.toFixed(0)}</span><b>${i+1}. ${e.l.name}</b>${bars(e)}${e.l.region} ${e.l.umd} · ${sz(m)}<br>매매 ${eok(m.sale_med)} · 평당 ${ppS(m)} · 전세가율 ${pct(m.jeonse_ratio,false)}<br><span class="muted">준공 ${ageS(e.l)} · ${e.l.station??''} ${e.l.walk??''}m · ${e.l.shuttle??''}</span></div>`}).join('')||'<div class="muted">필터 결과 없음</div>';
 const G={};F.forEach(e=>{const k=e.l.region+' '+e.l.umd;(G[k]=G[k]||[]).push(e)});
 const rows=Object.entries(G).map(([k,es])=>{const mains=es.map(e=>e.ts.find(t=>t.is_main)||e.ts[0]);const pps=es.map(e=>e.pp).filter(x=>x);const best=[...es].sort((a,b)=>b.recScore-a.recScore)[0];
  const tops=es.map(e=>e.recScore).filter(x=>x!=null).sort((a,b)=>b-a).slice(0,3);
  return {dong:k,sc:tops.length?tops.reduce((a,b)=>a+b,0)/tops.length:null,n:es.length,pp:med(pps),lo:pps.length?Math.min(...pps):null,hi:pps.length?Math.max(...pps):null,ratio:med(mains.map(m=>m.jeonse_ratio)),yoy:med(mains.map(m=>m.sale_yoy)),sale:med(es.map(e=>(e.rt||e.ts.find(t=>t.is_main)||e.ts[0]).sale_med)),far:med(es.map(e=>e.l.far)),zs:zonesOf(es.map(e=>e.l)),...Object.fromEntries((D.anchors||[]).map((a,i)=>['a'+i,med(es.map(e=>e.l.ad?e.l.ad[i]:null))])),rsale:(best.rt||best.ts.find(t=>t.is_main)||best.ts[0]).sale_med,best}});rows.forEach(r=>r.rdn=r.zs.length);
 rows.sort(cmpBy(r=>DS.k==='rec'?r.best.recScore:r[DS.k],DS));
 $('#dtbl tbody').innerHTML=rows.map(r=>`<tr><td class="l"><a href="#" onclick="$('#q').value='${r.dong.split(' ').pop()}';render();return false">${r.dong}</a></td><td><b>${r.sc!=null?r.sc.toFixed(0):'–'}</b></td><td>${r.n}</td><td>${eok(r.sale)}</td><td><b>${r.pp?Math.round(r.pp).toLocaleString()+'만':'–'}</b></td>
  <td class="muted">${r.lo?Math.round(r.lo).toLocaleString()+' ~ '+Math.round(r.hi).toLocaleString():'–'}</td><td>${pct(r.ratio,false)}</td><td class="${cl(r.yoy)}">${pct(r.yoy)}</td>${(D.anchors||[]).map((a,i)=>`<td>${r['a'+i]!=null?r['a'+i].toFixed(1):'–'}</td>`).join('')}<td>${r.far?Math.round(r.far)+'%':'–'}</td><td class="l">${stageBar(r.zs)}</td>
  <td class="l">${r.best.rec?'<span class="rec">1군</span> ':''}<a href="#" onclick="goTrend('${r.best.l.id}');return false">${r.best.l.name}</a></td><td>${eok(r.rsale)}</td></tr>`).join('')}
(()=>{const th=$('#dtbl th.anc-th');if(th)th.outerHTML=(D.anchors||[]).map((a,i)=>`<th data-k="a${i}" style="color:${a.color}">${a.name.replace('삼성전자 ','')} km</th>`).join('')})();
sortable('#dtbl',DS,drawDong);
// ---------- 추이
const sel={};
function card(e){const l=e.l,ts=e.ts,cur=sel[l.id]&&ts.find(t=>t.area_type===sel[l.id])?sel[l.id]:(ts.find(t=>t.is_main)||ts[0]).area_type;const t=ts.find(x=>x.area_type===cur);
 return `<div class="card" id="c-${l.id}" data-k="${l.id}|${cur}"><h3>${l.name}${e.recScore!=null?` <span style="color:#b54708;font-size:13px">${e.recScore.toFixed(0)}점</span>`:''}<button class="mapbtn" onclick="goMap('${l.id}')" title="지도 탭에서 이 단지 위치로 이동">🗺 지도에서 보기</button></h3><div class="sub">${l.region} ${l.umd} ${l.jibun} · 준공 ${ageS(l)} · ${l.hh?l.hh.toLocaleString()+'세대':'세대수 ?'} · ${l.station??''} ${l.walk??''}m · ${l.shuttle??''}${l.names.includes('·')?' · 같은 지번: '+l.names:''}<br>용적률 <b>${farS(l)}</b> · 정비구역 ${selfB(l)}${stageBar(zonesOf([l]),90)}</div>
 <div class="tbtn">${ts.map(x=>`<button class="${x.area_type===cur?'on':''}" onclick="sel['${l.id}']=${x.area_type};redrawCard('${l.id}')">${sz(x)}</button>`).join('')}</div>
 <div class="nums"><span>매매 중위 <b>${eok(t.sale_med)}</b></span><span class="${cl(t.sale_yoy)}">전년비 ${pct(t.sale_yoy)}</span><span class="${cl(t.vs_peak)}">고점비 ${pct(t.vs_peak)}</span>
 <span>전세 중위 <b>${eok(t.jeonse_med)}</b></span><span>전세가율 <b>${pct(t.jeonse_ratio,false)}</b></span><span class="muted">최근 매매 ${t.last_sale_date??'–'} ${t.last_sale_price?eok(t.last_sale_price):''}</span>
 <span>하락기 낙폭 <b class="dd">${t.dd!=null?pct(t.dd):'–'}</b> <span class="muted">${t.dd!=null?`(고점 ${t.dd_pm} ${eok(t.dd_pv)} → 저점 ${t.dd_tm} ${eok(t.dd_tv)})`:''}</span></span></div>
 ${CH[l.id+'|'+cur]||'<div class="nochart">거래 없음</div>'}
 <div class="lg"><i style="background:var(--sale)"></i>매매(3개월 이동중위, 점=개별거래)<i style="background:var(--jeonse)"></i>전세<i style="background:#e4e7ec;height:8px"></i>2022.1~2023.6 하락기 · 단위 억 · 낙폭 = 3개월 이동중위 기준 2021~22 고점 → 2023년 말까지 저점</div></div>`}
let LAST=[];
function redrawCard(id){const e=LAST.find(x=>x.l.id===id);if(e)$('#c-'+CSS.escape(id)).outerHTML=card(e)}
function drawCards(F){const k=$('#cSort').value;const rp=e=>e.rt||e.ts.find(t=>t.is_main)||e.ts[0];
 const G={rs:e=>e.tierKey!=null?-e.tierKey:null,sale:e=>rp(e).sale_med,sale_a:e=>rp(e).sale_med,pp:e=>ppOf(rp(e)),pp_a:e=>ppOf(rp(e)),ratio:e=>rp(e).jeonse_ratio,dd:e=>rp(e).dd,dd_a:e=>rp(e).dd,yoy:e=>rp(e).sale_yoy,far_a:e=>e.l.far,rd:e=>zonesOf([e.l]).length,name:e=>e.l.name}[k];
 const asc=['sale_a','pp_a','dd_a','far_a','name'].includes(k);
 $('#cards').innerHTML=[...F].sort(cmpBy(G,{asc})).map(card).join('')}
$('#cSort').onchange=()=>drawCards(LAST);
// 차트 마우스 오버: 그 달의 중위 매매·전세·전세가율·거래 수
const TIP=document.createElement('div');TIP.className='tip';TIP.style.display='none';document.body.appendChild(TIP);
document.addEventListener('mousemove',ev=>{const sv=ev.target.closest&&ev.target.closest('#cards svg.chart');const card=sv&&sv.closest('.card');
 if(!sv||!card){TIP.style.display='none';document.querySelectorAll('#cards .hov').forEach(h=>h.style.display='none');return}
 const M=CHM[card.dataset.k];if(!M){TIP.style.display='none';return}
 const b=sv.getBoundingClientRect(),x=(ev.clientX-b.left)*M.w/b.width;const n=M.m.length;let i=Math.round((x-M.x0)/(M.x1-M.x0)*(n-1));i=Math.max(0,Math.min(n-1,i));
 const hx=M.x0+(M.x1-M.x0)*i/(n-1);const h=sv.querySelector('.hov');h.setAttribute('x1',hx);h.setAttribute('x2',hx);h.style.display='';
 const r=M.s[i]&&M.j[i]?M.j[i]/M.s[i]:(M.s3[i]&&M.j3[i]?M.j3[i]/M.s3[i]:null);
 TIP.innerHTML=`<b>${M.m[i]}</b><br>매매 중위 <b>${eok(M.s[i])}</b> <span class="muted">(${M.sn[i]}건 · 3개월 ${eok(M.s3[i])})</span><br>전세 중위 <b>${eok(M.j[i])}</b> <span class="muted">(${M.jn[i]}건 · 3개월 ${eok(M.j3[i])})</span><br>전세가율 <b>${pct(r,false)}</b>${M.s[i]&&M.j[i]?'':' <span class="muted">(3개월 기준)</span>'}`;
 TIP.style.display='';const tw=TIP.offsetWidth,thh=TIP.offsetHeight;let tx=ev.clientX+14,ty=ev.clientY+12;if(tx+tw>innerWidth-8)tx=ev.clientX-tw-14;if(ty+thh>innerHeight-8)ty=ev.clientY-thh-12;TIP.style.left=Math.max(4,tx)+'px';TIP.style.top=Math.max(4,ty)+'px'});
function goMap(id){const e=LAST.find(x=>x.l.id===id);if(!e||e.l.lat==null)return;tab('map');setTimeout(()=>{ML&&ML.focus&&ML.focus(id,e.l);window.scrollTo({top:0,behavior:'smooth'})},120)}
function goTrend(id){tab('trend');setTimeout(()=>{const c=document.getElementById('c-'+id);if(c){c.scrollIntoView({behavior:'smooth',block:'center'});c.style.outline='2px solid var(--acc)';setTimeout(()=>c.style.outline='',1500)}},50)}
// ---------- 신규
const NS={k:'seen',asc:false};
function drawNew(F){const by=Object.fromEntries(F.map(e=>[e.l.id,e]));const r=D.new.filter(x=>by[x.id]).map(x=>({...x,sc:by[x.id].recScore,amtv:parseFloat(x.amt)}));
 r.sort(cmpBy(x=>NS.k==='amt'?x.amtv:x[NS.k],NS));
 $('#newb').innerHTML=r.map(x=>`<tr><td class="l muted">${x.seen}</td><td class="l">${x.name}</td><td><b>${x.sc!=null?x.sc.toFixed(0):'–'}</b></td><td class="l"><span class="tag ${x.kind.startsWith('매매')?'':'j'}">${x.kind}</span></td><td class="l">${x.date}</td><td>${x.area}</td><td>${x.floor}</td><td>${x.amt}</td></tr>`).join('')
  ||`<tr><td class="l muted" colspan="8">최근 ${D.newDays}일 동안 새로 신고된 거래가 없습니다. (첫 실행 직후에는 비어 있고, 매일 갱신부터 쌓입니다)</td></tr>`}
// ---------- 공통: 표 정렬 (열 제목 클릭 → ▼/▲ 전환, 숫자 열은 처음 내림차순)
const TEXT_KEYS=new Set(['name','region','last','dong','seen','date','kind']);
function sortable(sel,st,draw){$$(sel+' th[data-k]').forEach(th=>th.onclick=()=>{const k=th.dataset.k;st.asc=st.k===k?!st.asc:TEXT_KEYS.has(k);st.k=k;mark(sel,st);draw(LAST)});mark(sel,st)}
function mark(sel,st){$$(sel+' th[data-k]').forEach(th=>{th.classList.toggle('asc',th.dataset.k===st.k&&st.asc);th.classList.toggle('desc',th.dataset.k===st.k&&!st.asc)})}
function cmpBy(get,st){return (a,b)=>{let x=get(a),y=get(b);if(x==null&&y==null)return 0;if(x==null)return 1;if(y==null)return -1;const c=typeof x==='string'?x.localeCompare(y,'ko'):x-y;return st.asc?c:-c}}
function tab(t){const fh=t==='tiers';$('#filters').style.display=fh?'none':'';const ft=$('#ftog');if(ft)ft.style.display=fh?'none':'';const fs=$('#fsum');if(fs)fs.style.display=fh?'none':'';$$('nav button').forEach(b=>b.classList.toggle('on',b.dataset.t===t));$$('.tab').forEach(x=>x.classList.toggle('on',x.id==='t-'+t));if(t==='map'){initMap();setTimeout(()=>{ML&&ML.resize();if(ML&&!ML._shown){ML._shown=1;ML.fit&&ML.fit()}drawMap(LAST)},30)}}
$$('nav button').forEach(b=>b.onclick=()=>tab(b.dataset.t));
function fsum(){const on=$$('#filters input[type=number],#filters input#q,#filters select').filter(i=>i.value).length+($$('#tChips input:not(:checked)').length?1:0);$('#fsum').textContent=`${LAST.length}단지 · 적용 중인 필터 ${on}개`}
(()=>{let hide;try{hide=localStorage.getItem('fHide')}catch(e){}if(hide==null)hide=innerWidth<760?'1':'0';const set=h=>{$('#filters').classList.toggle('hide',h);$('#ftog').textContent=h?'필터 펼치기 ▼':'필터 접기 ▲';try{localStorage.setItem('fHide',h?'1':'0')}catch(e){};setTimeout(()=>ML&&ML.resize(),50)};
 set(hide==='1');$('#ftog').onclick=()=>set(!$('#filters').classList.contains('hide'))})();
function render(){LAST=filt();recommend(LAST);$('#nLots').textContent=LAST.length;$('#nTypes').textContent=LAST.reduce((s,e)=>s+e.ts.length,0);drawMap(LAST);drawTable(LAST);drawCards(LAST);drawNew(LAST);fsum()}
$$('#filters input,#filters select').forEach(i=>i.addEventListener('input',render));
$('#colorBy').onchange=e=>{colorBy=e.target.value;legend();drawMap(LAST)};
$('#reset').onclick=()=>{$$('#filters input[type=number],#q').forEach(i=>i.value='');$('#reg').value='';$('#rdF').value='';$('#nInMin').value='';$$('#tChips input').forEach(i=>i.checked=true);render()};
$('#ringName').innerHTML=(D.anchors||[]).map(a=>`<b style="color:${a.color}">${a.name} ${a.rings.join('/')}km</b>`).join(' · ');
sortable('#ntbl',NS,drawNew);
// 공통 정렬: data-k 정렬이 없는 모든 표의 머리글 클릭 -> 오름/내림차순 (숫자·억·%·m 인식, 빈칸은 항상 아래)
function cellVal(td){if(!td)return null;const t=(td.dataset.v??td.textContent).trim();if(!t||t==='-'||t==='–'||t==='—')return null;
 const e=t.match(/^(-?[\d.,]+)\s*억(?:\s*([\d,]+))?/);if(e)return parseFloat(e[1].replace(/,/g,''))*1e4+(e[2]?parseFloat(e[2].replace(/,/g,'')):0);
 const m=t.match(/^[▲▼+]?\s*(-?[\d,]*\.?\d+)\s*(%|m|㎡|km|곳|세대|년|건|분|점|만)?(\s|$|\/|\()/);if(m)return parseFloat(m[1].replace(/,/g,''));return t}
const GSORT={};
function gsortApply(tb){const st=GSORT[tb.id||'_'];if(!st)return;const body=tb.tBodies[0];if(!body)return;
 const rows=[...body.rows].filter(r=>r.cells.length>1);rows.sort((a,b)=>{const x=cellVal(a.cells[st.i]),y=cellVal(b.cells[st.i]);
  if(x==null&&y==null)return 0;if(x==null)return 1;if(y==null)return -1;const c=(typeof x==='number'&&typeof y==='number')?x-y:String(x).localeCompare(String(y),'ko',{numeric:true});return st.asc?c:-c});
 rows.forEach(r=>body.appendChild(r));[...tb.tHead.rows[0].cells].forEach((th,k)=>{if(th.dataset.k)return;th.classList.toggle('asc',k===st.i&&st.asc);th.classList.toggle('desc',k===st.i&&!st.asc)})}
document.addEventListener('click',ev=>{const th=ev.target.closest('thead th');if(!th||th.dataset.k)return;const tb=th.closest('table');if(!tb||!tb.tBodies[0])return;
 const i=[...th.parentNode.cells].indexOf(th),key=tb.id||'_',st=GSORT[key];GSORT[key]={i,asc:st&&st.i===i?!st.asc:false};gsortApply(tb)});

const TIER_ORDER=['1군','2군','3군','등급외(환금성)','재개발','제외(세대수)','이력'];let TSEL='1군';
const TORD={'1군':1,'2군':2,'3군':3};
const GN=['g_liq','g_school','g_station','g_hh','g_shuttle','g_dsr','g_core'],GL=['환금성','학교','역·버스','세대','셔틀','회사','핵심지'];
function ymAgo(ym){if(!ym)return null;const s=String(ym).replace('-','');const n=new Date();return (n.getFullYear()-+s.slice(0,4))*12+(n.getMonth()+1-+s.slice(4,6))}
function bunOf(r,t){if(!r.bunyang||!t)return null;let B;try{B=JSON.parse(r.bunyang)}catch(e){return null}const b=B.filter(x=>Math.abs(x.area_m2-t.area_type)<=1.5).sort((a,c)=>Math.abs(a.area_m2-t.area_type)-Math.abs(c.area_m2-t.area_type))[0];return b||null}
function liqTip(r){const p=v=>v==null?'–':'상위 '+Math.max(1,Math.round((1-v)*100))+'%';return `같은 시군구 안 순위 · ${r.liq_track==='신축'?'입주 13~36개월':'하락기(22.1~23.6)'} ${p(r.liq_a)} · 최근 12개월 ${p(r.liq_b)} → 좋은 쪽 적용`}
const RZ_=(D.redev||{}).zones||{};const LOCB={'장소검색':'','동 중심':' <span class="muted" title="구역 좌표가 없어 법정동 중심으로 근사">(위치 근사)</span>'};
function gb(v){return v==null||v===''?'<span class="g gx">-</span>':`<span class="g g${v-1}">${v}</span>`}
function mainT(l){return l?(l.types||[]).find(t=>t.is_main)||(l.types||[])[0]:null}
// 지역(시군구) 대표 평형 평당가 중위 -> 지역 대비
const REGPP=(()=>{const g={};(D.lots||[]).forEach(l=>{const t=mainT(l),p=ppOf(t);if(p)(g[l.region]=g[l.region]||[]).push(p)});const o={};for(const k in g)o[k]=med(g[k]);return o})();
function supplyPy(t,l){return t&&t.supply_m2?t.supply_m2/3.3058:null}
function tRow(r){const l=LOTS[r.lot_id],t=mainT(l),pp=ppOf(t),rm=l?REGPP[l.region]:null;const rd=(l&&l.rd)||{};const sz_=rd.self!=null?RZ_[rd.self]:null;
 const nearN=(rd.near||[]).filter(n=>(RZ_[n.i]||{}).prog>=0.45).length;const sp=supplyPy(t,l);
 return {r,l,t,price:t?t.sale_med:null,pp,ppS:sp&&t.sale_med?t.sale_med/sp:null,vs:pp&&rm?pp/rm-1:null,ratio:t?t.jeonse_ratio:null,yoy:t?t.sale_yoy:null,
  dd:l&&l.c&&l.c.max_drawdown_pct!=null?l.c.max_drawdown_pct/100:null,rdSelf:sz_,nearN}}
let POPD={};
const COLHELP=`<b>열 설명</b> <span class="muted">(등급 1 최상 ~ 4 최하)</span><br>
<b>합계</b> 7개 등급의 합. 7이 최상, 28이 최하<br>
<b>환금성</b> 같은 시군구 단지끼리 회전율(거래÷세대수) 순위. 하락기(22.1~23.6)·최근 12개월 중 좋은 쪽 · 상위 15% 1 · 30% 2 · 50% 3 · 하위 절반은 <b>등급외</b> 탭. 신축(2022년 이후 준공)은 입주 첫 12개월(입주장)을 빼고 13~36개월 거래로 신축끼리 비교, 입주 18개월 미만은 관찰(제외). 셀에 마우스를 올리면 순위<br>
<b>학교</b> 큰길 안 건너고 300m 이내 1 · 길 하나 건넘 2 · 600m 이내 3 · 그 밖 4<br>
<b>역·버스</b> 역 도보 800m 1 · 1,200m 2 · 1,600m 3 · 그 밖 4. 강남·시청 직행 광역/M버스 정류장은 정류장 도보 등급+1과 비교해 좋은 쪽<br>
<b>세대</b> 800+ 1 · 700+ 2 · 500+ 3 (500 미만·미확인은 제외 탭)<br>
<b>셔틀</b> 단지 800m 안 삼성(화성·DSR행) 셔틀 운행 많음 1 · 보통 2 · 적음 3 · 없음 4<br>
<b>회사</b> DSR 직선 10/20/30km 이내 1/2/3 · 그 밖 4 &nbsp; <b>핵심지</b> 시청·강남·판교 중 가장 가까운 곳, 기준 동일<br>
<b>평형</b> 전용면적(㎡), 같은 단지라도 평형마다 한 행 · <b>매매 중위</b> 그 평형 최근 3개월 실거래 중위 (2건 미만이면 6개월)<br><b>최근 거래일 / 최근 거래가</b> 그 평형의 가장 최근 매매 계약일과 금액<br>
<b>분양 ±%</b> 매매 중위 옆 작은 글씨 = 청약홈 분양가(그 주택형 최고 공급금액) 대비 현재 시세 (2016년 이후 준공, 단지명·시군구로 매칭)<br>
<b>평당가(전용)</b> 매매 중위 ÷ 전용평. 공급면적 기준보다 25~30% 높게 나옴<br>
<b>지역 대비</b> 같은 시군구 대표 평형 평당가 중위 대비. 음수(파랑) = 더 쌈<br>
<b>전세가율</b> 최근 6개월 전세 중위 ÷ 매매 중위 · <span class="main-t">입주장</span> = 입주 24개월 이내라 전세가 눌려 있을 수 있음 &nbsp; <b>전년비</b> 1년 전 대비 매매 중위 변화<br>
<b>하락기 낙폭</b> 2021~23년 고점 대비 최대 하락률 (작을수록 방어력)<br>
<b>재개발</b> 단지가 정비구역 안이면 단계, 아니면 반경 안 조합설립 이후 구역 수 · (위치 근사) = 구역 좌표를 법정동 중심으로 대신함<br>
<b>역</b> 역 이름·도보 거리, 괄호 = 단지 안 동별 거리 범위(등급은 중간 동) &nbsp; <b>광역버스</b> 정류장 거리·도착지, 누르면 노선<br>
<b>초등학교</b> ✓ 큰길 안 건넘 · ⚠건넘 누르면 도로 이름 &nbsp; <b>약점</b> 3등급 이하 항목<br>
<span class="muted">머리글 클릭 = 정렬 · 아래 칸 숫자 = 그 값 이하 · 같은 단지 다른 평형은 별도 행 · 같은 등급 합이면 세대 많은 단지가 위</span>`;

function pop(ev,id){ev.stopPropagation();const p=$('#pop');p.innerHTML=POPD[id]||'';p.style.display='block';const x=Math.min(ev.pageX+8,innerWidth+scrollX-p.offsetWidth-12);p.style.left=x+'px';p.style.top=(ev.pageY+10)+'px'}
document.addEventListener('click',e=>{if(!e.target.closest('#pop'))$('#pop').style.display='none'});
// 열 필터: "~8억", "6~9억", "60%~", ">=700", "<1.5", 텍스트(포함). data-unit="억" 열은 단위 없는 숫자를 억으로 해석
function parseQ(q,unit,dir){q=q.trim();if(!q)return null;const num=s=>{s=s.trim();if(!s)return null;let m=s.match(/^(-?[\d.,]+)\s*(억)?/);if(!m)return NaN;let v=parseFloat(m[1].replace(/,/g,''));if(m[2]||unit==='억')v*=1e4;return v};
 let m=q.match(/^(>=|<=|>|<)\s*(.+)$/);if(m){const v=num(m[2]);if(isNaN(v))return {t:q};return {op:m[1],v}}
 m=q.match(/^([^~]*)~([^~]*)$/);if(m){const a=num(m[1]),b=num(m[2]);if((a!=null&&isNaN(a))||(b!=null&&isNaN(b)))return {t:q};return {lo:a,hi:b}}
 const v=num(q);if(v!=null&&!isNaN(v)&&/^[\d.,\s억%m-]+$/.test(q))return dir==='min'?{lo:v}:dir==='eq'?{lo:v,hi:v}:{hi:v};return {t:q.toLowerCase()}}
function passQ(td,f){if(!f)return true;if(f.t!=null)return (td?td.textContent:'').toLowerCase().includes(f.t);const v=cellVal(td);if(typeof v!=='number')return false;
 if(f.op)return f.op==='>='?v>=f.v:f.op==='<='?v<=f.v:f.op==='>'?v>f.v:v<f.v;return (f.lo==null||v>=f.lo)&&(f.hi==null||v<=f.hi)}
const FQ={};
function applyFilters(tb){const fr=tb.tHead.querySelector('tr.frow');if(!fr)return;const fs=[...fr.cells].map((c,i)=>{const inp=c.querySelector('input');const h=tb.tHead.rows[0].cells[i];return inp?parseQ(inp.value,h.dataset.unit,h.dataset.dir||(tb.id==='dsum'?'eq':'max')):null});
 let n=0;[...tb.tBodies[0].rows].forEach(r=>{if(r.cells.length<2)return;const ok=fs.every((f,i)=>passQ(r.cells[i],f));r.style.display=ok?'':'none';if(ok)n++});const c=$('#'+tb.id+'N');if(c)c.textContent=n}
function filterRow(tb,key){const hs=[...tb.tHead.rows[0].cells];const old=FQ[key]||{};
 tb.tHead.insertAdjacentHTML('beforeend','<tr class="frow">'+hs.map((h,i)=>`<td>${h.dataset.nf?'':`<input data-i="${i}" title="${key==='d'?'':h.dataset.dir==='min'?'숫자 = 이 값 이상':'숫자 = 이 값 이하'} (텍스트는 포함 검색)" placeholder="${h.dataset.ph||''}" value="${(old[i]||'').replace(/"/g,'&quot;')}">`}</td>`).join('')+'</tr>');
 tb.tHead.querySelectorAll('tr.frow input').forEach(inp=>inp.oninput=()=>{(FQ[key]=FQ[key]||{})[inp.dataset.i]=inp.value;applyFilters(tb)});applyFilters(tb)}
function th(lbl,o={}){return `<th${o.l?' class="l"':''}${o.dir?` data-dir="${o.dir}"`:''}${o.unit?` data-unit="${o.unit}"`:''}${o.ph?` data-ph="${o.ph}"`:''}${o.nf?' data-nf="1"':''}${o.title?` title="${o.title}"`:''}>${lbl}</th>`}
function drawTiers(){const T=D.tiers||[];const H=D.hist||[];const cnt={};T.forEach(r=>cnt[r.tier]=(cnt[r.tier]||0)+1);cnt['재개발']=(D.rv||[]).length;cnt['이력']=H.length;
 $('#tierChips').innerHTML=TIER_ORDER.map(k=>`<button class="tchip ${k===TSEL?'on':''}" data-k="${k}">${k} ${cnt[k]||0}</button>`).join('')+` <button class="tchip" onclick="pop(event,'help')">ⓘ 열 설명</button> <span class="muted" style="font-size:12px">표시 <b id="ttblN"></b>행(평형)</span>`;
 $$('#tierChips .tchip[data-k]').forEach(b=>b.onclick=()=>{TSEL=b.dataset.k;delete GSORT.ttbl;drawTiers()});
 const c=D.tcfg||{};const sm=(c.station_m||[800,1200,1600]);const th_=$('#ttbl thead'),tb=$('#ttbl tbody');POPD={help:COLHELP};
 $('#tierNote').innerHTML=`등급 1(최상)~4(최하) · 합계 = 7개 등급의 합(7이 최상, 낮을수록 좋음) · 환금성: 같은 시군구 회전율 순위 상위 15/30/50% = 1/2/3, 하위 절반은 등급외 · 1군: 모든 항목 ${c.tier1_max_grade??2} 이하 · 2군: 4 없음, 3이 ${c.tier2_max_threes??2}개 이하 · 역: 도보 ${sm.join('/')}m = 1/2/3, 강남·시청 직행 광역버스 정류장은 그 도보 등급+1 · 학교: 큰길 안 건너고 ${(c.school_m||[300])[0]}m 이내 = 1, 길 하나 건넘 = 2 · 머리글 아래 칸에 숫자를 넣으면 그 값 <b>이하</b>로 걸러요 (매매 9 = 9억 이하, 평형 60 = 60㎡ 이하, 세대수 800 = 800세대 이하). 글자는 포함 검색 · 같은 단지의 다른 평형은 별도 행`;
 if(TSEL==='이력'){th_.innerHTML='<tr>'+th('단지',{l:1})+th('지역',{l:1})+th('현재',{l:1})+th('상태',{l:1})+th('최고',{l:1})+th('처음 발견',{l:1})+th('마지막 확인',{l:1})+th('등급 변화',{l:1})+'</tr>';
  tb.innerHTML=[...H].sort((a,b)=>(a.status>b.status?1:-1)||(a.tier>b.tier?1:-1)).map(h=>`<tr><td class="l">${h.name}</td><td class="l">${(h.sgg_name||'').replace('경기도 ','')} ${h.umd}</td><td class="l">${h.tier}</td><td class="l" style="color:${h.status==='충족'?'#16a34a':'#dc2626'}">${h.status}</td><td class="l">${h.best_tier}</td><td class="l">${h.first_seen}</td><td class="l">${h.last_seen}</td><td class="l muted">${h.tier_log}</td></tr>`).join('');
  filterRow($('#ttbl'),'hist');gsortApply($('#ttbl'));$('#dongBox').style.display='none';return}
 if(TSEL==='재개발'){const R=[...(D.rv||[])].sort((a,b)=>(b.ratio_med??-9)-(a.ratio_med??-9)||(b.be_med??-9)-(a.be_med??-9));const ap=z=>z.mode==='건축물대장 근사';const pc=v=>v==null?'-':(v*100).toFixed(0)+'%';
  th_.innerHTML='<tr>'+th('구역',{l:1})+th('구분',{l:1})+th('단계',{l:1})+th('잔여(년)')+th('표본',{title:'실거래 = 구역 안 빌라 매매 건수 · 근사 = 건축물대장 다세대·연립 건물 수'})+th('매수가 중위',{unit:'억',ph:'5'})+th('손익분기 매수가',{unit:'억',ph:'5',title:'이 값보다 싸게 사야 남음 (기준 시나리오). 아래 작은 글씨 = 보수~낙관'})+th('대지지분')+th('종전자산 추정',{unit:'억'})+th('신축84 시세',{unit:'억'})+th('분담금 추정',{unit:'억'})+th('업사이드 기준')+th('보수 / 낙관',{nf:1})+th('연환산')+th('대지 실거래 단가',{title:'같은 법정동 대지(지목 대) 매매 실거래 ㎡당 중위, 최근 24개월'})+th('주의',{l:1})+'</tr>';
  tb.innerHTML=R.map(z=>`<tr><td class="l"><b>${z.zone}</b><br><span class="muted">${z.sigungu||''}${z.near_km!=null?' · 관심단지 '+z.near_km+'km':''}</span></td><td class="l">${z.src}</td><td class="l">${z.stage||'?'}</td><td>${z.years??''}</td><td>${z.n||0}<br><span class="muted" style="font-size:11px">${ap(z)?'건물·근사':'거래'}</span></td><td>${ap(z)?'<span class="muted">–</span>':eok(z.price_med)}</td><td><b>${eok(z.be_med)}</b><br><span class="muted" style="font-size:11px">${z.be_lo!=null?eok(z.be_lo)+'~'+eok(z.be_hi):''}</span></td><td>${z.land_ar_med?z.land_ar_med.toFixed(0)+'㎡':''}</td><td>${eok(z.jongjeon_med)}</td><td>${eok(z.new84)}</td><td>${eok(z.burden_med)}</td><td><b>${pc(z.ratio_med)}</b></td><td class="muted">${pc(z.ratio_lo)} / ${pc(z.ratio_hi)}</td><td>${pc(z.annual_med)}</td><td>${z.land_won_m2_med?Math.round(z.land_won_m2_med/1e4).toLocaleString()+'만/㎡':'–'}</td><td class="l muted">${z.cash_risk>0?'⚠ 기준일 이후 거래 '+z.cash_risk+'건(현금청산 위험) ':''}${ap(z)?'대지지분·전용은 건축물대장 근사(세대 평균) ':''}${z.base_date?'':'권리산정기준일 확인 필요'}</td></tr>`).join('')||'<tr><td class="l muted" colspan="16">아직 계산 전 (연립다세대 실거래 API 승인 반영 후 일일 실행에서 자동 계산)</td></tr>';
  $('#tierNote').innerHTML='종전자산 = 대지지분 × 같은 동 대지 실거래 단가 × k(0.75/0.85/0.95) + 건물 잔존가치 · 조합원가 = 인근 신축84 시세 × (0.85/0.80/0.75) · 업사이드 = 신축 시세 − (매수가 + 분담금 + 취득세 + 금리×잔여기간) · 손익분기 매수가 = (신축 시세 − 분담금) ÷ (1 + 취득세율 + 금리×잔여기간) · 보수/기준/낙관. <b>건물·근사</b> = 빌라 실거래 API를 못 받아 건축물대장(다세대·연립 건물의 대지면적÷세대수)으로 대지지분을 추정, 매수가가 없어 업사이드 % 대신 손익분기 매수가만 표시 (API가 열리면 자동으로 실거래 방식). 구역 경계 대신 중심 반경 300m 근사 · 공시지가(브이월드)는 자동 수집 서버(해외)에서 막혀 토지 실거래로 대체';
  filterRow($('#ttbl'),'rv');gsortApply($('#ttbl'));$('#dongBox').style.display='none';return}
 th_.innerHTML='<tr>'+th('순위')+th('단지',{l:1,ph:'이름'})+th('지역',{l:1,ph:'수지'})+th('합계',{ph:'10',title:'7개 등급의 합. 7이 최상'})+GL.map(g=>th(g,{ph:'2'})).join('')
  +th('매매 중위',{unit:'억',ph:'9',title:'그 평형 최근 3개월 실거래 중위'})+th('평형',{ph:'85',title:'전용㎡. 같은 단지라도 평형마다 한 행'})+th('최근 거래일',{l:1,title:'그 평형의 가장 최근 매매 계약일'})+th('최근 거래가',{unit:'억',ph:'9'})+th('평당가<br>(전용, 만원)',{ph:'4000',title:'매매 중위 ÷ 전용평(전용㎡÷3.3058). 흔히 말하는 공급면적 기준 평당가보다 25~30% 높게 나옴'})
  +th('지역 대비',{ph:'0',title:'같은 시군구 대표 평형 평당가(전용) 중위 대비. 음수 = 더 쌈'})+th('전세가율',{ph:'70'})+th('전년비')+th('하락기 낙폭',{title:'2021~22 고점 이후 최대 하락률'})
  +th('재개발',{l:1,title:'본 단지가 정비구역 안이면 단계, 아니면 반경 안 조합설립 이후 구역 수'})+th('세대수',{ph:'800',title:'많을수록 좋음 · 같은 등급 합이면 세대 많은 단지가 위'})+th('연식',{ph:'20'})+th('역',{l:1})+th('광역버스',{l:1})+th('초등학교',{l:1})+th('약점',{l:1})+'</tr>';
 const rows=[];T.filter(r=>r.tier===TSEL).forEach(r=>{const x=tRow(r);const ts=(x.l&&x.l.types||[]).filter(t=>t.sale_med!=null||t.last_sale_price!=null);if(!ts.length){rows.push(x);return}
  ts.forEach(t=>{const pp=ppOf(t),rm=REGPP[x.l.region];rows.push({...x,t,price:t.sale_med,pp,vs:pp&&rm?pp/rm-1:null,ratio:t.jeonse_ratio,yoy:t.sale_yoy})})});
 tb.innerHTML=rows.map(x=>{const r=x.r,l=x.l,t=x.t,id=r.lot_id;const we=r.walk_eff??r.walk_m;const rng=(a,b)=>a!=null&&b!=null&&r.geo_n_dong>1?` <span class="muted" title="단지 안 ${r.geo_n_dong}개 동의 직선거리 범위. 등급은 중간 동 기준">(${Math.round(a)}~${Math.round(b)})</span>`:'';
  let bus='';if(r.bus_stop){POPD['b'+id]=`<b>🚌 ${r.bus_stop}</b> · 단지에서 ${r.bus_stop_m}m<br>노선: ${r.bus_routes}<br>도착: ${r.bus_targets}<br><span class="muted">역 등급 = 정류장 도보 등급 + 1</span>`;bus=`<a href="#" onclick="pop(event,'b${id}');return false">🚌 ${Math.round(r.bus_stop_m)}m · ${String(r.bus_targets||'').replace('강남역','강남').replace('시청역','시청')}</a>`}
  let sch='';if(r.school_name){const cross=r.school_roads>0;if(cross)POPD['s'+id]=`<b>${r.school_name}</b> ${Math.round(r.school_m)}m<br>건너는 큰길: ${r.school_road_names}<br><span class="muted">OpenStreetMap 4차로급 도로 기준, 단지 대표점→학교 직선</span>`;
   sch=`${r.school_name.replace('초등학교','초')} ${Math.round(r.school_eff??r.school_m)}m${rng(r.geo_sc_min,r.geo_sc_max)}${cross?` <a href="#" onclick="pop(event,'s${id}');return false">⚠건넘</a>`:r.school_roads===0?' <span class="muted">✓</span>':''}`}
  let rdc='';if(x.rdSelf){rdc=`<b>본 단지</b> ${x.rdSelf.group||x.rdSelf.stage||''}${LOCB[x.rdSelf.loc_src]||''}`}else if(x.nearN){rdc=`<span class="muted">근처 ${x.nearN}곳</span>`}
  const st=r.station_name?`${r.station_name.replace(/ \S+선$/,'')} ${we?Math.round(we)+'m':''}${rng(r.geo_st_min,r.geo_st_max)}`:'';
  return `<tr ${l?`onclick="if(!event.target.closest('a'))goTrend('${id}')" style="cursor:pointer"`:''}><td>${r.tier_rank}</td><td class="l"><b>${r.name}</b>${r.liq_track==='신축'?' <span class="main-t" title="2022년 이후 준공: 입주 후 거래로 평가">신축</span>':''}</td><td class="l">${(r.sgg_name||'').replace('경기도 ','')} ${r.umd}</td><td><b>${r.l1??''}</b></td>${GN.map(g=>`<td${g==='g_liq'?` title="${liqTip(r)}"`:''}>${gb(r[g])}</td>`).join('')}
  <td>${eok(x.price)}${(b=>b&&x.price?` <span class="${x.price>=b.top_amount?'up':'dn'}" title="청약홈 분양가(최고) ${eok(b.top_amount)} · 공고 ${b.pblanc_de}" style="font-size:11px">분양 ${x.price>=b.top_amount?'+':''}${((x.price/b.top_amount-1)*100).toFixed(0)}%</span>`:'')(bunOf(r,t))}</td><td>${t?Math.round(t.area_type)+(t.is_main?'<span class="main-t">대표</span>':''):''}</td><td class="l muted">${t&&t.last_sale_date||''}</td><td>${t&&t.last_sale_price?eok(t.last_sale_price):'–'}</td><td>${x.pp?Math.round(x.pp).toLocaleString()+'만':'–'}</td>
  <td class="${x.vs==null?'':x.vs<0?'dn':'up'}">${x.vs==null?'–':(x.vs*100).toFixed(0)+'%'}</td><td><b>${x.ratio==null?'–':(x.ratio*100).toFixed(0)+'%'}</b>${(a=>r.liq_track==='신축'&&a!=null&&a<=24?' <span class="main-t" title="입주 24개월 이내: 입주장 전세 물량으로 전세가가 낮게 나올 수 있음">입주장</span>':'')(ymAgo(r.first_ym))}</td><td class="${cl(x.yoy)}">${pct(x.yoy)}</td><td class="muted">${x.dd==null?'–':(x.dd*100).toFixed(0)+'%'}</td>
  <td class="l">${rdc}</td><td>${r.hh?Math.round(r.hh):''}</td><td>${l&&l.age!=null?l.age+'년':''}</td><td class="l">${st}</td><td class="l">${bus}</td><td class="l">${sch}</td><td class="l muted">${r.weak||''}</td></tr>`}).join('')||'<tr><td class="l muted" colspan="28">해당 단지 없음</td></tr>';
 filterRow($('#ttbl'),'t');gsortApply($('#ttbl'));drawDongSum(T.map(tRow))}
function drawDongSum(X){$('#dongBox').style.display='';const G={};X.forEach(x=>{if(!TORD[x.r.tier])return;const k=(x.r.sgg_name||'').replace('경기도 ','')+' '+x.r.umd;(G[k]=G[k]||[]).push(x)});
 const rows=Object.entries(G).map(([k,xs])=>{const pps=xs.map(x=>x.pp).filter(v=>v);const c=n=>xs.filter(x=>x.r.tier===n).length;
  return `<tr style="cursor:pointer" onclick="dongPick('${xs[0].r.umd}')"><td class="l">${k}</td><td>${c('1군')||''}</td><td>${c('2군')||''}</td><td>${c('3군')||''}</td><td>${eok(med(xs.map(x=>x.price).filter(v=>v)))}</td><td>${pps.length?Math.round(Math.min(...pps)).toLocaleString()+'~'+Math.round(Math.max(...pps)).toLocaleString():'–'}</td><td>${(v=>v==null?'–':(v*100).toFixed(0)+'%')(med(xs.map(x=>x.ratio).filter(v=>v!=null)))}</td><td class="${cl(med(xs.map(x=>x.yoy).filter(v=>v!=null)))}">${pct(med(xs.map(x=>x.yoy).filter(v=>v!=null)))}</td></tr>`});
 const tb=$('#dsum');tb.innerHTML='<thead><tr>'+th('동네',{l:1,ph:'영통'})+th('1군')+th('2군')+th('3군')+th('매매 중위',{unit:'억'})+th('평당가 범위(전용, 만원)',{nf:1})+th('전세가율 중위')+th('전년비 중위')+'</tr></thead><tbody>'+rows.join('')+'</tbody>';
 if(!GSORT.dsum)GSORT.dsum={i:1,asc:false};filterRow(tb,'d');gsortApply(tb)}
function dongPick(umd){const inp=$('#ttbl thead tr.frow input[data-i="2"]');if(inp){inp.value=umd;inp.dispatchEvent(new Event('input'))}scrollTo({top:$('#ttbl').getBoundingClientRect().top+scrollY-80,behavior:'smooth'})}
drawTiers();tab('tiers');$('#minitabs').innerHTML=$$('nav button').map(b=>`<button data-t="${b.dataset.t}" onclick="tab('${b.dataset.t}');window.scrollTo(0,0)">${b.textContent}</button>`).join('');
addEventListener('scroll',()=>{$('#totop').style.display=scrollY>600?'flex':'none';const on=($('nav button.on')||{}).dataset;$$('#minitabs button').forEach(b=>b.classList.toggle('on',on&&b.dataset.t===on.t))},{passive:true});
legend();$('#rlg').innerHTML='정비구역 단계: '+RORD.map(k=>`<i style="background:${RCOL[k]}"></i>${k}`).join('')+` · 단지 반경 ${(D.redev||{}).nearKm}km 안 구역(본 단지 포함, 위치 못 찾은 구역 제외)<br><b>정비구역 자료 기준</b>: ${((D.redev||{}).status||{}).at||'?'} 수집 · 원자료(지자체 도시정비사업 통합자료)는 갱신이 느려 실제 인허가 단계보다 늦을 수 있음 · 구역 위치는 구역명 장소검색 결과(경계 아님), <span class="muted">(위치 근사)</span> = 법정동 중심으로 배치한 구역으로 '본 단지 재건축' 판정에서 제외`;
const start=()=>{initMap();render();if(!ML)$('#map').innerHTML='<div class="nochart">지도 라이브러리를 불러오지 못했습니다 (인터넷 연결 필요)</div>'};
if(D.kakaoKey&&window.kakao&&kakao.maps&&kakao.maps.load)kakao.maps.load(start);else start();
</script></body></html>"""
