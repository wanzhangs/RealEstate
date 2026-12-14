"""명령행 진입점: python -m aptscreen <doctor|regions|sync|screen|watch|track>"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import pipeline as P
from . import report as RP
from . import tracker as TR
from .kakao import Kakao
from .kapt import Kapt
from .molit import Molit
from .reb import Reb
from .util import KV, QuotaExceeded, current_ym, load_config, load_env, ym_range


def load_api_txt() -> None:
    """.env 가 없으면 상위 폴더의 API.txt(사용자가 정리한 키 메모)에서 키를 읽는다. 화면/로그에 출력하지 않음."""
    import re
    for p in (Path("API.txt"), Path("..") / "API.txt"):
        if not p.exists():
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"일반 인증키\s*\n\s*([0-9A-Za-z%+/=]{40,})", t)
        if m:
            os.environ.setdefault("DATA_GO_KR_KEY", m.group(1).strip())
        m = re.search(r"REST API 키\s*[:：]\s*([0-9a-fA-F]{32})", t)
        if m:
            os.environ.setdefault("KAKAO_REST_KEY", m.group(1).strip())
        return


def need(name: str) -> str:
    v = os.environ.get(name, "").strip()
    if not v:
        sys.exit(f"환경변수 {name} 가 없습니다. .env 파일(.env.example 참고) 또는 GitHub Secrets 에 설정하세요.")
    return v


class Ctx:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.kv = KV(Path(cfg["paths"]["cache"]) / "cache.sqlite")

    def kakao(self) -> Kakao:
        q = self.cfg["quota"]
        return Kakao(need("KAKAO_REST_KEY"), self.kv, {"kakao": q["kakao_daily"], "kakao_walk": q["kakao_walk_daily"]})

    def rent(self) -> Molit:
        from .molit import RENT_URL
        return Molit(need("DATA_GO_KR_KEY"), self.kv, self.cfg["paths"]["cache"],
                     self.cfg.get("molit_rent", {}).get("url", RENT_URL), self.cfg["quota"]["molit_daily"], kind="rent")

    def molit(self) -> Molit:
        return Molit(need("DATA_GO_KR_KEY"), self.kv, self.cfg["paths"]["cache"], self.cfg["molit"]["url"],
                     self.cfg["quota"]["molit_daily"])

    def reb(self) -> Reb | None:
        if not self.cfg.get("reb", {}).get("enabled", True):
            return None
        return Reb(need("DATA_GO_KR_KEY"), self.kv, self.cfg["quota"].get("reb_daily", 9000))

    def gbus(self):
        """경기도 버스 API (광역버스 보정). 키가 없거나 꺼져 있으면 None."""
        if not (self.cfg.get("bus") or {}).get("enabled", True) or not os.environ.get("DATA_GO_KR_KEY"):
            return None
        from .gbus import GBus
        return GBus(need("DATA_GO_KR_KEY"), self.kv, self.cfg["quota"].get("gbus_daily", 9000))

    def osm(self):
        from .osmroad import Overpass
        return Overpass(self.kv)

    def kapt(self) -> Kapt | None:
        if not self.cfg["kapt"]["enabled"]:
            return None
        return Kapt(need("DATA_GO_KR_KEY"), self.kv, self.cfg)


def regions_for(ctx: Ctx, kakao: Kakao):
    data = ctx.cfg["paths"]["data"]
    sg = P.load_sigungu(data)
    shuttle = P.load_shuttle(data, kakao)
    wp = P.workplace_xy(ctx.cfg, kakao)
    ctx.anchors = P.anchors_xy(ctx.cfg, kakao)
    ctx.center = ctx.anchors if ctx.cfg.get("anchors") else (ctx.anchors[0]["lat"], ctx.anchors[0]["lon"])
    reg = P.select_regions(ctx.cfg, kakao, sg, shuttle, ctx.anchors)
    return sg, shuttle, wp, reg


# ------------------------------------------------------------------ commands
def cmd_regions(ctx: Ctx, a):
    kakao = ctx.kakao()
    _, shuttle, wp, reg = regions_for(ctx, kakao)
    out = Path(ctx.cfg["paths"]["output"])
    out.mkdir(exist_ok=True)
    reg.to_csv(out / "regions.csv", index=False, encoding="utf-8-sig")
    print(f"직장 좌표: lat={wp[0]:.5f}, lon={wp[1]:.5f}  / 셔틀 정류장 {len(shuttle)}개 로드")
    print(reg.to_string(index=False))
    n = len(ym_range(ctx.cfg["period"]["start"], current_ym()))
    print(f"\n수집 대상 {len(reg)}개 시군구 x {n}개월 = 약 {len(reg) * n}회 호출(페이지 제외). 일 한도 {ctx.cfg['quota']['molit_daily']}회.")


def cmd_sync(ctx: Ctx, a):
    kakao, molit = ctx.kakao(), ctx.molit()
    _, _, _, reg = regions_for(ctx, kakao)
    start = a.start or ctx.cfg["period"]["start"]
    print(f"{len(reg)}개 시군구, {start} ~ 현재 수집 (캐시된 달은 건너뜀)")
    try:
        for sgg in reg["code"]:
            molit.sync_range(sgg, start, current_ym())
    except QuotaExceeded as e:
        print(f"\n[중단] {e}")
        sys.exit(2)
    print("완료.")


def cmd_screen(ctx: Ctx, a):
    cfg = ctx.cfg
    kakao = ctx.kakao()
    sg, shuttle, wp, reg = regions_for(ctx, kakao)
    trades = P.load_trades(cfg["paths"]["cache"], list(reg["code"]))
    if trades.empty:
        sys.exit("수집된 실거래가 없습니다. 먼저 `python -m aptscreen sync` 를 실행하세요.")
    print(f"실거래 {len(trades):,}건, 시군구 {reg['code'].nunique()}개 로드")
    cx = P.build_complexes(trades, cfg)
    try:
        cx = P.attach_households(cx, cfg, ctx.kapt(), cfg["paths"]["data"], reb=ctx.reb(),
                                 sgg_names=dict(zip(sg["code"], sg["name"])))
        master, ranked, funnel = P.run_screen(cfg, trades, kakao, shuttle, sg, wp, complexes=cx, center=ctx.center,
                                               gbus=ctx.gbus(), osm=None)   # 길 건넘 판정은 tiers 단계에서 나눠서 누적
        P.shuttle_points(cfg, kakao, sg)
        import json as _json
        Path(cfg["paths"]["data"], "meta.json").write_text(_json.dumps({
            "center": {"name": ctx.anchors[0]["name"], "lat": ctx.anchors[0]["lat"], "lon": ctx.anchors[0]["lon"]},
            "anchors": ctx.anchors,
            "workplace": {"name": cfg["workplace"]["name"], "lat": wp[0], "lon": wp[1]}}, ensure_ascii=False, indent=1), encoding="utf-8")
    except QuotaExceeded as e:
        print(f"\n[중단] {e}\n캐시는 보존됨. 내일 `screen` 을 다시 실행하면 이어서 진행합니다.")
        sys.exit(2)
    write_outputs(cfg, master, ranked, funnel, shuttle_loaded=len(shuttle))


def cmd_watch(ctx: Ctx, a):
    """관심 단지: init(후보 CSV에서 등록) / list / seed(2021~ 전체 원장) / update(최근 3개월)"""
    cfg = ctx.cfg
    if a.action == "list":
        print(TR.read_watchlist(cfg)[["lot_id", "name", "umd", "screen_score"]].to_string(index=False))
    elif a.action == "init":
        c = pd.read_csv(a.src, dtype={"sgg": str, "jibun": str}, encoding="utf-8-sig")
        wl = TR.init_watchlist(cfg, c, top=a.n, replace=a.replace)
        print(f"관심 단지 {len(wl)}곳 -> data/watchlist.csv")
    elif a.action == "redev":
        redev_refresh(ctx, force=True)
    elif a.action == "bldg":
        from .bldg import Bldg, fill
        out = fill(cfg, TR.read_watchlist(cfg), ctx.kakao(), Bldg(need("DATA_GO_KR_KEY"), ctx.kv))
        print(f"건축물대장: 용적률 {out['far'].notna().sum()}/{len(out)} 단지 -> data/building.csv")
    elif a.action in ("seed", "update"):
        months = TR.seed_months(cfg) if a.action == "seed" else TR.daily_months(a.months)
        seen = "seed" if a.action == "seed" else TR.today()
        try:
            res = TR.update(cfg, ctx.molit(), ctx.rent() if not a.no_rent else None, months, seen)
        except QuotaExceeded as e:
            sys.exit(f"[중단] {e}")
        ns, nr = sum(v[0] for v in res.values()), sum(v[1] for v in res.values())
        print(f"{a.action}: 새 매매 {ns}건, 새 전월세 {nr}건")


def _budget(cfg) -> float:
    """누적 판정 단계마다 쓸 시간(초). 일일 실행 40분 제한 안에 끝나게. 환경변수 FILL_BUDGET_S 로 덮어씀."""
    import time as _t
    return _t.time() + float(os.environ.get("FILL_BUDGET_S") or cfg["tiers"].get("fill_budget_s", 360))


def _graded(cand: pd.DataFrame) -> pd.Series:
    """외부 조회(OSM·버스) 대상: 환금성 등급외가 아닌 단지만 (조회 한도를 후보군에 먼저 씀)."""
    u = cand["liq_ungraded"].astype(str).isin(["True", "true", "1"]) if "liq_ungraded" in cand else pd.Series(False, index=cand.index)
    return ~u


def _fill_school_roads(cand: pd.DataFrame, d: Path, cfg: dict, kv=None) -> pd.DataFrame:
    """단지->초등학교 큰길 횡단 판정을 data/screen/school_roads.csv 에 누적 (실행마다 최대 osm_per_run 곳씩)."""
    import json as _json
    from .osmroad import Overpass
    from .tracker import lot_id
    f = d / "school_roads.csv"
    have = pd.read_csv(f, dtype=str, encoding="utf-8-sig").fillna("") if f.exists() else pd.DataFrame(columns=["key", "roads", "names"])
    cand["_key"] = [f"{lot_id(str(s), u, str(j))}|{sn}" for s, u, j, sn in zip(cand["sgg"], cand["umd"], cand["jibun"], cand["school_name"])]
    pre = cand[pd.to_numeric(cand.get("school_roads"), errors="coerce").notna() & ~cand["_key"].isin(set(have["key"]))]
    if len(pre):   # 선정 단계에서 이미 판정한 것도 파일에 보관
        have = pd.concat([have, pd.DataFrame({"key": pre["_key"], "roads": pre["school_roads"].astype(int).astype(str),
                                              "names": pre["school_road_names"].fillna("")})], ignore_index=True)
    known = set(have["key"])
    todo = cand[_graded(cand) & cand["school_x"].notna() & ~cand["_key"].isin(known)].head(int(cfg["tiers"].get("osm_per_run", 400)))
    osm, new = Overpass(kv, pause=float(cfg["tiers"].get("osm_pause", 1.0))), []
    import time as _t
    dl = _budget(cfg)
    for _, r in todo.iterrows():
        if not osm.ok or _t.time() > dl:
            break
        x = osm.roads_between((r["y"], r["x"]), (r["school_y"], r["school_x"]))
        if x is not None:
            new.append({"key": r["_key"], "roads": len(x), "names": ", ".join(x)})
    if new:
        have = pd.concat([have, pd.DataFrame(new)], ignore_index=True)
    if new or len(pre):
        have.drop_duplicates("key", keep="last").to_csv(f, index=False, encoding="utf-8-sig")
    m = have.set_index("key")
    cand["school_roads"] = pd.to_numeric(cand["_key"].map(m["roads"]), errors="coerce")
    cand["school_road_names"] = cand["_key"].map(m["names"])
    from .util import redact
    (d / "diag_osm.json").write_text(redact(_json.dumps({"date": TR.today(), "todo": len(todo), "done": len(new), "calls": osm.calls,
                                                  "known": int(cand["school_roads"].notna().sum()), "total": len(cand),
                                                  "stopped": not osm.ok, "last_error": osm.err}, ensure_ascii=False)), encoding="utf-8")
    print(f"학교 길 건넘 판정: 이번 {len(new)}곳 추가, 누적 {int(cand['school_roads'].notna().sum())}/{len(cand)}" + (f" (중단: {osm.err})" if not osm.ok else ""))
    return cand.drop(columns="_key")


def _fill_bus(cand: pd.DataFrame, d: Path, ctx) -> pd.DataFrame:
    """광역버스 판정을 data/screen/bus_stops.csv 에 누적. 선정 때 못 한 단지를 매 실행 이어서 확인 (일일 한도까지)."""
    import json as _json
    import requests as _rq
    from .gbus import direct_bus
    from .pipeline import anchors_xy
    from .tracker import lot_id
    cfg = ctx.cfg
    f = d / "bus_stops.csv"
    cols = ["lot_id", "checked", "bus_stop", "bus_stop_m", "bus_routes", "bus_targets"]
    have = pd.read_csv(f, dtype=str, encoding="utf-8-sig").fillna("") if f.exists() else pd.DataFrame(columns=cols)
    cand["lot_id_"] = [lot_id(str(s), u, str(j)) for s, u, j in zip(cand["sgg"], cand["umd"], cand["jibun"])]
    if "bus_checked" in cand:   # 선정 단계 결과도 보관
        pre = cand[cand["bus_checked"].astype(str).isin(["True", "true", "1"]) & ~cand["lot_id_"].isin(set(have["lot_id"]))]
        if len(pre):
            have = pd.concat([have, pd.DataFrame({"lot_id": pre["lot_id_"], "checked": "1", "bus_stop": pre["bus_stop"].fillna(""),
                                                  "bus_stop_m": pre["bus_stop_m"].fillna(""), "bus_routes": pre["bus_routes"].fillna(""),
                                                  "bus_targets": pre["bus_targets"].fillna("")})], ignore_index=True)
    near = cand["walk_m"] <= cfg["tiers"]["station_m"][0]
    todo = cand[_graded(cand) & ~near & ~cand["lot_id_"].isin(set(have["lot_id"]))]
    gb, new, msg, errs = ctx.gbus(), [], "", 0
    if gb is not None and len(todo):
        B = cfg.get("bus") or {}
        tg = [a for a in anchors_xy(cfg, None) if a["name"] in B.get("targets", ["강남역", "시청역"])]
        import time as _t
        dl = _budget(cfg)
        for _, r in todo.iterrows():
            if _t.time() > dl:
                msg = "시간 예산 소진(다음 실행에서 이어서)"
                break
            try:
                b = direct_bus(gb, float(r["y"]), float(r["x"]), tg, B)
                errs = 0
            except QuotaExceeded:
                msg = "경기도 버스 API 일일 한도"
                break
            except (_rq.RequestException, RuntimeError) as e:
                errs += 1
                msg = str(e)[:150]
                if errs >= 10:
                    break
                continue
            new.append({"lot_id": r["lot_id_"], "checked": "1", **({k: str(b[k.replace("bus_", "") if k != "bus_stop" else "stop"])
                        for k in ("bus_stop", "bus_stop_m", "bus_routes", "bus_targets")} if b else {})})
    if new:
        have = pd.concat([have, pd.DataFrame(new)], ignore_index=True)
    have = have.drop_duplicates("lot_id", keep="last").reindex(columns=cols).fillna("")
    have.to_csv(f, index=False, encoding="utf-8-sig")
    m = have.set_index("lot_id")
    for c in ("bus_stop", "bus_routes", "bus_targets"):
        cand[c] = cand["lot_id_"].map(m[c]).replace("", np.nan).fillna(cand.get(c))
    cand["bus_stop_m"] = pd.to_numeric(cand["lot_id_"].map(m["bus_stop_m"]), errors="coerce").fillna(pd.to_numeric(cand.get("bus_stop_m"), errors="coerce"))
    left = int((~near & ~cand["lot_id_"].isin(set(have["lot_id"]))).sum())
    from .util import redact
    (d / "diag_bus.json").write_text(redact(_json.dumps({"date": TR.today(), "done": len(new), "left": left, "with_bus": int(cand["bus_stop"].notna().sum()),
                                                  "msg": msg}, ensure_ascii=False)), encoding="utf-8")
    print(f"광역버스 판정: 이번 {len(new)}곳, 남은 {left}곳, 직행 정류장 있는 단지 {int(cand['bus_stop'].notna().sum())}곳" + (f" ({msg})" if msg else ""))
    return cand.drop(columns="lot_id_")


def _fill_geo(cand: pd.DataFrame, d: Path, ctx) -> pd.DataFrame:
    """단지 동별 위치(브이월드 건물)로 역·학교 거리 범위를 구해 data/screen/bldg_geo.csv 에 누적. 실행마다 geo_per_run 곳."""
    import json as _json
    import requests as _rq
    from .bldggeo import OSMBldg, spread
    from .redev_value import pnu as _pnu
    from .tracker import lot_id
    from .util import redact
    cfg = ctx.cfg
    f = d / "bldg_geo.csv"
    cols = ["lot_id", "n_dong", "st_min", "st_mid", "st_max", "st_rep", "sc_min", "sc_mid", "sc_max", "sc_rep", "walk_mid", "status"]
    have = pd.read_csv(f, dtype={"lot_id": str}, encoding="utf-8-sig") if f.exists() else pd.DataFrame(columns=cols)
    cand["lot_id_"] = [lot_id(str(s), u, str(j)) for s, u, j in zip(cand["sgg"], cand["umd"], cand["jibun"])]
    kakao_ok = bool(os.environ.get("KAKAO_REST_KEY"))
    todo = cand[_graded(cand) & ~cand["lot_id_"].isin(set(have["lot_id"].astype(str)))].head(int(cfg["tiers"].get("geo_per_run", 300)))
    new, err, fails, vb = [], "", 0, None
    if kakao_ok and len(todo):
        vb, kk = OSMBldg(ctx.kv), ctx.kakao()
        names = dict(zip(*[pd.read_csv(Path(cfg["paths"]["data"]) / "sigungu.csv", dtype={"code": str}, encoding="utf-8-sig")[c] for c in ("code", "name")]))
        import time as _t
        dl = _budget(cfg)
        for _, r in todo.iterrows():
            if _t.time() > dl:
                break
            try:
                hh_ = pd.to_numeric(r.get("households"), errors="coerce")
                res = vb.buildings(float(r["y"]), float(r["x"]), str(r["name"]), hh_)
                dongs, how = (res if res else (None, ""))
                if dongs is None:
                    fails += 1
                    err = vb.err or "PNU 없음"
                    if fails >= 15 and not new:
                        break
                    continue
                rep = (float(r["y"]), float(r["x"]))
                st = None
                if isinstance(r.get("station_name"), str) and r["station_name"]:
                    docs = kk.category("SW8", r["x"], r["y"], 2500)
                    hit = next((x for x in docs if x.get("place_name") == r["station_name"]), docs[0] if docs else None)
                    st = (float(hit["y"]), float(hit["x"])) if hit else None
                sc = (float(r["school_y"]), float(r["school_x"])) if pd.notna(r.get("school_x")) else None
                a, b = spread(rep, dongs, st) if st else None, spread(rep, dongs, sc) if sc else None
                wm = r.get("walk_m")
                walk_mid = (float(wm) * a["mid"] / a["rep"]) if a and pd.notna(wm) and a["rep"] > 30 else np.nan
                new.append({"lot_id": r["lot_id_"], "n_dong": len(dongs),
                            **{f"st_{k}": round(a[k]) if a else np.nan for k in ("min", "mid", "max", "rep")},
                            **{f"sc_{k}": round(b[k]) if b else np.nan for k in ("min", "mid", "max", "rep")},
                            "walk_mid": round(walk_mid) if walk_mid == walk_mid else np.nan, "status": how or "건물 없음"})
            except QuotaExceeded:
                err = "일일 한도"
                break
            except (_rq.RequestException, ValueError, KeyError, TypeError) as e:
                fails += 1
                err = str(e)[:150]
                if fails >= 15 and not new:
                    break
    if new:
        have = pd.concat([have, pd.DataFrame(new)], ignore_index=True).drop_duplicates("lot_id", keep="last")
        have.reindex(columns=cols).to_csv(f, index=False, encoding="utf-8-sig")
    m = have.set_index(have["lot_id"].astype(str))
    for c in cols[1:]:
        cand["geo_" + c] = cand["lot_id_"].map(m[c]) if c in m else np.nan
    (d / "diag_geo.json").write_text(redact(_json.dumps({"date": TR.today(), "done": len(new), "known": int(cand["geo_n_dong"].notna().sum()),
                                                        "total": len(cand), "fails": fails, "last_error": err,
                                                        "source": "OpenStreetMap"}, ensure_ascii=False)), encoding="utf-8")
    print(f"동별 위치: 이번 {len(new)}곳, 누적 {int(cand['geo_n_dong'].notna().sum())}/{len(cand)}" + (f" (오류: {redact(err)})" if err else ""))
    return cand.drop(columns="lot_id_")


def tiers_refresh(ctx: Ctx) -> dict:
    """후보군 등급 계산 -> data/screen/tiers.csv, 이력은 candidates_history.csv 에 누적(삭제 없음)."""
    from . import tiers as TI
    cfg = ctx.cfg
    d = Path(cfg["paths"]["data"]) / "screen"
    src = next((p for p in (Path(cfg["paths"]["output"]) / "candidates.csv", d / "candidates.csv") if p.exists()), None)
    if src is None:
        return {"msg": "candidates.csv 없음"}
    cand = pd.read_csv(src, dtype={"sgg": str, "jibun": str}, encoding="utf-8-sig")
    cand = _fill_school_roads(cand, d, cfg, ctx.kv)
    try:
        cand = _fill_bus(cand, d, ctx)
    except Exception as e:  # noqa: BLE001
        print(f"광역버스 판정 생략: {e}")
    try:
        cand = _fill_geo(cand, d, ctx)
    except Exception as e:  # noqa: BLE001
        from .util import redact
        print(f"동별 위치 생략: {redact(e)}")
    fb = Path(cfg["paths"]["data"]) / "building.csv"
    bd = pd.read_csv(fb, dtype={"lot_id": str}, encoding="utf-8-sig") if fb.exists() else None
    t = TI.compute(cand, cfg, bd)
    try:   # 청약홈 분양가: 신축 단지의 분양가 대비 시세
        import json as _json
        import time as _t
        from . import bunyang as BY
        bf = d / "bunyang.csv"
        bun = None
        if os.environ.get("DATA_GO_KR_KEY"):
            bun = BY.fill(BY.Applyhome(need("DATA_GO_KR_KEY")), bf, per_run=int(cfg["tiers"].get("bunyang_per_run", 400)),
                          deadline=_t.time() + float(cfg["tiers"].get("bunyang_budget_s", 180)))
        elif bf.exists():
            bun = pd.read_csv(bf, dtype=str, encoding="utf-8-sig").fillna("")
        recent = t[pd.to_numeric(t["build_year"], errors="coerce") >= 2016]
        mm = BY.match(recent, bun)
        t["bunyang"] = t["lot_id"].astype(str).map(lambda k: _json.dumps(mm[k], ensure_ascii=False) if k in mm else "")
        print(f"분양가 매칭: {len(mm)}/{len(recent)}곳 (2016년 이후 준공)")
    except Exception as e:  # noqa: BLE001
        from .util import redact
        print(f"분양가 생략: {redact(e)}")
    d.mkdir(parents=True, exist_ok=True)
    t[[c for c in TI.TIER_COLS if c in t.columns]].to_csv(d / "tiers.csv", index=False, encoding="utf-8-sig")
    h = TI.update_history(d / "candidates_history.csv", t, TR.today())
    cnt = t["tier"].value_counts().to_dict()
    print("후보군:", ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())), f"| 누적 이력 {len(h)}곳")
    return {k: int(v) for k, v in cnt.items()} | {"history": len(h)}


def cmd_redev_value(ctx: Ctx, a):
    from . import redev_value as RV
    if getattr(a, "if_stale", False):   # 일일 실행: 지난 계산이 실패했거나 7일 지났을 때만
        import json as _j
        sp = Path(ctx.cfg["paths"]["data"]) / "redev_value" / "status.json"
        try:
            old = _j.loads(sp.read_text(encoding="utf-8"))
            age = (pd.Timestamp(TR.today()) - pd.Timestamp(old.get("date", "2000-01-01"))).days
            if old.get("ok") and age < 7 and old.get("mode", "실거래") == "실거래" and not any("시간 예산" in str(x) for x in old.get("errors") or []):
                print(f"재개발 업사이드: 최근 계산({old.get('date')}) 유효 -> 생략")
                return
        except (OSError, ValueError):
            pass
        # 건축물대장 근사 중이면 매일 다시 시도: 연립다세대 API가 열리면 바로 실거래 방식으로 바뀌고, 조회는 캐시라 빠름
    import json as _json
    import traceback
    out = Path(ctx.cfg["paths"]["data"]) / "redev_value"
    out.mkdir(parents=True, exist_ok=True)
    try:
        st = RV.run(ctx.cfg, ctx.kv, ctx.kakao(), Path(ctx.cfg["paths"]["data"]), Path(ctx.cfg["paths"]["cache"]),
                    TR.read_watchlist(ctx.cfg))
    except Exception as e:  # noqa: BLE001  원인을 파일로 남겨 로그 없이도 확인 가능하게
        st = {"ok": False, "msg": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
    st["date"] = TR.today()
    from .util import redact
    (out / "status.json").write_text(redact(_json.dumps(st, ensure_ascii=False, indent=1, default=str)), encoding="utf-8")
    print("재개발 업사이드:", {k: v for k, v in st.items() if k != "trace"})


def cmd_tiers(ctx: Ctx, a):
    tiers_refresh(ctx)


def cmd_report(ctx: Ctx, a):
    TR.compute_summary(ctx.cfg)
    out = RP.build(ctx.cfg, a.out)
    print(f"리포트: {out}")


def bldg_topup(ctx: Ctx) -> dict:
    """건축물대장(세대수·용적률)을 못 가져온 단지만 다시 조회. 실패해도 매일 실행은 계속."""
    from .bldg import Bldg, fill
    p = Path(ctx.cfg["paths"]["data"]) / "building.csv"
    wl = TR.read_watchlist(ctx.cfg)
    try:
        have = pd.read_csv(p, encoding="utf-8-sig") if p.exists() else pd.DataFrame(columns=["lot_id", "src"])
        ok_ids = set(have.loc[have["src"].isin(["총괄표제부", "표제부"]), "lot_id"])
        todo = wl[~wl["lot_id"].isin(ok_ids)]
        if todo.empty:
            return {"todo": 0}
        if not os.environ.get("KAKAO_REST_KEY"):
            return {"todo": len(todo), "msg": "KAKAO_REST_KEY 없음"}
        print(f"건축물대장 재조회: {len(todo)}곳")
        logs = []
        out = fill(ctx.cfg, wl, ctx.kakao(), Bldg(need("DATA_GO_KR_KEY"), ctx.kv), log=lambda m: (print(m), logs.append(str(m))))
        print(f"건축물대장: 세대수 확인 {out['hh_bldg'].notna().sum()}/{len(out)}")
        return {"todo": len(todo), "ok": int(out["src"].isin(["총괄표제부", "표제부"]).sum()), "log": logs[:12]}
    except Exception as e:  # noqa: BLE001
        print(f"건축물대장 재조회 오류(건너뜀): {e}")
        return {"msg": str(e)[:300]}


def redev_refresh(ctx: Ctx, force: bool = False) -> dict:
    """정비사업 자료 갱신 (7일에 1회). 실패해도 매일 실행은 계속."""
    from . import redev as RD
    if not (ctx.cfg.get("redev") or {}).get("enabled", True):
        return {"ok": False, "msg": "config 에서 꺼짐"}
    try:
        kk = ctx.kakao() if os.environ.get("KAKAO_REST_KEY") else None
        st = RD.refresh(ctx.cfg, need("DATA_GO_KR_KEY"), kk, TR.read_watchlist(ctx.cfg), force=force)
    except Exception as e:  # noqa: BLE001
        st = {"ok": False, "msg": f"정비사업 갱신 오류: {e}"}
    print("정비사업:", ("구역 %s곳 (위치 %s곳) %s" % (st.get("n"), st.get("located"), st.get("at"))) if st.get("ok") else st.get("msg"))
    return st


def cmd_daily(ctx: Ctx, a):
    """GitHub Actions 용: 최근 3개월 매매·전월세 갱신 -> 지표 -> HTML."""
    if TR.read_watchlist(ctx.cfg).empty:
        print("data/watchlist.csv 가 비어 있습니다. PC 에서 run.bat 1번(전체 새로 선정) 후 4번(GitHub 올리기)을 먼저 실행하세요.")
        return
    try:
        res = TR.update(ctx.cfg, ctx.molit(), ctx.rent(), TR.daily_months(3), TR.today())
    except QuotaExceeded as e:
        sys.exit(f"[중단] {e}")
    ns, nr = sum(v[0] for v in res.values()), sum(v[1] for v in res.values())
    print(f"새 매매 {ns}건, 새 전월세 {nr}건")
    TR.compute_summary(ctx.cfg)
    bst = bldg_topup(ctx)
    rst = redev_refresh(ctx)
    try:
        tst = tiers_refresh(ctx)
    except Exception as e:  # noqa: BLE001  등급 계산 문제로 매일 리포트가 멈추지 않게
        tst = {"msg": f"후보군 계산 오류: {e}"}
        print(tst["msg"])
    # 실행 기록: 매 실행마다 커밋이 남아 정상 동작 여부를 저장소에서 바로 확인할 수 있음
    import datetime as _dt
    import json as _json
    from .util import KST
    st = {"run_at": _dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M"), "new_sale": ns, "new_rent": nr,
          "lots": len(TR.read_watchlist(ctx.cfg)), "runner": os.environ.get("GITHUB_ACTIONS") and "github" or "local",
          "redev": {k: rst.get(k) for k in ("ok", "msg", "n", "located", "at")}, "bldg": bst, "tiers": tst}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).with_name("status.json").write_text(_json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"리포트: {RP.build(ctx.cfg, a.out)}")


def cmd_doctor(ctx: Ctx, a):
    """각 API 를 1회씩 호출해 키/활용신청/응답 필드를 점검 (첫 실행 전 권장)."""
    cfg = ctx.cfg
    ok = lambda s: print(f"  [OK] {s}")  # noqa: E731
    ng = lambda s: print(f"  [!!] {s}")  # noqa: E731
    print("1) 국토부 실거래 API")
    try:
        molit = ctx.molit()
        ym = None
        from .util import shift_ym
        for back in (1, 2, 3):
            ym = shift_ym(current_ym(), -back)
            rows = molit.fetch_month("41597", ym)
            if rows:
                break
        ok(f"41597(화성 동탄구) {ym}: {len(rows)}건. aptSeq 형식 예: {rows[0]['apt_seq']}" if rows else "응답은 왔으나 0건 (코드/월 확인)")
        if rows and "-" in rows[0]["apt_seq"] and rows[0]["apt_seq"].count("-") > 1:
            ng("aptSeq 필드가 없어 대체 키(시군구-동-지번-이름)를 사용 중")
    except Exception as e:  # noqa: BLE001
        ng(f"{type(e).__name__}: {e}")
    print("1b) 국토부 전월세 실거래 API")
    try:
        from .util import shift_ym as _sy
        rows = ctx.rent().fetch_month("41597", _sy(current_ym(), -1))
        ok(f"41597(화성 동탄구) 전월세 {len(rows)}건" if rows else "응답은 왔으나 0건")
    except Exception as e:  # noqa: BLE001
        ng(f"{type(e).__name__}: {e} -> 공공데이터포털에서 '아파트 전월세 실거래가 자료' 활용신청 필요")
    print("2) 카카오 로컬/도보")
    try:
        k = ctx.kakao()
        wp = P.workplace_xy(cfg, k)
        ok(f"직장 좌표 lat={wp[0]:.5f} lon={wp[1]:.5f} (실제 DSR 위치인지 지도에서 확인)")
        st = k.category("SW8", wp[1], wp[0], 5000)
        ok(f"반경 5km 지하철역 {len(st)}곳" if st else "5km 내 역 없음(정상일 수 있음)")
        if st:
            w = k.walk(wp[1], wp[0], float(st[0]["x"]), float(st[0]["y"]))
            ok(f"도보경로 {st[0]['place_name']}: {w}" if w else "도보 경로 응답 없음 (카카오맵 도보 API 사용설정/쿼터 확인)")
    except Exception as e:  # noqa: BLE001
        ng(f"{type(e).__name__}: {e}")
    print("3a) 한국부동산원 세대수(UNIT_CNT)")
    try:
        rows = ctx.reb().search("반송동")
        ok(f"'반송동' 검색 {len(rows)}건, 예: {rows[0].get('ADRES')} / {rows[0].get('COMPLEX_NM1')} / 세대수 {rows[0].get('UNIT_CNT')}" if rows else "0건 (LIKE 검색 형식 확인 필요)")
    except Exception as e:  # noqa: BLE001
        ng(f"{type(e).__name__}: {e}")
    print("3) K-apt 세대수 (실패해도 진행 가능: 거래건수 기반 순위로 대체)")
    try:
        kap = ctx.kapt()
        lst = kap.list_sigungu("41590") if kap else []
        if lst:
            ok(f"단지목록 {len(lst)}개, 필드: {sorted(lst[0].keys())}")
            hh = kap.households(lst[0].get("kaptCode", ""))
            ok(f"세대수 예시: {lst[0].get('kaptName')} = {hh}" if hh else "기본정보에서 세대수 필드를 못 찾음 -> kapt.py HH_KEYS 확인")
        else:
            ng("단지목록 0건 -> config.yaml kapt.list_url / 활용신청 확인")
    except Exception as e:  # noqa: BLE001
        ng(f"{type(e).__name__}: {e}")
    print("정비사업) 국토부 전국 도시정비사업 통합 데이터 (data.go.kr 15160169 활용신청 필요)")
    try:
        from . import redev as RD
        z = RD.fetch(need("DATA_GO_KR_KEY"))
        ok(f"{len(z)}개 구역, 단계 예: {', '.join(z['group'].value_counts().head(4).index)}")
    except Exception as e:  # noqa: BLE001
        ng(f"{type(e).__name__}: {e}")
    if a.codes:
        print("4) 시군구 코드 유효성 (최근 월 거래 0건이면 코드 변경 의심, 예: 화성시 구 신설)")
        molit = ctx.molit()
        sg = P.load_sigungu(cfg["paths"]["data"])
        from .util import shift_ym
        ym = shift_ym(current_ym(), -2)
        for c, n in zip(sg["code"], sg["name"]):
            try:
                cnt = len(molit.fetch_month(c, ym))
                (ok if cnt else ng)(f"{c} {n}: {cnt}건")
            except QuotaExceeded as e:
                ng(str(e))
                break


# ------------------------------------------------------------------ 출력
def write_screen_all(cfg: dict, master: pd.DataFrame) -> None:
    """탈락 사유 조회용 (리포트 '빠진 단지 찾기'). 수집 지역 전체 단지, 핵심 열만 data/screen/screen_all.csv."""
    keep = [c for c in ("name", "sgg_name", "sgg", "umd", "jibun", "households", "build_year", "n_trades", "active_ratio",
                        "turnover_annual", "liq_pct", "dist_center_km", "sam_score", "school_name", "school_m", "walk_m",
                        "station_name", "bus_stop", "fail") if c in master.columns]
    m = master[keep].copy()
    if "sgg_name" not in m.columns and "sgg" in m.columns:
        try:
            sg = pd.read_csv(Path(cfg["paths"]["data"]) / "sigungu.csv", dtype={"code": str}, encoding="utf-8-sig")
            m.insert(1, "sgg_name", m["sgg"].astype(str).map(dict(zip(sg["code"], sg["name"]))))
        except OSError:
            pass
    for c in ("active_ratio", "turnover_annual", "liq_pct", "dist_center_km", "sam_score"):
        if c in m.columns:
            m[c] = pd.to_numeric(m[c], errors="coerce").round(3)
    sd = Path(cfg["paths"]["data"]) / "screen"
    sd.mkdir(parents=True, exist_ok=True)
    m.to_csv(sd / "screen_all.csv", index=False, encoding="utf-8-sig")
    print(f"탈락 사유 자료: data/screen/screen_all.csv {len(m):,}곳")


def write_outputs(cfg: dict, master: pd.DataFrame, ranked: pd.DataFrame, funnel, shuttle_loaded: int):
    out = Path(cfg["paths"]["output"])
    out.mkdir(exist_ok=True)
    master.to_csv(out / "all_complexes.csv", index=False, encoding="utf-8-sig")
    ranked.to_csv(out / "candidates.csv", index=False, encoding="utf-8-sig")
    write_screen_all(cfg, master)
    n = cfg["top_n"]
    L = ["# 관심 단지 후보", ""]
    if shuttle_loaded == 0:
        L += ["> 셔틀은 정류장이 아니라 **생활권 단위**(bonuschip 셔틀 생활권 지도, 2026-09 수집) 운행빈도로 판정했습니다. "
              "삼성 많음/보통 생활권이면 30km 밖도 허용(최대 60km). 실제 정류장 위치는 셔틀Go 앱에서 확인하세요.", ""]
    L += ["## 필터 깔때기", "", "| 단계 | 남은 단지 |", "|---|---|"] + [f"| {a} | {b:,} |" for a, b in funnel] + [""]
    L += [f"## 상위 {n}", "", "| # | 단지 | 위치 | 점수 | 연식 | 세대 | 하락기 거래/회전율 | 역(도보) | 초등학교 | 삼성셔틀 | 하이닉스셔틀 | 직장까지 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in ranked.head(n).iterrows():
        hh = f"{int(r['households']):,}" if pd.notna(r["households"]) else "?"
        turn = f"{int(r['n_trades'])}건 / {r['turnover_annual'] * 100:.1f}%" if pd.notna(r["turnover_annual"]) else f"{int(r['n_trades'])}건 / ?"
        def sh(stop, m, score):
            if pd.notna(m):
                return f"{stop} {int(m)}m" if m <= cfg["shuttle"]["max_m"] else "-"
            return stop if score > 0 and isinstance(stop, str) else "-"
        sam = sh(r["samsung_stop"], r["samsung_m"], r["sam_score"])
        hyn = sh(r["hynix_stop"], r["hynix_m"], r["hyn_score"])
        est = "*" if r["walk_method"] == "est" else ""
        L.append(f"| {r['rank']} | [{r['name']}]({r['map_link']}){(' (=' + r['also_named'] + ')') if isinstance(r.get('also_named'), str) and r['also_named'] else ''} | {r['sgg_name']} {r['umd']} | {r['score']:.0f} | {int(r['build_year'])} | {hh} | {turn} | "
                 f"{r['station_name']} {int(r['walk_m'])}m{est} | {r['school_name']} ({r['school_tier']}, {int(r['school_m'])}m) | {sam} | {hyn} | {r['dist_dsr_km']:.1f}km |")
    L += ["", "`*` 도보거리는 카카오 도보 API 한도 때문에 직선거리x1.3 추정치 (내일 재실행하면 실측으로 갱신).",
          "초등학교 'inside'=150m 이내, 'adjacent'=300m 이내 — 도로 횡단/통학구역은 직접 확인 필요.", ""]
    (out / "top10.md").write_text("\n".join(L), encoding="utf-8")
    (out / "funnel.md").write_text("\n".join(L[: L.index(f"## 상위 {n}")]), encoding="utf-8")
    print("\n".join(L))
    print(f"\n저장: {out}/top10.md, candidates.csv, all_complexes.csv(탈락 사유 포함)")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    load_env()
    load_api_txt()
    ap = argparse.ArgumentParser(prog="aptscreen")
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("doctor", help="API 키/응답 점검")
    d.add_argument("--codes", action="store_true", help="시군구 코드 유효성도 점검(~70회 호출)")
    sub.add_parser("regions", help="수집 대상 시군구 미리보기 (실거래 호출 없음)")
    s = sub.add_parser("sync", help="실거래 수집(재개 가능)")
    s.add_argument("--from", dest="start")
    sub.add_parser("screen", help="필터+점수 -> output/")
    w = sub.add_parser("watch", help="관심 단지 관리")
    w.add_argument("action", choices=["list", "init", "seed", "update", "bldg", "redev"])
    w.add_argument("--src", default="output/candidates.csv", help="init: screen 결과 CSV")
    w.add_argument("--n", type=int, default=None, help="init: 상위 n개만 (기본 전체)")
    w.add_argument("--months", type=int, default=3, help="update: 최근 몇 개월")
    w.add_argument("--no-rent", action="store_true", help="전월세 API 활용신청 전이면 매매만")
    w.add_argument("--replace", action="store_true", help="init: 관심 단지 목록을 새 후보로 교체")
    sub.add_parser("tiers", help="후보군 등급 계산 + 이력 누적")
    rv = sub.add_parser("redev-value", help="재개발 구역 업사이드 추정 (빌라 실거래·공시지가)")
    rv.add_argument("--if-stale", action="store_true", help="지난 계산이 실패했거나 7일 지났을 때만")
    r = sub.add_parser("report", help="지표 계산 + docs/index.html")
    r.add_argument("--out", default="docs/index.html")
    dly = sub.add_parser("daily", help="Actions 매일 실행: update + report")
    dly.add_argument("--out", default="docs/index.html")
    a = ap.parse_args(argv)
    ctx = Ctx(load_config(a.config))
    {"doctor": cmd_doctor, "regions": cmd_regions, "sync": cmd_sync, "screen": cmd_screen,
     "watch": cmd_watch, "report": cmd_report, "daily": cmd_daily, "tiers": cmd_tiers, "redev-value": cmd_redev_value}[a.cmd](ctx, a)
