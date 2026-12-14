"""오프라인 테스트: 실제 API 없이 합성 데이터와 가짜 클라이언트로 파이프라인 전체를 검증."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aptscreen import pipeline as P
from aptscreen.molit import Molit, normalize_item
from aptscreen.util import KV, DEFAULTS, QuotaExceeded, _merge, haversine_m, norm_name, norm_ym, ym_range

WP = (37.2000, 127.0700)


# ------------------------------------------------------------------ 가짜 카카오
class FakeKakao:
    def __init__(self, addr, pois):
        self.addr, self.pois = addr, pois  # addr: {"반송동 100": (lat, lon)}  pois: [(code, name, lat, lon)]
        self.walk_calls = 0
        self.walk_limit = 10**9

    def geocode(self, q):
        for k, (lat, lon) in self.addr.items():
            if k in q:
                return {"x": lon, "y": lat, "b_code": "4159010100", "address": q}
        return None

    def keyword(self, q, x=None, y=None, radius=None):
        return []

    def category(self, code, x, y, radius, pages=1):
        out = []
        for c, name, lat, lon in self.pois:
            d = haversine_m(y, x, lat, lon)
            if c == code and d <= radius:
                out.append({"place_name": name, "category_name": "교육", "x": str(lon), "y": str(lat), "distance": str(int(d))})
        return sorted(out, key=lambda d: float(d["distance"]))

    def b_code(self, x, y):
        return "41590"

    def walk(self, x1, y1, x2, y2):
        self.walk_calls += 1
        if self.walk_calls > self.walk_limit:
            raise QuotaExceeded("kakao_walk")
        d = haversine_m(y1, x1, y2, x2) * 1.25
        return int(d), int(d / 1.25)


def mk_trades(apt_seq, name, umd, jibun, per_month, build=2012, sgg="41590", start="202201", end="202306", price=60000):
    rows = []
    for ym in ym_range(start, end):
        for k in range(per_month):
            rows.append({"sgg": sgg, "ym": ym, "apt_seq": apt_seq, "apt_name": name, "umd": umd, "jibun": jibun,
                         "road": "", "build_year": str(build), "area": 84.9, "price": price + k * 100,
                         "date": f"{ym[:4]}-{ym[4:]}-{10 + k:02d}", "floor": str(5 + k), "dong": "",
                         "cancelled": False, "direct": False})
    return rows


@pytest.fixture
def cfg():
    c = json.loads(json.dumps(DEFAULTS))
    c["liquidity"]["min_percentile"] = 20
    c["paths"]["data"] = "/nonexistent-test-data"
    return c


def world():
    # (lat, lon): 1도 위도 ~111km
    addr = {"반송동 100": (37.2100, 127.0800), "반송동 200": (37.2150, 127.0850), "반송동 300": (37.2200, 127.0900),
            "반송동 400": (37.6000, 127.0700),  # 44km
            "반송동 500": (37.5200, 127.0700),  # 35.5km, 셔틀 있음
            "반송동 600": (37.1900, 127.0600), "반송동 700": (37.2300, 127.0500)}
    pois = [
        ("SC4", "반송초등학교", 37.2105, 127.0805), ("SC4", "A2초등학교", 37.2152, 127.0852),
        ("SC4", "먼초등학교", 37.5202, 127.0702), ("SC4", "D초등학교", 37.6002, 127.0702),
        ("SC4", "F초등학교", 37.1902, 127.0602), ("SC4", "G초등학교", 37.2302, 127.0502),
        ("SW8", "동탄역 SRT", 37.2130, 127.0840),     # A 근처(~600m)
        ("SW8", "B역 1호선", 37.2170, 127.0870),
        ("SW8", "C역 1호선", 37.2230, 127.0930),
        ("SW8", "E역 1호선", 37.5230, 127.0730),
        ("SW8", "D역 1호선", 37.6030, 127.0730),
        # F 는 근처에 역 없음
        ("SW8", "G역", 37.2325, 127.0525),
    ]
    return FakeKakao(addr, pois)


def test_haversine_and_names():
    assert abs(haversine_m(37.0, 127.0, 37.01, 127.0) - 1112) < 5
    assert norm_name("동탄 레이크 자이 (1단지) 아파트") == "동탄레이크자이"
    assert norm_name("동탄 1단지 아파트") == "동탄1단지"
    assert norm_ym("2022-01") == "202201" and norm_ym("2022.1") == "202201"
    assert ym_range("2022-11", "2023-02") == ["202211", "202212", "202301", "202302"]


def test_full_pipeline(cfg):
    kakao = world()
    rows = (mk_trades("41590-1", "A단지", "반송동", "100", 3)      # 통과: 초품아+역+셔틀
            + mk_trades("41590-2", "B단지-거래적음", "반송동", "200", 0)  # 거래 없음 -> 아예 안 보임
            + mk_trades("41590-3", "C단지", "반송동", "300", 3)      # 학교 없음
            + mk_trades("41590-4", "D단지-먼곳", "반송동", "400", 3)  # 반경 밖, 셔틀 없음
            + mk_trades("41590-5", "E단지-셔틀완화", "반송동", "500", 3)  # 반경 밖이지만 셔틀 있음
            + mk_trades("41590-6", "F단지-역없음", "반송동", "600", 3)
            + mk_trades("41590-7", "G단지-신축", "반송동", "700", 3, build=2023))  # 하락기 이후 준공
    # B 는 한 달 1건만
    rows += mk_trades("41590-2", "B단지-거래적음", "반송동", "200", 1, start="202201", end="202203")
    trades = pd.DataFrame(rows)
    sg = pd.DataFrame({"code": ["41590"], "name": ["경기도 화성시"]})
    shuttle = pd.DataFrame([
        {"company": "samsung", "route": "R1", "stop_name": "A앞", "lat": 37.2102, "lon": 127.0802, "dest": "화성DSR"},
        {"company": "hynix", "route": "H1", "stop_name": "A뒤", "lat": 37.2095, "lon": 127.0795, "dest": "이천"},
        {"company": "samsung", "route": "R2", "stop_name": "E앞", "lat": 37.5205, "lon": 127.0705, "dest": "화성"},
        {"company": "samsung", "route": "R3", "stop_name": "기흥행", "lat": 37.2100, "lon": 127.0800, "dest": "기흥"},
    ])
    cx = P.build_complexes(trades, cfg)
    cx["households"] = cx["apt_seq"].map({f"41590-{i}": 1500 for i in range(1, 8)})
    master, ranked, funnel = P.run_screen(cfg, trades, kakao, shuttle, sg, WP, complexes=cx, log=lambda *_: None)

    assert set(ranked["name"]) == {"A단지", "G단지-신축", "E단지-셔틀완화"}, ranked[["name", "score"]]   # 신축은 입주 후 거래로 평가(신축 트랙)
    assert ranked.set_index("name").at["G단지-신축", "liq_track"] == "신축"
    fails = dict(zip(master["name"], master["fail"]))
    assert fails["B단지-거래적음"] == "few_trades"
    assert fails["C단지"] == "no_elementary_school"
    assert fails["D단지-먼곳"] == "outside_radius_no_shuttle"
    assert fails["F단지-역없음"] == "station_and_bus_too_far"
    assert fails["G단지-신축"] is None          # 신축 트랙으로 통과
    a = ranked.set_index("name").loc["A단지"]
    assert a["school_tier"] == "inside" and a["region_rule"] == "radius"
    assert a["samsung_m"] < 800 and a["hynix_m"] < 800   # 하이닉스 근접 가산
    e = ranked.set_index("name").loc["E단지-셔틀완화"]
    assert e["region_rule"] == "shuttle_relaxed" and e["dist_dsr_km"] > 30
    assert a["score"] > e["score"]
    assert funnel[0][1] == 7 and funnel[-1][1] == 3


def test_hynix_bonus_and_required_shuttle(cfg):
    kakao = world()
    trades = pd.DataFrame(mk_trades("41590-1", "A단지", "반송동", "100", 3))
    sg = pd.DataFrame({"code": ["41590"], "name": ["경기도 화성시"]})
    base = pd.DataFrame([{"company": "samsung", "route": "R", "stop_name": "s", "lat": 37.2102, "lon": 127.0802, "dest": "화성"}])
    both = pd.concat([base, pd.DataFrame([{"company": "hynix", "route": "H", "stop_name": "h", "lat": 37.2101, "lon": 127.0801, "dest": ""}])])
    def run(sh, c=cfg):
        cx = P.build_complexes(trades, c); cx["households"] = 1500
        return P.run_screen(c, trades, kakao, sh, sg, WP, complexes=cx, log=lambda *_: None)[1]
    assert run(both).iloc[0]["score"] > run(base).iloc[0]["score"]
    c2 = json.loads(json.dumps(cfg)); c2["shuttle"]["required"] = True
    assert run(pd.DataFrame(columns=base.columns), c2).empty  # 셔틀 필수로 바꾸면 셔틀 없는 단지는 탈락


def test_walk_quota_falls_back_to_estimate(cfg):
    kakao = world(); kakao.walk_limit = 0
    trades = pd.DataFrame(mk_trades("41590-1", "A단지", "반송동", "100", 3))
    sg = pd.DataFrame({"code": ["41590"], "name": ["경기도 화성시"]})
    cx = P.build_complexes(trades, cfg); cx["households"] = 1500
    _, ranked, _ = P.run_screen(cfg, trades, kakao, pd.DataFrame(columns=["company", "route", "stop_name", "lat", "lon", "dest"]),
                                sg, WP, complexes=cx, log=lambda *_: None)
    assert ranked.iloc[0]["walk_method"] == "est"


def test_liquidity_percentile_and_unknown_households(cfg):
    c = json.loads(json.dumps(cfg)); c["liquidity"]["out_below"] = 0.5
    rows = []
    for i, n in enumerate([1, 2, 3, 4, 5, 6], 1):
        rows += mk_trades(f"41590-{i}", f"단지{i}", "반송동", str(i), n)
    trades = pd.DataFrame(rows)
    cx = P.build_complexes(trades, c)
    cx["households"] = 1000.0
    cx.loc[cx["apt_seq"] == "41590-6", "households"] = np.nan   # 세대수 모름 -> 거래건수 순위로 대체
    P.liquidity_stage(cx, c)
    ung = dict(zip(cx["name"], cx["liq_ungraded"]))
    assert not ung["단지6"] and ung["단지1"]   # 거래 적은 쪽은 탈락이 아니라 등급외
    assert cx.loc[cx["name"] == "단지1", "fail"].isna().all() or cx.loc[cx["name"] == "단지1", "fail"].iloc[0] == "few_trades"
    assert cx.loc[cx["name"] == "단지6", "hh_known"].iloc[0] == False  # noqa: E712


# ------------------------------------------------------------------ 실거래 API
def _xml(items, total, code="00"):
    body = "".join("<item>" + "".join(f"<{k}>{v}</{k}>" for k, v in it.items()) + "</item>" for it in items)
    return (f"<response><header><resultCode>{code}</resultCode><resultMsg>OK</resultMsg></header>"
            f"<body><items>{body}</items><numOfRows>1000</numOfRows><pageNo>1</pageNo><totalCount>{total}</totalCount></body></response>").encode()


class FakeResp:
    def __init__(self, content): self.content = content
    def raise_for_status(self): pass


class FakeSession:
    def __init__(self, pages): self.pages, self.calls = pages, []
    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append(params)
        return FakeResp(self.pages[min(params["pageNo"], len(self.pages)) - 1])


ITEM = {"aptNm": "테스트 아파트", "aptSeq": "41590-99", "umdNm": "반송동", "jibun": "123", "buildYear": "2012",
        "dealAmount": " 85,000", "excluUseAr": "84.97", "dealYear": "2022", "dealMonth": "7", "dealDay": "3",
        "floor": "12", "aptDong": "", "cdealType": "", "cdealDay": "", "dealingGbn": "중개거래"}


def test_molit_parse_paginate_cache_and_quota(tmp_path):
    kv = KV(tmp_path / "c.sqlite")
    sess = FakeSession([_xml([ITEM, {**ITEM, "dealDay": "4", "cdealType": "O", "cdealDay": "22.08.01"}], 3), _xml([{**ITEM, "dealDay": "5", "dealingGbn": "직거래"}], 3)])
    m = Molit("k%2Bk", kv, tmp_path, "http://x", daily_limit=5, session=sess)
    assert m.key == "k+k"
    rows = m.fetch_month("41590", "202207")
    assert len(rows) == 3 and rows[0]["price"] == 85000 and rows[0]["area"] == 84.97
    assert [r["cancelled"] for r in rows] == [False, True, False] and rows[2]["direct"] is True
    assert m.sync_month("41590", "202207") is True and m.sync_month("41590", "202207") is False  # 두 번째는 캐시
    assert len(m.read_month("41590", "202207")) == 3
    m2 = Molit("k", kv, tmp_path, "http://x", daily_limit=2, session=FakeSession([_xml([ITEM], 1)]))
    with pytest.raises(QuotaExceeded):
        for ym in ["202201", "202202", "202203", "202204"]:
            m2.fetch_month("41590", ym)


def test_molit_gateway_quota_error(tmp_path):
    err = b"<OpenAPI_ServiceResponse><cmmMsgHeader><errMsg>SERVICE ERROR</errMsg><returnAuthMsg>LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS_ERROR</returnAuthMsg><returnReasonCode>22</returnReasonCode></cmmMsgHeader></OpenAPI_ServiceResponse>"
    m = Molit("k", KV(tmp_path / "c.sqlite"), tmp_path, "http://x", session=FakeSession([err]))
    with pytest.raises(QuotaExceeded):
        m.fetch_month("41590", "202207")


def test_fallback_apt_seq():
    it = ET.fromstring("<item><aptNm>가나 아파트</aptNm><umdNm>동</umdNm><jibun>1</jibun><dealAmount>1,000</dealAmount><excluUseAr>59.9</excluUseAr><dealYear>2022</dealYear><dealMonth>1</dealMonth><dealDay>2</dealDay></item>")
    assert normalize_item(it, "41590", "202201")["apt_seq"] == "41590-동-1-가나"


# ------------------------------------------------------------------ git 추적 파일
def test_max_drawdown():
    rows = []
    for i, ym in enumerate(ym_range("202101", "202312")):
        p = 50000 + i * 1000 if ym <= "202206" else 50000 + 17 * 1000 - (i - 17) * 1500
        rows.append({"apt_seq": "x", "ym": ym, "area": 84.9, "price": p})
    dd = P.max_drawdown_pct(pd.DataFrame(rows), "x")
    assert -40 < dd < -15


def test_reb_households(tmp_path):
    from aptscreen.reb import Reb
    class R:
        status_code = 200
        def __init__(s, d): s.d = d
        def raise_for_status(s): pass
        def json(s): return {"data": s.d}
    class S:
        def get(s, url, params=None, timeout=None):
            return R([{"ADRES": "경기도 화성시 반송동 1001", "COMPLEX_NM1": "다른", "UNIT_CNT": 300},
                      {"ADRES": "경기도 화성시 반송동 100", "COMPLEX_NM1": "시범 A단지", "UNIT_CNT": 1200},
                      {"ADRES": "경기도 오산시 반송동 100", "COMPLEX_NM1": "A단지", "UNIT_CNT": 50}])
    r = Reb("k", KV(tmp_path / "c.sqlite"), session=S())
    assert r.households("경기도 화성시", "반송동", "100", "A단지") == 1200


def test_shuttle_regions(tmp_path, cfg):
    (tmp_path / "shuttle_regions.csv").write_text(
        "region,sgg_codes,umd_list,samsung,hynix\n화성 동탄,41590,반송동;석우동,많음,공식\n화성 향남,41590,향남읍,적음,\n", encoding="utf-8-sig")
    regs = P.load_shuttle_regions(tmp_path)
    kakao = world()
    rows = mk_trades("41590-4", "D단지-먼곳", "반송동", "400", 3) + mk_trades("41590-3", "C", "향남읍", "300", 3)
    trades = pd.DataFrame(rows)
    cx = P.build_complexes(trades, cfg); cx["households"] = 1500
    cfg["paths"]["data"] = str(tmp_path)
    sg = pd.DataFrame({"code": ["41590"], "name": ["경기도 화성시"]})
    m, ranked, _ = P.run_screen(cfg, trades, kakao, pd.DataFrame(columns=["company", "route", "stop_name", "lat", "lon", "dest"]),
                                sg, WP, complexes=cx, log=lambda *_: None)
    d = m[m["name"] == "D단지-먼곳"].iloc[0]
    assert d["shuttle_region"] == "화성 동탄" and d["region_rule"] == "shuttle_relaxed" and d["hyn_score"] == 1.0


def test_load_api_txt(tmp_path, monkeypatch):
    from aptscreen.cli import load_api_txt
    monkeypatch.chdir(tmp_path); monkeypatch.delenv("DATA_GO_KR_KEY", raising=False); monkeypatch.delenv("KAKAO_REST_KEY", raising=False)
    (tmp_path / "API.txt").write_text("[개발계정]x\n일반 인증키\n" + "a" * 64 + "\n\n카카오 \nREST API 키 : " + "b" * 32 + "\n", encoding="utf-8")
    load_api_txt()
    import os
    assert os.environ["DATA_GO_KR_KEY"] == "a" * 64 and os.environ["KAKAO_REST_KEY"] == "b" * 32


# ------------------------------------------------------------------ 관심 단지 v2 (지번 기준, 매매+전월세, HTML)
class FakeApi:
    """sync_month/read_month 만 흉내. data: {(sgg, ym): [rows]}"""
    def __init__(self, data): self.data, self.calls = data, []
    def sync_month(self, sgg, ym, force=False): self.calls.append((sgg, ym)); return True
    def read_month(self, sgg, ym): return list(self.data.get((sgg, ym), []))


def _sale(sgg, ym, d, price, jibun="100", area=84.9, floor="5", cancelled=False, name="A단지"):
    return {"sgg": sgg, "ym": ym, "apt_name": name, "umd": "반송동", "jibun": jibun, "area": area, "price": price,
            "date": f"{ym[:4]}-{ym[4:]}-{d:02d}", "floor": floor, "cancelled": cancelled, "direct": False}


def _rent(sgg, ym, d, dep, monthly=0, jibun="100", area=84.9, floor="7"):
    return {"sgg": sgg, "ym": ym, "apt_name": "A단지", "umd": "반송동", "jibun": jibun, "area": area, "deposit": dep,
            "monthly": monthly, "jeonse": monthly == 0, "date": f"{ym[:4]}-{ym[4:]}-{d:02d}", "floor": floor,
            "contract_type": "신규"}


def test_tracker_seed_update_summary_report(tmp_path, monkeypatch):
    from aptscreen import tracker as TR, report as RP
    from aptscreen.util import current_ym, shift_ym
    monkeypatch.chdir(tmp_path)
    cfg = json.loads(json.dumps(DEFAULTS)); cfg["period"]["start"] = shift_ym(current_ym(), -23)
    cand = pd.DataFrame([{"name": "A단지", "also_named": "A단지2차", "sgg": "41597", "sgg_name": "경기도 화성시 동탄구", "umd": "반송동",
                          "jibun": "100", "score": 90.0, "build_year": 2010, "households": 1000, "station_name": "동탄역",
                          "walk_m": 500, "school_name": "초", "school_m": 100, "shuttle_region": "화성 동탄", "dist_dsr_km": 4.2,
                          "x": 127.07, "y": 37.2}])
    wl = TR.init_watchlist(cfg, cand)
    assert wl.iloc[0]["lot_id"] == "41597-반송동-100" and wl.iloc[0]["names"] == "A단지|A단지2차"
    months = TR.seed_months(cfg)
    sale, rent = {}, {}
    for k, ym in enumerate(months):
        code = "41590" if k < 6 else "41597"           # 옛 코드에 과거 거래 (구 신설 시뮬레이션)
        sale[(code, ym)] = [_sale(code, ym, 10, 80000 + k * 500), _sale(code, ym, 11, 50000, jibun="999")]
        rent[(code, ym)] = [_rent(code, ym, 12, 48000 + k * 200), _rent(code, ym, 13, 10000, monthly=100)]
    TR.update(cfg, FakeApi(sale), FakeApi(rent), months, "seed", log=lambda *_: None)
    s = TR._read(Path("data/sale/41597-반송동-100.csv"), TR.SALE_COLS)
    assert len(s) == len(months) and (s["first_seen"] == "seed").all()   # 옛 코드 41590 분도 포함, 다른 지번 제외
    # 새 거래 + 취소 반영
    ym = current_ym()
    sale2 = {("41597", ym): [_sale("41597", ym, 10, 80000 + (len(months) - 1) * 500, cancelled=True), _sale("41597", ym, 20, 99000)]}
    res = TR.update(cfg, FakeApi(sale2), FakeApi({}), [ym], TR.today(), log=lambda *_: None)
    assert res["41597-반송동-100"] == (1, 0)
    s = TR._read(Path("data/sale/41597-반송동-100.csv"), TR.SALE_COLS)
    assert len(s) == len(months) + 1 and s[s["price"] == 99000]["first_seen"].iloc[0] == TR.today()
    assert s[s["date"] == f"{ym[:4]}-{ym[4:]}-10"]["cancelled"].iloc[0] and s[s["date"] == f"{ym[:4]}-{ym[4:]}-10"]["first_seen"].iloc[0] == "seed"
    sm = TR.compute_summary(cfg).iloc[0]
    assert sm["area_type"] == 85 and 0.4 < sm["jeonse_ratio"] < 0.8 and sm["sale_yoy"] > 0
    out = RP.build(cfg, "docs/index.html")
    h = out.read_text(encoding="utf-8")
    assert "A단지" in h and "9.90억" in h and "<svg" in h and "전세가율" in h


def test_bldg_lookup(tmp_path):
    from aptscreen.bldg import Bldg, split_jibun
    assert split_jibun("973-3") == ("0", "0973", "0003") and split_jibun("산12") == ("1", "0012", "0000")
    class R:
        def __init__(s, items): s.items = items; s.text = "{}"
        def raise_for_status(s): pass
        def json(s): return {"response": {"body": {"items": {"item": s.items}}}}
    class S:
        def __init__(s): s.calls = []
        def get(s, url, params=None, timeout=None):
            s.calls.append(url)
            if url.endswith("getBrRecapTitleInfo"):
                return R({"vlRat": "249.87", "bcRat": "15.2", "hhldCnt": "1842", "useAprDay": "19971120"})
            return R([])
    b = Bldg("k", KV(tmp_path / "c.sqlite"), session=S())
    x = b.lookup("4111710300", "973-3")
    assert x["far"] == 249.87 and x["hh_bldg"] == 1842 and x["src"] == "총괄표제부"


def test_center_separate_from_workplace(cfg):
    """반경은 center 기준, 직장 거리는 따로 기록."""
    kakao = world()
    rows = mk_trades("41590-1", "A단지", "반송동", "100", 3) + mk_trades("41590-4", "D단지", "반송동", "400", 3)
    trades = pd.DataFrame(rows)
    sg = pd.DataFrame({"code": ["41590"], "name": ["경기도 화성시"]})
    cx = P.build_complexes(trades, cfg); cx["households"] = 1500
    m, ranked, _ = P.run_screen(cfg, trades, kakao, pd.DataFrame(columns=["company", "route", "stop_name", "lat", "lon", "dest"]),
                                sg, WP, complexes=cx, log=lambda *_: None, center=(37.60, 127.07))
    d = m.set_index("name")
    assert d.loc["D단지", "dist_center_km"] < 1 and d.loc["D단지", "dist_dsr_km"] > 40
    assert d.loc["A단지", "fail"] == "outside_radius_no_shuttle"
    assert list(ranked["name"]) == ["D단지"]


def test_bldg_fill_survives_errors(tmp_path, cfg):
    from aptscreen.bldg import fill
    class K:
        def geocode(self, q): return {"b_code": "4111710300", "x": 1, "y": 1}
    class B:
        n = 0
        def lookup(self, b, j):
            B.n += 1
            if B.n == 1: raise ValueError("이상한 응답")
            return {"far": 200.0, "bcr": 15.0, "hh_bldg": 900.0, "use_apr": "", "src": "총괄표제부"}
    cfg["paths"]["data"] = str(tmp_path)
    wl = pd.DataFrame([{"lot_id": f"L{i}", "name": f"단지{i}", "sgg_name": "경기도 수원시 영통구", "umd": "영통동", "jibun": "1", "x": 1, "y": 1} for i in range(3)])
    out = fill(cfg, wl, K(), B(), log=lambda *_: None)
    assert list(out["src"]) == ["조회 실패", "총괄표제부", "총괄표제부"]


def test_molit_retries_transient_errors(tmp_path, monkeypatch):
    import time as _t
    monkeypatch.setattr(_t, "sleep", lambda *_: None)
    import requests as _rq
    class S:
        n = 0
        def get(self, url, params=None, timeout=None):
            S.n += 1
            if S.n < 3:
                raise _rq.ConnectionError("reset")
            return FakeResp(_xml([ITEM], 1))
    m = Molit("k", KV(tmp_path / "c.sqlite"), tmp_path, "http://x", session=S())
    assert len(m.fetch_month("41590", "202207")) == 1 and S.n == 3


def test_update_skips_failed_region(tmp_path, monkeypatch):
    from aptscreen import tracker as TR
    monkeypatch.chdir(tmp_path)
    cfg = json.loads(json.dumps(DEFAULTS))
    cand = pd.DataFrame([{"name": n, "also_named": "", "sgg": g, "sgg_name": "x", "umd": "반송동", "jibun": "100", "score": 90.0}
                         for n, g in (("A", "41597"), ("B", "41117"))])
    TR.init_watchlist(cfg, cand)
    class Bad(FakeApi):
        def sync_month(self, sgg, ym, force=False):
            if sgg == "41117":
                raise RuntimeError("일시 오류")
    ym = "202612"
    api = Bad({("41597", ym): [_sale("41597", ym, 3, 50000)]})
    res = TR.update(cfg, api, None, [ym], "2026-12-10", log=lambda *_: None)
    assert res["41597-반송동-100"] == (1, 0) and res["41117-반송동-100"] == (0, 0)


def test_update_stops_on_api_outage(tmp_path, monkeypatch):
    """API 장애(연속 실패) -> 남은 지역은 더 부르지 않고 받아둔 자료로 진행, 예외 없이 끝남."""
    from aptscreen import tracker as TR
    monkeypatch.chdir(tmp_path)
    cfg = json.loads(json.dumps(DEFAULTS))
    cand = pd.DataFrame([{"name": f"A{i}", "also_named": "", "sgg": g, "sgg_name": "x", "umd": "반송동", "jibun": str(100 + i), "score": 90.0}
                         for i, g in enumerate(("41597", "41117", "41135", "41131", "41133"))])
    TR.init_watchlist(cfg, cand)
    calls = []
    class Down(FakeApi):
        def sync_month(self, sgg, ym, force=False):
            calls.append(sgg)
            raise RuntimeError("연결 끊김")
    TR.update(cfg, Down({}), None, ["202612"], "2026-12-10", log=lambda *_: None)
    assert len(calls) == 3


def test_ring_score_and_anchor_overlap():
    rs = P.ring_score
    assert rs(5, [10, 20, 30]) == 1 and abs(rs(20, [10, 20, 30]) - 2 / 3) < 1e-9 and abs(rs(30, [10, 20, 30]) - 1 / 3) < 1e-9
    assert rs(35, [10, 20, 30]) == 0 and abs(rs(20, [10, 20]) - 0.5) < 1e-9
    A = [{"name": "a", "lat": 37.0, "lon": 127.0, "rings": [10, 20, 30], "weight": 1.0},
         {"name": "b", "lat": 37.2, "lon": 127.0, "rings": [10, 20, 30], "weight": 1.0}]
    mid = P.access_of(37.1, 127.0, A)      # 두 기준점 모두 ~11km
    edge = P.access_of(36.9, 127.0, A)     # a 11km, b 33km
    assert mid["n_in"] == 2 and edge["n_in"] == 1 and mid["access"] > edge["access"]


def test_multi_anchor_screen(cfg):
    kakao = world()
    rows = mk_trades("41590-1", "A단지", "반송동", "100", 3) + mk_trades("41590-4", "D단지", "반송동", "400", 3)
    trades = pd.DataFrame(rows)
    sg = pd.DataFrame({"code": ["41590"], "name": ["경기도 화성시"]})
    cx = P.build_complexes(trades, cfg); cx["households"] = 1500
    anchors = [{"name": "북", "lat": 37.60, "lon": 127.07, "rings": [10, 20], "weight": 1.0},
               {"name": "남", "lat": 37.21, "lon": 127.08, "rings": [10], "weight": 1.3}]
    m, ranked, funnel = P.run_screen(cfg, trades, kakao, pd.DataFrame(columns=["company", "route", "stop_name", "lat", "lon", "dest"]),
                                     sg, WP, complexes=cx, log=lambda *_: None, center=anchors)
    assert set(ranked["name"]) == {"A단지", "D단지"}        # 서로 다른 기준점 반경 안
    assert all(ranked["n_in"] == 1) and "기준점(북·남)" in funnel[2][0]


# ---------------------------------------------------------------- 정비사업
def test_redev_stage_and_link(tmp_path):
    import json as _j
    import pandas as pd
    from aptscreen import redev as RD
    assert RD.stage_of("조합설립인가")[1] == "조합설립"
    assert RD.stage_of("관리처분계획인가")[1] == "관리처분"
    assert RD.stage_of("착공")[0] == 0.9
    assert RD.city_key("서울", "강남구") == RD.wl_city_key("서울특별시 강남구")
    assert RD.city_key("경기도", "용인시 수지구") == RD.wl_city_key("경기도 용인시 수지구")

    class Resp:
        def __init__(self, code, d): self.status_code, self._d, self.text = code, d, str(d)
        def json(self): return self._d

    class Sess:
        def __init__(self, code=200): self.code = code
        def get(self, url, params=None, timeout=None):
            if "infuser" in url:
                return Resp(200, {"paths": {"/15160169/v1/uddi:abc": {}}})
            assert url.endswith("uddi:abc")
            if self.code != 200:
                return Resp(self.code, {"msg": "no"})
            return Resp(200, {"totalCount": 3, "data": [
                {"시도": "경기도", "시군구": "용인시 수지구", "구역명칭": "신정마을주공1단지 재건축", "현 사업추진단계": "조합설립인가", "사업유형": "재건축", "사업시행자": "조합", "공급 예정 세대수": "1,500"},
                {"시도": "경기도", "시군구": "용인시 수지구", "구역명칭": "풍덕천2구역", "현 사업추진단계": "관리처분인가", "사업유형": "재개발", "사업시행자": "조합", "공급 예정 세대수": ""},
                {"시도": "부산광역시", "시군구": "해운대구", "구역명칭": "우동3구역", "현 사업추진단계": "착공", "사업유형": "재개발"}]})

    class FakeKakao:
        def keyword(self, q):
            if "풍덕천2" in q:
                return [{"x": "127.095", "y": "37.322", "address_name": "경기 용인시 수지구 풍덕천동 1", "place_name": "풍덕천2구역"}]
            return []
        def geocode(self, q): return None

    cfg = {"paths": {"data": str(tmp_path)}}
    wl = pd.DataFrame({"sgg_name": ["경기도 용인시 수지구"]})
    st = RD.refresh(cfg, "k", None, wl, session=Sess(403))
    assert not st["ok"] and "활용신청" in st["msg"]
    st = RD.refresh(cfg, "k", FakeKakao(), wl, session=Sess())
    assert st["ok"] and st["n"] == 2 and st["located"] == 1
    lots = [{"name": "신정마을주공1", "names": "신정마을주공1", "sgg_name": "경기도 용인시 수지구", "lat": 37.3217, "lon": 127.0917}]
    zones, rst = RD.link(cfg, lots)
    rd = lots[0]["rd"]
    assert zones[rd["self"]]["group"] == "조합설립"
    assert len(rd["near"]) == 1 and zones[rd["near"][0]["i"]]["group"] == "관리처분"
    assert RD.lot_score(rd, zones) == 0.45
    # 7일 안에는 다시 받지 않음 (실패 세션이어도 예전 자료 유지)
    assert RD.refresh(cfg, "k", None, wl, session=Sess(500))["ok"]


def test_liquidity_rank_among_sufficient_peers(cfg):
    """표본 부족 단지는 비교 집단에서 빠지고, 충분한 단지끼리 순위 -> 약 절반이 등급외."""
    rows = []
    for i in range(1, 21):
        rows += mk_trades(f"41590-{i}", f"단지{i}", "반송동", str(i), 4 + i)      # 충분한 표본, 거래량 제각각
    for i in range(21, 41):
        rows += mk_trades(f"41590-{i}", f"소량{i}", "반송동", str(i), 1, start="202201", end="202201")   # 표본 부족
    cx = P.build_complexes(pd.DataFrame(rows), cfg)
    cx["households"] = 1000.0
    P.liquidity_stage(cx, cfg)
    ok = cx[cx["fail"].isna()]
    assert len(ok) == 20 and (cx.loc[cx["fail"].notna(), "fail"] == "few_trades").all()
    assert 8 <= ok["liq_ungraded"].sum() <= 11                 # 하위 절반
    assert (ok["liq_score"] >= 0.85).sum() <= 4                # 상위 15% 남짓만 1등급
