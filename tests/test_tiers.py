"""후보군 등급·광역버스 판정·이력 누적 오프라인 테스트."""
import pandas as pd

from aptscreen import tiers as T
from aptscreen.gbus import direct_bus
from aptscreen.osmroad import crossings
from aptscreen.util import DEFAULTS, _merge

CFG = _merge(DEFAULTS, {"workplace": {"lat": 37.2235, "lon": 127.0634},
                        "anchors": [{"name": "강남역", "lat": 37.4979, "lon": 127.0276},
                                    {"name": "시청역", "lat": 37.5657, "lon": 126.9769},
                                    {"name": "DSR", "use_workplace": True}]})


def test_station_grade_bus_one_step_worse():
    assert T.station_grade(700, None, CFG) == 1
    assert T.station_grade(1500, None, CFG) == 3
    assert T.station_grade(2500, None, CFG) == 4
    assert T.station_grade(2500, 300, CFG) == 2      # 정류장 300m*1.3 -> 1등급 +1
    assert T.station_grade(700, 100, CFG) == 1       # 역이 더 좋으면 역 등급
    assert T.station_grade(1100, 700, CFG) == 2      # 정류장 910m -> 2+1=3, 역 2 -> 2


def test_school_and_hh_grades():
    assert T.school_grade(120, 0, CFG) == 1
    assert T.school_grade(250, 1, CFG) == 2
    assert T.school_grade(500, 0, CFG) == 3
    assert T.school_grade(250, 2, CFG) == 3
    assert T.school_grade(120, float("nan"), CFG) == 1
    assert T.school_grade(None, None, CFG) == 4
    assert T.hh_grade(850, CFG) == 1 and T.hh_grade(720, CFG) == 2 and T.hh_grade(510, CFG) == 3
    assert T.hh_grade(400, CFG) is None and T.hh_grade(float("nan"), CFG) is None


def test_crossings():
    road = [{"id": 1, "tags": {"name": "중앙로"}, "geometry": [{"lat": 37.0, "lon": 127.001}, {"lat": 37.01, "lon": 127.001}]}]
    assert crossings((37.005, 127.0), (37.005, 127.002), road) == ["중앙로"]
    assert crossings((37.005, 127.0), (37.005, 127.0005), road) == []


class FakeGBus:
    def around(self, lat, lon):
        return [{"stationId": "S1", "stationName": "단지앞", "x": lon + 0.002, "y": lat}]

    def via(self, sid):
        return [{"routeId": "R1", "routeName": "M4108", "routeTypeCd": 14}, {"routeId": "R2", "routeName": "1", "routeTypeCd": 13}]

    def route_stations(self, rid):
        return [{"x": 127.0280, "y": 37.4975}] if rid == "R1" else [{"x": 126.9769, "y": 37.5657}]


def test_direct_bus_only_express_types():
    tg = [{"name": "강남역", "lat": 37.4979, "lon": 127.0276}, {"name": "시청역", "lat": 37.5657, "lon": 126.9769}]
    b = direct_bus(FakeGBus(), 37.2, 127.08, tg, CFG["bus"])
    assert b and b["targets"] == "강남역" and b["routes"] == "M4108" and 150 < b["stop_m"] < 200


def test_history_is_append_only(tmp_path):
    p = tmp_path / "h.csv"
    t1 = pd.DataFrame([{"lot_id": "a", "name": "A", "sgg_name": "x", "umd": "u", "tier": "1군"},
                       {"lot_id": "b", "name": "B", "sgg_name": "x", "umd": "u", "tier": "2군"}])
    T.update_history(p, t1, "2026-12-01")
    t2 = pd.DataFrame([{"lot_id": "a", "name": "A", "sgg_name": "x", "umd": "u", "tier": "2군"},
                       {"lot_id": "c", "name": "C", "sgg_name": "x", "umd": "u", "tier": "3군"}])
    h = T.update_history(p, t2, "2026-12-02").set_index("lot_id")
    assert set(h.index) == {"a", "b", "c"}
    assert h.at["b", "status"] == "미충족" and h.at["b", "last_seen"] == "2026-12-01"
    assert h.at["a", "tier"] == "2군" and h.at["a", "best_tier"] == "1군" and h.at["a", "first_seen"] == "2026-12-01"
    assert "2026-12-02:2군" in h.at["a", "tier_log"]


def test_redev_scenario_and_pnu():
    from aptscreen import redev_value as R
    assert R.pnu("1138010300", "180-12") == "1138010300101800012"
    sc = R.scenario(price=50000, land_ar=33, area=45, build_year=1990, land_won=8_000_000, newp=120000, years=6, cfg=R.DEFAULT)
    base = sc[1]
    assert abs(base["jongjeon"] - (33 * 8_000_000 * 0.85 / 1e4 + 45 * 1_500_000 * 0.1 / 1e4)) < 1
    assert base["burden"] == base["member"] - base["jongjeon"]
    assert sc[0]["ratio"] < sc[1]["ratio"] < sc[2]["ratio"]


def test_appendmerge_keeps_all_rows():
    from aptscreen.appendmerge import merge
    old = "lot_id,name,sgg_name,umd,first_seen,last_seen,first_tier,tier,best_tier,status,tier_log\n" \
          "a,A,x,u,2026-12-01,2026-12-05,1군,1군,1군,충족,2026-12-01:1군\nb,B,x,u,2026-12-01,2026-12-05,2군,2군,2군,충족,2026-12-01:2군\n"
    stale = "lot_id,name,sgg_name,umd,first_seen,last_seen,first_tier,tier,best_tier,status,tier_log\n" \
            "a,A,x,u,2026-12-01,2026-12-06,1군,2군,1군,충족,2026-12-01:1군 2026-12-06:2군\n"
    out = pd.read_csv(__import__("io").StringIO(merge("data/screen/candidates_history.csv", stale, old))).set_index("lot_id")
    assert set(out.index) == {"a", "b"}                       # 오래된 실행 결과가 b 를 지우지 못함
    assert out.at["a", "tier"] == "2군" and out.at["a", "best_tier"] == "1군"
    roads = merge("data/screen/school_roads.csv", "key,roads,names\nk1,0,\n", "key,roads,names\nk2,1,x로\n")
    assert "k1" in roads and "k2" in roads


def test_bldggeo_spread():
    from aptscreen.bldggeo import _centroid, spread
    c = _centroid({"type": "Polygon", "coordinates": [[[127.0, 37.0], [127.001, 37.0], [127.001, 37.001], [127.0, 37.001]]]})
    assert abs(c[0] - 37.0005) < 1e-6 and abs(c[1] - 127.0005) < 1e-6
    s = spread((37.0, 127.0), [(37.0, 127.0), (37.0, 127.002), (37.0, 127.004)], (37.0, 127.01))
    assert s["min"] < s["mid"] < s["max"] and abs(s["rep"] - s["max"]) < 1


def test_bldggeo_match_by_name():
    from aptscreen.bldggeo import VWorldBldg

    class KV0:
        d = {}
        def has(self, k): return k in self.d
        def get(self, k): return self.d[k]
        def set(self, k, v): self.d[k] = v
        def hit(self, *a): pass
    kv = KV0()
    kv.d["vwb2:37.00000,127.00000"] = [{"p": {"buld_nm": "롯데캐슬골드타운 101동"}, "c": [37.0, 127.0]},
                                      {"p": {"buld_nm": "성복초등학교"}, "c": [37.001, 127.0]}]
    vb = VWorldBldg("k", kv)
    assert vb.buildings(37.0, 127.0, "성복역롯데캐슬골드타운", "100") == [(37.0, 127.0)]


def test_osmbldg_name_then_fallback():
    from aptscreen.bldggeo import OSMBldg

    class KV0:
        def __init__(self, d): self.d = d
        def has(self, k): return k in self.d
        def get(self, k): return self.d[k]
        def set(self, k, v): self.d[k] = v
    feats = [{"c": [37.0, 127.0], "b": "apartments", "p": {"name": "롯데캐슬골드타운 101동"}},
             {"c": [37.0005, 127.0], "b": "apartments", "p": {"name": "롯데캐슬골드타운 102동"}},
             {"c": [37.001, 127.0], "b": "school", "p": {"name": "성복초등학교"}}]
    ob = OSMBldg(KV0({"osmb:37.00000,127.00000": feats}))
    d, how = ob.buildings(37.0, 127.0, "성복역롯데캐슬골드타운", 1000)
    assert how == "이름" and len(d) == 2
    ob2 = OSMBldg(KV0({"osmb:37.00000,127.00000": [{"c": [37.0 + i * 0.0003, 127.0], "b": "apartments", "p": {}} for i in range(4)]}))
    d2, how2 = ob2.buildings(37.0, 127.0, "아무단지", 900)
    assert how2 == "근사" and len(d2) == 4


def test_land_unit_prices():
    from aptscreen.redev_value import land_unit_prices
    rows = [{"sgg": "11440", "umd": "망원동", "jimok": "대", "area": 100.0, "price": 150000.0, "share": "", "cancelled": False}] * 3 + \
           [{"sgg": "11440", "umd": "망원동", "jimok": "전", "area": 100.0, "price": 1.0, "share": "", "cancelled": False},
            {"sgg": "11440", "umd": "망원동", "jimok": "대", "area": 100.0, "price": 1.0, "share": "지분", "cancelled": False}]
    umd, sgg = land_unit_prices(rows)
    assert umd[("11440", "망원동")] == 15_000_000          # 15억/100㎡ = 1,500만원/㎡
    assert "11440" not in sgg                               # 시군구는 5건 이상일 때만


def test_write_screen_all(tmp_path):
    from aptscreen.cli import write_screen_all
    cfg = {"paths": {"data": str(tmp_path)}}
    master = pd.DataFrame([{"name": "약수하이츠", "sgg": "11140", "umd": "신당동", "households": 2282, "fail": "low_liquidity", "x": 1}])
    write_screen_all(cfg, master)
    out = pd.read_csv(tmp_path / "screen" / "screen_all.csv")
    assert out.loc[0, "fail"] == "low_liquidity" and "x" not in out.columns
