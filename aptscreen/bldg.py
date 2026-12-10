"""건축물대장(국토교통부 건축HUB 건축물대장정보 서비스, data.go.kr 15134735) — 단지별 용적률·건폐율·세대수·사용승인일.

1) 카카오 주소검색으로 '시군구 법정동 지번' -> 법정동코드(10자리)
2) 총괄표제부(getBrRecapTitleInfo): 단지 전체 용적률(vlRat)·건폐율(bcRat)·세대수(hhldCnt)·사용승인일(useAprDay)
3) 총괄표제부가 없으면 표제부(getBrTitleInfo)의 동별 값으로 대체(세대수 합, 용적률 최댓값)
결과: data/building.csv (lot_id, b_code, far, bcr, hh_bldg, use_apr, src)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import requests

from .util import KV, QuotaExceeded

BASE = "https://apis.data.go.kr/1613000/BldRgstHubService"
COLS = ["lot_id", "b_code", "far", "bcr", "hh_bldg", "use_apr", "src"]


def split_jibun(jibun: str) -> tuple[str, str, str]:
    """'973-3' -> ('0', '0973', '0003'), '산12' -> ('1', '0012', '0000')"""
    j = str(jibun).strip()
    plat = "1" if j.startswith("산") else "0"
    m = re.match(r"산?\s*(\d+)(?:-(\d+))?", j)
    if not m:
        return plat, "", ""
    return plat, f"{int(m.group(1)):04d}", f"{int(m.group(2) or 0):04d}"


def _f(v):
    try:
        x = float(v)
        return x if x > 0 else None
    except (TypeError, ValueError):
        return None


class Bldg:
    def __init__(self, key: str, kv: KV, daily_limit: int = 9000, session: requests.Session | None = None):
        self.key = unquote(key) if "%" in key else key
        self.kv = kv
        self.limit = daily_limit
        self.s = session or requests.Session()

    def _get(self, op: str, params: dict) -> list[dict]:
        ck = "bldg:" + op + json.dumps(params, sort_keys=True)
        if self.kv.has(ck):
            return self.kv.get(ck)
        self.kv.hit("bldg", self.limit)
        import time
        for k, wait in enumerate((0, 5, 15, 30)):   # 일시 오류(타임아웃·5xx·빈 응답)는 잠시 뒤 다시
            time.sleep(wait)
            try:
                r = self.s.get(f"{BASE}/{op}", params={"serviceKey": self.key, "_type": "json", "numOfRows": 100, "pageNo": 1, **params}, timeout=30)
                if getattr(r, "status_code", 200) >= 500 or not r.text.strip():
                    raise requests.RequestException(f"HTTP {r.status_code}")
                break
            except requests.RequestException:
                if k == 3:
                    raise
        r.raise_for_status()
        txt = r.text.strip()
        if txt.startswith("<"):  # 게이트웨이 오류는 XML 로 옴
            msg = re.findall(r"<(?:returnAuthMsg|errMsg|resultMsg)>([^<]*)<", txt)
            raise RuntimeError(f"건축물대장 API 오류: {' / '.join(msg) or txt[:200]} (공공데이터포털 '건축HUB_건축물대장정보 서비스' 활용신청 확인)")
        try:
            data = r.json()
        except ValueError:
            raise RuntimeError(f"건축물대장 API 응답 해석 실패: {txt[:200]}")
        resp = data.get("response") or {}
        code = str((resp.get("header") or {}).get("resultCode", "00"))
        if code not in ("00", "0", "000"):
            raise RuntimeError(f"건축물대장 API 오류 {code}: {(resp.get('header') or {}).get('resultMsg')}")
        body = resp.get("body") or {}
        items = body.get("items") or {}
        items = items.get("item", []) if isinstance(items, dict) else items
        items = [items] if isinstance(items, dict) else (items or [])
        self.kv.set(ck, items)
        return items

    def lookup(self, b_code: str, jibun: str) -> dict:
        plat, bun, ji = split_jibun(jibun)
        p = {"sigunguCd": b_code[:5], "bjdongCd": b_code[5:10], "platGbCd": plat, "bun": bun, "ji": ji}
        recap = [x for x in self._get("getBrRecapTitleInfo", p)]
        if recap:
            x = max(recap, key=lambda r: _f(r.get("hhldCnt")) or 0)
            return {"far": _f(x.get("vlRat")), "bcr": _f(x.get("bcRat")), "hh_bldg": _f(x.get("hhldCnt")),
                    "use_apr": str(x.get("useAprDay") or "")[:8], "src": "총괄표제부"}
        title = [x for x in self._get("getBrTitleInfo", p) if "공동주택" in str(x.get("mainPurpsCdNm", "")) or _f(x.get("hhldCnt"))]
        if title:
            hh = sum(_f(x.get("hhldCnt")) or 0 for x in title)
            fars = [_f(x.get("vlRat")) for x in title if _f(x.get("vlRat"))]
            aprs = sorted(str(x.get("useAprDay") or "")[:8] for x in title if x.get("useAprDay"))
            return {"far": max(fars) if fars else None, "bcr": None, "hh_bldg": hh or None,
                    "use_apr": aprs[0] if aprs else "", "src": "표제부"}
        return {"far": None, "bcr": None, "hh_bldg": None, "use_apr": "", "src": "없음"}


def fill(cfg: dict, wl: pd.DataFrame, kakao, bldg: Bldg, log=print) -> pd.DataFrame:
    p = Path(cfg["paths"]["data"]) / "building.csv"
    have = pd.read_csv(p, dtype={"lot_id": str, "b_code": str}, encoding="utf-8-sig") if p.exists() else pd.DataFrame(columns=COLS)
    done = set(have.loc[have["src"].isin(["총괄표제부", "표제부"]), "lot_id"]) if len(have) else set()
    rows = [r.to_dict() for _, r in have.iterrows() if r["lot_id"] in done]
    errors = 0
    for _, lot in wl.iterrows():
        if lot["lot_id"] in done:
            continue
        # 단지 하나의 실패(응답 형식, 일시 오류 등)가 전체를 멈추지 않도록 단지별로 처리
        try:
            g = kakao.geocode(f"{lot['sgg_name']} {lot['umd']} {lot['jibun']}")
            b = (g or {}).get("b_code", "")
            if not b and pd.notna(lot.get("x")):
                b = kakao.b_code(float(lot["x"]), float(lot["y"]))
            if not b:
                rows.append({"lot_id": lot["lot_id"], "b_code": "", "src": "주소변환 실패"})
                continue
            info = bldg.lookup(b, lot["jibun"])
            errors = 0
        except QuotaExceeded as e:
            log(f"  [중단] {e}")
            break
        except Exception as e:  # noqa: BLE001
            errors += 1
            log(f"  [건너뜀] {lot['name']}: {type(e).__name__}: {str(e)[:200]}")
            rows.append({"lot_id": lot["lot_id"], "b_code": "", "src": "조회 실패"})
            if errors >= 10:
                log("  [중단] 연속 10건 실패 - 건축물대장 API 상태/활용신청을 확인하세요")
                break
            continue
        rows.append({"lot_id": lot["lot_id"], "b_code": b, **info})
        log(f"  {lot['name']}: 용적률 {info['far']} / 세대 {info['hh_bldg']} ({info['src']})")
    out = pd.DataFrame(rows, columns=COLS)
    out.to_csv(p, index=False, encoding="utf-8-sig")
    return out
