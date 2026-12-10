"""국토교통부 아파트 매매 실거래가 상세 자료 (공공데이터포털 15126468) 클라이언트.

- 시군구(LAWD_CD) x 계약월(DEAL_YMD) 단위로 호출하고 결과를 cache/molit/<sgg>/<yyyymm>.jsonl 로 보관.
- 지난 달들은 확정이므로 한 번만 받고, 최근 N개월은 신고 지연(계약 후 30일) 때문에 매번 다시 받음.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote

import requests

from .util import KV, QuotaExceeded, current_ym, norm_name, shift_ym, ym_range

OK_CODES = {"00", "000", "0"}


def _text(el: ET.Element, tag: str) -> str:
    v = el.findtext(tag)
    return v.strip() if v else ""


def normalize_item(el: ET.Element, sgg: str, ym: str) -> dict:
    """XML <item> 하나를 내부 표준 행으로 변환. 필드명이 일부 달라도 깨지지 않도록 방어적으로 작성."""
    name = _text(el, "aptNm")
    umd = _text(el, "umdNm")
    jibun = _text(el, "jibun")
    seq = _text(el, "aptSeq") or f"{sgg}-{umd}-{jibun}-{norm_name(name)}"
    amount = _text(el, "dealAmount").replace(",", "")
    area = _text(el, "excluUseAr")
    y, m, d = _text(el, "dealYear"), _text(el, "dealMonth"), _text(el, "dealDay")
    cancelled = bool(_text(el, "cdealType") or _text(el, "cdealDay"))
    return {
        "sgg": sgg,
        "ym": ym,
        "apt_seq": seq,
        "apt_name": name,
        "umd": umd,
        "jibun": jibun,
        "road": _text(el, "roadNm"),
        "build_year": _text(el, "buildYear"),
        "area": float(area) if area else None,
        "price": int(amount) if amount.isdigit() else None,
        "date": f"{int(y):04d}-{int(m):02d}-{int(d):02d}" if y and m and d else f"{ym[:4]}-{ym[4:]}-01",
        "floor": _text(el, "floor"),
        "dong": _text(el, "aptDong"),
        "cancelled": cancelled,
        "direct": _text(el, "dealingGbn") == "직거래",
    }


def _num(s: str) -> int | None:
    s = (s or "").replace(",", "").strip()
    return int(s) if s.lstrip("-").isdigit() else None


def normalize_rent(el: ET.Element, sgg: str, ym: str) -> dict:
    """아파트 전월세 실거래(RTMSDataSvcAptRent) <item> -> 표준 행. 월세 0 이면 전세."""
    y, m, d = _text(el, "dealYear"), _text(el, "dealMonth"), _text(el, "dealDay")
    area = _text(el, "excluUseAr")
    monthly = _num(_text(el, "monthlyRent")) or 0
    return {
        "sgg": sgg,
        "ym": ym,
        "apt_name": _text(el, "aptNm"),
        "umd": _text(el, "umdNm"),
        "jibun": _text(el, "jibun"),
        "build_year": _text(el, "buildYear"),
        "area": float(area) if area else None,
        "deposit": _num(_text(el, "deposit")),
        "monthly": monthly,
        "jeonse": monthly == 0,
        "date": f"{int(y):04d}-{int(m):02d}-{int(d):02d}" if y and m and d else f"{ym[:4]}-{ym[4:]}-01",
        "floor": _text(el, "floor"),
        "contract_type": _text(el, "contractType"),   # 신규 / 갱신 (2021-06 이후)
        "pre_deposit": _num(_text(el, "preDeposit")),
    }


RENT_URL = "https://apis.data.go.kr/1613000/RTMSDataSvcAptRent/getRTMSDataSvcAptRent"


class Molit:
    def __init__(self, key: str, kv: KV, cache_dir: str | Path, url: str, daily_limit: int = 9000,
                 session: requests.Session | None = None, kind: str = "trade"):
        self.key = unquote(key) if "%" in key else key  # 인코딩 키/디코딩 키 모두 허용
        self.kv = kv
        self.kind = kind
        self.normalize = normalize_rent if kind == "rent" else normalize_item
        self.root = Path(cache_dir) / ("molit_rent" if kind == "rent" else "molit")
        self.url = url
        self.limit = daily_limit
        self.s = session or requests.Session()

    # ---- 저수준 호출
    def _call(self, sgg: str, ym: str, page: int, rows: int = 1000) -> ET.Element:
        import time
        last = None
        for attempt in range(4):   # 일시 오류(접속 끊김, 5xx, 깨진 응답)는 5/15/45초 쉬고 재시도
            self.kv.hit("molit_rent" if self.kind == "rent" else "molit", self.limit)
            try:
                r = self.s.get(
                    self.url,
                    params={"serviceKey": self.key, "LAWD_CD": sgg, "DEAL_YMD": ym, "pageNo": page, "numOfRows": rows},
                    timeout=30,
                )
                if getattr(r, "status_code", 200) >= 500:
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                root = ET.fromstring(r.content)
                break
            except (requests.RequestException, ET.ParseError) as e:
                last = e
                if attempt < 3:
                    time.sleep(5 * 3 ** attempt)
        else:
            raise RuntimeError(f"실거래 API 일시 오류 {sgg} {ym}: {last}")
        if root.tag == "OpenAPI_ServiceResponse":  # 게이트웨이 단계 오류
            msg = (root.findtext(".//returnAuthMsg") or "") + " " + (root.findtext(".//errMsg") or "")
            reason = root.findtext(".//returnReasonCode") or ""
            if reason == "22" or "LIMITED" in msg.upper():
                raise QuotaExceeded("molit(공공데이터포털)")
            raise RuntimeError(f"공공데이터포털 오류 {reason}: {msg.strip()} (활용신청/키/승인 상태를 확인하세요)")
        code = (root.findtext(".//resultCode") or "").strip()
        if code and code not in OK_CODES:
            raise RuntimeError(f"실거래 API 오류 {code}: {root.findtext('.//resultMsg')}")
        return root

    def fetch_month(self, sgg: str, ym: str) -> list[dict]:
        out, page = [], 1
        while True:
            root = self._call(sgg, ym, page)
            items = root.findall(".//item")
            out.extend(self.normalize(it, sgg, ym) for it in items)
            total = int(root.findtext(".//totalCount") or 0)
            if not items or len(out) >= total:
                return out
            page += 1

    # ---- 캐시 계층
    def month_path(self, sgg: str, ym: str) -> Path:
        return self.root / sgg / f"{ym}.jsonl"

    def read_month(self, sgg: str, ym: str) -> list[dict]:
        p = self.month_path(sgg, ym)
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]

    def sync_month(self, sgg: str, ym: str, force: bool = False) -> bool:
        """캐시에 없거나 force 이면 호출. 실제로 호출했으면 True."""
        p = self.month_path(sgg, ym)
        if p.exists() and not force:
            return False
        rows = self.fetch_month(sgg, ym)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        tmp.replace(p)  # 중간에 끊겨도 반쪽짜리 파일이 남지 않도록
        return True

    def sync_range(self, sgg: str, start: str, end: str | None = None, refresh_recent: int = 3,
                   log=print) -> int:
        end = end or current_ym()
        recent_from = shift_ym(current_ym(), -(refresh_recent - 1))
        calls = 0
        for ym in ym_range(start, end):
            if self.sync_month(sgg, ym, force=ym >= recent_from):
                calls += 1
        log(f"  {sgg}: {calls}개월 갱신")
        return calls
