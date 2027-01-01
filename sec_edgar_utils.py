#!/usr/bin/env python3
"""
Rate-limit-resilient SEC EDGAR (efts.sec.gov / data.sec.gov) & yfinance helpers.
Uses tenacity exponential backoff on 429/5xx and strict SEC User-Agent compliance.
"""

import time
from datetime import datetime
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

SEC_HEADERS = {
    "User-Agent": "ResearchAgent/1.0 (research@example.com)",
    "Accept-Encoding": "gzip, deflate",
}
ET = ZoneInfo("America/New_York")


class RateLimitError(Exception):
    pass


@retry(
    retry=retry_if_exception_type((RateLimitError, requests.exceptions.RequestException)),
    wait=wait_exponential(multiplier=2, min=2, max=45),
    stop=stop_after_attempt(5),
    reraise=True,
)
def sec_get_json(url: str, params: Optional[dict] = None) -> dict:
    """GET JSON from SEC EDGAR with 429/5xx exponential backoff."""
    time.sleep(0.12)  # Stay well below SEC 10 req/s cap
    resp = requests.get(url, headers=SEC_HEADERS, params=params, timeout=20)
    if resp.status_code in (429, 500, 502, 503, 504):
        raise RateLimitError(f"SEC HTTP {resp.status_code} for {url}")
    resp.raise_for_status()
    return resp.json()


def sec_get_company_tickers() -> Dict[str, str]:
    """Return {TICKER: CIK_10_DIGITS} from SEC company_tickers.json."""
    data = sec_get_json("https://www.sec.gov/files/company_tickers.json")
    out: Dict[str, str] = {}
    for entry in data.values():
        tk = str(entry.get("ticker", "")).strip().upper()
        cik = str(entry.get("cik_str", "")).zfill(10)
        if tk and cik != "0000000000":
            out[tk] = cik
    return out


def sec_get_submissions(cik: str) -> dict:
    """Fetch full company submissions JSON from data.sec.gov for a 10-digit CIK."""
    cik10 = str(cik).zfill(10)
    return sec_get_json(f"https://data.sec.gov/submissions/CIK{cik10}.json")


def efts_search_filings(
    forms: str,
    start_date: str,
    end_date: str,
    q: str = "",
    size: int = 100,
    start_offset: int = 0,
) -> dict:
    """Query SEC EDGAR EFTS full-text search API cleanly with backoff."""
    params = {
        "forms": forms,
        "dateRange": "custom",
        "startdt": start_date,
        "enddt": end_date,
        "from": start_offset,
        "size": size,
    }
    if q:
        params["q"] = q
    return sec_get_json("https://efts.sec.gov/LATEST/search-index", params=params)


def classify_edgar_session(acceptance_dt_str: str) -> str:
    """
    Convert SEC UTC acceptanceDateTime to America/New_York ET and classify:
      - 'BMO': < 09:30 ET (earliest entry = T Open)
      - 'INTRADAY': 09:30-16:00 ET (earliest daily-bar entry = T Close or T+1 Open)
      - 'AMC': >= 16:00 ET (earliest entry = T+1 Open)
    """
    dt_utc = datetime.fromisoformat(acceptance_dt_str.replace("Z", "+00:00"))
    dt_et = dt_utc.astimezone(ET)
    hm = dt_et.hour * 60 + dt_et.minute
    if hm < 9 * 60 + 30:
        return "BMO"
    if hm >= 16 * 60:
        return "AMC"
    return "INTRADAY"


@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    stop=stop_after_attempt(4),
    reraise=True,
)
def fetch_yfinance_ohlcv(tickers: List[str], start: str = "2021-10-01", end: str = "2026-12-31") -> pd.DataFrame:
    """Download daily OHLCV from yfinance with retry protection."""
    df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=True)
    if df is None or df.empty:
        raise RuntimeError("yfinance returned empty DataFrame")
    return df
