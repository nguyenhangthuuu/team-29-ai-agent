# src/pipeline/ex_dividend.py
"""
Ex-Dividend Risk Guard for QDC Fall 2026 (Belfius ReBel x QuantumBlack).
Per Official QDC FAQ Q11:
  "No, dividends will not be credited to your cash balance: portfolios are valued
   at closing prices only. You might, however, want to consider the impact on ETF
   prices when they go ex-dividend."

This module monitors all 8 Distributing (DIST) UCITS ETFs in the 50-ETF universe,
inspects historical December ex-dividend distributions from Yahoo Finance (cached 24h),
and surfaces actionable warnings before live order submission (Dec 7 - Dec 21, 2026).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import yfinance as yf

from src.pipeline.etf_universe import ETF_UNIVERSE, ETFMeta

EX_DIV_CACHE_FILE = Path("data/ex_dividend_schedule_cache.json")
CACHE_TTL_SECONDS = 86400  # 24 hours

_MEMORY_CACHE: Dict[str, Any] = {}
_MEMORY_CACHE_TS: float = 0.0

DIST_ETFS: List[ETFMeta] = [
    e for e in ETF_UNIVERSE if getattr(e, "distribution_policy", "ACC").upper() == "DIST"
]
DIST_TICKER_SET = {e.ticker for e in DIST_ETFS}


def _fetch_single_etf_div_profile(etf: ETFMeta) -> Dict[str, Any]:
    """Fetches historical dividend schedule for a single DIST ETF via yfinance."""
    dec_dates: List[str] = []
    recent_dates: List[str] = []
    avg_drop_pct = 0.0
    last_div_eur = 0.0

    try:
        t = yf.Ticker(etf.yf_symbol)
        divs = t.dividends
        hist = t.history(period="3y", auto_adjust=False)
        close_s = hist["Close"].dropna() if not hist.empty and "Close" in hist.columns else None

        if divs is not None and not divs.empty:
            # Inspect last 3 years of dividends
            divs_tail = divs.tail(16)
            drops: List[float] = []
            for dt, amt in divs_tail.items():
                dt_str = str(dt.date())
                amt_val = float(amt)
                if amt_val <= 0:
                    continue
                recent_dates.append(f"{dt_str} (€{amt_val:.2f})")
                last_div_eur = amt_val
                if dt.month == 12:
                    dec_dates.append(f"{dt_str} (€{amt_val:.2f})")
                if close_s is not None and not close_s.empty:
                    # Estimate dividend drop % using nearest closing price
                    try:
                        sub = close_s.loc[:dt_str]
                        p_ref = float(sub.iloc[-1]) if not sub.empty else float(close_s.iloc[-1])
                        if p_ref > 0:
                            drops.append((amt_val / p_ref) * 100.0)
                    except Exception:
                        pass
            if drops:
                avg_drop_pct = round(sum(drops[-4:]) / len(drops[-4:]), 2)
    except Exception:
        pass

    has_dec_history = len(dec_dates) > 0
    risk_level = "HIGH_DEC_RISK" if has_dec_history else "DIST_MONITOR"

    if has_dec_history:
        advisory = (
            f"EX-DIVIDEND ALERT (QDC FAQ Q11): {etf.ticker} is a Distributing ETF with historical "
            f"December ex-dividend payouts ({', '.join(dec_dates[-2:])}, est. price drop ~{avg_drop_pct:.2f}%). "
            f"Dividends are NOT credited to cash in QDC — verify ex-div date before holding through Dec 7-21."
        )
    else:
        advisory = (
            f"DISTRIBUTING ETF NOTICE (QDC FAQ Q11): {etf.ticker} distributes cash dividends "
            f"(no recent Dec payout recorded; est. payout ~{avg_drop_pct:.2f}%). "
            f"Confirm on justETF that no ex-dividend date falls in Dec 7-23."
        )

    return {
        "ticker": etf.ticker,
        "isin": etf.isin,
        "yf_symbol": etf.yf_symbol,
        "full_name": etf.full_name,
        "exchange": etf.exchange,
        "distribution_policy": "DIST",
        "risk_level": risk_level,
        "has_december_ex_div_history": has_dec_history,
        "historical_dec_ex_divs": dec_dates[-3:],
        "recent_ex_divs": recent_dates[-4:],
        "last_dividend_eur": round(last_div_eur, 4),
        "estimated_ex_div_drop_pct": avg_drop_pct,
        "advisory": advisory,
    }


def get_ex_dividend_calendar(force_refresh: bool = False) -> Dict[str, Dict[str, Any]]:
    """
    Returns ex-dividend risk profiles for all 8 DIST ETFs (cached in RAM and on disk for 24h).
    Mapping: ticker -> profile dict.
    """
    global _MEMORY_CACHE, _MEMORY_CACHE_TS
    now_ts = time.time()

    if not force_refresh and _MEMORY_CACHE and (now_ts - _MEMORY_CACHE_TS) < CACHE_TTL_SECONDS:
        return _MEMORY_CACHE

    if not force_refresh and EX_DIV_CACHE_FILE.exists():
        try:
            if (now_ts - EX_DIV_CACHE_FILE.stat().st_mtime) < CACHE_TTL_SECONDS:
                with open(EX_DIV_CACHE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and len(data) == len(DIST_ETFS):
                    _MEMORY_CACHE = data
                    _MEMORY_CACHE_TS = now_ts
                    return data
        except Exception:
            pass

    calendar: Dict[str, Dict[str, Any]] = {}
    for etf in DIST_ETFS:
        calendar[etf.ticker] = _fetch_single_etf_div_profile(etf)

    try:
        EX_DIV_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(EX_DIV_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(calendar, f, indent=2)
    except Exception:
        pass

    _MEMORY_CACHE = calendar
    _MEMORY_CACHE_TS = now_ts
    return calendar


def get_ticker_ex_div_alert(ticker: str) -> Optional[Dict[str, Any]]:
    """Returns the Ex-Dividend alert dict if ticker is a DIST ETF, else None."""
    if ticker not in DIST_TICKER_SET:
        return None
    cal = get_ex_dividend_calendar()
    return cal.get(ticker)
