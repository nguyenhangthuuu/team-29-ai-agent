# src/pipeline/etf_stats.py
"""
ETF Universe Institutional Statistics Hub.
Calculates 6 standardized financial performance and risk metrics across all 50 UCITS ETFs
strictly anchored to Day T-1 Close (as_of_date) with an official 0:00 CET timestamp.
Includes tooltip definitions for interactive newbie guidance.
"""

import os
from datetime import date, timedelta
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np

from src.pipeline.etf_universe import ETF_UNIVERSE, ETFMeta

METRIC_TOOLTIPS = {
    "return_pa": {
        "title": "Return % p.a. (CAGR)",
        "definition": "Compound Annual Growth Rate computed across the trailing 252 sessions, reflecting annualized capital growth."
    },
    "change_prev_window": {
        "title": "Since Prev Window",
        "definition": "Percentage and EUR price change from the previous QDC trading window's execution price (Mon/Thu T-1 Close) to the current session's T-1 Close."
    },
    "price_trend_30d": {
        "title": "30-Day Price Trend",
        "definition": "Trailing 30-session price trajectory sparkline and percentage change, indicating short-term momentum."
    },
    "volatility_pa": {
        "title": "Volatility % p.a.",
        "definition": "Annualized standard deviation of daily log returns (scaled by sqrt(252)), quantifying price dispersion."
    },
    "max_drawdown": {
        "title": "Max Drawdown %",
        "definition": "Maximum peak-to-trough capital decline over the trailing 252 sessions, indicating worst-case tail risk."
    },
    "sharpe_ratio": {
        "title": "Sharpe Ratio (Rf = 2.5%)",
        "definition": "Risk-adjusted excess return over the European risk-free benchmark rate (2.5%). Values > 1.0 indicate attractive risk-adjusted performance."
    },
    "momentum_6m": {
        "title": "6-Month Momentum %",
        "definition": "Cumulative price return over trailing 126 trading sessions (~6 months), measuring medium-term trend persistence."
    }
}


def _previous_qdc_trading_window(trading_date_str: str) -> date:
    """
    Returns the most recent official QDC trading window (Monday=0 or Thursday=3)
    strictly prior to `trading_date_str`.
    """
    cur = date.fromisoformat(str(trading_date_str)[:10]) - timedelta(days=1)
    while cur.weekday() not in (0, 3):
        cur -= timedelta(days=1)
    return cur


def calculate_etf_universe_stats(
    prices_df: pd.DataFrame,
    as_of_date: str,
    trading_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Computes core institutional metrics for all 50 ETFs as of as_of_date Close,
    including price change since the previous QDC trading window (Mon/Thu).
    Strictly zero lookahead: only data on or before as_of_date is used.
    """
    if not isinstance(prices_df.index, pd.DatetimeIndex):
        prices_df.index = pd.to_datetime(prices_df.index)

    date_slice = prices_df.loc[:as_of_date]
    if date_slice.empty:
        return {
            "as_of_date": as_of_date,
            "trading_date": trading_date or as_of_date,
            "prev_window_date": None,
            "last_updated_cet": f"{as_of_date} 00:00 CET",
            "metrics": [],
            "statistics": [],
            "tooltips": METRIC_TOOLTIPS
        }

    # Resolve reference trading window T and previous QDC trading window (Mon/Thu < T)
    if trading_date:
        ref_trading_str = str(trading_date)[:10]
    else:
        next_bday = pd.Timestamp(as_of_date) + pd.offsets.BDay(1)
        ref_trading_str = str(next_bday.date())
    prev_window_dt = _previous_qdc_trading_window(ref_trading_str)
    prev_window_str = str(prev_window_dt)
    prev_window_ts = pd.Timestamp(prev_window_str)

    meta_map = {e.ticker: e for e in ETF_UNIVERSE}
    stats_list = []

    for ticker in prices_df.columns:
        meta = meta_map.get(ticker)
        col_series = date_slice[ticker].dropna()
        if col_series.empty or len(col_series) < 10:
            continue

        latest_price = float(col_series.iloc[-1])
        latest_price_date = str(col_series.index[-1].date())
        n_days = len(col_series)

        # 0. Price change & sparkline history since previous QDC trading window (its T-1 execution close < prev_window_ts)
        prior_win_series = col_series.loc[col_series.index < prev_window_ts]
        if not prior_win_series.empty:
            prev_win_price = float(prior_win_series.iloc[-1])
            prev_win_price_ts = prior_win_series.index[-1]
            prev_win_price_date = str(prev_win_price_ts.date())
            change_prev_window_eur = round(latest_price - prev_win_price, 2)
            change_prev_window_pct = round(
                ((latest_price - prev_win_price) / max(1e-6, prev_win_price)) * 100.0, 2
            )
            prev_win_slice = col_series.loc[prev_win_price_ts:]
            if len(prev_win_slice) < 2:
                prev_win_slice = col_series.tail(2)
        else:
            prev_win_price = latest_price
            prev_win_price_date = latest_price_date
            change_prev_window_eur = 0.0
            change_prev_window_pct = 0.0
            prev_win_slice = col_series.tail(2)

        p_history_prev_window = [
            {"date": str(d.date()), "price": round(float(p), 4)}
            for d, p in prev_win_slice.items()
        ]

        # 1. 30-Day & 60-Day Trend & Price Change
        recent_30 = col_series.tail(30)
        p_history = [
            {"date": str(d.date()), "price": round(float(p), 4)}
            for d, p in recent_30.items()
        ]
        if len(recent_30) >= 2:
            change_30d = round(((recent_30.iloc[-1] - recent_30.iloc[0]) / recent_30.iloc[0]) * 100, 2)
        else:
            change_30d = 0.0

        recent_60 = col_series.tail(60)
        p_history_60 = [
            {"date": str(d.date()), "price": round(float(p), 4)}
            for d, p in recent_60.items()
        ]
        if len(recent_60) >= 2:
            change_60d = round(((recent_60.iloc[-1] - recent_60.iloc[0]) / recent_60.iloc[0]) * 100, 2)
        else:
            change_60d = change_30d

        # 2. Return % p.a. (CAGR over min(252, n_days))
        eval_window = min(252, n_days)
        window_series = col_series.tail(eval_window)
        p_start = float(window_series.iloc[0])
        p_end = float(window_series.iloc[-1])
        
        if p_start > 0 and eval_window > 20:
            cagr = ((p_end / p_start) ** (252.0 / eval_window)) - 1.0
            return_pa_pct = round(cagr * 100, 2)
        else:
            return_pa_pct = 0.0

        # 3. Volatility % p.a.
        log_rets = np.log(col_series / col_series.shift(1)).dropna()
        recent_vol_series = log_rets.tail(min(252, len(log_rets)))
        if len(recent_vol_series) >= 20:
            ann_vol = float(recent_vol_series.std() * np.sqrt(252) * 100)
            volatility_pa_pct = round(ann_vol, 2)
        else:
            volatility_pa_pct = 15.0

        # 4. Max Drawdown % (over 252 sessions)
        cummax = window_series.cummax()
        drawdowns = (window_series / cummax) - 1.0
        max_dd_pct = round(float(drawdowns.min() * 100), 2)

        # 5. Sharpe Ratio (Rf = 2.5%)
        rf_rate = 0.025
        if volatility_pa_pct > 0.5:
            sharpe = ( (return_pa_pct / 100.0) - rf_rate ) / (volatility_pa_pct / 100.0)
            sharpe_ratio = round(float(sharpe), 2)
        else:
            sharpe_ratio = 0.0

        # 6. 6-Month Momentum (ROC & sparkline over 126 sessions)
        mom_window = min(126, n_days)
        recent_6m = col_series.tail(mom_window)
        p_history_6m = [
            {"date": str(d.date()), "price": round(float(p), 4)}
            for d, p in recent_6m.items()
        ]
        if mom_window >= 20:
            p_mom_start = float(recent_6m.iloc[0])
            momentum_6m_pct = round(((latest_price - p_mom_start) / max(0.0001, p_mom_start)) * 100, 2)
        else:
            momentum_6m_pct = change_30d

        stats_list.append({
            "ticker": ticker,
            "full_name": meta.full_name if meta else ticker,
            "isin": meta.isin if meta else "N/A",
            "theme": meta.theme if meta else "General",
            "is_leveraged": bool(meta.is_leveraged_or_short) if meta else False,
            "latest_close_price": round(latest_price, 4),
            "latest_close_date": latest_price_date,
            "prev_window_date": prev_window_str,
            "prev_window_price_date": prev_win_price_date,
            "prev_window_price": round(prev_win_price, 4),
            "price_history_prev_window": p_history_prev_window,
            "change_prev_window_pct": change_prev_window_pct,
            "change_prev_window_eur": change_prev_window_eur,
            "return_pa_pct": return_pa_pct,
            "price_history_30d": p_history,
            "change_30d_pct": change_30d,
            "price_history_60d": p_history_60,
            "change_60d_pct": change_60d,
            "price_history_6m": p_history_6m,
            "volatility_pa_pct": volatility_pa_pct,
            "max_drawdown_pct": max_dd_pct,
            "sharpe_ratio": sharpe_ratio,
            "momentum_6m_pct": momentum_6m_pct
        })

    # Sort descending by 6-month momentum
    stats_list.sort(key=lambda x: x["momentum_6m_pct"], reverse=True)

    return {
        "as_of_date": as_of_date,
        "trading_date": ref_trading_str,
        "prev_window_date": prev_window_str,
        "last_updated_cet": f"{as_of_date} 00:00 CET",
        "total_etfs": len(stats_list),
        "tooltips": METRIC_TOOLTIPS,
        "statistics": stats_list
    }
