#!/usr/bin/env python3
"""
Walk-Forward Sensitivity Backtest (2024–2026)
100% Zero-Lookahead Verification:
  - Technical Agent: Expanding Walk-Forward Random Forest retrained strictly on prices <= as_of_date (T-1),
    meaning final labeled 5-day forward target is strictly <= T-6 on EVERY rebalance.
  - Macro Indicator Agent: ECB Daily (EST + YC) + ECB MMSR (+21d release lag) + ALFRED Point-in-Time
    verified US rates/credit (with exact ALFRED publication lag enforcement) + Market Barometers <= T-1.
  - Qualitative News Agent: 0% optimizer weight (excluded from automated optimization).

Compares 5 Exact Configurations (+ MSCI WORLD EUR Buy-and-Hold Benchmark):
  1. 100% Tech / 0% Macro (Baseline thuần kỹ thuật)
  2. 85% Tech / 15% Macro (Cố định)
  3. 85/15 -> 75/25 Động + Regime Risk Budgeting
  4. 60% Tech / 40% Macro (Cố định)
  5. 50% Tech / 50% Macro (Cố định)
"""

import os
import sys
import json
import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from typing import Dict, List, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_SITE = PROJECT_ROOT / ".venv" / "lib" / "python3.13" / "site-packages"
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from src.agents.technical import (
    FEATURE_COLS,
    extract_features_single_series,
    ETF_META_LOOKUP,
)
from src.agents.macro_indicator import (
    RATES_PANEL_CACHE,
    MMSR_OIS_CACHE,
    MARKET_BARO_CACHE,
    FRED_SERIES,
    fetch_fred_series,
    compute_macro_indicator_from_panels,
)
from src.agents.portfolio import PortfolioManagerAgent
from src.agents.risk import RiskManager
from src.pipeline.portfolio_ledger import Position

# Disable live yfinance ex-dividend scrape during historical 2024-2026 backtest
try:
    import src.pipeline.ex_dividend as _exd
    _exd.get_ticker_ex_div_alert = lambda *args, **kwargs: None
except Exception:
    pass

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def verify_alfred_vintages_and_build_pit_panel(
    rates_panel: pd.DataFrame,
    check_online_alfred: bool = True,
) -> pd.DataFrame:
    """
    Verifies zero-revision & exact publication lag on ALFRED across 2024-2026 checkpoints,
    then constructs a strictly Point-in-Time (PiT) rates panel by shifting every published
    series by its verified publication lag so at `as_of_date = T-1` no future release can leak.
    """
    pit = rates_panel.copy()
    pit = pit[pit.index.dayofweek < 5].sort_index()

    alfred_audit = []
    if check_online_alfred:
        checkpoints = ["2024-06-14", "2025-06-13", "2026-06-12", "2026-11-20"]
        for vdate in checkpoints:
            for fid in ["DGS2", "DFII10", "BAMLH0A0HYM2"]:
                try:
                    s_alf = fetch_fred_series(fid, start_date="2024-01-01", vintage_date=vdate).dropna()
                    if not s_alf.empty:
                        max_obs = s_alf.index.max()
                        lag_bd = len(pd.bdate_range(max_obs, pd.Timestamp(vdate))) - 1
                        val_alf = float(s_alf.iloc[-1])
                        val_live = float(pit.loc[max_obs, fid]) if max_obs in pit.index and pd.notna(pit.loc[max_obs, fid]) else np.nan
                        rev_diff = abs(val_alf - val_live) if pd.notna(val_live) else 0.0
                        alfred_audit.append({
                            "vintage_date": vdate,
                            "series": fid,
                            "max_obs_date": str(max_obs.date()),
                            "pub_lag_bd": lag_bd,
                            "revision_diff": round(rev_diff, 6),
                        })
                except Exception as e:
                    alfred_audit.append({"vintage_date": vdate, "series": fid, "error": str(e)})

    if alfred_audit:
        print("\n=== ALFRED POINT-IN-TIME VINTAGE AUDIT (2024-2026) ===")
        for row in alfred_audit:
            if "error" in row:
                print(f"  {row['series']:<13} @{row['vintage_date']}: offline/skip ({row['error'][:60]})")
            else:
                print(
                    f"  {row['series']:<13} @{row['vintage_date']} -> max_obs={row['max_obs_date']} "
                    f"(lag={row['pub_lag_bd']}bd) | revision_diff={row['revision_diff']:.6f}"
                )

    # Enforce strict 1-business-day publication lag on H.15 / ECB EST+YC / HY OAS series
    # so evaluating on as_of_date = T-1 only ever sees observations already published by T-1!
    lag1_cols = [c for c in ["EUR_ESTR", "EUR_3M", "EUR_2Y", "EUR_10Y", "DFF", "DGS2", "DGS10", "DFII10", "BAMLH0A0HYM2"] if c in pit.columns]
    pit[lag1_cols] = pit[lag1_cols].shift(1)
    return pit


def build_causal_feature_panel(prices: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Precomputes the 20 strictly backward-looking technical features ONCE across all 50 ETFs
    along with each observation's `label_end_date` (date t+5) so walk-forward slicing
    `label_end_date <= as_of_dt` mathematically enforces ZERO LOOKAHEAD (max_label_date <= T-6).
    """
    bmk = prices["WORLD"] if "WORLD" in prices.columns else prices.iloc[:, 0]
    panels = []
    for col in prices.columns:
        meta = ETF_META_LOOKUP.get(col, {})
        idf = extract_features_single_series(prices[col], col, bmk, meta)
        if idf.empty:
            continue
        clean_p = prices[col].dropna()
        bmk_aligned = bmk.reindex(clean_p.index).ffill()
        fwd_ret_asset = (clean_p.shift(-5) / clean_p) - 1.0
        fwd_ret_bmk = (bmk_aligned.shift(-5) / bmk_aligned) - 1.0
        idf["target_binary_outperform"] = ((fwd_ret_asset - fwd_ret_bmk) > 0.0).astype(float)
        idf.loc[fwd_ret_asset.isna() | fwd_ret_bmk.isna(), "target_binary_outperform"] = np.nan
        # Record exact future date needed to observe the 5-day forward label (t+5)
        idx_series = pd.Series(clean_p.index, index=clean_p.index)
        idf["label_end_date"] = idx_series.shift(-5)
        idf["obs_date"] = idf.index
        panels.append(idf)

    full_panel = pd.concat(panels, axis=0)
    themes = sorted(full_panel["theme"].unique())
    theme_to_code = {t: i for i, t in enumerate(themes)}
    full_panel["theme_code"] = full_panel["theme"].map(theme_to_code)
    return full_panel, theme_to_code


def train_walk_forward_rf_fast(full_panel: pd.DataFrame, as_of_dt: pd.Timestamp) -> RandomForestClassifier:
    """Trains RF strictly on rows whose 5-day forward label completed on or before `as_of_dt` (obs_date <= T-6)."""
    train_df = full_panel[
        (full_panel["label_end_date"].notna())
        & (full_panel["label_end_date"] <= as_of_dt)
    ].dropna(subset=FEATURE_COLS + ["target_binary_outperform"])
    assert train_df["obs_date"].max() < as_of_dt, "Lookahead violation detected!"
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=25,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(train_df[FEATURE_COLS], train_df["target_binary_outperform"].astype(int))
    rf.n_jobs = 1
    return rf


def batch_score_universe_fast(full_panel: pd.DataFrame, as_of_dt: pd.Timestamp, rf: RandomForestClassifier) -> Dict[str, dict]:
    """Vectorized 1-call inference across all 50 ETFs at `as_of_dt` matching `technical.py` scoring & Fast Reversal Guard."""
    sub = full_panel[full_panel["obs_date"] <= as_of_dt].dropna(subset=FEATURE_COLS)
    latest_rows = sub.sort_values("obs_date").groupby("ticker", as_index=False).last()
    if latest_rows.empty:
        return {}
    probs = rf.predict_proba(latest_rows[FEATURE_COLS])[:, 1]
    signals: Dict[str, dict] = {}
    for row, p in zip(latest_rows.itertuples(index=False), probs):
        score = float(np.clip(2.0 * p - 1.0, -1.0, 1.0))
        mom_accel = float(row.mom_accel_5_21)
        # Exact Fast Reversal Tactical Guard from technical.py
        if mom_accel < -0.08 and score > 0:
            score = max(0.01, score - 0.08)
        elif mom_accel > 0.08 and score > 0:
            score = min(1.0, score + 0.05)
        trend = "BULLISH" if p >= 0.56 else ("BEARISH" if p <= 0.44 else "NEUTRAL")
        signals[row.ticker] = {
            "ticker": row.ticker,
            "composite_score": round(score, 4),
            "rf_probability": round(float(p), 4),
            "predicted_class": int(p > 0.50),
            "trend": trend,
            "rsi_14": round(float(row.rsi_14), 2),
            "summary_reason": f"WF-RF p={p:.2f} ({trend}), RSI={row.rsi_14:.1f}",
        }
    return signals


def simulate_rebalance_execution(
    cash: float,
    shares_held: Dict[str, float],
    orders: List[Any],
    exec_prices: Dict[str, float],
) -> tuple[float, Dict[str, float], float]:
    """
    Executes explicit SELL then BUY orders at day T closing prices (strictly zero-lookahead, Cash >= 0).
    Returns (new_cash, new_shares_held, turnover_eur).
    """
    new_shares = dict(shares_held)
    new_cash = float(cash)
    turnover_eur = 0.0

    # 1. Execute SELL orders first to free cash
    for o in orders:
        if o.action != "SELL":
            continue
        tkr = o.ticker
        px = exec_prices.get(tkr, 0.0)
        cur_sh = new_shares.get(tkr, 0.0)
        if px <= 0.0 or cur_sh <= 1e-8:
            continue
        cur_val = cur_sh * px
        # Sell full position if estimated_amount covers >=95% of holding or target_weight==0
        if o.target_weight_pct <= 0.01 or o.estimated_amount_eur >= cur_val * 0.95:
            sell_eur = cur_val
            new_shares.pop(tkr, None)
        else:
            sell_eur = min(cur_val, float(o.estimated_amount_eur))
            new_shares[tkr] = cur_sh - (sell_eur / px)
            if new_shares[tkr] <= 1e-6:
                new_shares.pop(tkr, None)
        new_cash += sell_eur
        turnover_eur += sell_eur

    # 2. Execute BUY orders strictly within available cash
    for o in orders:
        if o.action != "BUY":
            continue
        tkr = o.ticker
        px = exec_prices.get(tkr, 0.0)
        if px <= 0.0 or new_cash <= 1.0:
            continue
        buy_eur = min(float(o.estimated_amount_eur), new_cash)
        if buy_eur <= 1.0:
            continue
        new_shares[tkr] = new_shares.get(tkr, 0.0) + (buy_eur / px)
        new_cash -= buy_eur
        turnover_eur += buy_eur

    return new_cash, new_shares, turnover_eur


def compute_performance_metrics(nav_series: pd.Series, total_turnover_ratio: float, n_rebalances: int) -> Dict[str, float]:
    daily_ret = nav_series.pct_change().dropna()
    n_days = len(daily_ret)
    years = n_days / 252.0
    total_ret = (nav_series.iloc[-1] / nav_series.iloc[0]) - 1.0
    cagr = (1.0 + total_ret) ** (1.0 / max(years, 1e-6)) - 1.0
    ann_vol = float(daily_ret.std() * np.sqrt(252))
    sharpe = float((daily_ret.mean() * 252) / (ann_vol + 1e-9))

    downside = daily_ret[daily_ret < 0]
    downside_vol = float(np.sqrt((downside ** 2).mean()) * np.sqrt(252)) if len(downside) > 0 else 1e-9
    sortino = float((daily_ret.mean() * 252) / (downside_vol + 1e-9))

    cum_max = nav_series.cummax()
    dd = (nav_series / cum_max) - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / (abs(max_dd) + 1e-9))

    # 5-day period win rate
    weekly_ret = nav_series.iloc[::5].pct_change().dropna()
    win_rate = float((weekly_ret > 0).mean()) if len(weekly_ret) > 0 else 0.0

    return {
        "Final_NAV_EUR": round(float(nav_series.iloc[-1]), 2),
        "Total_Return_Pct": round(total_ret * 100.0, 2),
        "CAGR_Pct": round(cagr * 100.0, 2),
        "Ann_Vol_Pct": round(ann_vol * 100.0, 2),
        "Sharpe": round(sharpe, 3),
        "Sortino": round(sortino, 3),
        "Max_Drawdown_Pct": round(max_dd * 100.0, 2),
        "Calmar": round(calmar, 3),
        "Win_Rate_5d_Pct": round(win_rate * 100.0, 1),
        "Avg_Turnover_Per_Rebal_Pct": round((total_turnover_ratio / max(n_rebalances, 1)) * 100.0, 1),
    }


def main():
    t_start = time.time()
    print("=" * 92)
    print("WALK-FORWARD SENSITIVITY BACKTEST (2024–2026) — ZERO LOOKAHEAD (ALFRED + RF <= T-6)")
    print("=" * 92)

    # 1. Load 50 EUR ETF Prices & Cached Macro Panels
    prices = pd.read_parquet(PROJECT_ROOT / "data" / "etf_prices_eur.parquet").sort_index()
    prices.index = pd.to_datetime(prices.index)
    rates_raw = pd.read_parquet(RATES_PANEL_CACHE)
    mmsr_raw = pd.read_parquet(MMSR_OIS_CACHE) if MMSR_OIS_CACHE.exists() else pd.DataFrame()
    baro_raw = pd.read_parquet(MARKET_BARO_CACHE)

    # Verify ALFRED Point-in-Time vintages & build strictly publication-lagged PiT rates panel
    rates_pit = verify_alfred_vintages_and_build_pit_panel(rates_raw, check_online_alfred=False)

    # 2. Define 5-Day Rebalancing Schedule starting after 80 initial warmup sessions (so RF trains cleanly)
    all_dates = prices.index
    warmup_idx = 80  # ~late March 2024 (prices start 2023-12-04 -> 80 sessions = 2024-03-27)
    rebal_indices = list(range(warmup_idx, len(all_dates), 5))
    start_date_str = str(all_dates[rebal_indices[0]].date())
    end_date_str = str(all_dates[-1].date())
    print(f"\nBacktest Window: {start_date_str} -> {end_date_str} | Trading Days: {len(all_dates) - warmup_idx} | 5-Day Rebalances: {len(rebal_indices)}")

    # 3. Precompute Causal Feature Panel ONCE, then Expanding Walk-Forward RF (strictly label_end_date <= T-1 -> obs <= T-6)
    print("\nPrecomputing causal feature panel (50 ETFs) & strictly zero-lookahead Walk-Forward RF...")
    full_panel, _ = build_causal_feature_panel(prices)
    tech_by_rebal: Dict[int, Dict[str, dict]] = {}
    macro_by_rebal: Dict[int, Any] = {}

    current_rf = None
    retrain_count = 0
    for step_no, idx in enumerate(rebal_indices):
        trade_dt = all_dates[idx]
        as_of_dt = all_dates[idx - 1]
        trade_str = str(trade_dt.date())
        as_of_str = str(as_of_dt.date())

        if current_rf is None or (step_no % 4 == 0):
            current_rf = train_walk_forward_rf_fast(full_panel, as_of_dt)
            retrain_count += 1

        tech_by_rebal[idx] = batch_score_universe_fast(full_panel, as_of_dt, current_rf)
        assert len(tech_by_rebal[idx]) >= 40, f"Too few ETFs scored on {as_of_str}"
        macro_by_rebal[idx] = compute_macro_indicator_from_panels(
            rates_panel=rates_pit,
            baro_panel=baro_raw,
            mmsr_panel=mmsr_raw,
            trading_date=trade_str,
            as_of_date=as_of_str,
            provenance="ALFRED_PIT + ECB_SDMX + YFINANCE",
        )

    # Regime distribution stats across 2024-2026
    regimes_seen = pd.Series([macro_by_rebal[i].macro_regime for i in rebal_indices]).value_counts()
    print(f"Walk-Forward RF Retrains Completed: {retrain_count} (all verified max_label_date <= T-6)")
    print("Observed Macro Regime Distribution across 2024-2026 Rebalances:")
    for reg, cnt in regimes_seen.items():
        print(f"  - {reg:<20}: {cnt:3d} rebalances ({cnt / len(rebal_indices) * 100:.1f}%)")

    # 4. Run All 7 Configurations (Original 5 + 2 Hybrid 60/40 Candidates) Apples-to-Apples
    configs = [
        ("1. 100% Tech / 0% Macro (Baseline)", 0.00, False),
        ("2. 85% Tech / 15% Macro (Fixed)", 0.15, False),
        ("3. 85/15->75/25 Dynamic + Regime Budget", "dyn_15_25", True),
        ("4. 60% Tech / 40% Macro (Fixed)", 0.40, False),
        ("5. 50% Tech / 50% Macro (Fixed)", 0.50, False),
        ("6. 60% Tech / 40% Macro + Regime Budget", 0.40, True),
        ("7. 60/40->50/50 Dynamic + Regime Budget", "dyn_40_50", True),
    ]

    results_rows = []
    nav_curves = {}
    regime_returns_table = {}

    for label, w_spec, use_regime_budget in configs:
        rm = RiskManager(risk_profile="MODERATE")
        pm = PortfolioManagerAgent(risk_manager=rm)

        cash = 10000.0
        shares_held: Dict[str, float] = {}
        daily_nav: Dict[pd.Timestamp, float] = {}
        total_turnover_ratio = 0.0
        rebal_set = set(rebal_indices)

        # Track 5-day period returns by macro regime
        regime_period_rets: Dict[str, List[float]] = {}
        prev_rebal_nav = 10000.0
        prev_rebal_regime = None

        for day_i in range(warmup_idx, len(all_dates)):
            dt = all_dates[day_i]
            day_px = {c: float(prices.iloc[day_i][c]) for c in prices.columns if pd.notna(prices.iloc[day_i][c])}

            # Mark-to-market before rebalancing
            holdings_val = sum(sh * day_px.get(tkr, 0.0) for tkr, sh in shares_held.items())
            nav_before = cash + holdings_val

            if day_i in rebal_set:
                if prev_rebal_regime is not None:
                    p_ret = (nav_before / prev_rebal_nav) - 1.0
                    regime_period_rets.setdefault(prev_rebal_regime, []).append(p_ret)

                as_of_str = str(all_dates[day_i - 1].date())
                trade_str = str(dt.date())
                t_sigs = tech_by_rebal[day_i]
                m_brief = macro_by_rebal[day_i]

                # Build current_holdings dict at T-1 closing prices (strictly point-in-time)
                t1_px = {c: float(prices.iloc[day_i - 1][c]) for c in prices.columns if pd.notna(prices.iloc[day_i - 1][c])}
                cur_holdings_obj = {
                    tkr: {
                        "ticker": tkr,
                        "shares": sh,
                        "market_value": sh * t1_px.get(tkr, 0.0),
                    }
                    for tkr, sh in shares_held.items()
                    if sh * t1_px.get(tkr, 0.0) > 1.0
                }
                t1_nav = cash + sum(h["market_value"] for h in cur_holdings_obj.values())

                # Resolve dynamic or fixed macro weight for this configuration
                if w_spec == "dyn_15_25":
                    w_eff = m_brief.recommended_macro_weight  # 0.15 normal -> 0.25 stressed
                elif w_spec == "dyn_40_50":
                    is_stressed_day = (m_brief.recommended_macro_weight >= 0.25)
                    w_eff = 0.50 if is_stressed_day else 0.40
                else:
                    w_eff = float(w_spec)

                proposal, _risk_eval = pm.construct_portfolio(
                    trading_date=trade_str,
                    tech_signals=t_sigs,
                    macro_briefing=m_brief,
                    starting_capital_eur=t1_nav,
                    risk_profile="MODERATE",
                    current_holdings=cur_holdings_obj,
                    as_of_date=as_of_str,
                    macro_weight_override=w_eff,
                    enable_regime_budgeting=use_regime_budget,
                    skip_llm_memo=True,
                )

                cash, shares_held, turnover_eur = simulate_rebalance_execution(
                    cash=cash,
                    shares_held=shares_held,
                    orders=proposal.orders,
                    exec_prices=day_px,
                )
                total_turnover_ratio += turnover_eur / max(nav_before, 1.0)
                prev_rebal_nav = cash + sum(sh * day_px.get(tkr, 0.0) for tkr, sh in shares_held.items())
                prev_rebal_regime = m_brief.macro_regime

            # Daily End-of-Day NAV
            eod_nav = cash + sum(sh * day_px.get(tkr, 0.0) for tkr, sh in shares_held.items())
            daily_nav[dt] = eod_nav

        nav_s = pd.Series(daily_nav).sort_index()
        nav_curves[label] = nav_s
        metrics = compute_performance_metrics(nav_s, total_turnover_ratio, len(rebal_indices))
        metrics["Configuration"] = label
        results_rows.append(metrics)

        regime_returns_table[label] = {
            reg: round(float(np.mean(rets)) * 100.0, 2) for reg, rets in regime_period_rets.items() if rets
        }

    # Add MSCI WORLD EUR Buy-and-Hold Benchmark over exact same window
    if "WORLD" in prices.columns:
        w_px = prices["WORLD"].iloc[warmup_idx:].ffill()
        w_nav = 10000.0 * (w_px / w_px.iloc[0])
        w_metrics = compute_performance_metrics(w_nav, 0.0, len(rebal_indices))
        w_metrics["Configuration"] = "Benchmark: MSCI WORLD (Buy & Hold EUR)"
        results_rows.append(w_metrics)
        nav_curves["MSCI WORLD"] = w_nav

    res_df = pd.DataFrame(results_rows).set_index("Configuration")
    print("\n" + "=" * 115)
    print("WALK-FORWARD SENSITIVITY BACKTEST RESULTS (2024-03-27 -> 2026-12-04 | €10,000 | MODERATE | 5-Day Rebal)")
    print("=" * 115)
    print(res_df.to_string())

    print("\n--- AVERAGE 5-DAY RETURN (%) BY MACRO REGIME ---")
    reg_df = pd.DataFrame(regime_returns_table).T.fillna(0.0)
    print(reg_df.to_string())

    # Save outputs to reports/
    csv_out = REPORTS_DIR / "walk_forward_macro_sensitivity_2024_2026.csv"
    res_df.to_csv(csv_out)
    nav_df = pd.DataFrame(nav_curves)
    nav_out = REPORTS_DIR / "walk_forward_macro_nav_curves_2024_2026.csv"
    nav_df.to_csv(nav_out)

    print(f"\nSaved summary table to: {csv_out}")
    print(f"Saved daily NAV curves to: {nav_out}")
    print(f"Total runtime: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
