# src/pipeline/data_loader.py
"""
Data Agent Ingestion Pipeline for QDC Fall 2026 (Belfius ReBel x QuantumBlack).
Downloads official EUR closing prices directly from Xetra (.DE), Euronext Brussels (.BR),
and Euronext Milan (.MI) — no FX conversion applied (QDC FAQ Q2 & Q10).
Includes data-quality sanity checks for missing series and abnormal split jumps.
"""
from datetime import datetime, timezone
import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path
from src.pipeline.etf_universe import ETF_UNIVERSE

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def fetch_and_normalize_prices(period: str = "3y") -> pd.DataFrame:
    """
    Downloads daily closing prices directly in EUR from the official competition exchanges
    (Xetra .DE, Euronext Brussels .BR, Euronext Milan .MI) and returns a clean 50-ETF DataFrame.
    Uses raw split-adjusted Close (auto_adjust=False) to match QDC valuation rules (no dividend credit, FAQ Q11).
    """
    symbols = list(dict.fromkeys(etf.yf_symbol for etf in ETF_UNIVERSE))
    print(f"Downloading historical EUR closing prices for {len(symbols)} instruments (Xetra / Brussels / Milan)...")

    raw = yf.download(symbols, period=period, actions=True, auto_adjust=False, progress=False)

    if isinstance(raw.columns, pd.MultiIndex) and "Close" in raw.columns.get_level_values(0):
        close_data = raw["Close"]
        splits_data = raw["Stock Splits"] if "Stock Splits" in raw.columns.get_level_values(0) else None
    elif "Close" in raw.columns:
        close_data = raw["Close"]
        splits_data = raw["Stock Splits"] if "Stock Splits" in raw.columns else None
    else:
        close_data = raw
        splits_data = None

    prices_eur = pd.DataFrame(index=close_data.index)

    missing_count = 0
    for etf in ETF_UNIVERSE:
        if etf.yf_symbol in close_data.columns:
            series = close_data[etf.yf_symbol].copy()
            if series.dropna().empty:
                print(f"Warning: {etf.ticker} ({etf.yf_symbol}) returned empty series!")
                missing_count += 1
                continue

            # Repair Yahoo Finance unadjusted stock splits (e.g. LYBK.DE 80:1 split on 2026-10-26/27)
            if splits_data is not None and etf.yf_symbol in splits_data.columns:
                sp = splits_data[etf.yf_symbol]
                nz_splits = sp[(sp.notna()) & (sp > 0) & (sp != 1.0)]
                for sp_date, ratio in nz_splits.items():
                    ratio = float(ratio)
                    # Check within +/- 5 calendar days around reported split date for an unadjusted price step
                    valid_s = series.dropna()
                    window = valid_s.loc[
                        (valid_s.index >= sp_date - pd.Timedelta(days=5))
                        & (valid_s.index <= sp_date + pd.Timedelta(days=5))
                    ]
                    if len(window) >= 2:
                        pct = window.pct_change()
                        expected_factor = 1.0 / ratio
                        for j_date in pct.index[1:]:
                            idx_pos = valid_s.index.get_loc(j_date)
                            if idx_pos > 0:
                                prev_val = float(valid_s.iloc[idx_pos - 1])
                                curr_val = float(valid_s.iloc[idx_pos])
                                if prev_val > 0 and abs((curr_val / prev_val) / expected_factor - 1.0) < 0.12:
                                    series.loc[series.index < j_date] = series.loc[series.index < j_date] / ratio
                                    print(
                                        f"Split Repair Applied: {etf.ticker} ({etf.yf_symbol}) "
                                        f"divided pre-{j_date.date()} prices by {ratio:.1f}x (Yahoo Finance unadjusted split)."
                                    )
                                    break

            prices_eur[etf.ticker] = series
        else:
            print(f"Warning: {etf.ticker} ({etf.yf_symbol}) missing in download!")
            missing_count += 1

    # Forward-fill cross-exchange holiday gaps (e.g., German vs Belgian/Italian holidays)
    # without back-filling before an ETF's true inception date.
    prices_eur = prices_eur.ffill().dropna(how="all")

    # Sanity check: flag extreme single-day moves (>40%) that could indicate unadjusted splits or bad ticks
    daily_pct = prices_eur.pct_change(fill_method=None)
    anomalies = []
    for col in daily_pct.columns:
        ext = daily_pct[col].dropna()
        bad = ext[ext.abs() > 0.40]
        if not bad.empty:
            for dt, val in bad.items():
                anomalies.append((col, str(dt.date()), round(float(val) * 100, 2)))

    if anomalies:
        print(f"Data Quality Notice — {len(anomalies)} single-day move(s) > 40% detected:")
        for tkr, dt, pct in anomalies:
            print(f"  * {tkr} on {dt}: {pct:+.2f}%")
    else:
        print("Data Quality Check PASSED: 0 abnormal single-day jumps (>40%) detected.")

    print(f"Extraction complete. Missing: {missing_count}. Total columns: {prices_eur.shape[1]}")
    return prices_eur


def compute_quant_features(prices: pd.DataFrame, window: int = 60):
    """
    Computes daily returns, rolling annualized volatility, drawdowns, and correlations.
    Preserves staggered inception dates by avoiding dropna() across all columns simultaneously.
    """
    daily_returns = prices.pct_change(fill_method=None).dropna(how="all")

    # Annualized Volatility (daily std * sqrt(252))
    annualized_vol = daily_returns.rolling(window).std() * np.sqrt(252)

    # Maximum Drawdown calculation
    cumulative_max = prices.cummax()
    drawdowns = (prices - cumulative_max) / cumulative_max

    # 60-day Correlation Matrix
    recent_corr = daily_returns.tail(window).corr()

    return {
        "prices": prices,
        "returns": daily_returns,
        "volatility": annualized_vol,
        "drawdowns": drawdowns,
        "correlations": recent_corr
    }


def run_pipeline(refresh_news: bool = True):
    """
    Main execution entry point for Task 1 Data Pipeline.
    Downloads latest EUR ETF closing prices, computes quant features, and (when `refresh_news=True`)
    automatically refreshes live financial news headlines up through Trading Day T.
    """
    data_dir = PROJECT_ROOT / "data"
    data_dir.mkdir(exist_ok=True)

    prices = fetch_and_normalize_prices(period="3y")
    quant = compute_quant_features(prices)

    # Save processed files locally
    prices.to_parquet(data_dir / "etf_prices_eur.parquet")
    quant["returns"].to_parquet(data_dir / "etf_returns.parquet")
    quant["volatility"].to_parquet(data_dir / "etf_volatility.parquet")
    quant["correlations"].to_csv(data_dir / "etf_correlation_matrix.csv")

    print("\nTask 1 Pipeline successfully executed!")
    print(f"Data range: {prices.index[0].date()} to {prices.index[-1].date()} ({len(prices)} sessions)")
    print(f"Total ETFs loaded: {prices.shape[1]}/50")
    print(f"Files saved in {data_dir} directory.")

    if refresh_news:
        try:
            from src.agents.macro import fetch_live_headlines
            today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            next_bday = (prices.index[-1] + pd.offsets.BDay(1)).strftime("%Y-%m-%d") if not prices.empty else today_str
            news_ref_date = max(today_str, next_bday)
            headlines, meta = fetch_live_headlines(
                reference_date=news_ref_date,
                lookback_days=5,
                force_refresh=True,
            )
            print(f"Live news auto-refreshed: {len(headlines)} headlines (window: {meta.get('window_used')}).")
        except Exception as e:
            print(f"Live news auto-refresh skipped (offline/unavailable): {e}")


if __name__ == "__main__":
    run_pipeline()
