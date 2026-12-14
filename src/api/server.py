# src/api/server.py
"""
Belfius ReBel x QuantumBlack Agentic Trader — REST API & Web Server
Institutional Asset Management Cockpit for 50 UCITS ETF Portfolio.
Strictly zero-lookahead: Day T executes at Day T-1 Close prices.
Supports Mode Mandate vs Mode Advise, Simulation Time-Stepping, and ETF Universe Statistics.
"""

import os
import json
import time
import datetime
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np
from dotenv import load_dotenv

# Automatically load environment variables from .env file
load_dotenv()

from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from pydantic import BaseModel, Field

from src.pipeline.etf_universe import ETF_UNIVERSE, ETFMeta
from src.pipeline.portfolio_ledger import PortfolioLedger, LedgerSnapshot
from src.pipeline.trade_journal import (
    record_hitl_session,
    recalculate_portfolio_from_journal,
    close_session_and_start_new,
    get_active_session_id,
)
from src.pipeline.headline_audit import get_headline_audit_trail
from src.pipeline.simulation_engine import SimulationEngine
from src.pipeline.etf_stats import calculate_etf_universe_stats, METRIC_TOOLTIPS
from src.pipeline.llm_router import get_llm_status
from src.pipeline.ex_dividend import get_ex_dividend_calendar, get_ticker_ex_div_alert
from src.pipeline.data_loader import run_pipeline as run_data_loader_pipeline
from src.orchestration.logger import log_event
from src.agents.advisory_copilot import generate_etf_advise_thesis
from src.agents.technical import (
    evaluate_all_etfs, evaluate_etf_technical, retrain_if_new_data, _TECH_SIGNALS_CACHE
)
from src.agents.macro import (
    evaluate_macro_agent,
    fetch_market_macro_indicators,
    fetch_live_headlines,
    _HEADLINES_MEMORY_CACHE,
    _MACRO_BRIEFING_CACHE,
    MacroBriefing,
)
from src.agents.macro_indicator import evaluate_macro_indicator_agent
from src.agents.news_event import evaluate_qualitative_news_agent
from src.agents.risk import RiskManager, RISK_PROFILES, RiskEvaluation
from src.agents.portfolio import PortfolioManagerAgent
from src.orchestration.state import OrderItem, PortfolioProposal
from src.orchestration.graph import build_advisory_graph

app = FastAPI(title="Belfius ReBel Agentic Trader API — Production v2.5", version="2.7.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global State Singletons (anchored to PROJECT_ROOT for CWD independence)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = PROJECT_ROOT / "src" / "web"
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
PRICE_PATH = str(PROJECT_ROOT / "data" / "etf_prices_eur.parquet")
_prices_df: Optional[pd.DataFrame] = None
_prices_mtime: float = 0.0

# Institutional Simulation Engine & Unified LangGraph Pipeline Singletons
sim_engine = SimulationEngine(price_path=PRICE_PATH)
_ledger = sim_engine.ledger
_advisory_graph = build_advisory_graph()

_last_proposal: Optional[PortfolioProposal] = None
_last_ai_proposed_orders: List[Dict[str, Any]] = []
_last_risk_eval: Optional[RiskEvaluation] = None
_last_signals: Optional[Dict[str, Any]] = None
_last_macro: Optional[Any] = None


def get_market_data(auto_refresh_news: bool = True) -> pd.DataFrame:
    """
    Loads `data/etf_prices_eur.parquet` into memory and automatically detects on-disk updates.
    Whenever a newer price file is loaded while the server is running (e.g. CLI `data_loader.py`
    or `git pull`), invalidates dependent caches and automatically refreshes live financial news
    up through Trading Day T.
    """
    global _prices_df, _prices_mtime
    disk_exists = os.path.exists(PRICE_PATH)
    disk_mtime = os.path.getmtime(PRICE_PATH) if disk_exists else 0.0
    disk_updated = disk_exists and _prices_mtime > 0.0 and disk_mtime > _prices_mtime

    if _prices_df is None or _prices_df.empty or disk_updated:
        if disk_exists:
            df = pd.read_parquet(PRICE_PATH)
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            _prices_df = df.sort_index()
            _prices_mtime = disk_mtime

            if disk_updated:
                sim_engine._load_prices()
                if "_REBALANCE_RESPONSE_CACHE" in globals():
                    _REBALANCE_RESPONSE_CACHE.clear()
                _TECH_SIGNALS_CACHE.clear()
                _HEADLINES_MEMORY_CACHE.clear()
                _MACRO_BRIEFING_CACHE.clear()
                if auto_refresh_news:
                    try:
                        today_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
                        news_ref_date = max(today_str, sim_engine.current_trading_date)
                        fetch_live_headlines(reference_date=news_ref_date, lookback_days=5, force_refresh=True)
                    except Exception:
                        pass
        else:
            _prices_df = pd.DataFrame()
    return _prices_df


# Request Models
class RebalanceRequest(BaseModel):
    trading_date: Optional[str] = None
    risk_profile: str = "MODERATE"
    user_arguments: Optional[str] = None
    mode: str = "MANDATE"  # "MANDATE" or "ADVISE"
    custom_orders: Optional[List[Dict[str, Any]]] = None


class InitSimulationRequest(BaseModel):
    start_date: str = "2026-10-02"
    mode: str = "SIMULATION"
    risk_profile: str = "MODERATE"


class JumpDateRequest(BaseModel):
    target_date: str


class ModeChangeRequest(BaseModel):
    mode: Optional[str] = None
    interaction_mode: Optional[str] = None


class SwapRequest(BaseModel):
    remove_ticker: str
    add_ticker: str
    current_orders: List[Dict[str, Any]]
    trading_date: Optional[str] = None
    risk_profile: str = "MODERATE"


class ExecuteRequest(BaseModel):
    trading_date: str
    orders: List[Dict[str, Any]]
    risk_profile: str = "MODERATE"
    auto_step: bool = False


class OrderTicketRequest(BaseModel):
    trading_date: Optional[str] = None
    orders: List[Dict[str, Any]]
    risk_profile: str = "MODERATE"
    executive_memo: Optional[str] = None
    human_notes: Optional[str] = None


def build_natural_macro_narrative(
    regime: str,
    fed_hd: float,
    ecb_hd: float,
    spread: float,
    vix: float,
    sentiment: float,
    total_headlines: int,
    cash_reserve: float
) -> str:
    """Synthesizes macroeconomic indices into clear, natural, boardroom-level financial narrative."""
    if regime == "RISK_ON":
        regime_desc = "Global financial markets are exhibiting constructive risk appetite, supported by healthy equity momentum and manageable financial conditions."
    elif regime == "RISK_OFF":
        regime_desc = "Global financial markets are operating under defensive pressure, marked by heightened risk aversion and cross-asset volatility."
    elif regime == "STAGFLATION":
        regime_desc = "The macroeconomic landscape reflects stagflationary friction, with cooling economic output colliding with stubborn underlying price pressures."
    else:
        regime_desc = "Global markets remain in a watchful consolidation phase as institutional investors balance growth resilience against monetary policy cross-currents."

    if fed_hd > 0.20:
        fed_desc = "The US Federal Reserve maintains a restrictive monetary stance to keep downward pressure on inflation"
    elif fed_hd < -0.20:
        fed_desc = "The US Federal Reserve is pivoting toward an accommodative policy stance with planned rate reductions"
    else:
        fed_desc = "The US Federal Reserve remains in a patient, data-dependent holding pattern"

    if ecb_hd > 0.20:
        ecb_desc = "the European Central Bank continues to prioritize disinflation with elevated policy rates"
    elif ecb_hd < -0.20:
        ecb_desc = "the European Central Bank has initiated monetary easing in response to softening Eurozone industrial output and subdued credit demand"
    else:
        ecb_desc = "the European Central Bank maintains a neutral stance, evaluating incoming inflation prints meeting-by-meeting"

    if spread > 0.15:
        spread_desc = "This monetary divergence provides structural support to the US Dollar while placing relative pressure on European sovereign yields."
    elif spread < -0.15:
        spread_desc = "This divergence makes European equities increasingly attractive on a relative borrowing cost basis."
    else:
        spread_desc = "Monetary policy trajectories across the Atlantic remain largely aligned with steady currency exchange dynamics."

    if vix > 22.0:
        vol_desc = f"Equity market implied volatility is elevated (VIX at {vix:.1f}), triggering automated risk shields and strict avoidance of daily leveraged decay."
    elif vix < 16.0:
        vol_desc = f"Market volatility is well-contained (VIX at {vix:.1f}), creating an orderly environment for strategic thematic capital deployment."
    else:
        vol_desc = f"Volatility is trading within a normal historical corridor (VIX at {vix:.1f}), recommending balanced risk factor allocation."

    if sentiment > 0.10:
        news_desc = f"Analysis across {total_headlines} real-time global news items confirms positive sentiment, anchored by resilient corporate earnings and technological investment."
    elif sentiment < -0.10:
        news_desc = f"Our semantic review across {total_headlines} audited financial headlines indicates prevailing caution regarding tariff discussions, geopolitical developments, and margin compression."
    else:
        news_desc = f"Sentiment across {total_headlines} audited financial headlines remains neutral, balancing solid technological fundamentals with macro uncertainties."

    conclusion = f"Strategic Posture: ReBel maintains a prudent cash allocation of {cash_reserve:.1f}% to preserve downside liquidity while concentrating deployable capital into high-conviction momentum themes."

    return f"{regime_desc} {fed_desc}, while {ecb_desc}. {spread_desc} {vol_desc} {news_desc}\n\n{conclusion}"


def build_dynamic_central_bank_sectors(
    macro_briefing: MacroBriefing,
    market_ind: Dict[str, float],
) -> Dict[str, str]:
    """
    Dynamically synthesizes the 4 institutional macro-sector cards from live point-in-time
    central bank indices (Fed/ECB Apel-Grimaldi HD, Uncertainty, Spread) and market telemetry
    (US10Y, VIX, Brent, Gold, DXY, EUR/USD) — replacing static hardcoded strings.
    """
    fed_hd = float(macro_briefing.fed_hawkish_dovish_score)
    ecb_hd = float(macro_briefing.ecb_hawkish_dovish_score)
    spread = float(macro_briefing.transatlantic_policy_spread)
    fed_unc = float(macro_briefing.fed_uncertainty_score)
    ecb_unc = float(macro_briefing.ecb_uncertainty_score)
    tilts = macro_briefing.theme_macro_tilts or {}

    vix = float(market_ind.get("VIX", 16.5))
    us10y = float(market_ind.get("US10Y", 4.25))
    brent = float(market_ind.get("BRENT", 75.0))
    gold = float(market_ind.get("GOLD", 2600.0))
    dxy = float(market_ind.get("DXY", 104.0))
    eurusd = float(market_ind.get("EURUSD", 1.08))

    rates_bias = (
        "restrictive inflation vigilance" if max(fed_hd, ecb_hd) > 0.20
        else ("accommodative easing bias" if min(fed_hd, ecb_hd) < -0.20 else "data-dependent policy pause")
    )
    rates_text = (
        f"Fed HD {fed_hd:+.2f} (Unc. {fed_unc:.1f}%) vs ECB HD {ecb_hd:+.2f} (Unc. {ecb_unc:.1f}%) signal {rates_bias}; "
        f"US 10Y Treasury yield stands at {us10y:.2f}% under {macro_briefing.macro_regime} regime."
    )

    tech_tilt = float(tilts.get("Technology", 0.0))
    eu_tilt = float(tilts.get("European Equities", 0.0))
    def_tilt = float(tilts.get("Defensive Sectors", 0.0))
    credit_tone = (
        "elevated risk aversion favoring quality and defensive balance sheets" if vix > 20.0
        else ("constructive risk appetite supporting cyclical and growth multiples" if vix < 16.0 else "selective rotation across corporate sectors")
    )
    credit_text = (
        f"Implied volatility (VIX {vix:.1f}) reflects {credit_tone}; "
        f"macro tilts favor EU Equities ({eu_tilt:+.2f}) and Defensives ({def_tilt:+.2f}) vs Tech ({tech_tilt:+.2f})."
    )

    energy_tilt = float(tilts.get("Energy & Commodities", 0.0))
    metals_tilt = float(tilts.get("Precious Metals", 0.0))
    oil_state = (
        "elevated energy inflation pressure" if brent >= 85.0
        else ("contained crude input costs" if brent <= 72.0 else "balanced crude supply-demand pricing")
    )
    energy_text = (
        f"Brent crude at ${brent:.1f}/bbl indicates {oil_state} while Gold trades at ${gold:,.0f}/oz "
        f"(Energy tilt {energy_tilt:+.2f}, Precious Metals tilt {metals_tilt:+.2f})."
    )

    em_tilt = float(tilts.get("Emerging Markets", 0.0))
    fx_driver = (
        "USD strength pressuring emerging markets" if dxy > 104.5
        else ("softer USD cushioning global liquidity" if dxy < 101.0 else "range-bound transatlantic FX flows")
    )
    fx_text = (
        f"Transatlantic policy spread ({spread:+.2f}) anchors EUR/USD at {eurusd:.4f} and DXY at {dxy:.1f}, "
        f"indicating {fx_driver} (EM macro tilt {em_tilt:+.2f})."
    )

    return {
        "Interest Rates & Inflation": rates_text,
        "Corporate Growth & Credit": credit_text,
        "Energy & Green Transition": energy_text,
        "Trade, FX & Global Spreads": fx_text,
    }


# =====================================================================
# SIMULATION ENGINE CONTROLLER ROUTES
# =====================================================================

@app.get("/api/simulation/state")
def get_simulation_state():
    """Returns full current session telemetry, trading dates, and portfolio status."""
    telemetry = sim_engine.get_telemetry()
    all_dates = sim_engine.get_available_trading_dates()
    dates_rev = list(reversed(all_dates))
    telemetry["available_dates"] = dates_rev
    telemetry["latest_date"] = all_dates[-1] if all_dates else "2026-11-20"
    telemetry["risk_profiles"] = RISK_PROFILES
    telemetry["universe_count"] = len(ETF_UNIVERSE)
    return telemetry


@app.post("/api/simulation/init")
def init_simulation(req: InitSimulationRequest):
    """
    Initializes/resets simulation session at start_date with €10,000 cash.
    All market telemetry is anchored to start_date - 1 Close.
    """
    _REBALANCE_RESPONSE_CACHE.clear()
    telemetry = sim_engine.init_session(
        start_date=req.start_date,
        mode=req.mode,
        risk_profile=req.risk_profile
    )
    all_dates = sim_engine.get_available_trading_dates()
    telemetry["available_dates"] = list(reversed(all_dates))
    telemetry["latest_date"] = all_dates[-1] if all_dates else "2026-11-20"
    telemetry["risk_profiles"] = RISK_PROFILES
    telemetry["universe_count"] = len(ETF_UNIVERSE)
    return telemetry


@app.post("/api/simulation/step")
def step_next_trading_day():
    """Advances simulation session by one trading day: Day T -> Day T+1."""
    _REBALANCE_RESPONSE_CACHE.clear()
    telemetry = sim_engine.step_next_trading_day()
    all_dates = sim_engine.get_available_trading_dates()
    telemetry["available_dates"] = list(reversed(all_dates))
    telemetry["latest_date"] = all_dates[-1] if all_dates else "2026-11-20"
    telemetry["risk_profiles"] = RISK_PROFILES
    telemetry["universe_count"] = len(ETF_UNIVERSE)
    return telemetry


@app.post("/api/simulation/jump")
def jump_to_date(req: JumpDateRequest):
    """Fast-forwards to target_date in the future."""
    try:
        _REBALANCE_RESPONSE_CACHE.clear()
        telemetry = sim_engine.jump_to_date(req.target_date)
        all_dates = sim_engine.get_available_trading_dates()
        telemetry["available_dates"] = list(reversed(all_dates))
        telemetry["latest_date"] = all_dates[-1] if all_dates else "2026-11-20"
        telemetry["risk_profiles"] = RISK_PROFILES
        telemetry["universe_count"] = len(ETF_UNIVERSE)
        return telemetry
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/simulation/mode")
def set_simulation_mode(req: ModeChangeRequest):
    """Updates simulation mode (SIMULATION vs PRACTICE_LIVE) or interaction mode (MANDATE vs ADVISE)."""
    if req.mode:
        sim_engine.mode = req.mode.upper()
    if req.interaction_mode:
        sim_engine.set_interaction_mode(req.interaction_mode)
    sim_engine._save_state()
    return sim_engine.get_telemetry()


@app.get("/api/llm/status")
def get_llm_router_status():
    """Returns live LLM provider, active Gemini model, call counts, cache hits, and token telemetry."""
    return get_llm_status()


@app.get("/api/etf/ex-dividend-calendar")
def get_ex_dividend_calendar_endpoint(force_refresh: bool = False):
    """
    Returns Ex-Dividend risk profiles for all 8 Distributing (DIST) ETFs in the QDC universe.
    Per QDC FAQ Q11, dividends are NOT credited to cash; price drops on ex-dividend dates directly reduce NAV.
    """
    cal = get_ex_dividend_calendar(force_refresh=force_refresh)
    high_risk = [v["ticker"] for v in cal.values() if v.get("has_december_ex_div_history")]
    return {
        "total_dist_etfs": len(cal),
        "high_december_risk_tickers": high_risk,
        "qdc_rule_reference": "QDC FAQ Q11: Dividends are not credited to cash; portfolios are valued at closing prices only.",
        "calendar": cal,
    }


@app.post("/api/data/refresh")
def refresh_market_data():
    """
    One-click live market data refresh for QDC trading mornings (Dec 7, 10, 14, 17, 21):
      1. Downloads latest EUR closing prices for all 50 Xetra/Brussels/Milan ETFs (with auto split repair).
      2. Reloads in-memory price DataFrame and SimulationEngine dataset.
      3. Clears stale Rebalance and Technical Signal caches.
      4. Checks and retrains walk-forward Random Forest model if new closing dates arrived.
    """
    global _prices_df, _prices_mtime
    try:
        # News refresh is executed right after advancing sim_engine.current_trading_date below
        run_data_loader_pipeline(refresh_news=False)

        # Reload parquet into memory and sync SimulationEngine
        _prices_df = None
        _prices_mtime = 0.0
        df = get_market_data(auto_refresh_news=False)
        sim_engine._load_prices()

        # Invalidate all dependent caches
        _REBALANCE_RESPONSE_CACHE.clear()
        _TECH_SIGNALS_CACHE.clear()
        _HEADLINES_MEMORY_CACHE.clear()
        _MACRO_BRIEFING_CACHE.clear()

        latest_market_date = str(df.index.max().date()) if not df.empty else sim_engine.as_of_market_date
        retrained, ml_msg, _ = retrain_if_new_data(df, force=False) if not df.empty else (False, "No data", {})

        # Advance simulation state to next trading session anchored to the latest market close if behind
        avail_dates = sim_engine.get_available_trading_dates()
        if avail_dates and sim_engine.current_trading_date < avail_dates[-1]:
            sim_engine.current_trading_date, sim_engine.as_of_market_date = sim_engine.resolve_dates(avail_dates[-1])
            sim_engine._save_state()

        # Automatically refresh live financial news headlines up through Trading Day T
        today_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        news_ref_date = max(today_str, sim_engine.current_trading_date)
        news_count = 0
        try:
            hl_items, _ = fetch_live_headlines(reference_date=news_ref_date, lookback_days=5, force_refresh=True)
            news_count = len(hl_items)
        except Exception:
            pass

        try:
            from src.agents.news_event import get_central_bank_artifact
            get_central_bank_artifact("FED", reference_date=news_ref_date)
            get_central_bank_artifact("ECB", reference_date=news_ref_date)
        except Exception:
            pass

        log_event(
            event_type="MARKET_DATA_REFRESHED",
            node_name="data_pipeline",
            payload={
                "latest_market_date": latest_market_date,
                "sessions": len(df),
                "etf_count": int(df.shape[1]) if not df.empty else 0,
                "ml_retrained": retrained,
                "news_headlines_refreshed": news_count,
                "news_reference_date": news_ref_date,
            },
        )
        return {
            "success": True,
            "latest_market_date": latest_market_date,
            "current_trading_date": sim_engine.current_trading_date,
            "as_of_market_date": sim_engine.as_of_market_date,
            "sessions": len(df),
            "etf_count": int(df.shape[1]) if not df.empty else 0,
            "ml_retrained": retrained,
            "ml_message": ml_msg,
            "news_headlines_refreshed": news_count,
            "news_reference_date": news_ref_date,
            "available_dates": avail_dates,
            "message": f"Refreshed 50 EUR ETFs up to {latest_market_date} Close ({len(df)} sessions) & auto-updated {news_count} live news headlines through {news_ref_date}. {ml_msg}",
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Market data refresh failed: {str(e)}")


@app.post("/api/news/refresh")
def refresh_live_news(reference_date: Optional[str] = None, lookback_days: int = 5):
    """
    Force-refreshes live financial headlines (Google News RSS, Yahoo Finance, CNBC RSS)
    up through Trading Day T and checks for updated official Fed/ECB PDFs, writing cleanly to
    `data/news_headlines_cache.json` and `logs/news_headlines_audit.jsonl`, and clearing rebalance/macro caches.
    """
    try:
        _HEADLINES_MEMORY_CACHE.clear()
        _MACRO_BRIEFING_CACHE.clear()
        _REBALANCE_RESPONSE_CACHE.clear()

        today_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        ref_dt = reference_date or max(today_str, sim_engine.current_trading_date)
        headlines, meta = fetch_live_headlines(
            reference_date=ref_dt,
            lookback_days=lookback_days,
            force_refresh=True,
        )

        # Refresh official Fed & ECB PDF archive metadata if online
        cb_status = {}
        try:
            from src.agents.news_event import get_central_bank_artifact
            fed_doc, _ = get_central_bank_artifact("FED", reference_date=ref_dt)
            ecb_doc, _ = get_central_bank_artifact("ECB", reference_date=ref_dt)
            cb_status = {"fed": fed_doc.title, "ecb": ecb_doc.title}
        except Exception:
            pass

        log_event(
            event_type="NEWS_HEADLINES_REFRESHED",
            node_name="news_refresh_api",
            payload={
                "reference_date": ref_dt,
                "total_collected": len(headlines),
                "latest_timestamp": meta.get("latest_timestamp"),
                "window_used": meta.get("window_used"),
            },
        )
        return {
            "success": True,
            "reference_date": ref_dt,
            "total_collected": len(headlines),
            "latest_timestamp": meta.get("latest_timestamp"),
            "window_used": meta.get("window_used"),
            "central_banks": cb_status,
            "message": f"Fetched {len(headlines)} fresh headlines (window: {meta.get('window_used')}, latest: {str(meta.get('latest_timestamp', ''))[:16]} UTC).",
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Live news refresh failed: {str(e)}")


@app.post("/api/export/order-ticket")
def export_belfius_order_ticket(req: OrderTicketRequest):
    """
    Generates an official Belfius QDC Order Submission Ticket (CSV + Markdown + Compliance Checklist):
      - Strictly orders SELL before BUY, capped at 5 orders (QDC FAQ Q7 & Q9).
      - Computes exact EUR Amount and Fractional Units at Day T-1 Close price (QDC FAQ Q1 & Q4).
      - Verifies post-trade Cash >= 0 (QDC FAQ Q5) and flags Distributing (DIST) Ex-Dividend risk (QDC FAQ Q11).
      - Persists a permanent Markdown record under `logs/order_tickets/` for the Final Deliverable & AI Appendix.
    """
    import csv
    import io

    df = get_market_data()
    t_req = req.trading_date or sim_engine.current_trading_date
    t_date, as_of_date = sim_engine.resolve_dates(t_req)
    date_slice = df.loc[:as_of_date] if not df.empty else df
    meta_map = {e.ticker: e for e in ETF_UNIVERSE}

    # Current pre-trade cash & positions marked to Day T-1 Close
    current_prices = (
        {col: float(date_slice[col].dropna().iloc[-1]) for col in date_slice.columns if not date_slice[col].dropna().empty}
        if not date_slice.empty else {}
    )
    pre_trade_nav = _ledger.mark_to_market(current_prices) if current_prices else 10000.0
    pre_trade_cash = float(_ledger.cash)

    # Enforce SELL-first ordering and 5-order cap
    raw_orders = list(req.orders or [])
    over_5_cap = len(raw_orders) > 5
    ordered_in = (
        [o for o in raw_orders if str(o.get("action", "BUY")).upper() == "SELL"]
        + [o for o in raw_orders if str(o.get("action", "BUY")).upper() != "SELL"]
    )[:5]

    ticket_rows: List[Dict[str, Any]] = []
    total_sell_eur = 0.0
    total_buy_eur = 0.0
    ex_div_warnings: List[str] = []
    special_notes: List[str] = []

    for idx, o in enumerate(ordered_in, 1):
        tkr = str(o.get("ticker", "")).strip()
        action = str(o.get("action", "BUY")).upper()
        meta = meta_map.get(tkr)
        price = current_prices.get(tkr, float(o.get("limit_price_eur", 0.0)))
        amount_eur = round(float(o.get("target_amount_eur", o.get("estimated_amount_eur", 0.0))), 2)
        if amount_eur <= 0.0 and o.get("target_weight_pct"):
            amount_eur = round(pre_trade_nav * (float(o["target_weight_pct"]) / 100.0), 2)
        units = round(amount_eur / price, 6) if price > 0 else 0.0

        if action == "SELL":
            total_sell_eur += amount_eur
        else:
            total_buy_eur += amount_eur

        dist_policy = getattr(meta, "distribution_policy", "ACC") if meta else "ACC"
        ex_div_info = get_ticker_ex_div_alert(tkr) if dist_policy == "DIST" else None
        if ex_div_info:
            ex_div_warnings.append(ex_div_info["advisory"])
        if tkr == "NASDAQ 3X":
            special_notes.append(
                "NASDAQ 3X (IE00BLRPRL42): Verify official Xetra (3QQQ) T-1 close on justETF/Börse Frankfurt before form submission."
            )

        ticket_rows.append({
            "order_no": idx,
            "action": action,
            "ticker": tkr,
            "full_name": meta.full_name if meta else tkr,
            "isin": meta.isin if meta else "UNKNOWN",
            "official_exchange": meta.exchange if meta else "Xetra (Deutsche Börse)",
            "yf_symbol": meta.yf_symbol if meta else "N/A",
            "t_minus_1_close_eur": round(price, 4),
            "order_amount_eur": amount_eur,
            "fractional_units": units,
            "target_weight_pct": round(float(o.get("target_weight_pct", (amount_eur / max(1.0, pre_trade_nav)) * 100)), 2),
            "distribution_policy": dist_policy,
            "ex_dividend_risk": ex_div_info["risk_level"] if ex_div_info else "NONE",
            "ex_dividend_dec_dates": ex_div_info.get("historical_dec_ex_divs", []) if ex_div_info else [],
        })

    post_trade_cash = round(pre_trade_cash + total_sell_eur - total_buy_eur, 2)
    cash_sufficient = post_trade_cash >= -0.01
    all_in_universe = all(r["isin"] != "UNKNOWN" for r in ticket_rows)

    checklist = {
        "order_count_valid": (len(ticket_rows) <= 5) and (not over_5_cap),
        "total_orders": len(ticket_rows),
        "sell_orders_count": sum(1 for r in ticket_rows if r["action"] == "SELL"),
        "buy_orders_count": sum(1 for r in ticket_rows if r["action"] == "BUY"),
        "cash_sufficient": cash_sufficient,
        "pre_trade_nav_eur": round(pre_trade_nav, 2),
        "pre_trade_cash_eur": round(pre_trade_cash, 2),
        "total_sell_proceeds_eur": round(total_sell_eur, 2),
        "total_buy_cost_eur": round(total_buy_eur, 2),
        "post_trade_cash_eur": post_trade_cash,
        "all_etfs_in_official_universe": all_in_universe,
        "dist_etfs_in_ticket": [r["ticker"] for r in ticket_rows if r["distribution_policy"] == "DIST"],
        "ex_dividend_warnings": ex_div_warnings,
        "special_notes": special_notes,
        "ready_for_belfius_form": (len(ticket_rows) <= 5) and (not over_5_cap) and cash_sufficient and all_in_universe,
    }

    # Build CSV export
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow([
        "Order #", "Action", "Ticker", "ISIN", "Official Exchange",
        "T-1 Close (EUR)", "Order Amount (EUR)", "Fractional Units", "Weight %", "Distribution"
    ])
    for r in ticket_rows:
        writer.writerow([
            r["order_no"], r["action"], r["ticker"], r["isin"], r["official_exchange"],
            f"{r['t_minus_1_close_eur']:.4f}", f"{r['order_amount_eur']:.2f}",
            f"{r['fractional_units']:.6f}", f"{r['target_weight_pct']:.2f}", r["distribution_policy"]
        ])
    csv_content = csv_buf.getvalue()

    # Build Markdown Ticket & persist to logs/order_tickets/
    memo_text = req.executive_memo or (_last_proposal.executive_memo if _last_proposal else "N/A")
    md_lines = [
        f"# Belfius QDC Order Submission Ticket — Session `{t_date}`",
        f"- **Team:** Team 29 (No Fog Finance) | **Risk Profile:** `{req.risk_profile}`",
        f"- **Execution Price Reference (Day T-1 Close):** `{as_of_date}` (EUR, zero FX, zero fees)",
        f"- **Pre-Trade NAV:** €{pre_trade_nav:,.2f} | **Pre-Trade Cash:** €{pre_trade_cash:,.2f}",
        f"- **SELL Proceeds:** €{total_sell_eur:,.2f} | **BUY Cost:** €{total_buy_eur:,.2f} | **Post-Trade Cash:** €{post_trade_cash:,.2f}",
        f"- **Pre-Submission Check:** `{'READY' if checklist['ready_for_belfius_form'] else 'CHECK VIOLATIONS'}` ({len(ticket_rows)}/5 orders, Cash >= 0: `{cash_sufficient}`)",
        "",
        "## Orders to Submit (SELL First, Then BUY)",
        "| # | Action | Ticker | ISIN | Exchange | T-1 Close (EUR) | Amount (EUR) | Fractional Units | Dist |",
        "| :-: | :-: | :--- | :--- | :--- | :---: | :---: | :---: | :-: |",
    ]
    for r in ticket_rows:
        md_lines.append(
            f"| {r['order_no']} | **{r['action']}** | `{r['ticker']}` | `{r['isin']}` | {r['official_exchange']} "
            f"| €{r['t_minus_1_close_eur']:.4f} | €{r['order_amount_eur']:,.2f} | `{r['fractional_units']:.6f}` | {r['distribution_policy']} |"
        )
    if ex_div_warnings:
        md_lines.extend(["", "## Ex-Dividend Warnings (QDC FAQ Q11)"])
        for w in ex_div_warnings:
            md_lines.append(f"- ⚠️ {w}")
    if special_notes:
        md_lines.extend(["", "## Special Execution Notes"])
        for sn in special_notes:
            md_lines.append(f"- ℹ️ {sn}")
    md_lines.extend(["", "## Investment Committee CIO Memo", memo_text])
    if req.human_notes:
        md_lines.extend(["", "## Human-in-the-Loop Approval Notes", req.human_notes])
    md_content = "\n".join(md_lines) + "\n"

    ticket_dir = os.path.join("logs", "order_tickets")
    os.makedirs(ticket_dir, exist_ok=True)
    ts_tag = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    saved_path = os.path.join(ticket_dir, f"session_{t_date}_{ts_tag}.md")
    with open(saved_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    log_event(
        event_type="BELFIUS_ORDER_TICKET_EXPORTED",
        node_name="order_ticket_exporter",
        payload={
            "trading_date": t_date,
            "as_of_date": as_of_date,
            "saved_path": saved_path,
            "checklist": checklist,
            "orders": ticket_rows,
        },
    )

    return {
        "trading_date": t_date,
        "as_of_date": as_of_date,
        "saved_markdown_path": saved_path,
        "checklist": checklist,
        "rows": ticket_rows,
        "csv_content": csv_content,
        "markdown_content": md_content,
    }


@app.get("/api/etf/universe-stats")
def get_etf_universe_statistics(
    as_of_date: Optional[str] = None,
    trading_date: Optional[str] = None,
):
    """
    Computes institutional statistics for all 50 ETFs as of as_of_date Close (default: T-1 Close),
    including price change since the previous QDC trading window (Mon/Thu).
    Official update timestamp: 0:00 CET.
    """
    df = get_market_data()
    if trading_date:
        resolved_t, resolved_as_of = sim_engine.resolve_dates(trading_date)
        target_as_of = as_of_date or resolved_as_of
        target_trading = resolved_t
    else:
        target_as_of = as_of_date or sim_engine.as_of_market_date
        target_trading = sim_engine.current_trading_date
    stats_data = calculate_etf_universe_stats(df, as_of_date=target_as_of, trading_date=target_trading)
    return stats_data


@app.get("/api/etf/advise-thesis")
def get_etf_advise_thesis_endpoint(
    ticker: str = Query(..., description="ETF Ticker"),
    trading_date: Optional[str] = None,
    action: Optional[str] = Query("BUY", description="Order action: BUY or SELL")
):
    """
    Generates a concise 2-3 sentence AI Mini-Thesis in natural language for Mode Advise.
    Production v2.5: 60% Technical ML / 40% Quantitative Macro Smooth Tilts (+ 0% Qualitative News HITL-Only).
    """
    df = get_market_data()
    t_req = trading_date or sim_engine.current_trading_date
    t_date, as_of_date = sim_engine.resolve_dates(t_req)

    meta_map = {e.ticker: e for e in ETF_UNIVERSE}
    if ticker not in meta_map:
        raise HTTPException(status_code=404, detail=f"ETF ticker '{ticker}' not found in universe.")

    date_slice = df.loc[:as_of_date]
    if date_slice.empty or ticker not in date_slice.columns:
        raise HTTPException(status_code=400, detail=f"Price series unavailable for '{ticker}' as of {as_of_date}.")

    ticker_series = date_slice[ticker].dropna()
    bmk_series = date_slice["WORLD"].dropna() if "WORLD" in date_slice.columns else ticker_series
    close_price = float(ticker_series.iloc[-1]) if not ticker_series.empty else 100.0

    tech_sig = evaluate_etf_technical(ticker_series, ticker, bmk_series)
    macro_briefing = evaluate_macro_agent(trading_date=t_date, reference_date=as_of_date)

    thesis = generate_etf_advise_thesis(
        ticker=ticker,
        tech_sig=tech_sig,
        macro_briefing=macro_briefing,
        close_price=close_price,
        as_of_date=as_of_date,
        action=action or "BUY"
    )
    return thesis


# =====================================================================
# CORE PORTFOLIO & REBALANCING ROUTES
# =====================================================================

@app.get("/api/state")
def get_state():
    """Backward-compatible telemetry route."""
    return get_simulation_state()


_REBALANCE_RESPONSE_CACHE: Dict[str, Tuple[float, dict]] = {}

@app.post("/api/rebalance")
def run_rebalance(req: RebalanceRequest):
    """
    Runs multi-agent portfolio rebalancing analysis.
    Supports Mode Mandate (autonomous top 5) and Mode Advise (custom 5 user slots).
    Strict Anti-Lookahead: all market data, tech signals, and stats are anchored to Day T-1 Close.
    """
    global _last_proposal, _last_risk_eval, _last_signals, _last_macro, _REBALANCE_RESPONSE_CACHE
    try:
        df = get_market_data()
        if df.empty:
            raise HTTPException(status_code=500, detail="Market price dataset unavailable at data/etf_prices_eur.parquet.")

        # Resolve T and T-1 Close Date
        t_req = req.trading_date or sim_engine.current_trading_date
        t_date, as_of_date = sim_engine.resolve_dates(t_req)
        sim_engine.current_trading_date = t_date
        sim_engine.as_of_market_date = as_of_date
        sim_engine.risk_profile = req.risk_profile
        sim_engine.set_interaction_mode(req.mode)

        # Quick Cache Check for Mandate Mode (keyed by exact holdings, cash, and user arguments)
        is_mandate = req.mode.upper() == "MANDATE"
        holdings_sig = ",".join(f"{k}:{round(v.shares, 2)}" for k, v in sorted(_ledger.positions.items()))
        cache_key = f"{t_date}_{as_of_date}_{req.risk_profile}_{req.mode.upper()}_{holdings_sig}_{round(_ledger.cash, 0)}_{req.user_arguments or ''}"
        now_ts = time.time()
        if is_mandate and cache_key in _REBALANCE_RESPONSE_CACHE:
            if now_ts - _REBALANCE_RESPONSE_CACHE[cache_key][0] < 600:
                return _REBALANCE_RESPONSE_CACHE[cache_key][1]

        # 1. Mark to Market strictly on Day T-1 Close prices
        date_slice = df.loc[:as_of_date]
        if not date_slice.empty:
            current_prices = {
                col: float(date_slice[col].dropna().iloc[-1])
                for col in date_slice.columns
                if not date_slice[col].dropna().empty
            }
        else:
            current_prices = {col: float(df[col].dropna().iloc[-1]) for col in df.columns}

        current_nav = _ledger.mark_to_market(current_prices) if current_prices else 10000.0
        meta_map = {e.ticker: e for e in ETF_UNIVERSE}

        # Mode Branching: MANDATE (Unified LangGraph Adversarial Critique Pipeline) vs ADVISE (Discretionary Copilot)
        used_langgraph = False
        critique_iterations = 0
        if req.mode.upper() == "ADVISE" and req.custom_orders:
            # 2. Technical Agent (evaluated on historical data up to as_of_date)
            tech_signals = evaluate_all_etfs(date_slice)
            _last_signals = tech_signals

            # 3. Macro Agent (Strict Anti-Lookahead: reference_date = as_of_date)
            macro_briefing = evaluate_macro_agent(trading_date=t_date, reference_date=as_of_date)
            _last_macro = macro_briefing

            # 4. Portfolio & Risk Engine
            risk_engine = RiskManager(risk_profile=req.risk_profile)

            # Custom Orders provided by investor in Advise Mode (supports explicit BUY and SELL, max 5 orders)
            valid_orders_in = [o for o in req.custom_orders if o.get("ticker") in meta_map][:5]
            max_single_cap = risk_engine.max_single_weight

            # Project post-trade portfolio starting from current holdings
            post_values = {t: float(pos.market_value) for t, pos in _ledger.positions.items() if pos.market_value > 1.0}
            avail_cash = float(_ledger.cash)
            order_items: List[OrderItem] = []

            # Process SELL orders first so proceeds fund BUY orders (QDC FAQ Q9)
            sell_in = [o for o in valid_orders_in if str(o.get("action", "BUY")).upper() == "SELL"]
            buy_in = [o for o in valid_orders_in if str(o.get("action", "BUY")).upper() != "SELL"]

            for o in sell_in:
                tkr = o["ticker"]
                held_val = post_values.get(tkr, 0.0)
                if held_val <= 1.0:
                    continue
                req_pct = float(o.get("target_weight_pct", 0.0))
                req_amt = float(o.get("target_amount_eur", 0.0))
                sell_amt = req_amt if req_amt > 0.0 else (current_nav * (req_pct / 100.0) if req_pct > 0.0 else held_val)
                sell_amt = min(held_val, sell_amt)
                if sell_amt >= held_val * 0.985:
                    sell_amt = held_val
                    post_values.pop(tkr, None)
                else:
                    post_values[tkr] = held_val - sell_amt
                avail_cash += sell_amt

                sig = tech_signals.get(tkr)
                p_close = current_prices.get(tkr, 100.0)
                thesis_data = generate_etf_advise_thesis(tkr, sig, macro_briefing, p_close, as_of_date, action="SELL")
                order_items.append(OrderItem(
                    ticker=tkr,
                    action="SELL",
                    target_weight_pct=round((sell_amt / max(1.0, current_nav)) * 100, 1),
                    estimated_amount_eur=round(sell_amt, 2),
                    rationale=thesis_data["executive_mini_thesis"]
                ))

            # Process BUY orders within available cash and profile caps
            min_cash_eur = current_nav * risk_engine.min_cash_buffer
            deployable_cash = max(0.0, avail_cash - min_cash_eur) if not _ledger.positions else max(0.0, avail_cash)
            for o in buy_in:
                tkr = o["ticker"]
                raw_w = min(max_single_cap, max(0.02, float(o.get("target_weight_pct", 10.0)) / 100.0))
                desired_amt = round(current_nav * raw_w, 2)
                buy_amt = round(min(desired_amt, deployable_cash), 2)
                if buy_amt < 1.0:
                    continue
                post_values[tkr] = post_values.get(tkr, 0.0) + buy_amt
                deployable_cash = max(0.0, deployable_cash - buy_amt)
                sig = tech_signals.get(tkr)
                p_close = current_prices.get(tkr, 100.0)
                thesis_data = generate_etf_advise_thesis(tkr, sig, macro_briefing, p_close, as_of_date, action="BUY")
                order_items.append(OrderItem(
                    ticker=tkr,
                    action="BUY",
                    target_weight_pct=round((buy_amt / max(1.0, current_nav)) * 100, 1),
                    estimated_amount_eur=buy_amt,
                    rationale=thesis_data["executive_mini_thesis"]
                ))

            post_weights = {t: round(v / max(1.0, current_nav), 4) for t, v in post_values.items() if v > 1.0}
            risk_eval = risk_engine.evaluate_portfolio(post_weights, order_count=len(order_items), as_of_date=as_of_date)
            actual_cash = round(max(0.0, (1.0 - sum(post_weights.values())) * 100), 1)
            proposal = PortfolioProposal(
                investment_theme=f"Investor Discretionary Portfolio ({req.risk_profile})",
                macro_regime=macro_briefing.macro_regime,
                orders=order_items[:5],
                cash_weight_pct=actual_cash,
                executive_memo=(
                    f"Investor Advisory Mandate for {t_date} [Risk Profile: {req.risk_profile}]:\n"
                    f"Macro State: {macro_briefing.macro_regime} | Execution anchored to {as_of_date} Close.\n"
                    f"Discretionary allocation across {len(order_items)} user-selected order(s) with {actual_cash:.1f}% post-trade cash reserve."
                ),
                alternative_candidates=[]
            )
            log_event(
                event_type="ADVISE_PORTFOLIO_AUDIT",
                node_name="advisory_copilot_api",
                payload={
                    "trading_date": t_date,
                    "as_of_date": as_of_date,
                    "risk_profile": req.risk_profile,
                    "orders": [o.model_dump() for o in proposal.orders],
                    "is_risk_approved": risk_eval.is_approved,
                    "violations": risk_eval.violations,
                    "warnings": risk_eval.warnings,
                }
            )
        else:
            # Unified LangGraph 5-Node Pipeline: Data -> Technical -> Macro -> Risk -> Portfolio Manager
            used_langgraph = True
            from dataclasses import asdict as _asdict, is_dataclass as _is_dc
            serialized_holdings = {
                t: (pos.model_dump() if hasattr(pos, "model_dump") else (_asdict(pos) if _is_dc(pos) else dict(pos)))
                for t, pos in _ledger.positions.items()
                if float(getattr(pos, "market_value", 0.0)) > 1.0
            }
            graph_state = _advisory_graph.invoke(
                {
                    "trading_date": t_date,
                    "as_of_date": as_of_date,
                    "reference_date": as_of_date,
                    "starting_capital_eur": current_nav,
                    "portfolio_nav": current_nav,
                    "risk_profile": req.risk_profile,
                    "service_model": req.mode.upper(),
                    "user_arguments": req.user_arguments,
                    "current_holdings": serialized_holdings,
                    "skip_retrain": True,
                },
                config={"configurable": {"thread_id": f"cockpit-{t_date}-{req.risk_profile}-{int(now_ts)}"}},
            )
            tech_signals = graph_state["tech_signals"]
            macro_briefing = MacroBriefing(**graph_state["macro_briefing_obj"])
            proposal = PortfolioProposal(**graph_state["proposal_obj"])
            risk_eval = RiskEvaluation(**graph_state["risk_evaluation"])
            critique_iterations = int(graph_state.get("critique_iteration") or 0)
            _last_signals = tech_signals
            _last_macro = macro_briefing

        _last_proposal = proposal
        if used_langgraph:
            global _last_ai_proposed_orders
            _last_ai_proposed_orders = [o.model_dump() for o in proposal.orders]
        _last_risk_eval = risk_eval

        # Production v2.5 Quantitative Macro (Sigmoid Stress + Hard Rates) & Qualitative HITL (0% Optimizer Weight)
        try:
            q_macro = evaluate_macro_indicator_agent(trading_date=t_date, as_of_date=as_of_date, force_refresh=False)
        except Exception:
            q_macro = None

        try:
            # Qualitative news/events have 0% optimizer weight (HITL-only), so they include Trading Day T
            q_news = evaluate_qualitative_news_agent(
                as_of_date=t_date,
                us_2y_5d_bps=q_macro.us_2y_5d_bps if q_macro else None,
                eur_2y_5d_bps=q_macro.eur_2y_5d_bps if q_macro else None,
                use_llm=False,
                fetch_headlines=False,
            )
        except Exception:
            q_news = None

        # Compute point-in-time 60d asset volatilities & post-trade max pairwise correlation
        rm_telemetry = RiskManager(risk_profile=req.risk_profile)
        order_tickers = [o.ticker for o in proposal.orders]
        asset_vols_60d = rm_telemetry.get_asset_volatilities(order_tickers, as_of_date=as_of_date, window=60)
        held_and_ordered = list(dict.fromkeys(list(_ledger.positions.keys()) + order_tickers))
        cmat_60d = rm_telemetry.get_correlation_matrix(held_and_ordered, as_of_date=as_of_date, window=60)
        max_pairwise_corr_60d = 0.0
        if not cmat_60d.empty and len(cmat_60d.columns) >= 2:
            arr_corr = cmat_60d.values.copy()
            np.fill_diagonal(arr_corr, -1.0)
            max_pairwise_corr_60d = round(float(np.nanmax(arr_corr)), 2)

        market_ind = fetch_market_macro_indicators(as_of_date=as_of_date)
        vix = float(market_ind.get("VIX", 16.5))
        gold = float(market_ind.get("GOLD", 2600.0))
        brent = float(market_ind.get("BRENT", 75.0))
        gold_oil = round(gold / max(1.0, brent), 1)

        recent_30 = date_slice.tail(30)

        orders_out = []
        for o in proposal.orders:
            m = meta_map.get(o.ticker)
            price = float(date_slice[o.ticker].dropna().iloc[-1]) if not date_slice.empty and o.ticker in date_slice.columns else 100.0
            sig = tech_signals.get(o.ticker)
            sig_dict = sig.model_dump() if hasattr(sig, 'model_dump') else (sig if isinstance(sig, dict) else {})
            conviction = sig_dict.get("composite_score", 0.08)

            # 30-day historical daily closing prices
            price_hist_30d = []
            chg_30d = 0.0
            if o.ticker in recent_30.columns and not recent_30[o.ticker].dropna().empty:
                t_series = recent_30[o.ticker].dropna()
                price_hist_30d = [
                    {"date": str(d.date()), "price": round(float(p), 4)}
                    for d, p in t_series.items()
                ]
                if len(t_series) >= 2:
                    chg_30d = round(((t_series.iloc[-1] - t_series.iloc[0]) / t_series.iloc[0]) * 100, 2)

            dist_policy = getattr(m, "distribution_policy", "ACC") if m else "ACC"
            ex_div_alert = get_ticker_ex_div_alert(o.ticker) if dist_policy == "DIST" else None
            units_est = round(o.estimated_amount_eur / price, 6) if price > 0 else 0.0

            orders_out.append({
                "ticker": o.ticker,
                "full_name": m.full_name if m else o.ticker,
                "theme": m.theme if m else "Broad Market",
                "isin": m.isin if m else "N/A",
                "exchange": getattr(m, "exchange", "Xetra (Deutsche Börse)") if m else "Xetra (Deutsche Börse)",
                "distribution_policy": dist_policy,
                "ex_dividend_risk": ex_div_alert["risk_level"] if ex_div_alert else "NONE",
                "ex_dividend_advisory": ex_div_alert["advisory"] if ex_div_alert else None,
                "ex_dividend_dec_dates": ex_div_alert.get("historical_dec_ex_divs", []) if ex_div_alert else [],
                "action": o.action,
                "target_weight_pct": round(o.target_weight_pct, 2),
                "target_amount_eur": round(o.estimated_amount_eur, 2),
                "limit_price_eur": round(price, 4),
                "fractional_units": units_est,
                "conviction_score": round(conviction, 3),
                "asset_vol_60d_pct": round(asset_vols_60d.get(o.ticker, 0.20) * 100.0, 1),
                "momentum_label": sig_dict.get("trend", sig_dict.get("primary_trend", "BULLISH")),
                "thesis_memo": o.rationale,
                "price_history_30d": price_hist_30d,
                "change_30d_pct": chg_30d
            })

        alternatives_out = proposal.alternative_candidates or []

        # Benchmark WORLD Performance Comparison & Synchronized Portfolio Equity Curve
        bench_ret_series = []
        bench_nav_scaled = []
        chart_dates = []
        port_navs = []
        port_ret_series = []

        if "WORLD" in date_slice.columns:
            w_series = date_slice["WORLD"].dropna().tail(30)
            if not w_series.empty:
                chart_dates = [str(d.date()) for d in w_series.index]

        # Determine the first trading date from execution blotter or snapshots
        first_trade_date = None
        if _ledger.trade_history:
            first_trade_date = _ledger.trade_history[0].trade_date
        elif _ledger.snapshots:
            first_trade_date = _ledger.snapshots[0].trade_date

        snap_map = {s.trade_date: s for s in _ledger.snapshots}

        # Baseline WORLD price on first_trade_date
        w0 = None
        if first_trade_date and "WORLD" in date_slice.columns:
            w_avail = date_slice["WORLD"].dropna()
            w_sub = w_avail.loc[:first_trade_date]
            if not w_sub.empty:
                w0 = float(w_sub.iloc[-1])
            elif not w_avail.empty:
                w0 = float(w_avail.iloc[0])

        for d in chart_dates:
            if not first_trade_date or d < first_trade_date:
                # Suppress points and lines for days prior to trading start
                port_navs.append(None)
                port_ret_series.append(None)
                bench_nav_scaled.append(None)
                bench_ret_series.append(None)
            else:
                # Benchmark return on day d anchored to first_trade_date
                if "WORLD" in date_slice.columns and d in date_slice.index:
                    w_curr = float(date_slice.loc[d, "WORLD"])
                    base_w = w0 if (w0 and w0 > 0) else w_curr
                    b_ret = round(((w_curr - base_w) / base_w) * 100, 2)
                    b_nav = round(10000.0 * (1.0 + b_ret / 100.0), 2)
                else:
                    b_ret = 0.0
                    b_nav = 10000.0
                bench_ret_series.append(b_ret)
                bench_nav_scaled.append(b_nav)

                # Portfolio valuation on day d
                if d == first_trade_date:
                    p_nav = 10000.0
                    p_ret = 0.0
                elif d in snap_map:
                    p_nav = snap_map[d].total_nav
                    p_ret = round(((p_nav - 10000.0) / 10000.0) * 100, 2)
                elif d == as_of_date:
                    p_nav = round(current_nav, 2)
                    p_ret = round(((p_nav - 10000.0) / 10000.0) * 100, 2)
                else:
                    # In-between trading days: mark active positions to market at Day d closing prices
                    if d in date_slice.index:
                        d_prices = {c: float(date_slice.loc[d, c]) for c in date_slice.columns if pd.notna(date_slice.loc[d, c])}
                        invested_d = sum(pos.shares * d_prices.get(t, pos.current_price) for t, pos in _ledger.positions.items())
                        p_nav = round(_ledger.cash + invested_d, 2)
                    else:
                        p_nav = round(current_nav, 2)
                    p_ret = round(((p_nav - 10000.0) / 10000.0) * 100, 2)

                port_navs.append(p_nav)
                port_ret_series.append(p_ret)

        valid_port_rets = [r for r in port_ret_series if r is not None]
        valid_bench_rets = [r for r in bench_ret_series if r is not None]
        latest_port_ret = valid_port_rets[-1] if valid_port_rets else round(((current_nav - 10000.0) / 10000.0) * 100, 2)
        latest_bench_ret = valid_bench_rets[-1] if valid_bench_rets else 0.0

        portfolio_chart = {
            "dates": chart_dates or [t_date],
            "portfolio_nav": port_navs,
            "portfolio_returns_pct": port_ret_series,
            "benchmark_nav_scaled": bench_nav_scaled,
            "benchmark_returns_pct": bench_ret_series,
            "current_return_pct": latest_port_ret,
            "benchmark_return_pct": latest_bench_ret,
            "alpha_pct": round(latest_port_ret - latest_bench_ret, 2)
        }

        # 5. Audited 5-Day Headlines with Real Sources and Clickable URLs
        # News carries 0% optimizer weight (HITL-only), so allow headlines through Trading Day T
        # (including overnight and trading-morning news) while quantitative models remain <= T-1.
        audit_df = get_headline_audit_trail(lookback_days=5, as_of_date=t_date, limit=None)
        headlines_out = []
        if not audit_df.empty:
            for _, row in audit_df.iterrows():
                raw_themes = row.get("detected_themes", "")
                if isinstance(raw_themes, list):
                    theme_str = ", ".join(raw_themes)
                else:
                    theme_str = str(raw_themes) if pd.notna(raw_themes) else "Global Macro"
                if not theme_str.strip():
                    theme_str = "Global Macro"

                pub_raw = str(row.get("published_at", ""))
                pub_fmt = pub_raw[:16].replace("T", " ") + " CET" if len(pub_raw) >= 16 else pub_raw

                headlines_out.append({
                    "title": str(row.get("title", "")),
                    "date": pub_fmt,
                    "sentiment": str(row.get("sentiment_label", "NEUTRAL")),
                    "score": round(float(row.get("sentiment_score", 0.0)), 2),
                    "source": str(row.get("source", "Reuters")),
                    "article_url": str(row.get("article_url", "https://www.reuters.com/markets")),
                    "category_theme": theme_str,
                    "primary_driver": str(row.get("primary_driver", "MACRO_EVENT")),
                    "economic_rationale": str(row.get("economic_rationale", "Macro transmission assessment."))
                })

        natural_summary = build_natural_macro_narrative(
            regime=macro_briefing.macro_regime,
            fed_hd=macro_briefing.fed_hawkish_dovish_score,
            ecb_hd=macro_briefing.ecb_hawkish_dovish_score,
            spread=macro_briefing.transatlantic_policy_spread,
            vix=vix,
            sentiment=macro_briefing.market_sentiment_score,
            total_headlines=len(headlines_out),
            cash_reserve=proposal.cash_weight_pct
        )

        min_pub = audit_df['published_at'].min()[:10] if not audit_df.empty and 'published_at' in audit_df.columns else t_date
        max_pub = audit_df['published_at'].max()[:10] if not audit_df.empty and 'published_at' in audit_df.columns else t_date

        response_payload = {
            "nav": round(current_nav, 2),
            "cash_eur": round(_ledger.cash, 2),
            "trading_date": t_date,
            "as_of_date": as_of_date,
            "risk_profile": req.risk_profile.upper(),
            "all_etf_tickers": sorted([e.ticker for e in ETF_UNIVERSE]),
            "profile_limits": {
                "max_single_pct": round(rm_telemetry.max_single_weight * 100, 1),
                "max_theme_pct": round(rm_telemetry.max_theme_weight * 100, 1),
                "max_leveraged_pct": round(rm_telemetry.max_leveraged_total * 100, 1),
                "min_cash_buffer_pct": round(rm_telemetry.min_cash_buffer * 100, 1),
                "max_investable_pct": round((1.0 - rm_telemetry.min_cash_buffer) * 100, 1),
                "max_var_target": round(rm_telemetry.max_var_target, 2),
                "max_volatility_target": round(rm_telemetry.max_volatility_target, 1),
            },
            "positions": [
                {
                    "ticker": pos.ticker,
                    "shares": round(float(pos.shares), 4),
                    "avg_cost": round(float(getattr(pos, "avg_entry_price", 0.0)), 4),
                    "current_price": round(float(pos.current_price), 4),
                    "market_value": round(float(pos.market_value), 2),
                    "weight_pct": round((float(pos.market_value) / max(1.0, current_nav)) * 100, 1),
                    "unrealized_pnl": round(float(pos.unrealized_pnl), 2),
                }
                for pos in _ledger.positions.values()
                if float(pos.market_value) > 1.0
            ],
            "mode": sim_engine.mode,
            "interaction_mode": sim_engine.interaction_mode,
            "orchestration_engine": "langgraph_advisory_5node" if used_langgraph else "advisory_copilot_discretionary",
            "investment_theme": proposal.investment_theme,
            "macro_regime": proposal.macro_regime,
            "cash_weight_pct": round(proposal.cash_weight_pct, 2),
            "cio_executive_memo": proposal.executive_memo,
            "orders": orders_out,
            "alternative_candidates": alternatives_out,
            "portfolio_chart": portfolio_chart,
            "risk_evaluation": {
                "passed": risk_eval.is_approved,
                "status": "PASSED" if risk_eval.is_approved else "WARNING",
                "var_95_daily_pct": round(risk_eval.var_95_daily_pct, 2),
                "cvar_95_daily_pct": round(risk_eval.cvar_95_daily_pct, 2),
                "portfolio_volatility_annualized": round(risk_eval.portfolio_volatility_annualized, 2),
                "max_var_target": round(rm_telemetry.max_var_target, 2),
                "max_volatility_target": round(rm_telemetry.max_volatility_target, 1),
                "max_pairwise_corr_60d": max_pairwise_corr_60d,
                "max_corr_cap": rm_telemetry.compute_dynamic_corr_bounds(
                    as_of_date=as_of_date,
                    window=60,
                    stress_probability=float(q_macro.stress_probability) if q_macro else 0.35,
                )["hard_cap"],
                "corr_soft_floor": 0.50,
                "corr_penalty_lambda": rm_telemetry.compute_dynamic_corr_bounds(
                    as_of_date=as_of_date,
                    window=60,
                    stress_probability=float(q_macro.stress_probability) if q_macro else 0.35,
                )["penalty_lambda"],
                "critique_iterations": critique_iterations,
                "max_critique_iterations": 3,
                "sizing_method": "Inverse-Volatility Risk Parity + Method A Hard VaR",
                "swap_conviction_hurdle": 0.10,
                "leveraged_weight_pct": round(risk_eval.leveraged_exposure_pct * 100, 2),
                "cash_buffer_pct": round(risk_eval.cash_reserve_pct * 100, 2),
                "theme_weights": {k: round(v * 100, 2) for k, v in risk_eval.theme_concentrations.items()},
                "critique_memos": risk_eval.violations + risk_eval.warnings,
                "recommendations": [risk_eval.risk_summary]
            },
            "macro_briefing": {
                "regime": q_macro.macro_regime if q_macro else macro_briefing.macro_regime,
                "stress_probability": round(float(q_macro.stress_probability), 4) if q_macro else 0.0,
                "recommended_macro_weight": round(float(q_macro.recommended_macro_weight), 2) if q_macro else 0.40,
                "sentiment_headline": q_macro.market_sentiment_score if q_macro else macro_briefing.market_sentiment_score,
                "fed_hawkish_dovish_score": round(macro_briefing.fed_hawkish_dovish_score, 2),
                "ecb_hawkish_dovish_score": round(macro_briefing.ecb_hawkish_dovish_score, 2),
                "transatlantic_policy_spread": round(q_macro.transatlantic_2y_spread, 2) if q_macro else round(macro_briefing.transatlantic_policy_spread, 2),
                "vix_level": q_macro.vix if q_macro else vix,
                "gold_oil_ratio": gold_oil,
                "theme_macro_tilts": {
                    k: round(v, 3) for k, v in (q_macro.theme_macro_tilts if q_macro else macro_briefing.theme_macro_tilts).items()
                },
                "tail_risk_alerts": (q_macro.tail_risk_alerts if q_macro else macro_briefing.tail_risk_alerts),
                "executive_summary": q_macro.executive_summary if q_macro else natural_summary,
                "central_bank_sectors": build_dynamic_central_bank_sectors(macro_briefing, market_ind),
                "quantitative_rates": {
                    "eur_estr": q_macro.eur_estr,
                    "eur_2y": q_macro.eur_2y,
                    "eur_10y": q_macro.eur_10y,
                    "us_effr": q_macro.us_effr,
                    "us_2y": q_macro.us_2y,
                    "us_10y": q_macro.us_10y,
                    "us_real_10y": q_macro.us_real_10y,
                    "us_breakeven_10y": q_macro.us_breakeven_10y,
                    "us_hy_oas": q_macro.us_hy_oas,
                    "mmsr_ois_1m": q_macro.mmsr_ois_1m,
                    "mmsr_ois_12m": q_macro.mmsr_ois_12m,
                    "mmsr_ois_release_date": q_macro.mmsr_ois_release_date,
                } if q_macro else {},
                "qualitative_hitl": {
                    "optimizer_weight": 0.0,
                    "fed_title": q_news.fed_report.title if (q_news and q_news.fed_report) else "Federal Reserve Official Statement",
                    "fed_pub_date": q_news.fed_report.pub_date if (q_news and q_news.fed_report) else as_of_date,
                    "fed_pdf_path": q_news.fed_report.local_pdf_path if (q_news and q_news.fed_report) else "",
                    "fed_executive_summary": (q_news.fed_report.executive_summary or "")[:650] if (q_news and q_news.fed_report) else "",
                    "ecb_title": q_news.ecb_report.title if (q_news and q_news.ecb_report) else "ECB Financial Stability / Economic Bulletin",
                    "ecb_pub_date": q_news.ecb_report.pub_date if (q_news and q_news.ecb_report) else as_of_date,
                    "ecb_pdf_path": q_news.ecb_report.local_pdf_path if (q_news and q_news.ecb_report) else "",
                    "ecb_executive_summary": (q_news.ecb_report.executive_summary or "")[:650] if (q_news and q_news.ecb_report) else "",
                    "divergence_alerts": [
                        msg for msg in [
                            (f"FED ({q_news.fed_tone_shift.market_divergence_flag}): {q_news.fed_tone_shift.divergence_explanation}"
                             if (q_news and q_news.fed_tone_shift and q_news.fed_tone_shift.divergence_explanation) else None),
                            (f"ECB ({q_news.ecb_tone_shift.market_divergence_flag}): {q_news.ecb_tone_shift.divergence_explanation}"
                             if (q_news and q_news.ecb_tone_shift and q_news.ecb_tone_shift.divergence_explanation) else None),
                        ] if msg
                    ],
                    "binary_event_alerts": list(q_news.binary_event_alerts) if (q_news and q_news.binary_event_alerts) else [],
                } if q_news else {"optimizer_weight": 0.0},
            },
            "headlines": headlines_out,
            "headline_window": {
                "as_of_date": t_date,
                "trading_date": t_date,
                "market_as_of_date": as_of_date,
                "date_range": f"{min_pub} to {max_pub}",
                "total_headlines": len(headlines_out),
                "sync_frequency": "HOURLY (0:00 - 23:00 CET)" if sim_engine.mode == "PRACTICE_LIVE" else "DAILY (0:00 CET)"
            },
            "llm_status": get_llm_status(),
            "notice_banner": (
                f"Trading Session {t_date} | "
                f"Execution price and quantitative models anchored to {as_of_date} Close (Day T-1)."
            )
        }
        if is_mandate:
            _REBALANCE_RESPONSE_CACHE[cache_key] = (now_ts, response_payload)
        return response_payload
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Rebalance execution failed: {str(e)}")


@app.post("/api/swap")
def swap_candidate(req: SwapRequest):
    """
    [C] Challenge Function: Swaps a runner-up candidate (Rank 6-10) in place of an existing order.
    Re-runs pre-trade risk engine audit instantly.
    """
    df = get_market_data()
    meta_map = {e.ticker: e for e in ETF_UNIVERSE}
    add_meta = meta_map.get(req.add_ticker)
    if not add_meta:
        raise HTTPException(status_code=400, detail=f"Ticker {req.add_ticker} not in universe")

    t_req = req.trading_date or sim_engine.current_trading_date
    t_date, as_of_date = sim_engine.resolve_dates(t_req)

    new_orders = []
    target_weight = 15.0
    for o in req.current_orders:
        if o["ticker"] == req.remove_ticker:
            target_weight = o["target_weight_pct"]
            continue
        new_orders.append(o)

    date_slice = df.loc[:as_of_date]
    if not date_slice.empty and add_meta.ticker in date_slice.columns:
        cand_price = float(date_slice[add_meta.ticker].dropna().iloc[-1])
    else:
        cand_price = 100.0

    current_prices = {col: float(date_slice[col].dropna().iloc[-1]) for col in date_slice.columns if not date_slice[col].dropna().empty} if not date_slice.empty else {}
    current_nav = _ledger.mark_to_market(current_prices) if current_prices else 10000.0
    cand_amount = round(current_nav * (target_weight / 100.0), 2)

    new_orders.append({
        "ticker": add_meta.ticker,
        "full_name": add_meta.full_name,
        "theme": add_meta.theme,
        "isin": add_meta.isin,
        "action": "BUY",
        "target_weight_pct": round(target_weight, 2),
        "target_amount_eur": cand_amount,
        "limit_price_eur": round(cand_price, 4),
        "conviction_score": 0.065,
        "momentum_label": "CHALLENGED",
        "thesis_memo": f"Discretionary substitution: Replaced {req.remove_ticker} with Rank candidate {add_meta.ticker} ({add_meta.full_name}) based on investor challenge."
    })

    # Re-evaluate Risk
    risk_engine = RiskManager(risk_profile=req.risk_profile)
    weights_dict = {o["ticker"]: o["target_weight_pct"] / 100.0 for o in new_orders}
    risk_eval = risk_engine.evaluate_portfolio(weights_dict, order_count=len(new_orders), as_of_date=as_of_date)

    log_event(
        event_type="HITL_CANDIDATE_SWAP",
        node_name="hitl_swap_api",
        payload={
            "trading_date": t_date,
            "as_of_date": as_of_date,
            "removed_ticker": req.remove_ticker,
            "added_ticker": req.add_ticker,
            "risk_profile": req.risk_profile,
            "is_risk_approved": risk_eval.is_approved,
            "violations": risk_eval.violations,
            "warnings": risk_eval.warnings,
        }
    )

    return {
        "orders": new_orders,
        "risk_evaluation": {
            "passed": risk_eval.is_approved,
            "status": "PASSED" if risk_eval.is_approved else "WARNING",
            "var_95_daily_pct": round(risk_eval.var_95_daily_pct, 2),
            "cash_buffer_pct": round(risk_eval.cash_reserve_pct * 100, 2),
            "theme_weights": {k: round(v * 100, 2) for k, v in risk_eval.theme_concentrations.items()},
            "critique_memos": risk_eval.violations + risk_eval.warnings
        }
    }


@app.post("/api/execute")
def execute_orders(req: ExecuteRequest):
    """
    Executes trades at Day T-1 Close price, updates PortfolioLedger, and writes immutable audit trail.
    If auto_step=True, advances to next trading day automatically.
    """
    _REBALANCE_RESPONSE_CACHE.clear()
    df = get_market_data()
    t_date, as_of_date = sim_engine.resolve_dates(req.trading_date)

    date_slice = df.loc[:as_of_date]
    if not date_slice.empty:
        current_prices = {
            col: float(date_slice[col].dropna().iloc[-1])
            for col in date_slice.columns
            if not date_slice[col].dropna().empty
        }
    else:
        current_prices = {col: float(df[col].dropna().iloc[-1]) for col in df.columns}

    target_orders = [
        {
            "ticker": o["ticker"],
            "action": str(o.get("action", "BUY")).upper(),
            "amount": float(o.get("target_amount_eur") or o.get("estimated_amount_eur") or o.get("amount_eur") or 0.0),
            "weight": float(o.get("target_weight_pct", 0.0)) / 100.0
        }
        for o in req.orders[:5]
    ]

    # Record BOTH AI proposed orders & actually executed orders in the HITL Trade Journal
    # and recalculate portfolio strictly from actually executed ETFs
    proposed_ref = _last_ai_proposed_orders if _last_ai_proposed_orders else [
        {"ticker": o["ticker"], "action": o["action"], "amount_eur": o["amount"], "weight_pct": o["weight"] * 100.0}
        for o in target_orders
    ]
    executed_ref = [
        {"ticker": o["ticker"], "action": o["action"], "amount_eur": o["amount"], "weight_pct": o["weight"] * 100.0}
        for o in target_orders
    ]
    journal_res = record_hitl_session(
        trading_date=t_date,
        as_of_date=as_of_date,
        proposed_orders=proposed_ref,
        executed_orders=executed_ref,
        human_notes=f"Executed via Web UI ({sim_engine.interaction_mode})",
        risk_profile=req.risk_profile,
        mode=sim_engine.interaction_mode,
        prices_df=df,
        sync_ledger=True,
        ledger=_ledger,
    )
    snapshot = _ledger.snapshots[-1] if _ledger.snapshots else _ledger.execute_rebalancing(
        target_orders=target_orders,
        current_prices=current_prices,
        trade_date=t_date,
        var_95=_last_risk_eval.var_95_daily_pct if _last_risk_eval else 0.0,
        cvar_95=_last_risk_eval.cvar_95_daily_pct if _last_risk_eval else 0.0,
    )

    log_event(
        event_type="HITL_TRADE_EXECUTION",
        node_name="hitl_execute_api",
        payload={
            "trading_date": t_date,
            "as_of_date": as_of_date,
            "risk_profile": req.risk_profile,
            "executed_orders": target_orders,
            "post_trade_nav": round(snapshot.total_nav, 2),
            "post_trade_cash": round(snapshot.cash, 2),
            "holdings_count": len(snapshot.holdings),
            "auto_step": req.auto_step,
        }
    )

    message = f"Successfully executed {len(target_orders)} orders for session {t_date} at {as_of_date} Close (Day T-1)."

    # Auto step to next trading day if requested
    next_day_stepped = False
    if req.auto_step:
        sim_engine.step_next_trading_day()
        next_day_stepped = True
        message += f" Advanced to next session: {sim_engine.current_trading_date}."

    telemetry = sim_engine.get_telemetry()

    return {
        "success": True,
        "message": message,
        "stepped_next_day": next_day_stepped,
        "nav": round(telemetry["portfolio_nav"], 2),
        "cash_balance": round(telemetry["cash_balance"], 2),
        "positions": telemetry["positions"],
        "trade_log": telemetry["trade_log"],
        "current_trading_date": sim_engine.current_trading_date,
        "as_of_market_date": sim_engine.as_of_market_date,
        "cumulative_return_pct": round(telemetry["cumulative_return_pct"], 2)
    }


class ResetPortfolioRequest(BaseModel):
    trading_date: Optional[str] = None
    reason: Optional[str] = None


@app.post("/api/reset")
def reset_portfolio(req: Optional[ResetPortfolioRequest] = None):
    """
    Closes the current portfolio session immutably (preserving all prior trade logs in
    `logs/hitl_trade_journal.jsonl`, `logs/sessions/`, `logs/portfolio_ledger_audit.jsonl`,
    and `reports/hitl_trade_journal.csv`), starts a brand-new session ID, and resets the
    active working portfolio & Web UI history back to clean €10,000.00 cash.
    """
    global _last_ai_proposed_orders, _last_risk_eval

    # 1. Seal old session & open new session in immutable repo logs (never delete past trades)
    reason = (
        req.reason
        if (req and req.reason)
        else "Portfolio reset to €10,000.00 via Web UI — previous session sealed immutably."
    )
    session_rollover = close_session_and_start_new(
        initial_capital=10000.0,
        reason=reason,
    )

    # 2. Reset active ledger & simulation state while keeping the user's current trading date
    keep_date = (req.trading_date if (req and req.trading_date) else None) or sim_engine.current_trading_date
    sim_engine.init_session(
        start_date=keep_date,
        mode=sim_engine.mode,
        risk_profile=sim_engine.risk_profile,
    )

    # 3. Clear cached rebalance responses and in-memory proposal state
    _REBALANCE_RESPONSE_CACHE.clear()
    _last_ai_proposed_orders = []
    _last_risk_eval = None

    log_event(
        event_type="PORTFOLIO_SESSION_RESET",
        node_name="reset_api",
        payload={
            "closed_session_id": session_rollover["closed_session_id"],
            "new_session_id": session_rollover["new_session_id"],
            "closed_entries_count": session_rollover["closed_entries_count"],
            "archived_jsonl_path": session_rollover["archived_jsonl_path"],
            "archived_csv_path": session_rollover["archived_csv_path"],
            "trading_date": sim_engine.current_trading_date,
        },
    )

    return {
        "success": True,
        "nav": 10000.0,
        "cash_balance": 10000.0,
        "positions": [],
        "trade_log": [],
        "cumulative_return_pct": 0.0,
        "closed_session_id": session_rollover["closed_session_id"],
        "new_session_id": session_rollover["new_session_id"],
        "closed_entries_count": session_rollover["closed_entries_count"],
        "archived_jsonl_path": session_rollover["archived_jsonl_path"],
        "archived_csv_path": session_rollover["archived_csv_path"],
        "current_trading_date": sim_engine.current_trading_date,
        "message": (
            f"Session {session_rollover['closed_session_id']} archived in repo logs. "
            f"Started fresh {session_rollover['new_session_id']} with €10,000.00 cash."
        ),
    }


class JournalRecordRequest(BaseModel):
    trading_date: str
    as_of_date: Optional[str] = None
    risk_profile: str = "MODERATE"
    mode: str = "ADVISE"
    proposed_orders: Optional[List[Dict[str, Any]]] = None
    executed_orders: List[Dict[str, Any]] = Field(default_factory=list)
    human_notes: str = ""


@app.get("/api/journal")
def get_hitl_journal():
    """
    Returns full HITL Proposed-vs-Executed trade journal and exact portfolio valuation
    recalculated strictly from actually executed ETFs (plus HITL Value-Add vs. pure AI shadow).
    """
    df = get_market_data()
    return recalculate_portfolio_from_journal(prices_df=df, sync_ledger=False)


@app.post("/api/journal/audit")
def audit_hitl_draft_orders(req: JournalRecordRequest):
    """
    Pre-trade live risk audit for Step 2 (HITL in-place editor).
    Simulates post-trade holdings from current actual positions + draft executed orders
    and checks all MiFID II caps, Method A Hard 1D 95% VaR, and 60d Max Correlation
    WITHOUT modifying the journal or ledger.
    """
    df = get_market_data()
    t_date, default_as_of = sim_engine.resolve_dates(req.trading_date)
    as_of_date = req.as_of_date or default_as_of

    date_slice = df.loc[:as_of_date]
    ref_px = {
        col: float(date_slice[col].dropna().iloc[-1])
        for col in date_slice.columns
        if not date_slice[col].dropna().empty
    } if not date_slice.empty else {}

    # Start from current actual positions marked to T-1 close
    post_vals: Dict[str, float] = {}
    for tkr, pos in _ledger.positions.items():
        if float(pos.shares) > 1e-6:
            px = ref_px.get(tkr, float(pos.current_price))
            post_vals[tkr] = float(pos.shares) * px
    avail_cash = float(_ledger.cash)
    nav_now = max(1.0, avail_cash + sum(post_vals.values()))

    draft = list(req.executed_orders[:5])
    sells = [o for o in draft if str(o.get("action", "BUY")).upper() == "SELL"]
    buys = [o for o in draft if str(o.get("action", "BUY")).upper() != "SELL"]

    unheld_sell_violations: List[str] = []
    for o in sells:
        tkr = o.get("ticker", "")
        held_v = post_vals.get(tkr, 0.0)
        if held_v <= 1.0:
            unheld_sell_violations.append(
                f"Short-Selling Not Permitted: Cannot SELL '{tkr}' because it is not currently held in your portfolio."
            )
            continue
        amt = float(o.get("amount_eur") or 0.0)
        pct = float(o.get("weight_pct") or 0.0)
        sell_v = amt if amt > 0 else (nav_now * (pct / 100.0) if pct > 0 else held_v)
        sell_v = min(held_v, sell_v)
        if sell_v >= held_v * 0.985:
            sell_v = held_v
            post_vals.pop(tkr, None)
        else:
            post_vals[tkr] = held_v - sell_v
        avail_cash += sell_v

    for o in buys:
        tkr = o.get("ticker", "")
        if not tkr:
            continue
        amt = float(o.get("amount_eur") or 0.0)
        pct = float(o.get("weight_pct") or 0.0)
        buy_v = amt if amt > 0 else (nav_now * (pct / 100.0) if pct > 0 else 0.0)
        if buy_v <= 1.0:
            continue
        post_vals[tkr] = post_vals.get(tkr, 0.0) + buy_v
        avail_cash -= buy_v

    post_nav = max(1.0, avail_cash + sum(post_vals.values()))
    post_weights = {t: round(v / post_nav, 4) for t, v in post_vals.items() if v > 1.0}

    rm = RiskManager(risk_profile=req.risk_profile)
    active_buy_tkrs = {o.get("ticker", "") for o in buys if o.get("ticker")}
    ev = rm.evaluate_portfolio(
        post_weights,
        order_count=len(req.executed_orders),
        as_of_date=as_of_date,
        allow_passive_drift=True,
        active_buy_tickers=active_buy_tkrs,
    )
    if unheld_sell_violations:
        ev.violations.extend(unheld_sell_violations)
        ev.is_approved = False
    if avail_cash < -1.0:
        ev.violations.append(f"Insufficient Cash: Draft BUY orders exceed available cash by €{abs(avail_cash):,.2f}.")
        ev.is_approved = False

    cmat = rm.get_correlation_matrix(list(post_weights.keys()), as_of_date=as_of_date, window=60)
    max_corr = 0.0
    if not cmat.empty and len(cmat.columns) >= 2:
        arr = cmat.values.copy()
        np.fill_diagonal(arr, -1.0)
        max_corr = round(float(np.nanmax(arr)), 2)

    # Per-order System Technical & Quantitative Macro Evaluation for HITL review
    order_evaluations: List[Dict[str, Any]] = []
    try:
        from src.agents.portfolio import resolve_macro_tilt
        meta_map = {e.ticker: e for e in ETF_UNIVERSE}
        tech_signals = evaluate_all_etfs(date_slice) if not date_slice.empty else {}
        try:
            q_macro = evaluate_macro_indicator_agent(trading_date=t_date, as_of_date=as_of_date, force_refresh=False)
        except Exception:
            q_macro = None

        w_macro = float(np.clip(getattr(q_macro, "recommended_macro_weight", 0.40), 0.0, 0.50)) if q_macro else 0.40
        w_tech = 1.0 - w_macro
        theme_tilts = q_macro.theme_macro_tilts if q_macro else {}
        macro_regime_now = q_macro.macro_regime if q_macro else "NEUTRAL"

        # Compute full 50-ETF blended conviction ranking for exact universe rank context
        all_convictions: Dict[str, float] = {}
        for tk, sig in tech_signals.items():
            m_tk = meta_map.get(tk)
            if not m_tk:
                continue
            ts_val = sig.get("composite_score", 0.0) if isinstance(sig, dict) else getattr(sig, "composite_score", 0.0)
            mt_val = resolve_macro_tilt(tk, m_tk, theme_tilts)
            all_convictions[tk] = round(float(np.clip(w_tech * ts_val + w_macro * mt_val, -1.0, 1.0)), 4)

        ranked_tickers = [tk for tk, _ in sorted(all_convictions.items(), key=lambda x: x[1], reverse=True)]
        rank_map = {tk: idx + 1 for idx, tk in enumerate(ranked_tickers)}

        draft_tickers = list(dict.fromkeys([str(o.get("ticker", "")) for o in draft if o.get("ticker")]))
        asset_vols = rm.get_asset_volatilities(draft_tickers, as_of_date=as_of_date, window=60)
        eval_corr_tickers = list(dict.fromkeys(list(post_weights.keys()) + draft_tickers))
        cmat_eval = rm.get_correlation_matrix(eval_corr_tickers, as_of_date=as_of_date, window=60)

        for o in draft:
            tkr = str(o.get("ticker", "")).strip()
            if not tkr:
                continue
            act = str(o.get("action", "BUY")).upper()
            amt = float(o.get("amount_eur") or 0.0)
            pct = float(o.get("weight_pct") or 0.0)
            eff_eur = round(amt if amt > 0 else (nav_now * (pct / 100.0) if pct > 0 else 0.0), 2)
            m = meta_map.get(tkr)
            sig = tech_signals.get(tkr)
            sig_d = sig.model_dump() if hasattr(sig, "model_dump") else (sig if isinstance(sig, dict) else {})

            tech_score = round(float(sig_d.get("composite_score", 0.0)), 3)
            rf_prob = round(float(sig_d.get("rf_probability", 0.5)) * 100.0, 1)
            pred_class = int(sig_d.get("predicted_class", 1 if rf_prob >= 50.0 else 0))
            trend = str(sig_d.get("trend", "NEUTRAL"))
            rsi_14 = round(float(sig_d.get("rsi_14", 50.0)), 1)
            rsi_sig = str(sig_d.get("rsi_signal", "NEUTRAL"))
            roc_21d = round(float(sig_d.get("roc_21d_pct", 0.0)), 2)
            roc_63d = round(float(sig_d.get("roc_63d_pct", 0.0)), 2)
            summary_reason = str(sig_d.get("summary_reason", "Technical evaluation unavailable."))
            macro_tilt = round(float(resolve_macro_tilt(tkr, m, theme_tilts)), 3) if m else 0.0
            blended_conv = round(float(all_convictions.get(tkr, w_tech * tech_score + w_macro * macro_tilt)), 3)
            uni_rank = rank_map.get(tkr)

            # Max 60d correlation against other post-trade holdings
            peer_corr = None
            if not cmat_eval.empty and tkr in cmat_eval.columns:
                peers = [p for p in post_weights.keys() if p != tkr and p in cmat_eval.columns]
                if peers:
                    cvals = [float(cmat_eval.at[tkr, p]) for p in peers if pd.notna(cmat_eval.at[tkr, p])]
                    if cvals:
                        peer_corr = round(max(cvals), 2)

            # Determine System Alignment Verdict
            flags: List[str] = []
            if act == "BUY":
                if blended_conv >= 0.05 and tech_score >= 0.0:
                    verdict_code = "ALIGNED"
                    verdict_label = "Model Aligned (Positive Conviction)"
                elif blended_conv < -0.05 or tech_score <= -0.15:
                    verdict_code = "CONTRARIAN"
                    verdict_label = "Counter-Model BUY (Weak/Downtrend Signal)"
                else:
                    verdict_code = "CAUTION"
                    verdict_label = "Mixed / Neutral Signal"
                if m and (m.distribution_policy or "ACC").upper() == "DIST":
                    flags.append("DIST ETF (QDC FAQ Q11: dividends are not credited to cash)")
                if m and m.is_amplified_leveraged and macro_regime_now in ("RISK_OFF", "STAGFLATION"):
                    flags.append(f"Amplified leverage ({m.leverage:+.0f}x) in {macro_regime_now}: high volatility drag risk")
                if peer_corr is not None and peer_corr > 0.75:
                    flags.append(f"High correlation ({peer_corr:.2f}) with existing portfolio holding")
            else:
                if blended_conv <= 0.0 or (uni_rank is not None and uni_rank > 15):
                    verdict_code = "ALIGNED"
                    verdict_label = "Model Aligned (Weak / Lower-Ranked)"
                elif blended_conv >= 0.08 and (uni_rank is not None and uni_rank <= 8):
                    verdict_code = "CONTRARIAN"
                    verdict_label = "Counter-Model SELL (Top-Ranked Holding)"
                else:
                    verdict_code = "CAUTION"
                    verdict_label = "Neutral Trim / Rebalance"

            order_evaluations.append({
                "action": act,
                "ticker": tkr,
                "theme": m.theme if m else "General",
                "distribution_policy": (m.distribution_policy if m else "ACC"),
                "leverage": float(m.leverage) if m else 1.0,
                "amount_eur": eff_eur,
                "ref_price_eur": round(float(ref_px.get(tkr, 0.0)), 4),
                "post_weight_pct": round(float(post_weights.get(tkr, 0.0)) * 100.0, 1),
                "rf_probability_pct": rf_prob,
                "predicted_class": pred_class,
                "tech_score": tech_score,
                "macro_tilt": macro_tilt,
                "blended_conviction": blended_conv,
                "universe_rank": uni_rank,
                "universe_total": len(ranked_tickers),
                "trend": trend,
                "rsi_14": rsi_14,
                "rsi_signal": rsi_sig,
                "roc_21d_pct": roc_21d,
                "roc_63d_pct": roc_63d,
                "asset_vol_60d_pct": round(float(asset_vols.get(tkr, 0.20)) * 100.0, 1),
                "max_corr_with_portfolio": peer_corr,
                "summary_reason": summary_reason,
                "verdict_code": verdict_code,
                "verdict_label": verdict_label,
                "flags": flags,
            })
    except Exception:
        order_evaluations = []

    return {
        "is_approved": ev.is_approved,
        "violations": ev.violations,
        "warnings": ev.warnings,
        "var_95_daily_pct": round(ev.var_95_daily_pct, 2),
        "max_var_target": round(rm.max_var_target, 2),
        "portfolio_volatility_annualized": round(ev.portfolio_volatility_annualized, 2),
        "max_volatility_target": round(rm.max_volatility_target, 1),
        "max_pairwise_corr_60d": max_corr,
        "post_cash_eur": round(avail_cash, 2),
        "post_cash_pct": round(max(0.0, (avail_cash / post_nav) * 100.0), 1),
        "order_count": len(req.executed_orders),
        "risk_summary": ev.risk_summary,
        "order_evaluations": order_evaluations,
    }


@app.post("/api/journal/record")
def post_hitl_journal_record(req: JournalRecordRequest):
    """
    Logs AI proposed orders alongside human-adjusted actual executed orders (<= 5 orders),
    recalculates Portfolio NAV & Positions strictly from actually traded ETFs, and syncs PortfolioLedger.
    """
    _REBALANCE_RESPONSE_CACHE.clear()
    df = get_market_data()
    t_date, default_as_of = sim_engine.resolve_dates(req.trading_date)
    as_of_date = req.as_of_date or default_as_of
    proposed = req.proposed_orders if req.proposed_orders is not None else _last_ai_proposed_orders

    try:
        res = record_hitl_session(
            trading_date=t_date,
            as_of_date=as_of_date,
            proposed_orders=proposed,
            executed_orders=req.executed_orders,
            human_notes=req.human_notes,
            risk_profile=req.risk_profile,
            mode=req.mode,
            prices_df=df,
            sync_ledger=True,
            ledger=_ledger,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    return res


@app.get("/api/ledger/history")
def get_ledger_history():
    """Returns complete trade log and historical mark-to-market snapshots."""
    return {
        "trade_log": [
            {
                "trade_date": tr.trade_date,
                "ticker": tr.ticker,
                "action": tr.action,
                "shares": round(tr.shares, 4),
                "price": round(tr.price, 4),
                "total_amount": round(tr.total_amount, 2),
                "fee": tr.fee
            }
            for tr in reversed(_ledger.trade_history)
        ],
        "snapshots": [
            {
                "trade_date": s.trade_date,
                "cash": round(s.cash, 2),
                "invested_value": round(s.invested_value, 2),
                "total_nav": round(s.total_nav, 2),
                "period_return_pct": round(s.period_return_pct, 2),
                "cumulative_return_pct": round(s.cumulative_return_pct, 2),
                "holdings": s.holdings
            }
            for s in _ledger.snapshots
        ]
    }


# Serve the Minimal Belfius ReBel Web UI (Production v2.5)
@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_path = WEB_DIR / "index.html"
    if index_path.exists():
        return index_path.read_text(encoding="utf-8")
    return "<h1>Belfius ReBel UI Loading...</h1>"


# Serve the Original Dark Neo-Terminal UI Backup
@app.get("/legacy", response_class=HTMLResponse)
def serve_legacy_index():
    backup_path = WEB_DIR / "index_v1_backup.html"
    if backup_path.exists():
        return backup_path.read_text(encoding="utf-8")
    return "<h1>Legacy UI Backup Not Found</h1>"


@app.on_event("startup")
def prewarm_application_cache():
    """Pre-warms market data, technical ML signals, macro agent, and initial Mandate rebalancing on server startup."""
    try:
        df = get_market_data()
        t_req = sim_engine.current_trading_date
        t_date, as_of_date = sim_engine.resolve_dates(t_req)
        date_slice = df.loc[:as_of_date] if not df.empty else df
        evaluate_all_etfs(date_slice)
        evaluate_macro_agent(trading_date=t_date, reference_date=as_of_date)
        run_rebalance(RebalanceRequest(trading_date=t_date, risk_profile=sim_engine.risk_profile, mode="MANDATE"))
        print(f"Pre-warmed market cache for session {t_date} (Close T-1: {as_of_date})")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Startup pre-warming notice: {e}")

