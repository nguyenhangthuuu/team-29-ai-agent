# tests/test_mas_validation.py
"""
Layer-1 Deterministic Verification & Contract Test Suite (Class 11 Validation Pyramid).
Run via: pytest tests/test_mas_validation.py -v
"""
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

try:
    import pytest
except ImportError:
    pytest = None  # Allows standalone execution via `python3 tests/test_mas_validation.py`


@contextmanager
def _expect_raises(exc_type):
    try:
        yield
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised, but no exception occurred.")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Disable live yfinance ex-dividend web lookups during deterministic unit tests
import src.pipeline.ex_dividend as _exd
_exd.get_ticker_ex_div_alert = lambda *args, **kwargs: None

from src.pipeline.llm_router import DEFAULT_GEMINI_CHAIN, _build_gemini_model_chain
from src.agents.risk import RiskManager
from src.agents.macro_indicator import (
    MacroIndicatorBriefing,
    RATES_PANEL_CACHE,
    MMSR_OIS_CACHE,
    MARKET_BARO_CACHE,
    compute_macro_indicator_from_panels,
)
from src.agents.news_event import (
    CentralBankToneShift,
    get_central_bank_artifact,
    evaluate_qualitative_news_agent,
)
from src.agents.portfolio import PortfolioManagerAgent, resolve_macro_tilt
from src.orchestration.graph import (
    build_advisory_graph,
    build_qdc_graph,
    _route_after_risk_audit,
    MAX_RISK_CRITIQUE_ITERS,
)


# ---------------------------------------------------------------------
# 1. LLM Router Model Chain Verification (P0 #1)
# ---------------------------------------------------------------------

def test_llm_router_uses_real_gemini_models():
    chain = _build_gemini_model_chain()
    assert len(DEFAULT_GEMINI_CHAIN) >= 3
    for m in DEFAULT_GEMINI_CHAIN:
        assert not m.startswith("gemini-3."), f"Non-existent model ID found: {m}"
    assert "gemini-2.5-flash" in DEFAULT_GEMINI_CHAIN
    assert len(chain) >= 1


# ---------------------------------------------------------------------
# 2. RiskManager Absolute Path, Override Signature & Water-Filling (P0 #2, P1 #4, P1 #6)
# ---------------------------------------------------------------------

def test_risk_manager_loads_returns_independent_of_cwd(tmp_path=None):
    orig_cwd = os.getcwd()
    target_dir = str(tmp_path) if tmp_path is not None else tempfile.gettempdir()
    try:
        os.chdir(target_dir)
        rm = RiskManager(risk_profile="MODERATE")
        assert rm.returns_df is not None and not rm.returns_df.empty
        vol, var95, cvar95 = rm.compute_portfolio_var(
            {"EUROPE 600": 0.45, "WORLD MIN VOL": 0.45},
            as_of_date="2026-11-30",
        )
        assert vol > 0.0
        assert var95 < 0.0
        assert cvar95 <= var95
    finally:
        os.chdir(orig_cwd)


def test_risk_manager_validate_user_override_accepts_order_count_and_as_of():
    rm = RiskManager(risk_profile="MODERATE")
    # 6 existing holdings (valid across multiple sessions) with only 2 orders placed today
    six_holdings = {
        "EUROPE 600": 0.15,
        "BEL 20": 0.15,
        "WORLD MIN VOL": 0.15,
        "STAPLES": 0.15,
        "GOLD": 0.15,
        "OVERNIGHT CASH": 0.15,
    }
    ok, violations, _ = rm.validate_user_override(
        six_holdings, order_count=2, as_of_date="2026-11-20"
    )
    assert ok is True, f"Unexpected violations: {violations}"
    assert len(violations) == 0

    # Exceeding 5 actual orders today must still be rejected
    ok_bad, viol_bad, _ = rm.validate_user_override(
        six_holdings, order_count=6, as_of_date="2026-11-20"
    )
    assert ok_bad is False
    assert any("Order Count Breach" in v for v in viol_bad)


def test_risk_manager_water_filling_redistributes_surplus_from_leveraged_cap():
    rm = RiskManager(risk_profile="MODERATE")  # max_single=18%, max_lev=5%, min_cash=10%, max_var=2.0%
    # Diversified moderate-vol basket (within 2.0% VaR limit) to verify water-filling without dead cash
    raw = {
        "PALLADIUM LVG": 0.20,  # gets clamped down to 0.05 -> frees 0.15
        "EUROPE 600": 0.15,
        "STAPLES": 0.15,
        "GOLD": 0.15,
        "WORLD MIN VOL": 0.15,
    }
    adj = rm.auto_rebalance_to_limits(raw, max_holdings=5, redistribute_surplus=True, as_of_date="2026-11-30")
    assert adj["PALLADIUM LVG"] <= 0.0501
    # Uncapped non-leveraged ETFs should scale up toward 18% cap (4*18% + 5% = 77%)
    assert sum(adj.values()) >= 0.75, f"Capital leaked into dead cash: {adj}"
    ev = rm.evaluate_portfolio(adj, order_count=5, as_of_date="2026-11-30")
    assert ev.is_approved is True
    assert abs(ev.var_95_daily_pct) <= rm.max_var_target + 0.01


def test_method_a_hard_var_guardrail_and_soft_vol_warning():
    rm = RiskManager(risk_profile="MODERATE")  # max_var_target = 2.00%, max_vol = 18.0%
    # Ultra-high-vol basket whose 1D 95% VaR exceeds -2.00%
    high_vol_basket = {
        "SILVER MINERS": 0.18,
        "COPPER MINERS": 0.18,
        "URANIUM": 0.18,
        "SEMIS": 0.18,
        "PALLADIUM LVG": 0.05,
    }
    ev_raw = rm.evaluate_portfolio(high_vol_basket, order_count=5, as_of_date="2026-10-30")
    assert abs(ev_raw.var_95_daily_pct) > rm.max_var_target
    assert ev_raw.is_approved is False, "Method A must reject portfolios breaching max_var_target!"
    assert any("VaR" in v for v in ev_raw.violations), f"Expected VaR violation, got: {ev_raw.violations}"

    # Auto-rebalance must proportionally scale risky weights into Cash so VaR <= 2.00%
    adj = ev_raw.adjusted_weights
    assert sum(adj.values()) < sum(high_vol_basket.values())
    ev_adj = rm.evaluate_portfolio(adj, order_count=len(adj), as_of_date="2026-10-30")
    assert ev_adj.is_approved is True, f"VaR-adjusted portfolio still rejected: {ev_adj.violations}"
    assert abs(ev_adj.var_95_daily_pct) <= rm.max_var_target + 0.01

    # Soft volatility warning check: a portfolio with Vol > 18% but VaR <= 2.00% MUST still be approved
    # (verifies Method A keeps max_volatility_target as advisory warning, not hard block)
    if ev_adj.portfolio_volatility_annualized > rm.max_volatility_target:
        assert any("Elevated Volatility" in w for w in ev_adj.warnings)


def test_inverse_volatility_conviction_sizing_favors_lower_vol_asset():
    rm = RiskManager(risk_profile="MODERATE")
    pm = PortfolioManagerAgent(risk_manager=rm)
    # Give identical conviction to low-vol (STAPLES, WORLD MIN VOL) and high-vol (SILVER MINERS, KOREA, SEMIS)
    tech_signals = {
        "STAPLES": {"composite_score": 0.30, "rf_probability": 0.65, "trend": "BULLISH", "summary_reason": "low vol"},
        "WORLD MIN VOL": {"composite_score": 0.30, "rf_probability": 0.65, "trend": "BULLISH", "summary_reason": "low vol"},
        "SILVER MINERS": {"composite_score": 0.30, "rf_probability": 0.65, "trend": "BULLISH", "summary_reason": "high vol"},
        "KOREA": {"composite_score": 0.30, "rf_probability": 0.65, "trend": "BULLISH", "summary_reason": "high vol"},
        "SEMIS": {"composite_score": 0.30, "rf_probability": 0.65, "trend": "BULLISH", "summary_reason": "high vol"},
    }
    neutral_macro = _dummy_macro("NEUTRAL")
    # Equalize macro tilts so conviction is identical across all 5 assets
    neutral_macro.theme_macro_tilts = {k: 0.20 for k in neutral_macro.theme_macro_tilts}

    prop, risk_eval = pm.construct_portfolio(
        trading_date="2026-11-02",
        tech_signals=tech_signals,
        macro_briefing=neutral_macro,
        starting_capital_eur=10000.0,
        risk_profile="MODERATE",
        as_of_date="2026-10-30",
        skip_llm_memo=True,
    )
    weights_by_tkr = {o.ticker: o.target_weight_pct for o in prop.orders}
    assert weights_by_tkr["STAPLES"] > weights_by_tkr["SILVER MINERS"], (
        f"Expected Inverse-Vol to allocate more to low-vol STAPLES than high-vol SILVER MINERS: {weights_by_tkr}"
    )
    assert weights_by_tkr["WORLD MIN VOL"] > weights_by_tkr["KOREA"], (
        f"Expected Inverse-Vol to allocate more to WORLD MIN VOL than KOREA: {weights_by_tkr}"
    )
    assert risk_eval.is_approved is True
    assert abs(risk_eval.var_95_daily_pct) <= rm.max_var_target + 0.01


def test_portfolio_case_b_emits_var_derisk_trim_on_high_vol_incumbents():
    rm = RiskManager(risk_profile="MODERATE")  # max_var_target = 2.00%
    pm = PortfolioManagerAgent(risk_manager=rm)
    # Existing holdings: 5 high-vol ETFs (individually <=18%, themes <=35%) whose combined VaR > 2.00%
    holdings = {
        "SILVER MINERS": {"ticker": "SILVER MINERS", "shares": 50.0, "market_value": 1750.0},
        "COPPER MINERS": {"ticker": "COPPER MINERS", "shares": 50.0, "market_value": 1750.0},
        "URANIUM": {"ticker": "URANIUM", "shares": 40.0, "market_value": 1750.0},
        "SEMIS": {"ticker": "SEMIS", "shares": 30.0, "market_value": 1750.0},
        "KOREA": {"ticker": "KOREA", "shares": 30.0, "market_value": 1750.0},
    }
    tech_signals = {
        t: {"composite_score": 0.30, "rf_probability": 0.65, "trend": "BULLISH", "summary_reason": "strong momentum"}
        for t in holdings
    }
    prop, risk_eval = pm.construct_portfolio(
        trading_date="2026-11-05",
        tech_signals=tech_signals,
        macro_briefing=_dummy_macro("NEUTRAL"),
        starting_capital_eur=10000.0,
        risk_profile="MODERATE",
        current_holdings=holdings,
        as_of_date="2026-11-04",
        skip_llm_memo=True,
    )
    assert len(prop.orders) <= 5
    assert any(o.action == "SELL" and "VAR DE-RISK TRIM" in o.rationale for o in prop.orders), (
        f"Expected [VAR DE-RISK TRIM] order on VaR-breaching holdings, got: {prop.orders}"
    )
    assert risk_eval.is_approved is True, f"Post-trim portfolio still rejected: {risk_eval.violations}"
    assert abs(risk_eval.var_95_daily_pct) <= rm.max_var_target + 0.01


# ---------------------------------------------------------------------
# 3. PortfolioManager Day-1 Water-Filling & Case-B Theme Cap Trim (P0 #2, P0 #3)
# ---------------------------------------------------------------------

def _dummy_macro(regime: str = "NEUTRAL", w_macro: float = 0.40) -> MacroIndicatorBriefing:
    return MacroIndicatorBriefing(
        trading_date="2026-11-02",
        as_of_date="2026-10-30",
        macro_regime=regime,
        recommended_macro_weight=w_macro,
        market_sentiment_score=0.10,
        eu_policy_gap=0.50,
        us_policy_gap=0.80,
        transatlantic_2y_spread=1.70,
        theme_macro_tilts={
            "Technology": 0.25,
            "European Equities": 0.25,
            "Emerging Markets": 0.10,
            "Energy & Commodities": 0.25,
            "Precious Metals": 0.35,
            "Govt Bonds (Long Duration)": -0.30,
            "High Yield Credit": 0.15,
            "Money Market (Cash)": 0.10,
            "Defensive Equities": 0.20,
            "Defensive Sectors": 0.20,
            "Digital Assets": 0.10,
        },
        executive_summary="Synthetic unit test macro briefing.",
    )


def test_portfolio_day1_no_cash_leakage_when_multiple_leveraged_etfs_rank_top():
    rm = RiskManager(risk_profile="MODERATE")
    pm = PortfolioManagerAgent(risk_manager=rm)

    # Simulate Day-1 Nov 2 edge case: two leveraged ETFs score highest alongside moderate-vol ETFs
    tech_signals = {
        "PALLADIUM LVG": {"composite_score": 0.40, "rf_probability": 0.70, "trend": "BULLISH", "summary_reason": "test"},
        "COPPER LVG": {"composite_score": 0.38, "rf_probability": 0.69, "trend": "BULLISH", "summary_reason": "test"},
        "EUROPE 600": {"composite_score": 0.35, "rf_probability": 0.68, "trend": "BULLISH", "summary_reason": "test"},
        "GOLD": {"composite_score": 0.32, "rf_probability": 0.66, "trend": "BULLISH", "summary_reason": "test"},
        "STAPLES": {"composite_score": 0.30, "rf_probability": 0.65, "trend": "BULLISH", "summary_reason": "test"},
        "WORLD MIN VOL": {"composite_score": 0.28, "rf_probability": 0.64, "trend": "BULLISH", "summary_reason": "test"},
        "HEALTH CARE": {"composite_score": 0.25, "rf_probability": 0.62, "trend": "BULLISH", "summary_reason": "test"},
    }
    prop, risk_eval = pm.construct_portfolio(
        trading_date="2026-11-02",
        tech_signals=tech_signals,
        macro_briefing=_dummy_macro("NEUTRAL"),
        starting_capital_eur=10000.0,
        risk_profile="MODERATE",
        as_of_date="2026-10-30",
        skip_llm_memo=True,
    )
    # Must NOT waste a slot on the 2nd leveraged ETF -> all 5 orders deployed & cash <= 25% (vs old 45.2% bug!)
    assert len(prop.orders) == 5
    assert prop.cash_weight_pct <= 25.0, f"Day-1 cash leakage persisted: {prop.cash_weight_pct}%"
    assert risk_eval.is_approved is True
    assert abs(risk_eval.var_95_daily_pct) <= rm.max_var_target + 0.01


def test_portfolio_case_b_trims_drifted_theme_cap_above_35_pct():
    rm = RiskManager(risk_profile="MODERATE")  # max_theme_weight = 35%
    pm = PortfolioManagerAgent(risk_manager=rm)

    # Existing holdings drifted to 39% Precious Metals (19% + 16% + 4%)
    holdings = {
        "GOLD MINERS": {"ticker": "GOLD MINERS", "shares": 25.0, "market_value": 1900.0},
        "SILVER MINERS": {"ticker": "SILVER MINERS", "shares": 50.0, "market_value": 1600.0},
        "GOLD": {"ticker": "GOLD", "shares": 6.0, "market_value": 400.0},
        "STAPLES": {"ticker": "STAPLES", "shares": 30.0, "market_value": 1600.0},
        "WORLD MIN VOL": {"ticker": "WORLD MIN VOL", "shares": 22.0, "market_value": 1600.0},
        "DEFENSE": {"ticker": "DEFENSE", "shares": 30.0, "market_value": 1500.0},
    }
    tech_signals = {
        t: {"composite_score": 0.15, "rf_probability": 0.57, "trend": "BULLISH", "summary_reason": "test"}
        for t in holdings
    }
    tech_signals["GOLD"]["composite_score"] = 0.05  # Weakest inside Precious Metals

    prop, risk_eval = pm.construct_portfolio(
        trading_date="2026-11-26",
        tech_signals=tech_signals,
        macro_briefing=_dummy_macro("RISK_OFF"),
        starting_capital_eur=10000.0,
        risk_profile="MODERATE",
        current_holdings=holdings,
        as_of_date="2026-11-25",
        skip_llm_memo=True,
    )
    sell_tickers = [o.ticker for o in prop.orders if o.action == "SELL"]
    assert len(sell_tickers) >= 1, "Expected mandatory trim on breached Precious Metals theme (>35%)!"
    assert len(prop.orders) <= 5
    pm_weight = risk_eval.theme_concentrations.get("Precious metals", 0.0)
    assert pm_weight <= 0.351, f"Theme cap still breached after trim: {pm_weight}"
    assert risk_eval.is_approved is True, f"Risk still rejected: {risk_eval.violations}"


# ---------------------------------------------------------------------
# 4. Macro Tilt Separation, Inverse Sign-Flip & Zero-Lookahead Contracts
# ---------------------------------------------------------------------

def test_resolve_macro_tilt_separates_fixed_income_and_inverts_short_etfs():
    from src.pipeline.etf_universe import ETF_UNIVERSE
    meta_map = {e.ticker: e for e in ETF_UNIVERSE}
    tilts = {
        "Technology": 0.30,
        "European Equities": 0.25,
        "Govt Bonds (Long Duration)": -0.52,
        "High Yield Credit": 0.20,
        "Money Market (Cash)": 0.28,
        "Defensive Equities": 0.15,
    }
    assert resolve_macro_tilt("US TREASURY 20Y", meta_map["US TREASURY 20Y"], tilts) == -0.52
    assert resolve_macro_tilt("HIGHY BOND", meta_map["HIGHY BOND"], tilts) == 0.20
    assert resolve_macro_tilt("OVERNIGHT CASH", meta_map["OVERNIGHT CASH"], tilts) == 0.28
    assert resolve_macro_tilt("STOXX SHORT", meta_map["STOXX SHORT"], tilts) == -0.25
    assert resolve_macro_tilt("S&P 500 SHORT", meta_map["S&P 500 SHORT"], tilts) == -0.30


def test_macro_indicator_60_40_default_and_point_in_time():
    assert RATES_PANEL_CACHE.exists() and MARKET_BARO_CACHE.exists(), "Local macro parquet caches missing"
    rates = pd.read_parquet(RATES_PANEL_CACHE)
    baro = pd.read_parquet(MARKET_BARO_CACHE)
    mmsr = pd.read_parquet(MMSR_OIS_CACHE) if MMSR_OIS_CACHE.exists() else None
    brief = compute_macro_indicator_from_panels(rates, baro, mmsr, "2026-12-07", "2026-12-04")
    assert brief.recommended_macro_weight == 0.40
    assert brief.as_of_date == "2026-12-04"
    assert "Govt Bonds (Long Duration)" in brief.theme_macro_tilts
    assert "High Yield Credit" in brief.theme_macro_tilts
    assert "Money Market (Cash)" in brief.theme_macro_tilts


# ---------------------------------------------------------------------
# 5. Qualitative Policy & News Agent (0% Optimizer Weight + Real Local PDFs)
# ---------------------------------------------------------------------

def test_qualitative_news_zero_optimizer_weight_and_real_pdf_summaries():
    fed_art, _ = get_central_bank_artifact("FED", reference_date="2026-12-04")
    ecb_art, _ = get_central_bank_artifact("ECB", reference_date="2026-12-04")
    assert fed_art.pdf_downloaded is True and Path(fed_art.local_pdf_path).exists()
    assert ecb_art.pdf_downloaded is True and Path(ecb_art.local_pdf_path).exists()
    # Must be real prose summary, NOT dot-leader Table of Contents!
    assert len(fed_art.executive_summary) > 150 and ". . ." not in fed_art.executive_summary
    assert len(ecb_art.executive_summary) > 150 and ". . ." not in ecb_art.executive_summary

    qual = evaluate_qualitative_news_agent(
        as_of_date="2026-12-04", use_llm=False, fetch_headlines=False
    )
    assert qual.optimizer_weight == 0.0


def test_pydantic_schemas_reject_out_of_bounds_values():
    with _expect_raises(ValidationError):
        CentralBankToneShift(
            bank="FED",
            comparison_mode="REDLINE_DIFF",
            current_doc_date="2026-10-28",
            forward_guidance_shift=2.5,  # Invalid: must be in [-1.0, 1.0]
        )


# ---------------------------------------------------------------------
# 6. LangGraph Adversarial Risk Critique Loop Verification (P1 #5)
# ---------------------------------------------------------------------

def test_langgraph_adversarial_critique_loop_compiles_and_terminates():
    adv_graph = build_advisory_graph()
    qdc_graph = build_qdc_graph()
    assert "risk_audit_node" in adv_graph.nodes
    assert "risk_audit_node" in qdc_graph.nodes

    # Unapproved with iter < MAX -> routes to revise_portfolio
    assert _route_after_risk_audit({
        "risk_evaluation": {"is_approved": False, "violations": ["Leveraged breach"]},
        "critique_iteration": 1,
        "risk_critique_feedback": "avoid leveraged",
    }) == "revise_portfolio"

    # Hard termination guard at MAX_RISK_CRITIQUE_ITERS (prevents infinite debate loops!)
    assert _route_after_risk_audit({
        "risk_evaluation": {"is_approved": False, "violations": ["Leveraged breach"]},
        "critique_iteration": MAX_RISK_CRITIQUE_ITERS,
        "risk_critique_feedback": "avoid leveraged",
    }) == "proceed"

    # Approved -> immediately proceeds
    assert _route_after_risk_audit({
        "risk_evaluation": {"is_approved": True, "violations": []},
        "critique_iteration": 0,
        "risk_critique_feedback": None,
    }) == "proceed"


# ---------------------------------------------------------------------
# 7. Financial Logic Fixes: Flaw #2 (Sigmoid), Flaw #3 (Correlation), Flaw #4 (Swap Hurdle)
# ---------------------------------------------------------------------

def test_macro_sigmoid_smooth_transition_across_vix_22():
    import pandas as pd
    from src.agents.macro_indicator import compute_macro_indicator_from_panels

    dates = pd.bdate_range("2026-09-01", "2026-11-02")
    rates = pd.DataFrame({
        "EUR_ESTR": 2.40, "EUR_3M": 2.60, "EUR_2Y": 2.90, "EUR_10Y": 3.20,
        "DFF": 3.90, "DGS2": 4.50, "DGS10": 4.80, "T10YIE": 2.10, "DFII10": 2.70,
        "BAMLH0A0HYM2": 3.50,
    }, index=dates)

    baro_lo = pd.DataFrame({"VIX": 21.9, "BRENT": 74.0, "DXY": 103.5, "EURUSD": 1.08, "GOLD": 2650.0}, index=dates)
    baro_hi = pd.DataFrame({"VIX": 22.1, "BRENT": 74.0, "DXY": 103.5, "EURUSD": 1.08, "GOLD": 2650.0}, index=dates)
    baro_crisis = pd.DataFrame({"VIX": 30.0, "BRENT": 74.0, "DXY": 103.5, "EURUSD": 1.08, "GOLD": 2650.0}, index=dates)

    b_lo = compute_macro_indicator_from_panels(rates, baro_lo, pd.DataFrame(), "2026-11-02", "2026-11-02")
    b_hi = compute_macro_indicator_from_panels(rates, baro_hi, pd.DataFrame(), "2026-11-02", "2026-11-02")
    b_cr = compute_macro_indicator_from_panels(rates, baro_crisis, pd.DataFrame(), "2026-11-02", "2026-11-02")

    # Smoothness across VIX=22.0: NO binary cliff (every tilt jumps by < 0.03 vs old 0.40-0.57 jump!)
    for k in ("Technology", "Defensive Equities", "Precious Metals", "Emerging Markets", "European Equities"):
        diff = abs(b_hi.theme_macro_tilts[k] - b_lo.theme_macro_tilts[k])
        assert diff < 0.03, f"Binary cliff detected on '{k}': {b_lo.theme_macro_tilts[k]} -> {b_hi.theme_macro_tilts[k]}"

    # Monotonicity: stress_probability strictly increases with VIX & crisis triggers RISK_OFF
    assert b_lo.stress_probability < b_hi.stress_probability < b_cr.stress_probability
    assert b_cr.macro_regime == "RISK_OFF"
    assert b_cr.theme_macro_tilts["Defensive Equities"] > b_lo.theme_macro_tilts["Defensive Equities"]
    assert b_cr.theme_macro_tilts["Technology"] < b_lo.theme_macro_tilts["Technology"]


def test_correlation_guardrail_prevents_false_diversification():
    rm = RiskManager(risk_profile="MODERATE")
    pm = PortfolioManagerAgent(risk_manager=rm)

    # Check 60d correlation between SILVER MINERS & GOLD MINERS (known high-corr pair > 0.75)
    cmat = rm.get_correlation_matrix(["SILVER MINERS", "GOLD MINERS", "S&P 500", "NASDAQ 100"], as_of_date="2026-10-30", window=60)
    assert not cmat.empty
    # Pick whichever pair has > 0.75 real correlation
    high_corr_pair = None
    for a, b in [("SILVER MINERS", "GOLD MINERS"), ("S&P 500", "NASDAQ 100")]:
        if a in cmat.columns and b in cmat.columns and float(cmat.at[a, b]) > 0.75:
            high_corr_pair = (a, b)
            break
    assert high_corr_pair is not None, f"Expected a >0.75 real correlation pair, got:\n{cmat}"
    t1, t2 = high_corr_pair

    tech_signals = {
        t1: {"composite_score": 0.45, "rf_probability": 0.72, "trend": "BULLISH", "summary_reason": "top 1"},
        t2: {"composite_score": 0.44, "rf_probability": 0.71, "trend": "BULLISH", "summary_reason": "correlated twin"},
        "STAPLES": {"composite_score": 0.30, "rf_probability": 0.65, "trend": "BULLISH", "summary_reason": "uncorr"},
        "HEALTH CARE": {"composite_score": 0.29, "rf_probability": 0.64, "trend": "BULLISH", "summary_reason": "uncorr"},
        "WORLD ENERGY": {"composite_score": 0.28, "rf_probability": 0.63, "trend": "BULLISH", "summary_reason": "uncorr"},
        "JAPAN": {"composite_score": 0.27, "rf_probability": 0.62, "trend": "BULLISH", "summary_reason": "uncorr"},
        "DEFENSE": {"composite_score": 0.26, "rf_probability": 0.61, "trend": "BULLISH", "summary_reason": "uncorr"},
    }
    neutral_macro = _dummy_macro("NEUTRAL")
    neutral_macro.theme_macro_tilts = {k: 0.15 for k in neutral_macro.theme_macro_tilts}

    prop, risk_eval = pm.construct_portfolio(
        trading_date="2026-11-02",
        tech_signals=tech_signals,
        macro_briefing=neutral_macro,
        starting_capital_eur=10000.0,
        risk_profile="MODERATE",
        as_of_date="2026-10-30",
        skip_llm_memo=True,
    )
    chosen = {o.ticker for o in prop.orders}
    assert t1 in chosen
    assert t2 not in chosen, f"False diversification not blocked: both {t1} and {t2} selected in {chosen}!"
    assert risk_eval.is_approved is True


def test_swap_conviction_hurdle_010_blocks_noisy_whipsaw():
    rm = RiskManager(risk_profile="MODERATE")
    pm = PortfolioManagerAgent(risk_manager=rm)

    # Existing compliant 6-ETF portfolio (10% exact cash, 15% each <= 18%, max theme 30% <= 35%, VaR well under 2.0%)
    holdings = {
        "STAPLES": {"ticker": "STAPLES", "shares": 28.0, "market_value": 1500.0},
        "HEALTH CARE": {"ticker": "HEALTH CARE", "shares": 25.0, "market_value": 1500.0},
        "WORLD MIN VOL": {"ticker": "WORLD MIN VOL", "shares": 20.0, "market_value": 1500.0},
        "DEFENSE": {"ticker": "DEFENSE", "shares": 30.0, "market_value": 1500.0},
        "GOLD": {"ticker": "GOLD", "shares": 22.0, "market_value": 1500.0},
        "WORLD ENERGY": {"ticker": "WORLD ENERGY", "shares": 25.0, "market_value": 1500.0},
    }
    neutral_macro = _dummy_macro("NEUTRAL")
    neutral_macro.theme_macro_tilts = {k: 0.15 for k in neutral_macro.theme_macro_tilts}

    # Case 1: New candidate (BRAZIL, uncorrelated) beats weakest incumbent by only +0.06 (< 0.10 hurdle) -> MUST HOLD (0 swaps)
    tech_small_gap = {
        "STAPLES": {"composite_score": 0.20, "rf_probability": 0.60, "trend": "BULLISH", "summary_reason": "held"},
        "HEALTH CARE": {"composite_score": 0.25, "rf_probability": 0.62, "trend": "BULLISH", "summary_reason": "held"},
        "WORLD MIN VOL": {"composite_score": 0.25, "rf_probability": 0.62, "trend": "BULLISH", "summary_reason": "held"},
        "DEFENSE": {"composite_score": 0.25, "rf_probability": 0.62, "trend": "BULLISH", "summary_reason": "held"},
        "GOLD": {"composite_score": 0.25, "rf_probability": 0.62, "trend": "BULLISH", "summary_reason": "held"},
        "WORLD ENERGY": {"composite_score": 0.25, "rf_probability": 0.62, "trend": "BULLISH", "summary_reason": "held"},
        "BRAZIL": {"composite_score": 0.30, "rf_probability": 0.65, "trend": "BULLISH", "summary_reason": "slightly higher"},
    }
    prop_hold, ev_hold = pm.construct_portfolio(
        trading_date="2026-11-12",
        tech_signals=tech_small_gap,
        macro_briefing=neutral_macro,
        starting_capital_eur=10000.0,
        risk_profile="MODERATE",
        current_holdings=holdings,
        as_of_date="2026-11-11",
        skip_llm_memo=True,
    )
    assert len(prop_hold.orders) == 0, f"Noisy whipsaw swap triggered below 0.10 hurdle: {prop_hold.orders}"
    assert ev_hold.is_approved is True

    # Case 2: New candidate beats weakest incumbent by +0.27 (> 0.10 hurdle) -> MUST SWAP
    tech_large_gap = dict(tech_small_gap)
    tech_large_gap["BRAZIL"] = {"composite_score": 0.65, "rf_probability": 0.80, "trend": "BULLISH", "summary_reason": "strong alpha"}
    prop_swap, ev_swap = pm.construct_portfolio(
        trading_date="2026-11-12",
        tech_signals=tech_large_gap,
        macro_briefing=neutral_macro,
        starting_capital_eur=10000.0,
        risk_profile="MODERATE",
        current_holdings=holdings,
        as_of_date="2026-11-11",
        skip_llm_memo=True,
    )
    actions = [o.action for o in prop_swap.orders]
    assert "SELL" in actions and "BUY" in actions, f"Expected valid alpha swap above 0.10 hurdle, got: {prop_swap.orders}"
    assert ev_swap.is_approved is True


# ---------------------------------------------------------------------
# 8. HITL Trade Journal (Proposed vs. Executed) & Exact Portfolio Recalculation
# ---------------------------------------------------------------------

def test_parse_order_line_supports_eur_shares_price_and_full_exit():
    from src.pipeline.trade_journal import parse_order_line

    ref_px = {"WORLD MIN VOL": 72.0, "GOLD": 60.0, "STAPLES": 54.0, "SEMIS": 15.0}
    o1 = parse_order_line("BUY WORLD MIN VOL 1800", ref_prices=ref_px)
    assert o1["action"] == "BUY" and o1["ticker"] == "WORLD MIN VOL" and o1["amount_eur"] == 1800.0
    assert abs(o1["shares"] - 25.0) < 1e-4

    o2 = parse_order_line("BUY GOLD 1500 @ 62.50", ref_prices=ref_px)
    assert o2["exec_price_eur"] == 62.50 and abs(o2["shares"] - 24.0) < 1e-4

    o3 = parse_order_line("BUY STAPLES 10 shares", ref_prices=ref_px)
    assert o3["shares"] == 10.0 and o3["amount_eur"] == 540.0

    o4 = parse_order_line("SELL SEMIS ALL", ref_prices=ref_px)
    assert o4["action"] == "SELL" and o4["ticker"] == "SEMIS" and o4["full_exit"] is True


def test_hitl_trade_journal_logs_proposed_vs_executed_and_recalculates_actual_nav():
    import tempfile
    import pandas as pd
    from src.pipeline.trade_journal import (
        DEFAULT_PRICES_PARQUET,
        record_hitl_session,
        recalculate_portfolio_from_journal,
    )

    prices = pd.read_parquet(DEFAULT_PRICES_PARQUET)
    with tempfile.TemporaryDirectory() as tmpdir:
        j_path = Path(tmpdir) / "hitl_journal.jsonl"
        c_path = Path(tmpdir) / "hitl_journal.csv"

        # Session 1: AI proposed SILVER MINERS + SEMIS, Human overrode to GOLD + STAPLES
        r1 = record_hitl_session(
            trading_date="2026-11-02",
            as_of_date="2026-10-30",
            proposed_orders=[
                {"action": "BUY", "ticker": "SILVER MINERS", "amount_eur": 2000.0},
                {"action": "BUY", "ticker": "SEMIS", "amount_eur": 2000.0},
            ],
            executed_orders=[
                {"action": "BUY", "ticker": "GOLD", "amount_eur": 2000.0},
                {"action": "BUY", "ticker": "STAPLES", "amount_eur": 2000.0},
            ],
            human_notes="Shifted to lower-volatility defensive core",
            prices_df=prices,
            journal_path=j_path,
            csv_path=c_path,
            sync_ledger=False,
        )
        assert r1["entry"]["human_decision"] == "MODIFIED"
        assert len(r1["entry"]["order_diff"]["added_by_human"]) == 2
        assert len(r1["entry"]["order_diff"]["removed_by_human"]) == 2

        # Session 2: Human trims GOLD €1,000 and buys HEALTH CARE €1,000
        record_hitl_session(
            trading_date="2026-11-09",
            as_of_date="2026-11-06",
            proposed_orders=[
                {"action": "SELL", "ticker": "GOLD", "amount_eur": 1000.0},
                {"action": "BUY", "ticker": "HEALTH CARE", "amount_eur": 1000.0},
            ],
            executed_orders=[
                {"action": "SELL", "ticker": "GOLD", "amount_eur": 1000.0},
                {"action": "BUY", "ticker": "HEALTH CARE", "amount_eur": 1000.0},
            ],
            human_notes="Approved rebalance",
            prices_df=prices,
            journal_path=j_path,
            csv_path=c_path,
            sync_ledger=False,
        )

        reval = recalculate_portfolio_from_journal(
            journal_path=j_path,
            prices_df=prices,
            valuation_date="2026-11-30",
            sync_ledger=False,
        )
        act = reval["actual_portfolio"]
        held_tickers = {p["ticker"] for p in act["positions"]}
        # Strictly reflects actually traded ETFs — NEVER the skipped AI proposals!
        assert held_tickers == {"GOLD", "STAPLES", "HEALTH CARE"}, f"Unexpected holdings: {held_tickers}"
        assert "SILVER MINERS" not in held_tickers and "SEMIS" not in held_tickers
        assert abs(act["cash_eur"] - 6000.0) < 1.0  # €10k - €4k + €1k - €1k = €6k cash
        assert act["total_nav_eur"] == round(act["cash_eur"] + act["invested_eur"], 2)
        assert c_path.exists()
        csv_txt = c_path.read_text(encoding="utf-8")
        assert "PROPOSED" in csv_txt and "EXECUTED" in csv_txt and "MODIFIED" in csv_txt


def test_passive_drift_tolerance_band_blocks_uneconomic_micro_trims():
    """
    Institutional Control Band (UCITS / Belfius Re=Bel):
    1) Mild passive drift (18.6%, 18.9%, 18.5% on Moderate 18% cap -> inside +2.0% band up to 20.0%)
       must NOT generate uneconomic €30-€90 [RISK TRIM] micro-orders; MAS should HOLD (0 orders)
       with Risk_Approved=True and emit soft Passive Drift Advisory warnings.
    2) Severe drift (21.5% > 20.0% tolerance band) MUST trigger a single economic [RISK TRIM]
       (>= €200) trimming back to 18.0% target cap.
    3) Active BUY pushing an ETF above 18.0% (e.g. 18.6%) MUST STILL be rejected as a hard violation.
    """
    rm = RiskManager(risk_profile="MODERATE")  # target cap 18%, passive drift ceiling 20%
    pm = PortfolioManagerAgent(risk_manager=rm)

    # Case 1: Mild passive drift (18.6%, 18.9%, 18.5%) — cash 9.5% (within 1.5% band of 10%)
    mild_holdings = {
        "WORLD MIN VOL": {"ticker": "WORLD MIN VOL", "shares": 25.0, "market_value": 1860.0},
        "STAPLES": {"ticker": "STAPLES", "shares": 35.0, "market_value": 1890.0},
        "HEALTH CARE": {"ticker": "HEALTH CARE", "shares": 30.0, "market_value": 1850.0},
        "GOLD": {"ticker": "GOLD", "shares": 25.0, "market_value": 1750.0},
        "EUROPE 600": {"ticker": "EUROPE 600", "shares": 25.0, "market_value": 1700.0},
    }
    tech_signals = {
        t: {"composite_score": 0.28, "rf_probability": 0.64, "trend": "BULLISH", "summary_reason": "steady trend"}
        for t in mild_holdings
    }
    prop_mild, eval_mild = pm.construct_portfolio(
        trading_date="2026-12-07",
        tech_signals=tech_signals,
        macro_briefing=_dummy_macro("NEUTRAL"),
        starting_capital_eur=10000.0,
        risk_profile="MODERATE",
        current_holdings=mild_holdings,
        as_of_date="2026-12-04",
        skip_llm_memo=True,
    )
    assert len(prop_mild.orders) == 0, f"Expected Hold Discipline (0 micro-trims), got: {prop_mild.orders}"
    assert eval_mild.is_approved is True, f"Mild passive drift wrongly rejected: {eval_mild.violations}"
    assert any("Passive Drift Advisory" in w for w in eval_mild.warnings), (
        f"Expected Passive Drift Advisory warning, got: {eval_mild.warnings}"
    )

    # Case 2: Severe passive drift (21.5% > 20.0% tolerance ceiling) -> MUST trim economically back to 18.0%
    severe_holdings = dict(mild_holdings)
    severe_holdings["STAPLES"] = {"ticker": "STAPLES", "shares": 40.0, "market_value": 2150.0}
    severe_holdings["EUROPE 600"] = {"ticker": "EUROPE 600", "shares": 20.0, "market_value": 1440.0}
    prop_sev, eval_sev = pm.construct_portfolio(
        trading_date="2026-12-07",
        tech_signals=tech_signals,
        macro_briefing=_dummy_macro("NEUTRAL"),
        starting_capital_eur=10000.0,
        risk_profile="MODERATE",
        current_holdings=severe_holdings,
        as_of_date="2026-12-04",
        skip_llm_memo=True,
    )
    staples_sells = [o for o in prop_sev.orders if o.ticker == "STAPLES" and o.action == "SELL"]
    assert len(staples_sells) == 1, f"Expected single economic [RISK TRIM] on STAPLES (21.5%), got: {prop_sev.orders}"
    assert staples_sells[0].estimated_amount_eur >= 200.0, f"Trim too small: {staples_sells[0]}"
    assert eval_sev.is_approved is True, f"Post-trim portfolio rejected: {eval_sev.violations}"

    # Case 3: Active BUY pushing STAPLES to 18.6% MUST still be blocked (zero drift tolerance for active buys!)
    ev_active_buy = rm.evaluate_portfolio(
        {"STAPLES": 0.186, "GOLD": 0.18, "WORLD MIN VOL": 0.18, "HEALTH CARE": 0.18, "EUROPE 600": 0.174},
        order_count=1,
        as_of_date="2026-12-04",
        allow_passive_drift=True,
        active_buy_tickers={"STAPLES"},
    )
    assert ev_active_buy.is_approved is False, "Active BUY above 18.0% cap must remain a hard violation!"
    assert any("Single Asset Breach: STAPLES" in v for v in ev_active_buy.violations)


def test_portfolio_reset_archives_closed_session_and_starts_clean_new_session():
    """
    Verifies Reset Portfolio to €10,000 behavior:
      1. Active Web UI view & NAV reset cleanly to €10,000 cash and 0 positions/trades.
      2. Closed session's trade log remains permanently preserved in master JSONL, master CSV,
         and a dedicated sealed archive file under `logs/sessions/`.
      3. Post-reset trades are logged strictly into a new session (`session-002`), never appended
         to the closed session and never mixing old holdings into the new €10,000 portfolio.
    """
    import tempfile
    from pathlib import Path
    from src.pipeline.trade_journal import (
        record_hitl_session,
        recalculate_portfolio_from_journal,
        close_session_and_start_new,
        load_journal_entries,
        get_active_session_id,
    )

    prices = pd.read_parquet(PROJECT_ROOT / "data" / "etf_prices_eur.parquet")
    with tempfile.TemporaryDirectory() as tmp:
        j_path = Path(tmp) / "hitl_trade_journal.jsonl"
        c_path = Path(tmp) / "hitl_trade_journal.csv"
        s_dir = Path(tmp) / "sessions"

        # 1. Session 001: trade GOLD
        assert get_active_session_id(j_path) == "session-001"
        r1 = record_hitl_session(
            trading_date="2026-12-07",
            as_of_date="2026-12-04",
            proposed_orders=[{"action": "BUY", "ticker": "GOLD", "amount_eur": 2000.0}],
            executed_orders=[{"action": "BUY", "ticker": "GOLD", "amount_eur": 2000.0}],
            human_notes="Session 1 trade",
            prices_df=prices,
            journal_path=j_path,
            csv_path=c_path,
            sync_ledger=False,
        )
        assert r1["portfolio_session_id"] == "session-001"

        # 2. Reset Portfolio -> seals session-001 & opens session-002
        roll = close_session_and_start_new(
            journal_path=j_path,
            csv_path=c_path,
            sessions_dir=s_dir,
            initial_capital=10000.0,
        )
        assert roll["closed_session_id"] == "session-001"
        assert roll["new_session_id"] == "session-002"
        assert roll["closed_entries_count"] == 1
        assert roll["archived_jsonl_path"] and Path(roll["archived_jsonl_path"]).exists()
        assert roll["archived_csv_path"] and Path(roll["archived_csv_path"]).exists()
        archived_snapshot_before = Path(roll["archived_jsonl_path"]).read_text(encoding="utf-8")

        # Web UI / active session view is completely cleared to €10,000 cash
        fresh = recalculate_portfolio_from_journal(
            journal_path=j_path, prices_df=prices, sync_ledger=False
        )
        assert fresh["active_session_id"] == "session-002"
        assert fresh["archived_sessions_count"] == 1
        assert fresh["sessions_logged"] == 0
        assert fresh["entries"] == []
        assert fresh["actual_portfolio"]["cash_eur"] == 10000.0
        assert fresh["actual_portfolio"]["positions"] == []

        # Full audit history still retains session-001 untouched
        all_hist = load_journal_entries(j_path, deduplicate_by_date=True, active_session_only=False)
        assert len(all_hist) == 1 and all_hist[0]["portfolio_session_id"] == "session-001"

        # 3. Session 002: trade STAPLES on the SAME calendar date (2026-12-07)
        r2 = record_hitl_session(
            trading_date="2026-12-07",
            as_of_date="2026-12-04",
            proposed_orders=[{"action": "BUY", "ticker": "STAPLES", "amount_eur": 1500.0}],
            executed_orders=[{"action": "BUY", "ticker": "STAPLES", "amount_eur": 1500.0}],
            human_notes="Session 2 fresh trade",
            prices_df=prices,
            journal_path=j_path,
            csv_path=c_path,
            sync_ledger=False,
        )
        assert r2["portfolio_session_id"] == "session-002"

        # Active portfolio holds ONLY STAPLES (€8,500 cash) — ZERO leakage of GOLD from session-001!
        s2_reval = recalculate_portfolio_from_journal(
            journal_path=j_path, prices_df=prices, sync_ledger=False
        )
        held_s2 = {p["ticker"] for p in s2_reval["actual_portfolio"]["positions"]}
        assert held_s2 == {"STAPLES"}, f"Old session leaked into session-002: {held_s2}"
        assert abs(s2_reval["actual_portfolio"]["cash_eur"] - 8500.0) < 1.0

        # Sealed session-001 archive file was NEVER modified after reset
        assert Path(roll["archived_jsonl_path"]).read_text(encoding="utf-8") == archived_snapshot_before
        assert "STAPLES" not in archived_snapshot_before

        # Master CSV permanently preserves BOTH session-001 (GOLD) and session-002 (STAPLES)
        csv_txt = c_path.read_text(encoding="utf-8")
        assert "Portfolio_Session_ID" in csv_txt
        assert "session-001" in csv_txt and "GOLD" in csv_txt
        assert "session-002" in csv_txt and "STAPLES" in csv_txt


def test_falling_knife_guard_penalizes_downtrending_silver_and_palladium():
    """
    Verifies Falling-Knife Guard on real 2026-12-04 market data:
      - Downtrending assets below SMA50 with deep 63d drop (SILVER MINERS, PALLADIUM LVG)
        receive an explicit Falling-Knife Guard penalty and no dead-cat bounce bonus.
      - Uptrending GOLD MINERS (above SMA50, positive 6M momentum) outranks SILVER MINERS
        within Precious Metals.
    """
    from src.agents.technical import evaluate_all_etfs
    from src.agents.macro_indicator import evaluate_macro_indicator_agent

    prices = pd.read_parquet(PROJECT_ROOT / "data" / "etf_prices_eur.parquet")
    if not isinstance(prices.index, pd.DatetimeIndex):
        prices.index = pd.to_datetime(prices.index)
    tech = evaluate_all_etfs(prices.loc[:"2026-12-04"])
    macro = evaluate_macro_indicator_agent(trading_date="2026-12-07", as_of_date="2026-12-04")
    pm = PortfolioManagerAgent(risk_manager=RiskManager("MODERATE"))
    conv = pm.compute_conviction_scores(tech, macro)

    assert "Falling-Knife Guard" in tech["SILVER MINERS"].summary_reason
    assert "Falling-Knife Guard" in tech["PALLADIUM LVG"].summary_reason
    assert "Falling-Knife Guard" not in tech["GOLD MINERS"].summary_reason
    assert conv["GOLD MINERS"] > conv["SILVER MINERS"], (
        f"Expected uptrending GOLD MINERS ({conv['GOLD MINERS']:.4f}) > downtrending SILVER MINERS ({conv['SILVER MINERS']:.4f})"
    )
    assert conv["PALLADIUM LVG"] < 0.0, f"Crashing PALLADIUM LVG should be negative conviction, got {conv['PALLADIUM LVG']:.4f}"


def test_dynamic_method_c_correlation_bounds_adapt_to_regime_and_stress():
    """
    Verifies Method C Dynamic Correlation Guardrail:
      - Dynamic hard cap `clip(P90(t), 0.75, 0.85)` adapts upward from quiet regime (Oct 2026: 0.75)
        to higher-correlation stress regime (Dec 2026: ~0.80), strictly bounded in [0.75, 0.85].
      - Soft correlation penalty slope `lambda(stress)` increases monotonically with stress_probability.
    """
    rm = RiskManager(risk_profile="MODERATE")
    b_quiet = rm.compute_dynamic_corr_bounds(as_of_date="2026-10-30", window=60, stress_probability=0.15)
    b_stress = rm.compute_dynamic_corr_bounds(as_of_date="2026-12-04", window=60, stress_probability=0.70)

    assert 0.75 <= b_quiet["hard_cap"] <= 0.85
    assert 0.75 <= b_stress["hard_cap"] <= 0.85
    assert b_stress["hard_cap"] > b_quiet["hard_cap"], (
        f"Expected dynamic P90 cap to adapt upward in higher-corr Dec vs Oct: {b_quiet} vs {b_stress}"
    )
    assert b_stress["penalty_lambda"] > b_quiet["penalty_lambda"]
    assert b_quiet["soft_floor"] == 0.50


def test_option_b_eight_etf_basket_limit_across_all_three_profiles():
    """
    Verifies Option B 8-ETF Basket Limit across CONSERVATIVE, MODERATE, and AGGRESSIVE:
      1. Day 1 (100% cash) deploys into Top 5 ETFs within QDC's 5-order cap.
      2. Session 2+ expands cleanly from 5 -> up to 8 ETFs (e.g. deploying CONSERVATIVE's
         remaining excess cash into ETFs #6-#7) while staying strictly <= 8 holdings.
      3. Holding 8 ETFs + excess cash + strong 9th candidate NEVER breaches 8 ETFs without
         a full exit; RiskManager rejects 9-ETF portfolios on all 3 profiles.
    """
    for prof in ("CONSERVATIVE", "MODERATE", "AGGRESSIVE"):
        rm_p = RiskManager(risk_profile=prof)
        assert rm_p.max_basket_size == 8
        nine_weights = {
            "WORLD MIN VOL": 0.08, "STAPLES": 0.08, "HEALTH CARE": 0.08,
            "GOLD": 0.08, "DEFENSE": 0.08, "EUROPE 600": 0.08,
            "JAPAN": 0.08, "BEL 20": 0.08, "WORLD ENERGY": 0.08,
        }
        ev_9 = rm_p.evaluate_portfolio(nine_weights, order_count=1, as_of_date="2026-12-04")
        assert ev_9.is_approved is False, f"{prof} should reject 9-ETF portfolio!"
        assert any("Basket Size Breach" in v for v in ev_9.violations)

    # Session 2 CONSERVATIVE expansion: 5 ETFs @ €1,200 (60% invested, 40% cash vs 20% target) -> adds #6..#7 (<= 8)
    rm_c = RiskManager(risk_profile="CONSERVATIVE")
    pm_c = PortfolioManagerAgent(risk_manager=rm_c)
    cons_holdings = {
        "WORLD MIN VOL": {"ticker": "WORLD MIN VOL", "shares": 16.0, "market_value": 1200.0},
        "STAPLES": {"ticker": "STAPLES", "shares": 22.0, "market_value": 1200.0},
        "HEALTH CARE": {"ticker": "HEALTH CARE", "shares": 19.0, "market_value": 1200.0},
        "GOLD": {"ticker": "GOLD", "shares": 18.0, "market_value": 1200.0},
        "DEFENSE": {"ticker": "DEFENSE", "shares": 24.0, "market_value": 1200.0},
    }
    tech_exp = {
        t: {"composite_score": 0.28, "rf_probability": 0.64, "trend": "BULLISH", "summary_reason": "core"}
        for t in ["WORLD MIN VOL", "STAPLES", "HEALTH CARE", "GOLD", "DEFENSE", "BEL 20", "JAPAN", "WORLD ENERGY", "OVERNIGHT CASH"]
    }
    macro_n = _dummy_macro("NEUTRAL")
    macro_n.theme_macro_tilts = {k: 0.15 for k in macro_n.theme_macro_tilts}
    prop_exp, ev_exp = pm_c.construct_portfolio(
        trading_date="2026-12-10",
        tech_signals=tech_exp,
        macro_briefing=macro_n,
        starting_capital_eur=10000.0,
        risk_profile="CONSERVATIVE",
        current_holdings=cons_holdings,
        as_of_date="2026-12-04",
        skip_llm_memo=True,
    )
    new_buys = [o.ticker for o in prop_exp.orders if o.action == "BUY" and o.ticker not in cons_holdings]
    assert len(new_buys) >= 1, f"Expected CONSERVATIVE Session 2 to expand beyond 5 ETFs using excess cash, got: {prop_exp.orders}"
    assert len(cons_holdings) + len(new_buys) <= 8
    assert ev_exp.is_approved is True, f"Expanded CONSERVATIVE portfolio rejected: {ev_exp.violations}"

    # Already at 8 ETFs + €2,000 excess cash + 9th ETF candidate -> MUST NOT exceed 8 holdings
    rm_m = RiskManager(risk_profile="MODERATE")
    pm_m = PortfolioManagerAgent(risk_manager=rm_m)
    eight_holdings = {
        t: {"ticker": t, "shares": 15.0, "market_value": 1000.0}
        for t in ["WORLD MIN VOL", "STAPLES", "HEALTH CARE", "GOLD", "DEFENSE", "BEL 20", "JAPAN", "WORLD ENERGY"]
    }
    tech_9 = dict(tech_exp)
    tech_9["BRAZIL"] = {"composite_score": 0.30, "rf_probability": 0.65, "trend": "BULLISH", "summary_reason": "9th candidate"}
    prop_8, ev_8 = pm_m.construct_portfolio(
        trading_date="2026-12-10",
        tech_signals=tech_9,
        macro_briefing=macro_n,
        starting_capital_eur=10000.0,
        risk_profile="MODERATE",
        current_holdings=eight_holdings,
        as_of_date="2026-12-04",
        skip_llm_memo=True,
    )
    assert ev_8.is_approved is True, f"8-ETF portfolio rejected: {ev_8.violations}"
    # Verify post-trade holdings count never exceeded 8
    held_post = set(eight_holdings.keys())
    for o in prop_8.orders:
        if o.action == "SELL" and o.estimated_amount_eur >= 980.0:
            held_post.discard(o.ticker)
        elif o.action == "BUY":
            held_post.add(o.ticker)
    assert len(held_post) <= 8, f"Exceeded 8-ETF cap: {held_post}"


def test_unleveraged_inverse_hedge_allowed_in_risk_off_while_amplified_leverage_locked():
    """
    Verifies separation between amplified leveraged ETFs (|L|>=2x: 3x/2x longs & -2x short)
    and unleveraged -1x inverse defensive hedges (S&P 500 SHORT):
      - Under RISK_OFF in AGGRESSIVE & MODERATE, amplified |L|>=2x ETFs (NASDAQ 3X, STOXX SHORT)
        STILL trigger [MANDATORY EXIT] via the Volatility Drag Guard.
      - Under RISK_OFF in AGGRESSIVE & MODERATE, S&P 500 SHORT (-1x) is NOT forcibly exited.
      - Under CONSERVATIVE, S&P 500 SHORT STILL triggers [MANDATORY EXIT] (0% short/swap allowed).
    """
    from src.pipeline.etf_universe import ETF_UNIVERSE
    from src.agents.portfolio import PortfolioManagerAgent
    from src.agents.risk import RiskManager

    meta_map = {e.ticker: e for e in ETF_UNIVERSE}
    assert meta_map["S&P 500 SHORT"].is_unleveraged_inverse is True
    assert meta_map["S&P 500 SHORT"].is_amplified_leveraged is False
    for amp_tkr in ["NASDAQ 3X", "COPPER LVG", "PALLADIUM LVG", "EURO STOXX 2X", "STOXX SHORT"]:
        assert meta_map[amp_tkr].is_amplified_leveraged is True, f"{amp_tkr} should be amplified leveraged"
        assert meta_map[amp_tkr].is_unleveraged_inverse is False, f"{amp_tkr} should not be unleveraged inverse"

    macro_ro = _dummy_macro("RISK_OFF")
    macro_ro.stress_probability = 0.77
    macro_ro.theme_macro_tilts = {
        "Technology": -0.30,
        "European Equities": -0.20,
        "Defensive Equities": 0.35,
        "Precious Metals": 0.30,
        "Money Market (Cash)": 0.25,
    }
    tech_sig = {
        "HEALTH CARE": {"composite_score": 0.05, "rf_probability": 0.52, "trend": "BULLISH", "summary_reason": "core"},
        "DEFENSE": {"composite_score": 0.05, "rf_probability": 0.52, "trend": "BULLISH", "summary_reason": "core"},
        "STAPLES": {"composite_score": 0.05, "rf_probability": 0.52, "trend": "BULLISH", "summary_reason": "core"},
        "WORLD MIN VOL": {"composite_score": 0.04, "rf_probability": 0.51, "trend": "BULLISH", "summary_reason": "core"},
        "S&P 500 SHORT": {"composite_score": 0.04, "rf_probability": 0.52, "trend": "BULLISH", "summary_reason": "hedge"},
        "NASDAQ 3X": {"composite_score": 0.06, "rf_probability": 0.53, "trend": "BULLISH", "summary_reason": "3x"},
        "STOXX SHORT": {"composite_score": 0.06, "rf_probability": 0.53, "trend": "BULLISH", "summary_reason": "-2x"},
        "GOLD": {"composite_score": 0.01, "rf_probability": 0.49, "trend": "NEUTRAL", "summary_reason": "gold"},
    }
    holdings = {
        "HEALTH CARE": {"ticker": "HEALTH CARE", "shares": 25.0, "market_value": 1800.0},
        "DEFENSE": {"ticker": "DEFENSE", "shares": 30.0, "market_value": 1800.0},
        "STAPLES": {"ticker": "STAPLES", "shares": 30.0, "market_value": 1800.0},
        "WORLD MIN VOL": {"ticker": "WORLD MIN VOL", "shares": 25.0, "market_value": 1800.0},
        "S&P 500 SHORT": {"ticker": "S&P 500 SHORT", "shares": 80.0, "market_value": 500.0},
        "NASDAQ 3X": {"ticker": "NASDAQ 3X", "shares": 5.0, "market_value": 500.0},
        "STOXX SHORT": {"ticker": "STOXX SHORT", "shares": 20.0, "market_value": 500.0},
    }

    # AGGRESSIVE in RISK_OFF: NASDAQ 3X (+3x) & STOXX SHORT (-2x) MUST exit; S&P 500 SHORT (-1x) MUST stay!
    pm_agg = PortfolioManagerAgent(risk_manager=RiskManager("AGGRESSIVE"))
    prop_agg, ev_agg = pm_agg.construct_portfolio(
        trading_date="2026-12-14",
        tech_signals=tech_sig,
        macro_briefing=macro_ro,
        starting_capital_eur=10000.0,
        risk_profile="AGGRESSIVE",
        current_holdings=holdings,
        as_of_date="2026-12-11",
        skip_llm_memo=True,
    )
    sells_agg = {o.ticker: o for o in prop_agg.orders if o.action == "SELL"}
    assert "NASDAQ 3X" in sells_agg and "[MANDATORY EXIT]" in sells_agg["NASDAQ 3X"].rationale
    assert "STOXX SHORT" in sells_agg and "[MANDATORY EXIT]" in sells_agg["STOXX SHORT"].rationale
    assert "S&P 500 SHORT" not in sells_agg, f"S&P 500 SHORT (-1x hedge) should NOT be sold in RISK_OFF: {sells_agg}"
    assert ev_agg.is_approved is True, f"AGGRESSIVE RISK_OFF portfolio rejected: {ev_agg.violations}"

    # MODERATE in RISK_OFF: S&P 500 SHORT at 5% (within 5% cap) MUST stay (no MANDATORY EXIT)
    pm_mod = PortfolioManagerAgent(risk_manager=RiskManager("MODERATE"))
    prop_mod, _ = pm_mod.construct_portfolio(
        trading_date="2026-12-14",
        tech_signals=tech_sig,
        macro_briefing=macro_ro,
        starting_capital_eur=10000.0,
        risk_profile="MODERATE",
        current_holdings=holdings,
        as_of_date="2026-12-11",
        skip_llm_memo=True,
    )
    sells_mod = {o.ticker: o for o in prop_mod.orders if o.action == "SELL"}
    assert "NASDAQ 3X" in sells_mod and "[MANDATORY EXIT]" in sells_mod["NASDAQ 3X"].rationale
    assert "STOXX SHORT" in sells_mod and "[MANDATORY EXIT]" in sells_mod["STOXX SHORT"].rationale
    assert "S&P 500 SHORT" not in sells_mod, f"MODERATE should keep 5% S&P 500 SHORT in RISK_OFF: {sells_mod}"

    # CONSERVATIVE in RISK_OFF: S&P 500 SHORT STILL must full-exit (0% inverse allowed)
    pm_cons = PortfolioManagerAgent(risk_manager=RiskManager("CONSERVATIVE"))
    prop_cons, _ = pm_cons.construct_portfolio(
        trading_date="2026-12-14",
        tech_signals=tech_sig,
        macro_briefing=macro_ro,
        starting_capital_eur=10000.0,
        risk_profile="CONSERVATIVE",
        current_holdings=holdings,
        as_of_date="2026-12-11",
        skip_llm_memo=True,
    )
    sells_cons = {o.ticker: o for o in prop_cons.orders if o.action == "SELL"}
    assert "S&P 500 SHORT" in sells_cons and "[MANDATORY EXIT]" in sells_cons["S&P 500 SHORT"].rationale


if __name__ == "__main__":
    test_fns = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in test_fns:
        fn()
        print(f"  PASSED: {fn.__name__}")
        passed += 1
    print(f"\nALL {passed}/{len(test_fns)} MAS LAYER-1 VERIFICATION TESTS PASSED!")
