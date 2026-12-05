# src/agents/portfolio.py
"""
Portfolio Manager Agent for QDC 2026/2027 (ReBel x QuantumBlack).
Synthesizes Technical Signals, Macro Regime & Headline Sentiment, and Risk Limits
to construct an optimal allocation of at most 5 orders per trading day.

Core Quantitative Mechanism:
  1. Multi-Factor Conviction Model:
       Conviction_i = 0.60 * TechnicalScore_i + 0.40 * ThemeMacroTilt_theme(i)
  2. Dynamic Cash Reserve Governance:
       - RISK_ON  (VIX < 18): 5% to 8% cash reserve (aggressive deployment)
       - RISK_OFF (VIX > 22): 10% to 15% cash reserve (capital preservation)
       - STAGFLATION: 10% cash reserve + commodities/precious metals tilt
  3. Volatility Drag Guard (Cheng & Madhavan, 2009):
       Rejects leveraged ETFs during elevated volatility or risk-off regimes.
  4. Closed-Loop Risk Manager Critique:
       If proposed weights trigger violations (single-asset > 20%, theme > 35%),
       it automatically accepts the Risk Engine's projected compliant weights.
  5. Boardroom-Level Investment Memo Generation.
"""

import re
from typing import Dict, List, Optional, Any, Tuple, Union
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.pipeline.etf_universe import ETF_UNIVERSE, ETFMeta
from src.agents.risk import RiskManager, RiskEvaluation
from src.agents.macro import MacroBriefing
from src.agents.macro_indicator import MacroIndicatorBriefing
from src.orchestration.state import OrderItem, PortfolioProposal

# Canonical mapping resolving ETF_UNIVERSE 20 themes to Macro Indicator Agent's 10 asset-class clusters
THEME_NORM_MAP: Dict[str, str] = {
    "equity / tech": "Technology",
    "frontier tech": "Technology",
    "us equity": "Technology",
    "income strategies": "Technology",
    "european equity": "European Equities",
    "home market": "European Equities",
    "financials": "European Equities",
    "emerging markets": "Emerging Markets",
    "energy & commodities": "Energy & Commodities",
    "energy transition": "Energy & Commodities",
    "industrial metals": "Energy & Commodities",
    "industrial & strategic metals": "Energy & Commodities",
    "precious metals": "Precious Metals",
    "defensive sector": "Defensive Equities",
    "health care": "Defensive Equities",
    "fixed income / bonds": "Govt Bonds (Long Duration)",
    "money market (cash)": "Money Market (Cash)",
    "digital assets": "Digital Assets",
}

# Ticker-specific fixed income / credit / cash overrides (separating Duration vs Credit vs Cash)
FIXED_INCOME_CLUSTER_MAP: Dict[str, str] = {
    "US TREASURY 20Y": "Govt Bonds (Long Duration)",
    "EUR GOVT BOND": "Govt Bonds (Long Duration)",
    "GLOBAL AGG BOND": "Govt Bonds (Long Duration)",
    "HIGHY BOND": "High Yield Credit",
    "OVERNIGHT CASH": "Money Market (Cash)",
    "WORLD MIN VOL": "Defensive Equities",
    "STAPLES": "Defensive Equities",
    "HEALTH CARE": "Defensive Equities",
    "DEFENSE": "Defensive Equities",
}

# Ticker-specific underlying cluster mapping for Leveraged & Inverse ETFs
LEVERAGED_INVERSE_CLUSTER_MAP: Dict[str, str] = {
    "STOXX SHORT": "European Equities",
    "EURO STOXX 2X": "European Equities",
    "S&P 500 SHORT": "Technology",
    "NASDAQ 3X": "Technology",
    "COPPER LVG": "Energy & Commodities",
    "PALLADIUM LVG": "Precious Metals",
}


def resolve_macro_tilt(
    ticker: str,
    meta: Optional[ETFMeta],
    theme_macro_tilts: Dict[str, float]
) -> float:
    """
    Resolves the true macroeconomic tilt [-1, +1] for any of the 50 ETFs across 10 asset-class clusters:
      - Separates Govt Bonds (Long Duration), High Yield Credit, Money Market (Cash), and Defensive Equities.
      - Maps global benchmarks (WORLD, Size & style factors) to a 65% US/Tech + 35% EU blend.
      - Maps Leveraged & Inverse ETFs to their exact underlying cluster and inverts sign for short ETFs.
    """
    if not theme_macro_tilts:
        return 0.0

    tilts_lower = {k.strip().lower(): float(v) for k, v in theme_macro_tilts.items()}
    tkr_upper = str(ticker).upper()

    # 1. Explicit ticker mapping for Leveraged & Inverse products (with sign inversion for short ETFs)
    if tkr_upper in LEVERAGED_INVERSE_CLUSTER_MAP:
        underlying_cluster = LEVERAGED_INVERSE_CLUSTER_MAP[tkr_upper].lower()
        base_tilt = tilts_lower.get(underlying_cluster, 0.0)
        sign = -1.0 if (meta is not None and meta.leverage < 0) else 1.0
        return round(float(np.clip(sign * base_tilt, -1.0, 1.0)), 4)

    # 2. Explicit Fixed Income / Credit / Cash / Defensive Equity separation
    if tkr_upper in FIXED_INCOME_CLUSTER_MAP:
        target = FIXED_INCOME_CLUSTER_MAP[tkr_upper].lower()
        if target in tilts_lower:
            return round(float(np.clip(tilts_lower[target], -1.0, 1.0)), 4)
        # Graceful fallback if legacy 7-cluster macro dict is supplied
        if "defensive sectors" in tilts_lower:
            return round(float(np.clip(tilts_lower["defensive sectors"], -1.0, 1.0)), 4)

    theme_clean = meta.theme.strip().lower() if meta else ""

    # 3. Global equity & developed factor benchmarks: 65% US/Tech + 35% European Equities blend
    if theme_clean in ("global equity (benchmark)", "size & style factors"):
        us_tilt = tilts_lower.get("technology", 0.0)
        eu_tilt = tilts_lower.get("european equities", 0.0)
        return round(float(np.clip(0.65 * us_tilt + 0.35 * eu_tilt, -1.0, 1.0)), 4)

    # 4. Direct case-insensitive match or canonical theme mapping
    if theme_clean in tilts_lower:
        return round(float(np.clip(tilts_lower[theme_clean], -1.0, 1.0)), 4)

    target_cluster = THEME_NORM_MAP.get(theme_clean)
    if target_cluster:
        if target_cluster.lower() in tilts_lower:
            return round(float(np.clip(tilts_lower[target_cluster.lower()], -1.0, 1.0)), 4)
        if target_cluster == "Defensive Equities" and "defensive sectors" in tilts_lower:
            return round(float(np.clip(tilts_lower["defensive sectors"], -1.0, 1.0)), 4)

    return 0.0

class PortfolioManagerAgent:
    """
    Constructs compliant, high-conviction ETF orders by synthesizing
    technical momentum, macroeconomic regimes, and risk limits.
    """
    def __init__(self, risk_manager: Optional[RiskManager] = None):
        self.risk_manager = risk_manager or RiskManager()
        self.meta_map: Dict[str, ETFMeta] = {etf.ticker: etf for etf in ETF_UNIVERSE}

    def parse_user_arguments(self, user_arguments: Optional[str]) -> Dict[str, Any]:
        """
        Intent-aware parser for natural language client arguments/challenges.
        Distinguishes exclusion intent ('no', 'avoid', 'exclude', 'drop', 'sell', 'without')
        from preference/boost intent ('prefer', 'more', 'boost', 'add', 'overweight', 'like', 'want')
        within the local clause window around each keyword.
        """
        if not user_arguments:
            return {
                "excluded_tickers": set(),
                "boosted_tickers": set(),
                "extra_cash_buffer": 0.0,
                "avoid_leveraged": False,
                "notes": []
            }

        args_lower = user_arguments.lower()
        excluded_tickers = set()
        boosted_tickers = set()
        extra_cash_buffer = 0.0
        avoid_leveraged = False
        notes = []

        EXCLUSION_VERBS = {
            "no", "not", "avoid", "exclude", "excluding", "drop", "sell",
            "without", "ban", "remove", "skip", "zero", "never", "dont", "don't", "less"
        }
        BOOST_VERBS = {
            "prefer", "more", "boost", "add", "overweight", "like", "want",
            "favor", "favour", "buy", "increase", "higher", "focus"
        }

        # Split into clauses on punctuation / conjunctions so intents don't bleed across clauses
        clauses = [c.strip() for c in re.split(r"[,;.]|\band\b|\bbut\b", args_lower) if c.strip()]

        def _clause_intent(clause: str) -> str:
            tokens = re.findall(r"[a-z']+", clause)
            has_excl = any(t in EXCLUSION_VERBS for t in tokens)
            has_boost = any(t in BOOST_VERBS for t in tokens)
            if has_excl and not has_boost:
                return "EXCLUDE"
            if has_boost and not has_excl:
                return "BOOST"
            if has_excl and has_boost:
                # If both appear in same clause (e.g. "don't want crypto"), exclusion takes precedence
                return "EXCLUDE"
            return "NEUTRAL"

        crypto_tickers = [
            e.ticker for e in ETF_UNIVERSE
            if "crypto" in e.theme.lower() or "digital asset" in e.theme.lower() or "bitcoin" in e.ticker.lower()
        ]
        tech_tickers = [
            e.ticker for e in ETF_UNIVERSE
            if "tech" in e.theme.lower() or "semiconductor" in e.full_name.lower()
        ]

        for clause in clauses:
            intent = _clause_intent(clause)

            # 1. Crypto / Digital Assets
            if any(w in clause for w in ["crypto", "bitcoin", "digital asset"]):
                if intent == "EXCLUDE":
                    excluded_tickers.update(crypto_tickers)
                    notes.append("Client Mandate: Excluded all Cryptocurrency / Digital Asset ETFs.")
                elif intent == "BOOST":
                    boosted_tickers.update(crypto_tickers)
                    notes.append("Client Preference: Tactically boosted Digital Asset ETFs.")

            # 2. Tech / Semiconductors
            if any(w in clause for w in ["tech", "semiconductor", "semis", "nasdaq"]):
                if intent == "EXCLUDE":
                    excluded_tickers.update(tech_tickers)
                    notes.append("Client Mandate: Excluded Technology and Semiconductor ETFs.")
                elif intent == "BOOST":
                    boosted_tickers.update(["NASDAQ", "SEMIS"])
                    notes.append("Client Preference: Tactically boosted Technology & Semiconductors (NASDAQ, SEMIS).")

            # 3. Leverage / Inverse
            if any(w in clause for w in ["leverage", "leveraged", "inverse", "short"]):
                if intent in ("EXCLUDE", "NEUTRAL"):
                    avoid_leveraged = True
                    notes.append("Client Mandate: Excluded all Leveraged and Inverse ETFs.")

            # 4. Gold / Defense / Energy
            if any(w in clause for w in ["gold", "precious metal"]):
                if intent == "EXCLUDE":
                    excluded_tickers.add("GOLD")
                    notes.append("Client Mandate: Excluded Physical Gold (GOLD).")
                else:
                    boosted_tickers.add("GOLD")
                    notes.append("Client Preference: Tactically boosted Physical Gold allocation.")

            if any(w in clause for w in ["defense", "defence", "aerospace"]):
                if intent == "EXCLUDE":
                    excluded_tickers.add("DEFENSE")
                    notes.append("Client Mandate: Excluded Aerospace & Defense (DEFENSE).")
                else:
                    boosted_tickers.add("DEFENSE")
                    notes.append("Client Preference: Tactically boosted Aerospace & Defense allocation.")

            if any(w in clause for w in ["energy", "oil"]):
                if intent == "EXCLUDE":
                    excluded_tickers.update(["WORLD ENERGY", "OIL & GAS E&P"])
                    notes.append("Client Mandate: Excluded Energy & Oil ETFs.")
                else:
                    boosted_tickers.add("WORLD ENERGY")
                    notes.append("Client Preference: Tactically boosted World Energy allocation.")

            # 5. Cash / Conservative reserve preference
            if any(w in clause for w in ["cash", "money market", "conservative", "liquidity"]):
                if intent != "EXCLUDE":
                    extra_cash_buffer = 0.08
                    notes.append("Client Preference: Increased cash reserve buffer by +8.0% for capital preservation.")

            # 6. Specific ticker exclusions or boosts
            for etf in ETF_UNIVERSE:
                t_lower = etf.ticker.lower()
                if re.search(rf"\b{re.escape(t_lower)}\b", clause):
                    if intent == "EXCLUDE":
                        excluded_tickers.add(etf.ticker)
                        notes.append(f"Client Mandate: Excluded specific asset {etf.ticker}.")
                    elif intent == "BOOST":
                        boosted_tickers.add(etf.ticker)
                        notes.append(f"Client Preference: Tactically boosted specific asset {etf.ticker}.")

        # Deduplicate notes preserving order
        notes = list(dict.fromkeys(notes))

        return {
            "excluded_tickers": excluded_tickers,
            "boosted_tickers": boosted_tickers,
            "extra_cash_buffer": extra_cash_buffer,
            "avoid_leveraged": avoid_leveraged,
            "notes": notes
        }

    def compute_conviction_scores(
        self,
        tech_signals: Dict[str, dict],
        macro_briefing: Union[MacroIndicatorBriefing, MacroBriefing],
        boosted_tickers: Optional[set] = None,
        macro_weight_override: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Blends Technical Score with Pure Quantitative Macro Indicator Tilt via canonical resolve_macro_tilt().
        Dynamic weight defaults to MacroIndicatorBriefing.recommended_macro_weight (15% normal -> 25% stressed),
        or uses `macro_weight_override` when specified (e.g., for sensitivity backtesting).
        """
        boosted_tickers = boosted_tickers or set()
        if macro_weight_override is not None:
            w_macro = float(np.clip(macro_weight_override, 0.0, 1.0))
        else:
            w_macro = float(np.clip(getattr(macro_briefing, "recommended_macro_weight", 0.15), 0.0, 0.50))
        w_tech = 1.0 - w_macro

        convictions = {}

        for ticker, sig_dict in tech_signals.items():
            meta = self.meta_map.get(ticker)
            if not meta:
                continue

            tech_score = sig_dict.get("composite_score", 0.0) if isinstance(sig_dict, dict) else getattr(sig_dict, "composite_score", 0.0)
            macro_tilt = resolve_macro_tilt(ticker, meta, macro_briefing.theme_macro_tilts)

            blended = (w_tech * tech_score) + (w_macro * macro_tilt)
            if ticker in boosted_tickers:
                blended += 0.30

            convictions[ticker] = round(float(np.clip(blended, -1.0, 1.0)), 4)

        return convictions

    def _extract_current_holdings_eur(
        self,
        current_holdings: Optional[Any],
        nav_eur: float
    ) -> Dict[str, float]:
        """Normalizes current_holdings (dict of Position/dict or list of position dicts) into {ticker: market_value_eur}."""
        held_values: Dict[str, float] = {}
        if not current_holdings:
            return held_values

        if isinstance(current_holdings, dict):
            for tkr, pos in current_holdings.items():
                if hasattr(pos, "market_value"):
                    mv = float(pos.market_value)
                elif isinstance(pos, dict):
                    mv = float(pos.get("market_value", 0.0))
                    if mv <= 0.0 and "weight_pct" in pos:
                        mv = (float(pos["weight_pct"]) / 100.0) * nav_eur
                else:
                    mv = 0.0
                if mv > 1.0:
                    held_values[str(tkr)] = mv
        elif isinstance(current_holdings, list):
            for pos in current_holdings:
                if isinstance(pos, dict) and "ticker" in pos:
                    mv = float(pos.get("market_value", 0.0))
                    if mv > 1.0:
                        held_values[str(pos["ticker"])] = mv

        return held_values

    def construct_portfolio(
        self,
        trading_date: str,
        tech_signals: Dict[str, dict],
        macro_briefing: Union[MacroIndicatorBriefing, MacroBriefing],
        starting_capital_eur: float = 10000.0,
        risk_profile: str = "MODERATE",
        user_arguments: Optional[str] = None,
        current_holdings: Optional[Dict[str, Any]] = None,
        as_of_date: Optional[str] = None,
        macro_weight_override: Optional[float] = None,
        enable_regime_budgeting: bool = True,
        skip_llm_memo: bool = False,
    ) -> Tuple[PortfolioProposal, RiskEvaluation]:
        """
        Main decision engine for the Portfolio Manager Agent with 5-Order Net Rebalancing.
        - Integrates Quantitative Macro Indicator Agent via:
            (1) Regime Risk Budgeting (cash/XEON buffer, leverage gate, regime-matched defensive pool)
            (2) Dynamic Conviction Weight (85/15 normal -> 75/25 stressed / rate-shock)
            (3) 10 Asset-Class Tilts (separating Govt Bonds, HY Credit, Money Market, Defensive Equities)
        - Qualitative News & Policy Agent has strictly 0% weight here (HITL advisory only).
        """
        eval_as_of = as_of_date or trading_date
        clean_profile = risk_profile.upper() if risk_profile.upper() in ["CONSERVATIVE", "MODERATE", "AGGRESSIVE"] else "MODERATE"
        self.risk_manager.set_risk_profile(clean_profile)

        # 1. Parse client argument challenges
        arg_insights = self.parse_user_arguments(user_arguments)
        excluded_tickers = arg_insights["excluded_tickers"]
        boosted_tickers = arg_insights["boosted_tickers"]
        extra_cash = arg_insights["extra_cash_buffer"]
        avoid_leveraged_arg = arg_insights["avoid_leveraged"]

        convictions = self.compute_conviction_scores(
            tech_signals,
            macro_briefing,
            boosted_tickers=boosted_tickers,
            macro_weight_override=macro_weight_override,
        )
        regime = macro_briefing.macro_regime if enable_regime_budgeting else "NEUTRAL"

        # 2. Determine Dynamic Target Cash Buffer & Leverage Gate (Regime Risk Budgeting)
        if clean_profile == "CONSERVATIVE":
            base_cash = 0.20  # Matches RiskManager min_cash_buffer = 20%
            if enable_regime_budgeting and regime in ["RISK_OFF", "STAGFLATION"]:
                base_cash = 0.25
            allow_leveraged = False
            max_single_cap = self.risk_manager.max_single_weight
        elif clean_profile == "AGGRESSIVE":
            base_cash = 0.05  # Matches RiskManager min_cash_buffer = 5%
            if enable_regime_budgeting and regime in ["RISK_OFF", "STAGFLATION"]:
                base_cash = 0.10
            allow_leveraged = (not avoid_leveraged_arg) and (
                (not enable_regime_budgeting) or (regime not in ["RISK_OFF", "STAGFLATION"])
            )
            max_single_cap = self.risk_manager.max_single_weight
        else:  # MODERATE
            base_cash = 0.10  # Matches RiskManager min_cash_buffer = 10%
            if enable_regime_budgeting and regime in ["RISK_OFF", "STAGFLATION"]:
                base_cash = 0.15
            elif enable_regime_budgeting and regime == "HAWKISH_REPRICING":
                base_cash = 0.12
            allow_leveraged = (not avoid_leveraged_arg) and (
                (not enable_regime_budgeting) or (regime == "RISK_ON")
            )
            max_single_cap = self.risk_manager.max_single_weight

        target_cash_pct = min(0.50, max(self.risk_manager.min_cash_buffer, base_cash + extra_cash))
        deployable_capital_pct = 1.0 - target_cash_pct

        # 3. Filter Candidate Assets (Sort by Conviction Descending)
        sorted_candidates = sorted(
            convictions.items(),
            key=lambda x: x[1],
            reverse=True
        )

        selected_tickers: List[str] = []
        selected_themes = set()

        for ticker, score in sorted_candidates:
            if ticker in excluded_tickers:
                continue

            meta = self.meta_map.get(ticker)
            if not meta:
                continue

            # Volatility Drag Guard: Skip leveraged if not permitted
            if meta.is_leveraged_or_short and not allow_leveraged:
                continue

            # In Conservative profile, filter out highly speculative/crypto assets
            if clean_profile == "CONSERVATIVE":
                theme_low = meta.theme.lower()
                if "crypto" in theme_low or "digital asset" in theme_low or "bitcoin" in meta.ticker.lower() or meta.is_leveraged_or_short:
                    continue

            theme = meta.theme
            if ticker not in selected_tickers:
                selected_tickers.append(ticker)
                selected_themes.add(theme)

            if len(selected_tickers) == 4:
                break

        # 4. Regime-Matched Defensive / Safe-Haven Pool for 5th Asset
        # CRITICAL: Stagflation & Hawkish Repricing EXCLUDE long-duration bonds (US TREASURY 20Y / EUR GOVT BOND)!
        if regime == "STAGFLATION":
            defensive_pool = [
                "GOLD", "OVERNIGHT CASH", "WORLD ENERGY", "STAPLES", "HEALTH CARE", "WORLD MIN VOL"
            ]
        elif regime == "HAWKISH_REPRICING":
            defensive_pool = [
                "OVERNIGHT CASH", "GOLD", "STAPLES", "HEALTH CARE", "WORLD MIN VOL"
            ]
        else:  # RISK_OFF (recession / credit stress) or CONSERVATIVE default
            defensive_pool = [
                "EUR GOVT BOND", "US TREASURY 20Y", "GOLD",
                "OVERNIGHT CASH", "WORLD MIN VOL", "STAPLES", "HEALTH CARE", "GLOBAL AGG BOND"
            ]

        if (enable_regime_budgeting and regime in ["RISK_OFF", "STAGFLATION", "HAWKISH_REPRICING"]) or clean_profile == "CONSERVATIVE":
            available_hedges = [
                t for t in defensive_pool
                if t not in selected_tickers and t not in excluded_tickers and t in self.meta_map
            ]
            viable_hedges = [t for t in available_hedges if convictions.get(t, -1.0) >= -0.05]
            if viable_hedges:
                viable_hedges.sort(key=lambda t: convictions.get(t, 0.0), reverse=True)
                selected_tickers.append(viable_hedges[0])
            else:
                if "OVERNIGHT CASH" not in selected_tickers and "OVERNIGHT CASH" not in excluded_tickers:
                    selected_tickers.append("OVERNIGHT CASH")
        else:
            for ticker, score in sorted_candidates:
                if len(selected_tickers) >= 5:
                    break
                if ticker not in selected_tickers and ticker not in excluded_tickers:
                    meta = self.meta_map.get(ticker)
                    if meta:
                        if meta.is_leveraged_or_short and not allow_leveraged:
                            continue
                        selected_tickers.append(ticker)

            if len(selected_tickers) < 5:
                for t in defensive_pool:
                    if t not in selected_tickers and t not in excluded_tickers:
                        selected_tickers.append(t)
                        break

        selected_tickers = selected_tickers[:5]

        # 5. Conviction-Weighted Ideal Target Portfolio Sizing
        if selected_tickers:
            min_c = min(convictions.get(t, 0.05) for t in selected_tickers)
            shift = max(0.0, -min_c + 0.05)
            pos_scores = {t: max(0.05, convictions.get(t, 0.0) + shift) for t in selected_tickers}
            total_score = sum(pos_scores.values())

            raw_weights = {}
            for t in selected_tickers:
                ideal_w = deployable_capital_pct * (pos_scores[t] / total_score)
                raw_weights[t] = round(min(max_single_cap, max(0.05, ideal_w)), 4)

            total_allocated = sum(raw_weights.values())
            if total_allocated > deployable_capital_pct:
                scale = deployable_capital_pct / total_allocated
                raw_weights = {t: round(raw_weights[t] * scale, 4) for t in selected_tickers}
        else:
            raw_weights = {}

        ideal_risk_eval = self.risk_manager.evaluate_portfolio(
            raw_weights, order_count=len(raw_weights), as_of_date=eval_as_of
        )
        ideal_weights = ideal_risk_eval.adjusted_weights if not ideal_risk_eval.is_approved else raw_weights

        # 6. NET PORTFOLIO TRANSITION ENGINE (Explicit SELL + BUY <= 5 Orders, Zero Silent Liquidation)
        held_values = self._extract_current_holdings_eur(current_holdings, starting_capital_eur)
        total_held_eur = sum(held_values.values())
        nav_eur = max(float(starting_capital_eur), total_held_eur)
        current_cash_eur = max(0.0, nav_eur - total_held_eur)

        def _get_tech_summary(tkr: str) -> str:
            ts = tech_signals.get(tkr, {})
            return (
                ts.get("summary_reason", "Momentum and macro regime alignment.")
                if isinstance(ts, dict)
                else getattr(ts, "summary_reason", "Momentum and macro regime alignment.")
            )

        proposed_orders: List[OrderItem] = []
        held_untouched: List[str] = []

        if not held_values:
            # --- CASE A: Clean Initial Deployment (Day 1, 100% Cash) ---
            final_weights = dict(ideal_weights)
            for ticker in selected_tickers:
                weight = final_weights.get(ticker, 0.0)
                if weight <= 0.001 or len(proposed_orders) >= 5:
                    continue
                amount_eur = round(nav_eur * weight, 2)
                proposed_orders.append(
                    OrderItem(
                        ticker=ticker,
                        action="BUY",
                        target_weight_pct=round(weight * 100, 1),
                        estimated_amount_eur=amount_eur,
                        rationale=f"[INITIAL ENTRY] {_get_tech_summary(ticker)}"
                    )
                )
            post_trade_weights = dict(final_weights)
            risk_eval = self.risk_manager.evaluate_portfolio(
                post_trade_weights, order_count=len(proposed_orders), as_of_date=eval_as_of
            )
            actual_cash_reserve = round((1.0 - sum(post_trade_weights.values())) * 100, 1)
        else:
            # --- CASE B: Active Portfolio Transition (Sessions 2-5) ---
            MAX_DAILY_ORDERS = 5
            MIN_TRADE_WEIGHT = 0.03
            MIN_TRADE_EUR = max(150.0, nav_eur * 0.015)
            SWAP_CONVICTION_HURDLE = 0.03

            held_weights = {t: v / nav_eur for t, v in held_values.items()}
            mandatory_sells: List[Dict[str, Any]] = []
            voluntary_sells: List[Dict[str, Any]] = []

            for tkr, curr_val in held_values.items():
                curr_w = held_weights[tkr]
                meta = self.meta_map.get(tkr)
                is_lev = meta.is_leveraged_or_short if meta else False
                is_crypto = meta is not None and (
                    "crypto" in meta.theme.lower() or "digital asset" in meta.theme.lower() or "bitcoin" in tkr.lower()
                )
                ticker_conv = convictions.get(tkr, 0.0)

                must_full_exit = (
                    (tkr in excluded_tickers)
                    or (is_lev and not allow_leveraged)
                    or (clean_profile == "CONSERVATIVE" and (is_lev or is_crypto))
                )
                cap_for_tkr = self.risk_manager.max_single_leveraged if is_lev else max_single_cap

                if must_full_exit:
                    mandatory_sells.append({
                        "ticker": tkr,
                        "amount_eur": round(curr_val, 2),
                        "full_exit": True,
                        "conviction": ticker_conv,
                        "reason": f"[MANDATORY EXIT] Risk/mandate guardrail exit ({clean_profile}/{regime}). {_get_tech_summary(tkr)}"
                    })
                elif curr_w > cap_for_tkr + 0.015:
                    trim_eur = round((curr_w - cap_for_tkr) * nav_eur, 2)
                    if trim_eur >= MIN_TRADE_EUR:
                        mandatory_sells.append({
                            "ticker": tkr,
                            "amount_eur": trim_eur,
                            "full_exit": False,
                            "conviction": ticker_conv,
                            "reason": f"[RISK TRIM] Trimming overweight position ({curr_w*100:.1f}% -> {cap_for_tkr*100:.1f}% cap)."
                        })
                elif tkr not in ideal_weights:
                    voluntary_sells.append({
                        "ticker": tkr,
                        "amount_eur": round(curr_val, 2),
                        "full_exit": True,
                        "conviction": ticker_conv,
                        "reason": f"[ROTATION EXIT] Replaced by higher-conviction opportunity (Conviction: {ticker_conv:+.2f}). {_get_tech_summary(tkr)}"
                    })
                else:
                    ideal_w = ideal_weights[tkr]
                    if (curr_w - ideal_w) >= MIN_TRADE_WEIGHT:
                        trim_eur = round((curr_w - ideal_w) * nav_eur, 2)
                        if trim_eur >= MIN_TRADE_EUR:
                            voluntary_sells.append({
                                "ticker": tkr,
                                "amount_eur": trim_eur,
                                "full_exit": False,
                                "conviction": ticker_conv,
                                "reason": f"[REBALANCE TRIM] Reducing weight from {curr_w*100:.1f}% toward {ideal_w*100:.1f}% target."
                            })

            # Sort sells: full exits & weakest conviction first
            mandatory_sells.sort(key=lambda x: (not x["full_exit"], x["conviction"]))
            voluntary_sells.sort(key=lambda x: (not x["full_exit"], x["conviction"]))

            # Identify BUY candidates (ideal tickers not held or materially under-weighted)
            buy_candidates: List[Dict[str, Any]] = []
            for tkr, ideal_w in sorted(ideal_weights.items(), key=lambda x: convictions.get(x[0], 0.0), reverse=True):
                curr_w = held_weights.get(tkr, 0.0)
                gap_w = ideal_w - curr_w
                if gap_w >= MIN_TRADE_WEIGHT:
                    desired_eur = round(gap_w * nav_eur, 2)
                    if desired_eur >= MIN_TRADE_EUR:
                        buy_candidates.append({
                            "ticker": tkr,
                            "desired_eur": desired_eur,
                            "ideal_w": ideal_w,
                            "conviction": convictions.get(tkr, 0.0),
                            "is_new": curr_w <= 0.001,
                            "reason": (
                                f"[NEW ENTRY] {_get_tech_summary(tkr)}"
                                if curr_w <= 0.001
                                else f"[TOP-UP ADD] Increasing weight from {curr_w*100:.1f}% toward {ideal_w*100:.1f}%. {_get_tech_summary(tkr)}"
                            )
                        })

            # Allocate the 5-order daily budget: Count(SELL) + Count(BUY) <= 5
            selected_sells: List[Dict[str, Any]] = list(mandatory_sells[:MAX_DAILY_ORDERS])
            selected_buys: List[Dict[str, Any]] = []
            used_sell_tickers = {s["ticker"] for s in selected_sells}
            used_buy_tickers = set()

            slots_left = MAX_DAILY_ORDERS - len(selected_sells)
            projected_cash = current_cash_eur + sum(s["amount_eur"] for s in selected_sells)
            target_cash_eur = nav_eur * target_cash_pct

            # Step B1: Restore minimum cash buffer if below target
            remaining_vol_sells = [s for s in voluntary_sells if s["ticker"] not in used_sell_tickers]
            while slots_left > 0 and projected_cash < (target_cash_eur - 50.0) and remaining_vol_sells:
                s = remaining_vol_sells.pop(0)
                s["reason"] = f"[CASH BUFFER EXIT] Raising liquidity toward {target_cash_pct*100:.1f}% target reserve. {_get_tech_summary(s['ticker'])}"
                selected_sells.append(s)
                used_sell_tickers.add(s["ticker"])
                projected_cash += s["amount_eur"]
                slots_left -= 1

            # Step B2: Deploy existing excess cash (1 order slot per BUY, no sell required)
            remaining_buys = [b for b in buy_candidates if b["ticker"] not in used_buy_tickers]
            while slots_left > 0 and (projected_cash - target_cash_eur) >= MIN_TRADE_EUR and remaining_buys:
                b = remaining_buys.pop(0)
                deploy_eur = min(b["desired_eur"], projected_cash - target_cash_eur)
                if deploy_eur >= MIN_TRADE_EUR:
                    selected_buys.append(b)
                    used_buy_tickers.add(b["ticker"])
                    projected_cash -= deploy_eur
                    slots_left -= 1

            # Step B3: Alpha-positive rotation pairs (1 SELL + 1 BUY = 2 slots)
            while slots_left >= 2 and remaining_vol_sells and remaining_buys:
                s = remaining_vol_sells[0]
                b = remaining_buys[0]
                if b["conviction"] > s["conviction"] + SWAP_CONVICTION_HURDLE:
                    remaining_vol_sells.pop(0)
                    remaining_buys.pop(0)
                    selected_sells.append(s)
                    used_sell_tickers.add(s["ticker"])
                    selected_buys.append(b)
                    used_buy_tickers.add(b["ticker"])
                    projected_cash += s["amount_eur"]
                    projected_cash -= min(b["desired_eur"], max(0.0, projected_cash - target_cash_eur))
                    slots_left -= 2
                else:
                    break

            # Step B4: Use leftover single slot if excess cash remains for another top BUY, or exit a clearly bearish incumbent
            if slots_left == 1:
                if remaining_buys and (projected_cash - target_cash_eur) >= MIN_TRADE_EUR:
                    b = remaining_buys.pop(0)
                    selected_buys.append(b)
                    used_buy_tickers.add(b["ticker"])
                    slots_left -= 1
                elif remaining_vol_sells and remaining_vol_sells[0]["conviction"] < -0.15:
                    s = remaining_vol_sells.pop(0)
                    s["reason"] = f"[BEARISH EXIT] Liquidating deteriorating holding (Conviction: {s['conviction']:+.2f}). {_get_tech_summary(s['ticker'])}"
                    selected_sells.append(s)
                    used_sell_tickers.add(s["ticker"])
                    slots_left -= 1

            # Simulate post-sell holdings and exact cash available for BUYs
            post_values = dict(held_values)
            total_sell_proceeds = 0.0
            final_sell_orders: List[OrderItem] = []

            for s in selected_sells:
                tkr = s["ticker"]
                curr_val = post_values.get(tkr, 0.0)
                if curr_val <= 1.0:
                    continue
                sell_amt = curr_val if s["full_exit"] else min(curr_val, s["amount_eur"])
                if sell_amt < 1.0:
                    continue
                total_sell_proceeds += sell_amt
                rem = curr_val - sell_amt
                if rem < 1.0:
                    post_values.pop(tkr, None)
                else:
                    post_values[tkr] = rem

                final_sell_orders.append(
                    OrderItem(
                        ticker=tkr,
                        action="SELL",
                        target_weight_pct=round((sell_amt / nav_eur) * 100, 1),
                        estimated_amount_eur=round(sell_amt, 2),
                        rationale=s["reason"]
                    )
                )

            cash_after_sells = current_cash_eur + total_sell_proceeds
            buy_budget_eur = max(0.0, cash_after_sells - target_cash_eur)

            # Size selected BUYs strictly within buy_budget_eur AND post-trade MiFID II caps
            final_buy_orders: List[OrderItem] = []
            if selected_buys and buy_budget_eur >= MIN_TRADE_EUR:
                total_desired = sum(b["desired_eur"] for b in selected_buys)
                scale_factor = min(1.0, buy_budget_eur / max(1.0, total_desired))

                def _current_theme_eur(theme_name: str) -> float:
                    return sum(
                        val for tk, val in post_values.items()
                        if (self.meta_map.get(tk).theme if self.meta_map.get(tk) else "Other") == theme_name
                    )

                def _current_lev_eur() -> float:
                    return sum(
                        val for tk, val in post_values.items()
                        if (self.meta_map.get(tk).is_leveraged_or_short if self.meta_map.get(tk) else False)
                    )

                remaining_buy_cash = buy_budget_eur
                for b in selected_buys:
                    tkr = b["ticker"]
                    meta = self.meta_map.get(tkr)
                    is_lev = meta.is_leveraged_or_short if meta else False
                    theme_name = meta.theme if meta else "Other"

                    existing_val = post_values.get(tkr, 0.0)
                    single_cap_eur = nav_eur * (self.risk_manager.max_single_leveraged if is_lev else max_single_cap)
                    single_headroom = max(0.0, single_cap_eur - existing_val)

                    theme_cap_eur = nav_eur * self.risk_manager.max_theme_weight
                    theme_headroom = max(0.0, theme_cap_eur - _current_theme_eur(theme_name))

                    lev_headroom = (
                        max(0.0, (nav_eur * self.risk_manager.max_leveraged_total) - _current_lev_eur())
                        if is_lev else remaining_buy_cash
                    )

                    planned_eur = b["desired_eur"] * scale_factor
                    buy_amt = round(min(planned_eur, remaining_buy_cash, single_headroom, theme_headroom, lev_headroom), 2)

                    if buy_amt < MIN_TRADE_EUR:
                        continue

                    post_values[tkr] = existing_val + buy_amt
                    remaining_buy_cash = max(0.0, remaining_buy_cash - buy_amt)
                    final_buy_orders.append(
                        OrderItem(
                            ticker=tkr,
                            action="BUY",
                            target_weight_pct=round((buy_amt / nav_eur) * 100, 1),
                            estimated_amount_eur=buy_amt,
                            rationale=b["reason"]
                        )
                    )

            # Strict order sequencing: ALL SELLs FIRST, THEN ALL BUYs, strictly <= 5 orders
            proposed_orders = (final_sell_orders + final_buy_orders)[:MAX_DAILY_ORDERS]

            # Identify incumbents held untouched (0 order slots consumed)
            traded_tickers = {o.ticker for o in proposed_orders}
            held_untouched = [t for t in post_values.keys() if t not in traded_tickers]

            post_trade_weights = {t: round(v / nav_eur, 4) for t, v in post_values.items() if v > 1.0}
            risk_eval = self.risk_manager.evaluate_portfolio(
                post_trade_weights, order_count=len(proposed_orders), as_of_date=eval_as_of
            )
            actual_cash_reserve = round(max(0.0, (1.0 - sum(post_trade_weights.values())) * 100), 1)

        # 8. Synthesize Boardroom-Level Investment Memo with Client Alignment
        client_notes_str = ""
        if arg_insights["notes"]:
            client_notes_str = "\nClient Argument Integration: " + " | ".join(arg_insights["notes"])

        n_sells = sum(1 for o in proposed_orders if o.action == "SELL")
        n_buys = sum(1 for o in proposed_orders if o.action == "BUY")
        sell_eur_total = sum(o.estimated_amount_eur for o in proposed_orders if o.action == "SELL")
        buy_eur_total = sum(o.estimated_amount_eur for o in proposed_orders if o.action == "BUY")

        if not proposed_orders:
            deployment_str = (
                f"Hold Discipline (0/5 orders): Existing portfolio ({', '.join(held_untouched)}) remains aligned "
                f"with top conviction signals; no rotation exceeded the turnover hurdle. "
                f"Cash reserve maintained at {actual_cash_reserve:.1f}%."
            )
        elif n_sells > 0:
            sell_list = ", ".join(o.ticker for o in proposed_orders if o.action == "SELL")
            buy_list = ", ".join(o.ticker for o in proposed_orders if o.action == "BUY") or "None (Cash Preservation)"
            hold_str = f" Holding untouched: {', '.join(held_untouched)}." if held_untouched else ""
            deployment_str = (
                f"Net Rebalancing ({n_sells} SELL + {n_buys} BUY = {len(proposed_orders)}/5 QDC orders): "
                f"SELL €{sell_eur_total:,.2f} ({sell_list}) to fund BUY €{buy_eur_total:,.2f} ({buy_list}).{hold_str} "
                f"Post-trade cash reserve: {actual_cash_reserve:.1f}% (min required: {self.risk_manager.min_cash_buffer*100:.1f}%)."
            )
        else:
            buy_list = ", ".join(o.ticker for o in proposed_orders)
            hold_str = f" Holding untouched: {', '.join(held_untouched)}." if held_untouched else ""
            deployment_str = (
                f"Capital Deployment ({n_buys} BUY = {len(proposed_orders)}/5 QDC orders): "
                f"Deploy €{buy_eur_total:,.2f} into {buy_list}.{hold_str} "
                f"Post-trade cash reserve: {actual_cash_reserve:.1f}% (min required: {self.risk_manager.min_cash_buffer*100:.1f}%)."
            )

        transatlantic_sp = float(
            getattr(
                macro_briefing,
                "transatlantic_2y_spread",
                getattr(macro_briefing, "transatlantic_policy_spread", 0.0),
            )
        )
        eff_macro_w = (
            float(macro_weight_override)
            if macro_weight_override is not None
            else float(getattr(macro_briefing, "recommended_macro_weight", 0.15))
        )
        hl_stream = getattr(macro_briefing, "headline_stream", None)
        hl_note = (
            f"HITL Qualitative News Reference (0% Optimizer Weight): {hl_stream.headline_sentiment_score:+.2f} "
            f"({hl_stream.news_regime}, Latency: {hl_stream.news_latency_minutes}m)."
            if hl_stream is not None
            else "Pure Quantitative Macro Indicator Mode (0% News Weight)."
        )

        deterministic_memo = (
            f"Investment Committee Proposal for {trading_date} [Risk Profile: {clean_profile}]:\n"
            f"Macro State: {macro_briefing.macro_regime} (Weight: {int(eff_macro_w * 100)}% Macro / {int((1 - eff_macro_w) * 100)}% Tech) | "
            f"US-EU 2Y Spread: {transatlantic_sp:+.2f}% | {hl_note}\n"
            f"{deployment_str}\n"
            f"Portfolio Risk Profile: Annualized Volatility={risk_eval.portfolio_volatility_annualized:.1f}%, "
            f"1-Day 95% Historical VaR={risk_eval.var_95_daily_pct:.2f}%, 1-Day 95% CVaR={risk_eval.cvar_95_daily_pct:.2f}%. "
            f"Leveraged exposure strictly maintained at {risk_eval.leveraged_exposure_pct*100:.1f}%."
            f"{client_notes_str}"
        )

        # Tier 1 LLM Synthesis (Chief Investment Officer Memo via centralized llm_router)
        memo = deterministic_memo
        if not skip_llm_memo:
            try:
                from src.pipeline.llm_router import invoke_text

                orders_summary_lines = [
                    f"- {o.action} {o.ticker} ({o.target_weight_pct:.1f}%, EUR {o.estimated_amount_eur:,.2f}): {o.rationale[:180]}"
                    for o in proposed_orders
                ] or ["- HOLD: Maintain existing portfolio (0/5 orders)."]
                top_catalysts = (
                    "; ".join(hl_stream.top_breaking_catalysts[:2])
                    if (hl_stream is not None and hl_stream.top_breaking_catalysts)
                    else "Pure quantitative rate & credit regime"
                )
                risk_flags = "; ".join((risk_eval.violations + risk_eval.warnings)[:2]) or "Zero hard breaches"

                cio_sys = (
                    "You are the Chief Investment Officer (CIO) at Belfius Asset Management chairing the ETF Investment Committee. "
                    "Write a crisp, boardroom-grade 3-4 sentence Executive Investment Memo in plain institutional English prose "
                    "(no markdown headers, no TO/FROM memo boilerplate, start directly with the investment thesis). "
                    "STRICT RULE: Only cite exact figures provided in the data packet; never invent prices, tickers, or returns. "
                    "Explain WHY the chosen SELL/BUY/HOLD actions fit the macro regime and technical alpha, and note the key risk guardrail."
                )
                cio_user = (
                    f"Trading Date: {trading_date} (anchored to {eval_as_of} Close) | Profile: {clean_profile}\n"
                    f"Macro Regime: {macro_briefing.macro_regime} (Weight {int(eff_macro_w * 100)}% Macro / {int((1 - eff_macro_w) * 100)}% Tech) | "
                    f"US-EU 2Y Spread: {transatlantic_sp:+.2f}%\n"
                    f"HITL Context (0% Optimizer Weight): {top_catalysts}\n"
                    f"Proposed Orders ({len(proposed_orders)}/5 QDC cap):\n" + "\n".join(orders_summary_lines) + "\n"
                    f"Untouched Holdings: {', '.join(held_untouched) if held_untouched else 'None'}\n"
                    f"Post-Trade Cash: {actual_cash_reserve:.1f}% (min {self.risk_manager.min_cash_buffer*100:.1f}%) | "
                    f"Ann Vol: {risk_eval.portfolio_volatility_annualized:.1f}% | 1D 95% VaR: {risk_eval.var_95_daily_pct:.2f}% | "
                    f"CVaR: {risk_eval.cvar_95_daily_pct:.2f}% | Risk Gate: {'PASSED' if risk_eval.is_approved else 'FLAGGED'} ({risk_flags})"
                    f"{client_notes_str}"
                )
                order_sig = "_".join(f"{o.action}{o.ticker}{o.target_weight_pct}" for o in proposed_orders)
                llm_memo, _llm_meta = invoke_text(
                    system_prompt=cio_sys,
                    user_prompt=cio_user,
                    agent_name="portfolio_manager_cio",
                    cache_key=f"cio_memo_{trading_date}_{eval_as_of}_{clean_profile}_{order_sig}",
                    ttl_seconds=1800,
                    temperature=0.2,
                    max_output_tokens=320,
                )
                if llm_memo:
                    memo = llm_memo
            except Exception as e:
                print(f"Portfolio CIO LLM synthesis notice: {e}. Using deterministic memo.")

        # Collect top runner-up candidates (ranks 6-10) for Challenge [C] and Modify [M] modes
        alternative_candidates = []
        for ticker, score in sorted_candidates:
            if ticker in selected_tickers or ticker in excluded_tickers:
                continue
            meta = self.meta_map.get(ticker)
            if not meta:
                continue
            if meta.is_leveraged_or_short and not allow_leveraged:
                continue
            if clean_profile == "CONSERVATIVE" and (meta.is_leveraged_or_short or "crypto" in meta.theme.lower()):
                continue

            sig = tech_signals.get(ticker, {})
            if isinstance(sig, dict):
                rf_prob = sig.get("rf_probability", sig.get("ml_win_probability", 0.50))
            else:
                rf_prob = getattr(sig, "rf_probability", getattr(sig, "ml_win_probability", 0.50))
            theme_tilt = resolve_macro_tilt(ticker, meta, macro_briefing.theme_macro_tilts)
            top_score = convictions.get(selected_tickers[0], score) if selected_tickers else score
            conviction_diff = round(abs(top_score - score) * 100, 1)

            evidence = (
                f"Runner-up alternative (Rank {len(alternative_candidates) + 6}): "
                f"RF probability={rf_prob*100:.1f}%, Macro tilt={theme_tilt:+.2f}, Conviction delta=-{conviction_diff}%. "
                f"Viable sub-optimal candidate if client challenges top-5 concentration."
            )

            alternative_candidates.append({
                "ticker": ticker,
                "full_name": meta.full_name,
                "theme": meta.theme,
                "conviction_score": round(score, 3),
                "rf_win_prob": round(rf_prob, 3),
                "theme_macro_tilt": round(theme_tilt, 2),
                "momentum_label": sig.get("trend", sig.get("primary_trend", "NEUTRAL")) if isinstance(sig, dict) else getattr(sig, "trend", "NEUTRAL"),
                "trade_off_evidence": evidence
            })
            if len(alternative_candidates) >= 5:
                break

        proposal = PortfolioProposal(
            investment_theme=f"{regime} Tactical Allocation ({clean_profile})",
            macro_regime=regime,
            orders=proposed_orders,
            cash_weight_pct=actual_cash_reserve,
            executive_memo=memo,
            alternative_candidates=alternative_candidates
        )

        return proposal, risk_eval

if __name__ == "__main__":
    from src.agents.technical import evaluate_all_etfs
    from src.agents.macro import evaluate_macro_agent

    print("=" * 70)
    print("PORTFOLIO MANAGER AGENT TEST")
    print("=" * 70)
    price_df = pd.read_parquet("data/etf_prices_eur.parquet")
    tech_signals = {t: sig.model_dump() for t, sig in evaluate_all_etfs(price_df).items()}
    macro_briefing = evaluate_macro_agent()

    pm = PortfolioManagerAgent()
    proposal, risk_eval = pm.construct_portfolio(
        trading_date="2026-11-18",
        tech_signals=tech_signals,
        macro_briefing=macro_briefing,
        starting_capital_eur=10000.0
    )

    print(f"\nTarget Regime: {proposal.macro_regime} | Cash Reserve: {proposal.cash_weight_pct:.1f}%")
    print(f"Risk Approval: {risk_eval.is_approved} ({risk_eval.risk_summary})")
    print(f"Portfolio Vol: {risk_eval.portfolio_volatility_annualized:.2f}% | 1-Day 95% VaR: {risk_eval.var_95_daily_pct:.2f}%")
    print("\nProposed Orders:")
    for o in proposal.orders:
        print(f"  • {o.action} {o.ticker:<18} | Weight: {o.target_weight_pct:>4.1f}% | Amount: €{o.estimated_amount_eur:>7.2f}")
    print(f"\nExecutive Memo:\n{proposal.executive_memo}")
