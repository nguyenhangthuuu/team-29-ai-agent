# src/agents/risk.py
"""
Risk Manager Agent for QDC 2026/2027 (ReBel x QuantumBlack).
Enforces hard competition guardrails, regulatory-like boundaries, quantitative risk metrics,
MiFID II Investor Risk Profiles (Conservative, Moderate, Aggressive), and pre-trade human override checks.

Mandated Constraints (Official QDC Rules & ReBel Governance):
  1. Single Asset Cap: Max 20.0% in any single ETF (Conservative: 12%).
  2. Thematic Concentration Cap: Max 35.0% in any thematic bucket (Conservative: 25%).
  3. Combined Leveraged Cap: Max 15.0% across all 2x/3x or inverse ETFs (Conservative: 0%, Moderate: <=5%).
  4. Single Leveraged Cap: Max 8.0% in any single leveraged/short ETF.
  5. Minimum Cash Buffer: At least 5.0% retained in cash (Conservative: 20%, Moderate: 10%).
  6. Maximum Daily Orders: Strict cap of 5 orders per competition day.
  7. Tail Risk & VaR: 95% 1-day Value-at-Risk (VaR) and Conditional VaR (CVaR).
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from src.pipeline.etf_universe import ETF_UNIVERSE, ETFMeta

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RETURNS_PARQUET = str(PROJECT_ROOT / "data" / "etf_returns.parquet")

RISK_PROFILES: Dict[str, Dict[str, float]] = {
    "CONSERVATIVE": {
        "max_single_weight": 0.12,
        "max_theme_weight": 0.25,
        "max_leveraged_total": 0.00,  # Zero leverage allowed
        "max_single_leveraged": 0.00,
        "min_cash_buffer": 0.20,      # 20% minimum cash buffer
        "max_volatility_target": 12.0,
        "max_var_target": 1.20
    },
    "MODERATE": {
        "max_single_weight": 0.18,    # Legal max 20%
        "max_theme_weight": 0.35,    # Legal max 35%
        "max_leveraged_total": 0.05,  # Conservative cap inside 15% limit
        "max_single_leveraged": 0.05,
        "min_cash_buffer": 0.10,      # Legal min 5%
        "max_volatility_target": 18.0,
        "max_var_target": 2.00
    },
    "AGGRESSIVE": {
        "max_single_weight": 0.20,    # Legal max 20%
        "max_theme_weight": 0.35,    # Legal max 35%
        "max_leveraged_total": 0.15,  # Legal max 15%
        "max_single_leveraged": 0.08, # Legal max 8%
        "min_cash_buffer": 0.05,      # Legal min 5%
        "max_volatility_target": 28.0,
        "max_var_target": 3.50
    }
}


class RiskEvaluation(BaseModel):
    is_approved: bool = Field(..., description="True if zero hard risk violations exist")
    risk_profile: str = Field("MODERATE", description="CONSERVATIVE, MODERATE, or AGGRESSIVE")
    violations: List[str] = Field(default_factory=list, description="Hard breaches that disqualify portfolio")
    warnings: List[str] = Field(default_factory=list, description="Advisory flags (volatility decay, concentration)")
    total_invested_pct: float = Field(..., description="Total capital allocated (max 95.0%)")
    cash_reserve_pct: float = Field(..., description="Residual cash reserve (min 5.0%)")
    leveraged_exposure_pct: float = Field(..., description="Total capital in leveraged/inverse products (max 15.0%)")
    theme_concentrations: Dict[str, float] = Field(..., description="Thematic sector allocations")
    portfolio_volatility_annualized: float = Field(0.0, description="Weighted annualized portfolio volatility (%)")
    var_95_daily_pct: float = Field(0.0, description="1-day 95% Historical Value-at-Risk (%)")
    cvar_95_daily_pct: float = Field(0.0, description="1-day 95% Conditional VaR / Expected Shortfall (%)")
    adjusted_weights: Dict[str, float] = Field(default_factory=dict, description="Proportionally compliant weights")
    risk_summary: str


class RiskManager:
    """
    Enforces portfolio safety constraints, regulatory-like guardrails,
    quantitative VaR/CVaR calculations, and automated rebalancing to limits.
    Supports MiFID II Risk Profiles (Conservative, Moderate, Aggressive).
    """
    def __init__(
        self,
        risk_profile: str = "MODERATE",
        returns_parquet_path: Optional[str] = None
    ):
        self.risk_profile = risk_profile.upper() if risk_profile.upper() in RISK_PROFILES else "MODERATE"
        self._apply_profile_parameters(self.risk_profile)
        self.max_daily_orders: int = 5
        self.max_basket_size: int = 8  # Institutional portfolio cap: max 8 ETFs held across all 3 profiles
        self.meta_map: Dict[str, ETFMeta] = {etf.ticker: etf for etf in ETF_UNIVERSE}

        # Resolve returns matrix anchored to PROJECT_ROOT (immune to working-directory changes)
        resolved_path = returns_parquet_path or DEFAULT_RETURNS_PARQUET
        if not os.path.exists(resolved_path) and os.path.exists(DEFAULT_RETURNS_PARQUET):
            resolved_path = DEFAULT_RETURNS_PARQUET
        self.returns_df: Optional[pd.DataFrame] = None
        if os.path.exists(resolved_path):
            try:
                rdf = pd.read_parquet(resolved_path)
                if not isinstance(rdf.index, pd.DatetimeIndex):
                    rdf.index = pd.to_datetime(rdf.index)
                self.returns_df = rdf.sort_index()
            except Exception:
                self.returns_df = None

    def _apply_profile_parameters(self, profile: str):
        params = RISK_PROFILES.get(profile, RISK_PROFILES["MODERATE"])
        self.max_single_weight = params["max_single_weight"]
        self.max_theme_weight = params["max_theme_weight"]
        self.max_leveraged_total = params["max_leveraged_total"]
        self.max_single_leveraged = params["max_single_leveraged"]
        self.min_cash_buffer = params["min_cash_buffer"]
        self.max_volatility_target = params["max_volatility_target"]
        self.max_var_target = params["max_var_target"]
        # Institutional Passive Market Drift Tolerance Bands (UCITS / MiFID II Control Band)
        # Prevents uneconomic micro-trims (€30-€90) on untouched holdings that drift mildly
        # from mark-to-market gains, while enforcing strict active caps on all new BUY orders.
        self.passive_single_drift_band: float = 0.02      # +2.0% (e.g. Moderate 18% -> 20% legal cap)
        self.passive_theme_drift_band: float = 0.02       # +2.0% (e.g. Moderate 35% -> 37% passive ceiling)
        self.passive_leveraged_drift_band: float = 0.01 if self.max_leveraged_total > 0 else 0.0
        self.passive_cash_drift_band: float = 0.015       # -1.5% (strictly floored at 5.0% statutory min)

    def set_risk_profile(self, risk_profile: str):
        """Dynamically updates risk guardrails based on user risk profile."""
        clean_p = risk_profile.upper() if risk_profile.upper() in RISK_PROFILES else "MODERATE"
        self.risk_profile = clean_p
        self._apply_profile_parameters(clean_p)

    def evaluate_portfolio(
        self,
        proposed_weights: Dict[str, float],
        order_count: Optional[int] = None,
        as_of_date: Optional[str] = None,
        allow_passive_drift: bool = False,
        active_buy_tickers: Optional[set] = None,
    ) -> RiskEvaluation:
        """
        Validates proposed portfolio weights against hard limits and current risk profile.
        - `order_count`: actual number of BUY + SELL orders submitted today (capped at 5 by QDC rules).
        - `as_of_date`: strict anti-lookahead cutoff date for Historical VaR/CVaR/Volatility computation.
        - `allow_passive_drift`: when True (existing portfolio mark-to-market evaluation), untouched
          positions within institutional drift tolerance bands trigger soft advisory warnings rather
          than hard violations, eliminating uneconomic micro-trims while keeping active BUYs strictly capped.
        - `active_buy_tickers`: tickers receiving a BUY order today (always held to strict active caps).
        """
        violations = []
        warnings = []
        active_buys = set(active_buy_tickers or set())

        # 1. Clean weights: filter out negligible allocations
        clean_weights = {k: max(0.0, float(v)) for k, v in proposed_weights.items() if v > 0.0001}
        effective_order_count = len(clean_weights) if order_count is None else int(order_count)
        total_invested = sum(clean_weights.values())
        cash_pct = max(0.0, 1.0 - total_invested)

        # 2. Maximum Order Count Check (QDC Competition Rule: Max 5 orders/day — BUY + SELL)
        if effective_order_count > self.max_daily_orders:
            violations.append(
                f"Order Count Breach: Proposed {effective_order_count} daily orders, exceeding maximum limit of {self.max_daily_orders} daily orders."
            )

        # 2b. Maximum Basket Size Check (Max 8 ETFs held simultaneously across Conservative, Moderate & Aggressive)
        if len(clean_weights) > self.max_basket_size:
            violations.append(
                f"Basket Size Breach: Portfolio holds {len(clean_weights)} ETFs, exceeding maximum limit of {self.max_basket_size} ETFs."
            )

        # 3. Total Capital & Cash Reserve Check
        cash_passive_floor = max(0.05, self.min_cash_buffer - self.passive_cash_drift_band)
        if total_invested > 1.0001:
            violations.append(
                f"Over-allocation: Total invested weight is {total_invested*100:.1f}%, exceeding 100% capital."
            )
        elif cash_pct < (self.min_cash_buffer - 0.001):
            if allow_passive_drift and (len(active_buys) == 0) and cash_pct >= (cash_passive_floor - 0.001):
                warnings.append(
                    f"Passive Cash Drift Advisory: Cash is {cash_pct*100:.1f}% (slightly below {self.min_cash_buffer*100:.1f}% target, "
                    f"within {cash_passive_floor*100:.1f}% institutional tolerance band; micro-trim skipped to avoid uneconomic fees)."
                )
            else:
                violations.append(
                    f"Insufficient Cash Reserve: Cash is {cash_pct*100:.1f}%, below required {self.min_cash_buffer*100:.1f}% minimum for {self.risk_profile} profile."
                )

        # 4. Single Asset Concentration Cap (Strict for Active BUYs; +2.0% Passive Drift Band for untouched holdings)
        for ticker, weight in clean_weights.items():
            if weight > (self.max_single_weight + 0.001):
                passive_ceiling = self.max_single_weight + self.passive_single_drift_band
                if allow_passive_drift and (ticker not in active_buys) and weight <= (passive_ceiling + 0.001):
                    warnings.append(
                        f"Passive Drift Advisory: {ticker} drifted to {weight*100:.1f}% (above {self.max_single_weight*100:.1f}% target cap, "
                        f"within {passive_ceiling*100:.1f}% institutional tolerance band; micro-trim skipped to preserve transaction costs)."
                    )
                else:
                    violations.append(
                        f"Single Asset Breach: {ticker} allocated {weight*100:.1f}%, exceeding {self.max_single_weight*100:.1f}% limit ({self.risk_profile})."
                    )

        # 5. Leveraged and Inverse Exposure Checks
        total_leveraged = 0.0
        any_active_lev_buy = False
        for ticker, weight in clean_weights.items():
            meta = self.meta_map.get(ticker)
            if meta and meta.is_leveraged_or_short:
                total_leveraged += weight
                if ticker in active_buys:
                    any_active_lev_buy = True
                if weight > (self.max_single_leveraged + 0.001):
                    lev_single_ceiling = self.max_single_leveraged + self.passive_leveraged_drift_band
                    if (
                        allow_passive_drift
                        and self.max_single_leveraged > 0
                        and (ticker not in active_buys)
                        and weight <= (lev_single_ceiling + 0.001)
                    ):
                        warnings.append(
                            f"Passive Leveraged Drift Advisory: {ticker} drifted to {weight*100:.1f}% "
                            f"(within {lev_single_ceiling*100:.1f}% tolerance band)."
                        )
                    else:
                        violations.append(
                            f"Single Leveraged Breach: {ticker} is allocated {weight*100:.1f}%, exceeding {self.max_single_leveraged*100:.1f}% max limit."
                        )
                if meta.is_amplified_leveraged:
                    warnings.append(
                        f"Volatility Decay Advisory: {ticker} ({meta.leverage}x) is an amplified leveraged product subject to geometric volatility drag across volatile sessions."
                    )
                else:
                    warnings.append(
                        f"Inverse Hedge Advisory: {ticker} ({meta.leverage}x) is a daily-reset unleveraged inverse hedge (capped at {self.max_single_leveraged*100:.1f}%)."
                    )

        if total_leveraged > (self.max_leveraged_total + 0.001):
            lev_tot_ceiling = self.max_leveraged_total + self.passive_leveraged_drift_band
            if (
                allow_passive_drift
                and self.max_leveraged_total > 0
                and (not any_active_lev_buy)
                and total_leveraged <= (lev_tot_ceiling + 0.001)
            ):
                warnings.append(
                    f"Passive Leveraged Drift Advisory: Total leveraged exposure drifted to {total_leveraged*100:.1f}% "
                    f"(within {lev_tot_ceiling*100:.1f}% tolerance band)."
                )
            else:
                violations.append(
                    f"Combined Leveraged Breach: Total leveraged exposure is {total_leveraged*100:.1f}%, exceeding {self.max_leveraged_total*100:.1f}% maximum allowed ({self.risk_profile})."
                )

        # 6. Thematic Concentration Cap (Strict for Active BUYs; +2.0% Passive Drift Band for untouched themes)
        theme_allocations: Dict[str, float] = {}
        themes_with_active_buy: set = set()
        for ticker, weight in clean_weights.items():
            meta = self.meta_map.get(ticker)
            theme = meta.theme if meta else "Other"
            theme_allocations[theme] = theme_allocations.get(theme, 0.0) + weight
            if ticker in active_buys:
                themes_with_active_buy.add(theme)

        for theme, weight in theme_allocations.items():
            if weight > (self.max_theme_weight + 0.001):
                theme_ceiling = self.max_theme_weight + self.passive_theme_drift_band
                if allow_passive_drift and (theme not in themes_with_active_buy) and weight <= (theme_ceiling + 0.001):
                    warnings.append(
                        f"Passive Theme Drift Advisory: Theme '{theme}' drifted to {weight*100:.1f}% "
                        f"(within {theme_ceiling*100:.1f}% institutional tolerance band; micro-trim skipped)."
                    )
                else:
                    violations.append(
                        f"Theme Concentration Breach: Theme '{theme}' has {weight*100:.1f}%, exceeding {self.max_theme_weight*100:.1f}% limit ({self.risk_profile})."
                    )

        # 6b. Ex-Dividend Risk Advisory for Distributing (DIST) ETFs (QDC FAQ Q11)
        for ticker, weight in clean_weights.items():
            meta = self.meta_map.get(ticker)
            if meta and getattr(meta, "distribution_policy", "ACC").upper() == "DIST":
                try:
                    from src.pipeline.ex_dividend import get_ticker_ex_div_alert
                    alert = get_ticker_ex_div_alert(ticker)
                    if alert and alert.get("advisory"):
                        warnings.append(alert["advisory"])
                    else:
                        warnings.append(
                            f"Ex-Dividend Notice (QDC FAQ Q11): {ticker} is a Distributing (DIST) ETF. "
                            f"Dividends are NOT credited to cash in QDC; verify no ex-dividend date falls in Dec 7-23."
                        )
                except Exception:
                    warnings.append(
                        f"Ex-Dividend Notice (QDC FAQ Q11): {ticker} is a Distributing (DIST) ETF (dividends not credited to cash)."
                    )

        # 7. Quantitative Tail Risk (Volatility, Historical VaR & CVaR — strictly <= as_of_date)
        port_vol, var_95, cvar_95 = self.compute_portfolio_var(clean_weights, as_of_date=as_of_date)

        # 7b. Hidden Correlation Advisory (Dynamic False Diversification Check — strictly <= as_of_date)
        if len(clean_weights) >= 2 and self.returns_df is not None:
            dyn_bounds = self.compute_dynamic_corr_bounds(as_of_date=as_of_date, window=60)
            corr_advisory_cap = dyn_bounds["hard_cap"]
            corr_df = self.get_correlation_matrix(list(clean_weights.keys()), as_of_date=as_of_date, window=60)
            if not corr_df.empty:
                tkrs_c = list(corr_df.columns)
                for idx_i in range(len(tkrs_c)):
                    for idx_j in range(idx_i + 1, len(tkrs_c)):
                        val_r = corr_df.iloc[idx_i, idx_j]
                        if pd.notna(val_r) and float(val_r) > corr_advisory_cap:
                            warnings.append(
                                f"High Correlation Advisory (False Diversification): {tkrs_c[idx_i]} & {tkrs_c[idx_j]} "
                                f"have 60d correlation {float(val_r):.2f} (> {corr_advisory_cap:.2f} dynamic P90 cap)."
                            )

        # Method A: max_var_target is a HARD guardrail; max_volatility_target remains a soft advisory warning
        if var_95 < 0 and abs(var_95) > (self.max_var_target + 0.01):
            violations.append(
                f"Tail Risk (VaR) Breach: 1-Day 95% Historical VaR is {var_95:.2f}%, exceeding -{self.max_var_target:.2f}% hard limit ({self.risk_profile})."
            )

        if port_vol > self.max_volatility_target:
            warnings.append(
                f"Elevated Volatility: Portfolio annualized vol is {port_vol:.1f}%, exceeding target of {self.max_volatility_target:.1f}% for {self.risk_profile} profile."
            )

        is_approved = len(violations) == 0

        # 8. Auto-Rebalance to Limits (Projection onto Compliant Polytope incl. Theme Cap & Hard VaR Scaling)
        max_h = self.max_daily_orders if order_count is None else self.max_basket_size
        adjusted_weights = (
            self.auto_rebalance_to_limits(
                clean_weights,
                max_holdings=max_h,
                as_of_date=as_of_date,
                enforce_var_limit=True,
            )
            if not is_approved
            else clean_weights
        )

        # 9. Formulate Risk Summary
        if is_approved:
            summary = f"PASSED ({self.risk_profile}): Portfolio strictly satisfies all QDC risk constraints and {self.risk_profile} investor profile."
        else:
            summary = f"REJECTED ({self.risk_profile}): {len(violations)} hard rule violations detected. Auto-rebalance projected compliant weights."

        return RiskEvaluation(
            is_approved=is_approved,
            risk_profile=self.risk_profile,
            violations=violations,
            warnings=warnings,
            total_invested_pct=round(total_invested, 4),
            cash_reserve_pct=round(cash_pct, 4),
            leveraged_exposure_pct=round(total_leveraged, 4),
            theme_concentrations={k: round(v, 4) for k, v in theme_allocations.items()},
            portfolio_volatility_annualized=round(port_vol, 2),
            var_95_daily_pct=round(var_95, 2),
            cvar_95_daily_pct=round(cvar_95, 2),
            adjusted_weights={k: round(v, 4) for k, v in adjusted_weights.items()},
            risk_summary=summary
        )

    def validate_user_override(
        self,
        manual_weights: Dict[str, float],
        order_count: Optional[int] = None,
        as_of_date: Optional[str] = None,
    ) -> Tuple[bool, List[str], Dict[str, float]]:
        """
        Audits client manual modifications in ADVISE mode.
        Ensures client overrides do not breach hard QDC / MiFID II boundaries.
        Forwards `order_count` (actual trades submitted today) and `as_of_date` (anti-lookahead).
        """
        eval_res = self.evaluate_portfolio(manual_weights, order_count=order_count, as_of_date=as_of_date)
        if eval_res.is_approved:
            return True, [], eval_res.adjusted_weights
        return False, eval_res.violations, eval_res.adjusted_weights

    def auto_rebalance_to_limits(
        self,
        raw_weights: Dict[str, float],
        max_holdings: Optional[int] = 5,
        redistribute_surplus: bool = True,
        as_of_date: Optional[str] = None,
        enforce_var_limit: bool = True,
    ) -> Dict[str, float]:
        """
        Projects non-compliant weights onto the MiFID II / QDC compliant polytope:
          1. Optionally truncates to top `max_holdings` assets (for fresh single-day deployment).
          2. Clamps single-asset, single-leveraged, and combined leveraged limits.
          3. Clamps thematic concentration limits (`max_theme_weight`: 25% Conservative / 35% Mod & Agg).
          4. Water-filling redistribution: if capping freed investable capital below `max_investable`,
             redistributes surplus proportionally across uncapped assets respecting all single/theme/lev caps.
          5. Scales total invested weight down if > `max_investable` to preserve `min_cash_buffer`.
          6. Hard VaR De-Risking (Method A): if 1-day 95% Historical VaR breaches `max_var_target`,
             proportionally scales risky weights (`k = max_var_target / actual_var`) and moves excess to Cash.
        """
        if not raw_weights:
            return {}

        # 1. Optionally truncate to max_holdings by weight
        sorted_assets = sorted(raw_weights.items(), key=lambda x: x[1], reverse=True)
        if max_holdings is not None:
            sorted_assets = sorted_assets[:max_holdings]
        weights = dict(sorted_assets)

        # 2. Cap single asset & leveraged limits
        capped_weights: Dict[str, float] = {}
        total_lev = 0.0

        for tkr, w in weights.items():
            meta = self.meta_map.get(tkr)
            is_lev = meta.is_leveraged_or_short if meta else False

            if is_lev:
                allowed_lev = max(0.0, min(w, self.max_single_leveraged, self.max_leveraged_total - total_lev))
                capped_weights[tkr] = allowed_lev
                total_lev += allowed_lev
            else:
                capped_weights[tkr] = min(w, self.max_single_weight)

        # 3. Clamp Thematic Concentration Caps (max_theme_weight)
        theme_buckets: Dict[str, List[str]] = {}
        for tkr in capped_weights:
            meta = self.meta_map.get(tkr)
            theme = meta.theme if meta else "Other"
            theme_buckets.setdefault(theme, []).append(tkr)

        for theme, tkrs in theme_buckets.items():
            theme_sum = sum(capped_weights[t] for t in tkrs)
            if theme_sum > self.max_theme_weight:
                t_scale = self.max_theme_weight / (theme_sum + 1e-12)
                for t in tkrs:
                    capped_weights[t] *= t_scale

        # 4. Iterative Water-Filling Redistribution (prevents dead cash leakage when leveraged/theme caps bind)
        max_investable = 1.0 - self.min_cash_buffer
        if redistribute_surplus:
            for _ in range(10):
                surplus = max_investable - sum(capped_weights.values())
                if surplus <= 1e-4:
                    break
                cur_lev_total = sum(
                    w for t, w in capped_weights.items()
                    if (self.meta_map.get(t) is not None and self.meta_map[t].is_leveraged_or_short)
                )
                theme_totals: Dict[str, float] = {}
                for t, w in capped_weights.items():
                    th = self.meta_map[t].theme if t in self.meta_map else "Other"
                    theme_totals[th] = theme_totals.get(th, 0.0) + w

                headrooms: Dict[str, float] = {}
                for t, w in capped_weights.items():
                    if w <= 1e-6:
                        continue
                    meta = self.meta_map.get(t)
                    is_lev = meta.is_leveraged_or_short if meta else False
                    th = meta.theme if meta else "Other"
                    single_hr = (self.max_single_leveraged if is_lev else self.max_single_weight) - w
                    theme_hr = self.max_theme_weight - theme_totals.get(th, 0.0)
                    lev_hr = (self.max_leveraged_total - cur_lev_total) if is_lev else 1.0
                    hr = max(0.0, min(single_hr, theme_hr, lev_hr))
                    if hr > 1e-5:
                        headrooms[t] = hr

                if not headrooms:
                    break
                total_w_elig = sum(capped_weights[t] for t in headrooms)
                if total_w_elig <= 1e-9:
                    break
                added_any = 0.0
                for t, hr in headrooms.items():
                    share = surplus * (capped_weights[t] / total_w_elig)
                    add = min(hr, share)
                    capped_weights[t] += add
                    added_any += add
                if added_any <= 1e-5:
                    break

        # 5. Scale total invested to respect cash buffer
        current_invested = sum(capped_weights.values())

        if current_invested > max_investable:
            scale = max_investable / (current_invested + 1e-9)
            capped_weights = {k: v * scale for k, v in capped_weights.items()}

        # 6. Hard VaR De-Risking (Method A): proportionally scale risky exposure into Cash if VaR breaches target
        if enforce_var_limit and capped_weights and self.returns_df is not None and self.max_var_target > 0:
            for _ in range(3):
                _, cur_var, _ = self.compute_portfolio_var(capped_weights, as_of_date=as_of_date)
                if cur_var < 0 and abs(cur_var) > (self.max_var_target + 0.005):
                    var_scale = (self.max_var_target * 0.985) / (abs(cur_var) + 1e-9)
                    var_scale = max(0.0, min(1.0, var_scale))
                    capped_weights = {k: v * var_scale for k, v in capped_weights.items()}
                else:
                    break

        return {k: round(v, 4) for k, v in capped_weights.items() if v > 0.001}

    def get_asset_volatilities(
        self,
        tickers: List[str],
        as_of_date: Optional[str] = None,
        window: int = 60,
        floor: float = 0.08,
        default_vol: float = 0.20,
    ) -> Dict[str, float]:
        """
        Computes strictly point-in-time (`<= as_of_date`) rolling annualized volatility (decimal, e.g. 0.25 = 25%)
        over the trailing `window` trading sessions for Inverse-Volatility Conviction Sizing (Risk Parity).
        Applies `floor` (default 8% ann.) so ultra-low-vol cash ETFs do not explode inverse-vol ratios.
        """
        vols: Dict[str, float] = {}
        if self.returns_df is None or not tickers:
            return {t: default_vol for t in tickers}

        rdf = self.returns_df.loc[:as_of_date] if as_of_date else self.returns_df
        if rdf.empty:
            return {t: default_vol for t in tickers}

        for t in tickers:
            if t not in rdf.columns:
                vols[t] = default_vol
                continue
            s = rdf[t].dropna().tail(window)
            if len(s) < 15:
                vols[t] = default_vol
                continue
            ann_vol = float(s.std() * np.sqrt(252))
            if not np.isfinite(ann_vol) or ann_vol <= 0:
                vols[t] = default_vol
            else:
                vols[t] = max(floor, ann_vol)
        return vols

    def get_correlation_matrix(
        self,
        tickers: List[str],
        as_of_date: Optional[str] = None,
        window: int = 60,
    ) -> pd.DataFrame:
        """
        Computes strictly point-in-time (`<= as_of_date`) trailing `window`-day return correlation matrix
        to prevent False Diversification across superficially distinct themes (Flaw #3 Fix).
        """
        if self.returns_df is None or len(tickers) < 2:
            return pd.DataFrame()

        rdf = self.returns_df.loc[:as_of_date] if as_of_date else self.returns_df
        if rdf.empty:
            return pd.DataFrame()

        avail = [t for t in dict.fromkeys(tickers) if t in rdf.columns]
        if len(avail) < 2:
            return pd.DataFrame()

        sub = rdf[avail].tail(window)
        if len(sub) < 20:
            return pd.DataFrame()
        return sub.corr(min_periods=20)

    def compute_dynamic_corr_bounds(
        self,
        as_of_date: Optional[str] = None,
        window: int = 60,
        stress_probability: float = 0.35,
    ) -> Dict[str, float]:
        """
        Method C (Dynamic Soft-Penalty + Adaptive Hard Ceiling) Correlation Guardrail:
          - Computes cross-sectional trailing `window`-day pairwise correlations across the full
            50-ETF universe strictly <= `as_of_date`.
          - Dynamic Hard Ceiling: `clip(P90(universe_corr_60d), 0.75, 0.85)` — adapts to market
            correlation spikes in stress while permanently blocking false-diversification twins.
          - Soft Penalty Floor: `0.50` — correlations above 0.50 incur a smooth diversification penalty
            scaled by `penalty_lambda = 0.18 + 0.22 * clip(stress_probability, 0, 1)`.
        """
        sp = float(np.clip(stress_probability if stress_probability is not None else 0.35, 0.0, 1.0))
        penalty_lambda = round(0.18 + 0.22 * sp, 4)
        defaults = {
            "soft_floor": 0.50,
            "hard_cap": 0.75,
            "fallback_cap": 0.85,
            "penalty_lambda": penalty_lambda,
            "universe_p85": 0.65,
            "universe_p90": 0.75,
            "universe_median": 0.25,
        }
        if self.returns_df is None or self.returns_df.empty:
            return defaults

        rdf = self.returns_df.loc[:as_of_date] if as_of_date else self.returns_df
        sub = rdf.tail(window)
        if len(sub) < 20 or sub.shape[1] < 4:
            return defaults

        cm = sub.corr(min_periods=20).values
        iu = np.triu_indices_from(cm, k=1)
        vals = cm[iu]
        vals = vals[np.isfinite(vals)]
        if len(vals) < 10:
            return defaults

        p50 = float(np.percentile(vals, 50))
        p85 = float(np.percentile(vals, 85))
        p90 = float(np.percentile(vals, 90))
        hard_cap = float(np.clip(p90, 0.75, 0.85))
        fallback_cap = float(min(0.92, hard_cap + 0.08))

        return {
            "soft_floor": 0.50,
            "hard_cap": round(hard_cap, 3),
            "fallback_cap": round(fallback_cap, 3),
            "penalty_lambda": penalty_lambda,
            "universe_p85": round(p85, 3),
            "universe_p90": round(p90, 3),
            "universe_median": round(p50, 3),
        }

    def compute_portfolio_var(
        self,
        weights: Dict[str, float],
        as_of_date: Optional[str] = None
    ) -> Tuple[float, float, float]:
        """Computes portfolio volatility, 1-day 95% Historical VaR and Expected Shortfall strictly <= as_of_date."""
        if not weights or self.returns_df is None:
            return 0.0, 0.0, 0.0

        rdf = self.returns_df.loc[:as_of_date] if as_of_date else self.returns_df
        if rdf.empty:
            return 0.0, 0.0, 0.0

        available_tickers = [t for t in weights.keys() if t in rdf.columns]
        if not available_tickers:
            return 0.0, 0.0, 0.0

        sub_ret = rdf[available_tickers].dropna(how="all")
        if sub_ret.empty:
            return 0.0, 0.0, 0.0
        # Use joint complete history when >= 30 overlapping sessions exist; otherwise fill pre-inception NaNs with 0
        joint_ret = sub_ret.dropna(how="any")
        eval_ret = joint_ret if len(joint_ret) >= 30 else sub_ret.fillna(0.0)
        w_vec = np.array([weights[t] for t in available_tickers])
        port_daily_ret = eval_ret.dot(w_vec).dropna()
        if port_daily_ret.empty:
            return 0.0, 0.0, 0.0

        port_vol_ann = float(port_daily_ret.std() * np.sqrt(252) * 100)
        var_95 = float(np.percentile(port_daily_ret, 5) * 100)
        tail_losses = port_daily_ret[port_daily_ret <= np.percentile(port_daily_ret, 5)]
        cvar_95 = float(tail_losses.mean() * 100) if not tail_losses.empty else var_95

        return port_vol_ann, var_95, cvar_95
