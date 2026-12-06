#!/usr/bin/env python3
# scripts/log_hitl_trade.py
"""
Interactive & Scriptable HITL Trade Logger + Actual Portfolio Re-Valuation Tool (VS Code / Terminal).

Usage Examples:
  # 1. Interactive mode (runs MAS, displays proposed orders, lets you approve or type actual HITL orders)
  python scripts/log_hitl_trade.py --date 2026-12-07 --profile MODERATE

  # 2. Non-interactive mode (logs MAS proposal + your exact executed orders in one command)
  python scripts/log_hitl_trade.py --date 2026-12-07 \
      --executed "BUY WORLD MIN VOL 1800; BUY STAPLES 1800; BUY GOLD 1500" \
      --notes "Replaced PALLADIUM LVG with GOLD ahead of FOMC"

  # 3. Re-value portfolio strictly from actually executed trades at latest closing prices (no new orders)
  python scripts/log_hitl_trade.py --revalue-only
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.agents.macro_indicator import evaluate_macro_indicator_agent
from src.agents.portfolio import PortfolioManagerAgent
from src.agents.risk import RiskManager
from src.agents.technical import evaluate_all_etfs
from src.pipeline.etf_universe import ETF_UNIVERSE
from src.pipeline.trade_journal import (
    DEFAULT_PRICES_PARQUET,
    _resolve_as_of_prices,
    parse_order_line,
    recalculate_portfolio_from_journal,
    record_hitl_session,
)


def print_revaluation_summary(reval: dict):
    act = reval["actual_portfolio"]
    shd = reval["ai_proposed_shadow_portfolio"]
    print("\n" + "=" * 78)
    print(f"ACTUAL PORTFOLIO VALUATION (Strictly from Executed ETFs | Mark-to-Market: {act['valuation_date']})")
    print("=" * 78)
    print(f"  Total Portfolio NAV   : €{act['total_nav_eur']:>10,.2f}  ({act['cumulative_return_pct']:+.2f}% vs €{act['initial_capital_eur']:,.0f})")
    print(f"  Invested Holdings     : €{act['invested_eur']:>10,.2f}  ({100.0 - act['cash_weight_pct']:.1f}%)")
    print(f"  Cash Reserve          : €{act['cash_eur']:>10,.2f}  ({act['cash_weight_pct']:.1f}%)")
    print(f"  Realized / Unreal PnL : €{act['realized_pnl_eur']:+,.2f} / €{act['unrealized_pnl_eur']:+,.2f}")
    print(f"  AI Shadow NAV (Pure)  : €{shd['total_nav_eur']:>10,.2f}  ({shd['cumulative_return_pct']:+.2f}%)")
    print(f"  HITL Value-Add        : €{reval['hitl_value_add_eur']:+,.2f}  ({reval['hitl_value_add_pct']:+.2f}%)")
    print("-" * 78)
    positions = act.get("positions", [])
    if not positions:
        print("  Positions: 100% Cash (no active ETF holdings)")
    else:
        print(f"  {'TICKER':<20} {'SHARES':>10} {'AVG COST':>10} {'MKT PX':>10} {'VALUE (€)':>11} {'WEIGHT':>7} {'UNREAL PNL':>11}")
        for p in sorted(positions, key=lambda x: -x["market_value"]):
            print(
                f"  {p['ticker']:<20} {p['shares']:>10.4f} €{p['avg_entry_price']:>8.4f} "
                f"€{p['current_price']:>8.4f} €{p['market_value']:>9,.2f} {p['weight_pct']:>6.1f}% €{p['unrealized_pnl']:>+9,.2f}"
            )
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(description="Log AI Proposed vs. Human-Adjusted Executed Trades & Recalculate Portfolio NAV")
    parser.add_argument("--date", type=str, default=None, help="Trading session date YYYY-MM-DD (e.g. 2026-12-07)")
    parser.add_argument("--profile", type=str, default="MODERATE", choices=["CONSERVATIVE", "MODERATE", "AGGRESSIVE"])
    parser.add_argument("--executed", type=str, default=None, help="Semicolon-separated executed orders (e.g. 'BUY GOLD 1500; BUY STAPLES 1800')")
    parser.add_argument("--approve-all", action="store_true", help="Automatically log all AI proposed orders as executed")
    parser.add_argument("--notes", type=str, default="", help="HITL rationale / override notes for QDC audit trail")
    parser.add_argument("--revalue-only", action="store_true", help="Only recalculate current portfolio value from logged executed trades")
    args = parser.parse_args()

    prices = pd.read_parquet(DEFAULT_PRICES_PARQUET)
    if not isinstance(prices.index, pd.DatetimeIndex):
        prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()

    if args.revalue_only:
        reval = recalculate_portfolio_from_journal(prices_df=prices, sync_ledger=True)
        print_revaluation_summary(reval)
        return

    t_date = args.date or str(prices.index[-1].date())
    prior_dates = prices.index[prices.index < pd.Timestamp(t_date)]
    as_of = str(prior_dates[-1].date()) if len(prior_dates) > 0 else str(prices.index[-1].date())
    ref_px = _resolve_as_of_prices(prices, as_of)
    meta_map = {e.ticker: e for e in ETF_UNIVERSE}

    # Build current actual holdings from previously logged executed trades
    cur_reval = recalculate_portfolio_from_journal(prices_df=prices, valuation_date=as_of, sync_ledger=False)
    act_now = cur_reval["actual_portfolio"]
    cur_holdings = {
        p["ticker"]: {"ticker": p["ticker"], "shares": p["shares"], "market_value": p["market_value"]}
        for p in act_now["positions"]
        if p["market_value"] > 1.0
    }
    nav_now = act_now["total_nav_eur"]

    # Run Production v2.5 MAS for proposed orders
    tech = {t: s.model_dump() for t, s in evaluate_all_etfs(prices.loc[:as_of]).items()}
    macro = evaluate_macro_indicator_agent(trading_date=t_date, as_of_date=as_of, force_refresh=False)
    rm = RiskManager(risk_profile=args.profile)
    pm = PortfolioManagerAgent(risk_manager=rm)
    prop, rev = pm.construct_portfolio(
        trading_date=t_date,
        tech_signals=tech,
        macro_briefing=macro,
        starting_capital_eur=nav_now,
        risk_profile=args.profile,
        current_holdings=cur_holdings,
        as_of_date=as_of,
        skip_llm_memo=True,
    )

    print("=" * 78)
    print(f"MAS PROPOSED ORDERS | Session: {t_date} (Close T-1: {as_of}) | Profile: {args.profile}")
    print(f"Current Actual NAV: €{nav_now:,.2f} | Macro: {macro.macro_regime} (Stress={macro.stress_probability*100:.1f}%) | Risk Approved: {rev.is_approved} | VaR95: {rev.var_95_daily_pct:.2f}%")
    print("-" * 78)
    proposed_dicts = []
    for i, o in enumerate(prop.orders, 1):
        px = ref_px.get(o.ticker, 0.0)
        isin = meta_map[o.ticker].isin if o.ticker in meta_map else "N/A"
        print(f"  {i}. {o.action:<4} {o.ticker:<18} | ISIN: {isin} | €{o.estimated_amount_eur:>8,.2f} ({o.target_weight_pct:>4.1f}%) | Px: €{px:.4f}")
        proposed_dicts.append({
            "action": o.action,
            "ticker": o.ticker,
            "amount_eur": o.estimated_amount_eur,
            "weight_pct": o.target_weight_pct,
            "exec_price_eur": px,
            "rationale": o.rationale,
        })
    if not proposed_dicts:
        print("  (0 orders proposed — HOLD)")
    print("=" * 78)

    # Determine actual executed orders (HITL)
    notes = args.notes
    if args.approve_all:
        executed_dicts = list(proposed_dicts)
    elif args.executed is not None:
        executed_dicts = []
        if args.executed.strip() and args.executed.strip().upper() != "HOLD":
            for raw_item in args.executed.split(";"):
                if raw_item.strip():
                    executed_dicts.append(parse_order_line(raw_item, ref_prices=ref_px))
    else:
        print("\nChoose HITL Action:")
        print("  [A] Approve 100% of AI proposed orders as executed")
        print("  [M] Modify — type your actual executed orders (max 5)")
        print("  [H] Hold / Reject — 0 trades executed today")
        choice = input("Your choice [A/M/H]: ").strip().upper()
        if choice == "A":
            executed_dicts = list(proposed_dicts)
        elif choice == "H":
            executed_dicts = []
        else:
            print("\nEnter actual executed orders (1 per line, blank line to finish, max 5).")
            print("Examples: 'BUY WORLD MIN VOL 1800' | 'BUY GOLD 1500 @ 62.50' | 'BUY STAPLES 25 shares' | 'SELL SEMIS ALL'")
            executed_dicts = []
            while len(executed_dicts) < 5:
                line = input(f"  Executed Order #{len(executed_dicts)+1}: ").strip()
                if not line:
                    break
                try:
                    parsed = parse_order_line(line, ref_prices=ref_px)
                    executed_dicts.append(parsed)
                    print(f"    ✓ Added: {parsed['action']} {parsed['ticker']} | €{parsed['amount_eur']:,.2f} ({parsed['shares']:.4f} sh @ €{parsed['exec_price_eur']:.4f})")
                except Exception as exc:
                    print(f"    ✗ Error: {exc} — please re-enter.")
        if not notes:
            notes = input("Optional HITL rationale note (for QDC audit trail): ").strip()

    res = record_hitl_session(
        trading_date=t_date,
        as_of_date=as_of,
        proposed_orders=proposed_dicts,
        executed_orders=executed_dicts,
        human_notes=notes,
        risk_profile=args.profile,
        mode="ADVISE" if executed_dicts != proposed_dicts else "MANDATE",
        prices_df=prices,
        sync_ledger=True,
    )

    entry = res["entry"]
    print(f"\n✓ Logged HITL Session: Decision = {entry['human_decision']}")
    print(f"  Order Diff   : {entry['order_diff']}")
    print(f"  JSONL Journal: {res['journal_jsonl_path']}")
    print(f"  CSV Report   : {res['journal_csv_path']}")

    full_reval = recalculate_portfolio_from_journal(prices_df=prices, sync_ledger=False)
    print_revaluation_summary(full_reval)


if __name__ == "__main__":
    main()
