from __future__ import annotations
# src/pipeline/trade_journal.py
"""
HITL Proposed-vs-Executed Trade Journal & Exact Portfolio Re-Valuation Engine.

Responsibilities:
  1. Logs BOTH AI-proposed orders (`proposed_orders`) AND human-adjusted actual executed orders
     (`executed_orders`) for every trading session into:
       - `logs/hitl_trade_journal.jsonl` (immutable structured audit trail)
       - `reports/hitl_trade_journal.csv` (spreadsheet-ready comparison table for QDC judges)
  2. Automatically detects `human_decision` (`APPROVED`, `MODIFIED`, `REJECTED`) and computes
     order-by-order diffs (`unchanged`, `modified`, `added_by_human`, `removed_by_human`).
  3. Deterministically replays all chronologically executed orders (`SELL` before `BUY`) from
     €10,000 initial capital and recalculates exact Portfolio NAV, Cash, Positions, Realized &
     Unrealized PnL, Daily Mark-to-Market equity curve, and HITL Value-Add (Actual Executed vs.
     Unmodified AI Proposal).
  4. Synchronizes the recalculated actual positions back into `PortfolioLedger` so CLI, Notebooks,
     and the Web UI always reflect the exact ETFs that were truly traded.
"""

import csv
import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.pipeline.etf_universe import ETF_UNIVERSE
from src.pipeline.portfolio_ledger import (
    LedgerSnapshot,
    PortfolioLedger,
    Position,
    TradeRecord,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JOURNAL_JSONL = PROJECT_ROOT / "logs" / "hitl_trade_journal.jsonl"
DEFAULT_JOURNAL_CSV = PROJECT_ROOT / "reports" / "hitl_trade_journal.csv"
DEFAULT_SESSIONS_DIR = PROJECT_ROOT / "logs" / "sessions"
DEFAULT_PRICES_PARQUET = PROJECT_ROOT / "data" / "etf_prices_eur.parquet"

_META_MAP = {e.ticker: e for e in ETF_UNIVERSE}
_TICKER_UPPER_MAP = {e.ticker.upper(): e.ticker for e in ETF_UNIVERSE}


def _load_prices(prices_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    if prices_df is not None and not prices_df.empty:
        df = prices_df.copy()
    elif DEFAULT_PRICES_PARQUET.exists():
        df = pd.read_parquet(DEFAULT_PRICES_PARQUET)
    else:
        return pd.DataFrame()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    return df.sort_index()


def _resolve_as_of_prices(prices_df: pd.DataFrame, as_of_date: str) -> Dict[str, float]:
    if prices_df.empty:
        return {}
    sub = prices_df.loc[:as_of_date]
    if sub.empty:
        sub = prices_df
    px: Dict[str, float] = {}
    for col in sub.columns:
        s = sub[col].dropna()
        if not s.empty:
            px[col] = float(s.iloc[-1])
    return px


def normalize_order_dict(
    raw: Dict[str, Any],
    ref_prices: Dict[str, float],
    nav_eur: float = 10000.0,
) -> Dict[str, Any]:
    """Normalizes any OrderItem / dict into a canonical trade journal order record."""
    if hasattr(raw, "model_dump"):
        raw = raw.model_dump()
    tkr_raw = str(raw.get("ticker", "")).strip()
    tkr = _TICKER_UPPER_MAP.get(tkr_raw.upper(), tkr_raw)
    action = str(raw.get("action", "BUY")).strip().upper()
    if action not in ("BUY", "SELL"):
        action = "BUY"

    meta = _META_MAP.get(tkr)
    price = float(
        raw.get("exec_price_eur")
        or raw.get("limit_price_eur")
        or raw.get("price")
        or ref_prices.get(tkr, 0.0)
    )
    amount_eur = float(
        raw.get("amount_eur")
        or raw.get("estimated_amount_eur")
        or raw.get("target_amount_eur")
        or raw.get("amount")
        or 0.0
    )
    shares = float(raw.get("shares") or raw.get("fractional_units") or 0.0)
    weight_pct = float(raw.get("weight_pct") or raw.get("target_weight_pct") or 0.0)
    full_exit = bool(raw.get("full_exit", False))

    if amount_eur <= 0.0 and shares > 0.0 and price > 0.0:
        amount_eur = shares * price
    elif amount_eur <= 0.0 and weight_pct > 0.0 and nav_eur > 0.0:
        amount_eur = nav_eur * (weight_pct / 100.0)

    if shares <= 0.0 and amount_eur > 0.0 and price > 0.0:
        shares = amount_eur / price

    if weight_pct <= 0.0 and amount_eur > 0.0 and nav_eur > 0.0:
        weight_pct = (amount_eur / nav_eur) * 100.0

    return {
        "action": action,
        "ticker": tkr,
        "isin": meta.isin if meta else str(raw.get("isin", "N/A")),
        "theme": meta.theme if meta else str(raw.get("theme", "")),
        "exec_price_eur": round(price, 4),
        "amount_eur": round(amount_eur, 2),
        "shares": round(shares, 6),
        "weight_pct": round(weight_pct, 2),
        "full_exit": full_exit,
        "rationale": str(raw.get("rationale") or raw.get("thesis_memo") or ""),
    }


def parse_order_line(line: str, ref_prices: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """
    Parses a human-entered CLI order line into a normalized order dict.
    Supported formats:
      - `BUY WORLD MIN VOL 1800`             (EUR amount)
      - `BUY WORLD MIN VOL 1800 @ 72.10`     (EUR amount with custom Belfius fill price)
      - `BUY GOLD 12.5 shares`               (explicit fractional shares)
      - `SELL SEMIS ALL`                     (full exit)
      - `SELL SEMIS 800`                     (partial EUR sell)
    """
    text = line.strip()
    if not text:
        raise ValueError("Empty order line.")

    # Optional `@ price` suffix
    custom_price = None
    if "@" in text:
        left, right = text.rsplit("@", 1)
        custom_price = float(right.strip().replace("€", ""))
        text = left.strip()

    tokens = text.split()
    if len(tokens) < 3:
        raise ValueError(f"Invalid order syntax '{line}'. Expected: ACTION TICKER AMOUNT_EUR (e.g. 'BUY GOLD 1500').")

    action = tokens[0].upper()
    if action not in ("BUY", "SELL"):
        raise ValueError(f"Action must be BUY or SELL, got '{action}'.")

    # Check if ends with `shares` / `units`
    is_shares = False
    if tokens[-1].lower() in ("shares", "share", "units", "unit", "sh"):
        is_shares = True
        qty_token = tokens[-2]
        ticker_str = " ".join(tokens[1:-2]).strip()
    else:
        qty_token = tokens[-1]
        ticker_str = " ".join(tokens[1:-1]).strip()

    matched_tkr = _TICKER_UPPER_MAP.get(ticker_str.upper())
    if not matched_tkr:
        # Allow partial unambiguous match
        matches = [t for tu, t in _TICKER_UPPER_MAP.items() if ticker_str.upper() in tu]
        if len(matches) == 1:
            matched_tkr = matches[0]
        else:
            raise ValueError(f"Unknown ETF ticker '{ticker_str}'. Use exact ticker from the 50-ETF universe.")

    raw: Dict[str, Any] = {"action": action, "ticker": matched_tkr}
    if custom_price is not None:
        raw["exec_price_eur"] = custom_price

    if qty_token.upper() in ("ALL", "FULL", "100%"):
        raw["full_exit"] = True
    elif is_shares:
        raw["shares"] = float(qty_token)
    else:
        raw["amount_eur"] = float(qty_token.replace("€", "").replace(",", ""))

    return normalize_order_dict(raw, ref_prices=ref_prices or {})


def compute_order_diff(
    proposed_orders: List[Dict[str, Any]],
    executed_orders: List[Dict[str, Any]],
) -> Tuple[str, Dict[str, List[str]]]:
    """
    Compares AI proposed orders vs. human-executed orders and classifies:
      - `APPROVED`: identical tickers, actions, and amounts within €25 / 1%
      - `REJECTED`: AI proposed >=1 order, human executed 0 orders
      - `MODIFIED`: any ticker added, removed, flipped, or materially resized
    """
    prop_map = {(o["action"], o["ticker"]): o for o in proposed_orders}
    exec_map = {(o["action"], o["ticker"]): o for o in executed_orders}

    unchanged: List[str] = []
    modified: List[str] = []
    added: List[str] = []
    removed: List[str] = []

    for key, po in prop_map.items():
        act, tkr = key
        if key not in exec_map:
            removed.append(f"{act} {tkr} (€{po['amount_eur']:,.2f})")
        else:
            eo = exec_map[key]
            amt_diff = abs(eo["amount_eur"] - po["amount_eur"])
            tol = max(25.0, po["amount_eur"] * 0.015)
            if amt_diff <= tol:
                unchanged.append(f"{act} {tkr} (€{eo['amount_eur']:,.2f})")
            else:
                modified.append(f"{act} {tkr} (€{po['amount_eur']:,.2f} -> €{eo['amount_eur']:,.2f})")

    for key, eo in exec_map.items():
        if key not in prop_map:
            act, tkr = key
            added.append(f"{act} {tkr} (€{eo['amount_eur']:,.2f})")

    if len(proposed_orders) > 0 and len(executed_orders) == 0:
        decision = "REJECTED"
    elif not modified and not added and not removed:
        decision = "APPROVED"
    else:
        decision = "MODIFIED"

    return decision, {
        "unchanged": unchanged,
        "modified": modified,
        "added_by_human": added,
        "removed_by_human": removed,
    }


def _parse_session_num(session_id: str) -> int:
    m = re.search(r"(\d+)$", str(session_id or ""))
    return int(m.group(1)) if m else 1


def get_active_session_id(journal_path: Path = DEFAULT_JOURNAL_JSONL) -> str:
    """
    Returns the currently active portfolio session ID (e.g. 'session-001', 'session-002', ...).
    Each portfolio reset appends an immutable `SESSION_RESET` boundary record advancing the ID.
    """
    path = Path(journal_path)
    if not path.exists():
        return "session-001"

    current_session = "session-001"
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("event_type") == "SESSION_RESET":
                nxt = rec.get("new_session_id")
                current_session = str(nxt) if nxt else f"session-{_parse_session_num(current_session) + 1:03d}"
            elif rec.get("portfolio_session_id"):
                current_session = str(rec["portfolio_session_id"])
    return current_session


def load_journal_entries(
    journal_path: Path = DEFAULT_JOURNAL_JSONL,
    deduplicate_by_date: bool = True,
    active_session_only: bool = True,
) -> List[Dict[str, Any]]:
    """
    Loads HITL journal trade records.
    - Respects immutable `SESSION_RESET` boundaries:
      * When `active_session_only=True` (default): returns ONLY trade entries belonging to the
        currently active session (after the latest reset), so the Web UI and active NAV start fresh.
      * When `active_session_only=False`: returns trade entries across ALL archived + active sessions.
    - When deduplicating, the latest entry per `(portfolio_session_id, trading_date)` wins so
      different sessions trading the same calendar date never overwrite each other.
    """
    path = Path(journal_path)
    if not path.exists():
        return []

    current_session = "session-001"
    trade_entries: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("event_type") == "SESSION_RESET":
                nxt = rec.get("new_session_id")
                current_session = str(nxt) if nxt else f"session-{_parse_session_num(current_session) + 1:03d}"
                continue
            if not rec.get("portfolio_session_id"):
                rec["portfolio_session_id"] = current_session
            else:
                current_session = str(rec["portfolio_session_id"])
            trade_entries.append(rec)

    if active_session_only:
        trade_entries = [e for e in trade_entries if e.get("portfolio_session_id") == current_session]

    if not deduplicate_by_date:
        return trade_entries

    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    session_order: List[str] = []
    for entry in trade_entries:
        sid = str(entry.get("portfolio_session_id", "session-001"))
        dt_key = str(entry.get("trading_date", ""))[:10]
        if sid not in session_order:
            session_order.append(sid)
        if dt_key:
            by_key[(sid, dt_key)] = entry

    ordered: List[Dict[str, Any]] = []
    for sid in session_order:
        dates_for_sid = sorted(dt for (s, dt) in by_key.keys() if s == sid)
        for dt in dates_for_sid:
            ordered.append(by_key[(sid, dt)])
    return ordered


def _write_entries_csv(entries: List[Dict[str, Any]], out_path: Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "Portfolio_Session_ID", "Trading_Date", "As_Of_T1", "Risk_Profile", "Human_Decision", "Record_Type",
        "Order_No", "Action", "Ticker", "ISIN", "Exec_Price_EUR", "Amount_EUR",
        "Shares", "Weight_Pct", "Human_Notes", "Post_Trade_NAV_EUR", "Post_Trade_Cash_EUR",
    ]
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for entry in entries:
            post = entry.get("post_trade_valuation", {})
            sid = entry.get("portfolio_session_id", "session-001")
            for rec_type, key in (("PROPOSED", "proposed_orders"), ("EXECUTED", "executed_orders")):
                ords = entry.get(key, [])
                if not ords:
                    writer.writerow({
                        "Portfolio_Session_ID": sid,
                        "Trading_Date": entry.get("trading_date"),
                        "As_Of_T1": entry.get("as_of_date"),
                        "Risk_Profile": entry.get("risk_profile"),
                        "Human_Decision": entry.get("human_decision"),
                        "Record_Type": rec_type,
                        "Order_No": 0,
                        "Action": "HOLD",
                        "Ticker": "-",
                        "ISIN": "-",
                        "Exec_Price_EUR": "",
                        "Amount_EUR": 0.0,
                        "Shares": 0.0,
                        "Weight_Pct": 0.0,
                        "Human_Notes": entry.get("human_notes", ""),
                        "Post_Trade_NAV_EUR": post.get("total_nav_eur", ""),
                        "Post_Trade_Cash_EUR": post.get("cash_eur", ""),
                    })
                else:
                    for idx, o in enumerate(ords, 1):
                        writer.writerow({
                            "Portfolio_Session_ID": sid,
                            "Trading_Date": entry.get("trading_date"),
                            "As_Of_T1": entry.get("as_of_date"),
                            "Risk_Profile": entry.get("risk_profile"),
                            "Human_Decision": entry.get("human_decision"),
                            "Record_Type": rec_type,
                            "Order_No": idx,
                            "Action": o.get("action"),
                            "Ticker": o.get("ticker"),
                            "ISIN": o.get("isin", ""),
                            "Exec_Price_EUR": o.get("exec_price_eur", ""),
                            "Amount_EUR": o.get("amount_eur", 0.0),
                            "Shares": o.get("shares", 0.0),
                            "Weight_Pct": o.get("weight_pct", 0.0),
                            "Human_Notes": entry.get("human_notes", ""),
                            "Post_Trade_NAV_EUR": post.get("total_nav_eur", ""),
                            "Post_Trade_Cash_EUR": post.get("cash_eur", ""),
                        })
    return out


def close_session_and_start_new(
    journal_path: Path = DEFAULT_JOURNAL_JSONL,
    csv_path: Path = DEFAULT_JOURNAL_CSV,
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
    initial_capital: float = 10000.0,
    reason: str = "Portfolio reset to €10,000.00 — previous session sealed immutably.",
) -> Dict[str, Any]:
    """
    Seals the current portfolio session immutably (preserving all prior trades in repo logs)
    and starts a brand-new session ID. Subsequent trades are written strictly to the new session
    and never appended to or mixed with closed sessions.
    """
    j_path = Path(journal_path)
    j_path.parent.mkdir(parents=True, exist_ok=True)

    closed_session_id = get_active_session_id(j_path)
    closed_entries = load_journal_entries(j_path, deduplicate_by_date=True, active_session_only=True)
    new_session_id = f"session-{_parse_session_num(closed_session_id) + 1:03d}"

    now_utc = datetime.now(timezone.utc)
    ts_tag = now_utc.strftime("%Y%m%d_%H%M%S")
    archived_jsonl: Optional[str] = None
    archived_csv: Optional[str] = None

    # Seal a dedicated frozen archive file for the closed session if it had any trades
    if closed_entries:
        s_dir = Path(sessions_dir)
        s_dir.mkdir(parents=True, exist_ok=True)
        arch_j = s_dir / f"hitl_{closed_session_id}_{ts_tag}.jsonl"
        with open(arch_j, "w", encoding="utf-8") as f:
            for e in closed_entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        arch_c = _write_entries_csv(closed_entries, s_dir / f"hitl_{closed_session_id}_{ts_tag}.csv")
        archived_jsonl = str(arch_j)
        archived_csv = str(arch_c)

    # Append immutable SESSION_RESET boundary marker to master journal (never delete old entries)
    reset_marker = {
        "event_type": "SESSION_RESET",
        "closed_session_id": closed_session_id,
        "new_session_id": new_session_id,
        "closed_entries_count": len(closed_entries),
        "archived_jsonl_path": archived_jsonl,
        "archived_csv_path": archived_csv,
        "reset_capital_eur": float(initial_capital),
        "timestamp_utc": now_utc.isoformat(),
        "reason": reason,
    }
    with open(j_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(reset_marker, ensure_ascii=False) + "\n")

    # Refresh master CSV so it retains every closed session under Portfolio_Session_ID
    export_journal_csv(journal_path=j_path, csv_path=csv_path)

    return {
        "closed_session_id": closed_session_id,
        "new_session_id": new_session_id,
        "closed_entries_count": len(closed_entries),
        "archived_jsonl_path": archived_jsonl,
        "archived_csv_path": archived_csv,
    }


def _simulate_order_stream(
    entries: List[Dict[str, Any]],
    order_field: str,
    prices_df: pd.DataFrame,
    initial_capital: float = 10000.0,
    valuation_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Deterministically replays either `executed_orders` or `proposed_orders` chronologically
    from `initial_capital`, enforcing SELL-before-BUY and exact mark-to-market accounting.
    """
    cash = float(initial_capital)
    shares_map: Dict[str, float] = {}
    avg_cost_map: Dict[str, float] = {}
    realized_pnl = 0.0
    trade_records: List[TradeRecord] = []
    snapshots: List[LedgerSnapshot] = []
    prev_nav = float(initial_capital)

    for entry in entries:
        t_date = str(entry.get("trading_date", ""))[:10]
        as_of = str(entry.get("as_of_date") or t_date)[:10]
        ref_px = _resolve_as_of_prices(prices_df, as_of)

        orders = list(entry.get(order_field, [])[:5])
        sells = [o for o in orders if str(o.get("action", "BUY")).upper() == "SELL"]
        buys = [o for o in orders if str(o.get("action", "BUY")).upper() != "SELL"]

        # 1. Execute SELL orders FIRST (QDC FAQ Q9)
        for o in sells:
            tkr = o["ticker"]
            cur_sh = shares_map.get(tkr, 0.0)
            if cur_sh <= 1e-6:
                continue
            px = float(o.get("exec_price_eur") or ref_px.get(tkr, 0.0))
            if px <= 0.0:
                continue

            cur_val = cur_sh * px
            req_amt = float(o.get("amount_eur", 0.0))
            req_sh = float(o.get("shares", 0.0))
            full_exit = bool(o.get("full_exit", False))

            if full_exit or (req_amt <= 0.0 and req_sh <= 0.0):
                sell_sh = cur_sh
            elif req_amt > 0.0:
                sell_sh = cur_sh if req_amt >= cur_val * 0.985 else min(cur_sh, req_amt / px)
            else:
                sell_sh = min(cur_sh, req_sh)

            if sell_sh <= 1e-6:
                continue

            proceeds = sell_sh * px
            avg_c = avg_cost_map.get(tkr, px)
            realized_pnl += (px - avg_c) * sell_sh
            cash += proceeds

            rem_sh = cur_sh - sell_sh
            if rem_sh <= 1e-6:
                shares_map.pop(tkr, None)
                avg_cost_map.pop(tkr, None)
            else:
                shares_map[tkr] = rem_sh

            trade_records.append(TradeRecord(
                trade_date=t_date,
                ticker=tkr,
                action="SELL",
                shares=round(sell_sh, 6),
                price=round(px, 4),
                total_amount=round(proceeds, 2),
                fee=0.0,
            ))

        # 2. Execute BUY orders SECOND within available cash >= 0 (QDC FAQ Q5)
        for o in buys:
            tkr = o["ticker"]
            px = float(o.get("exec_price_eur") or ref_px.get(tkr, 0.0))
            if px <= 0.0 or cash <= 1.0:
                continue

            req_amt = float(o.get("amount_eur", 0.0))
            req_sh = float(o.get("shares", 0.0))
            desired_eur = req_amt if req_amt > 0.0 else (req_sh * px)
            actual_eur = min(cash, desired_eur)
            if actual_eur <= 1.0:
                continue

            buy_sh = actual_eur / px
            old_sh = shares_map.get(tkr, 0.0)
            old_cost = avg_cost_map.get(tkr, px)
            new_sh = old_sh + buy_sh
            avg_cost_map[tkr] = ((old_sh * old_cost) + actual_eur) / max(1e-9, new_sh)
            shares_map[tkr] = new_sh
            cash = max(0.0, cash - actual_eur)

            trade_records.append(TradeRecord(
                trade_date=t_date,
                ticker=tkr,
                action="BUY",
                shares=round(buy_sh, 6),
                price=round(px, 4),
                total_amount=round(actual_eur, 2),
                fee=0.0,
            ))

        # Session snapshot marked at ref_px
        holdings_snap: Dict[str, Dict[str, float]] = {}
        invested_val = 0.0
        for tkr, sh in shares_map.items():
            p_now = ref_px.get(tkr, avg_cost_map.get(tkr, 0.0))
            mv = sh * p_now
            invested_val += mv
            holdings_snap[tkr] = {
                "shares": round(sh, 6),
                "avg_entry_price": round(avg_cost_map.get(tkr, p_now), 4),
                "current_price": round(p_now, 4),
                "market_value": round(mv, 2),
                "unrealized_pnl": round((p_now - avg_cost_map.get(tkr, p_now)) * sh, 2),
                "weight_pct": 0.0,
            }

        snap_nav = cash + invested_val
        for h in holdings_snap.values():
            h["weight_pct"] = round((h["market_value"] / max(1.0, snap_nav)) * 100.0, 2)

        period_pnl = snap_nav - prev_nav
        period_ret = ((snap_nav / max(1.0, prev_nav)) - 1.0) * 100.0
        cum_ret = ((snap_nav / initial_capital) - 1.0) * 100.0
        snapshots.append(LedgerSnapshot(
            trade_date=t_date,
            cash=round(cash, 2),
            invested_value=round(invested_val, 2),
            total_nav=round(snap_nav, 2),
            period_pnl=round(period_pnl, 2),
            period_return_pct=round(period_ret, 2),
            cumulative_return_pct=round(cum_ret, 2),
            var_95_pct=0.0,
            cvar_95_pct=0.0,
            holdings=holdings_snap,
        ))
        prev_nav = snap_nav

    # Final Mark-to-Market Valuation at latest available close (or explicit valuation_date)
    val_dt_str = valuation_date or (str(prices_df.index[-1].date()) if not prices_df.empty else "")
    latest_px = _resolve_as_of_prices(prices_df, val_dt_str) if val_dt_str else {}

    final_positions: Dict[str, Position] = {}
    invested_final = 0.0
    unrealized_total = 0.0
    for tkr, sh in sorted(shares_map.items()):
        p_now = latest_px.get(tkr, avg_cost_map.get(tkr, 0.0))
        mv = sh * p_now
        avg_c = avg_cost_map.get(tkr, p_now)
        upnl = (p_now - avg_c) * sh
        invested_final += mv
        unrealized_total += upnl
        final_positions[tkr] = Position(
            ticker=tkr,
            shares=round(sh, 6),
            avg_entry_price=round(avg_c, 4),
            current_price=round(p_now, 4),
            market_value=round(mv, 2),
            unrealized_pnl=round(upnl, 2),
            weight_pct=0.0,
        )

    total_nav_final = cash + invested_final
    for pos in final_positions.values():
        pos.weight_pct = round((pos.market_value / max(1.0, total_nav_final)) * 100.0, 2)

    # Daily Mark-to-Market NAV Series from first trade date through valuation_date
    daily_nav_series: List[Dict[str, Any]] = []
    if entries and not prices_df.empty:
        first_dt = str(entries[0]["trading_date"])[:10]
        # Replay day-by-day holdings for accurate MTM curve
        by_dt_orders = {str(e["trading_date"])[:10]: e for e in entries}
        sim_dates = [d for d in prices_df.index if str(d.date()) >= first_dt and (not val_dt_str or str(d.date()) <= val_dt_str)]
        # Build quick map of holdings after each session
        # Reuse exact trade_records sorted by trade_date
        cur_cash_d = float(initial_capital)
        cur_sh_d: Dict[str, float] = {}
        tr_by_date: Dict[str, List[TradeRecord]] = {}
        for tr in trade_records:
            tr_by_date.setdefault(tr.trade_date, []).append(tr)

        for dt_ts in sim_dates:
            d_str = str(dt_ts.date())
            for tr in tr_by_date.get(d_str, []):
                if tr.action == "SELL":
                    cur_sh_d[tr.ticker] = max(0.0, cur_sh_d.get(tr.ticker, 0.0) - tr.shares)
                    if cur_sh_d[tr.ticker] <= 1e-6:
                        cur_sh_d.pop(tr.ticker, None)
                    cur_cash_d += tr.total_amount
                else:
                    cur_sh_d[tr.ticker] = cur_sh_d.get(tr.ticker, 0.0) + tr.shares
                    cur_cash_d = max(0.0, cur_cash_d - tr.total_amount)
            row_px = prices_df.loc[dt_ts]
            inv_d = sum(sh * float(row_px[t]) for t, sh in cur_sh_d.items() if t in row_px and pd.notna(row_px[t]))
            nav_d = cur_cash_d + inv_d
            daily_nav_series.append({
                "date": d_str,
                "cash_eur": round(cur_cash_d, 2),
                "invested_eur": round(inv_d, 2),
                "nav_eur": round(nav_d, 2),
                "cumulative_return_pct": round(((nav_d / initial_capital) - 1.0) * 100.0, 2),
            })

    return {
        "valuation_date": val_dt_str,
        "initial_capital_eur": round(initial_capital, 2),
        "cash_eur": round(cash, 2),
        "invested_eur": round(invested_final, 2),
        "total_nav_eur": round(total_nav_final, 2),
        "realized_pnl_eur": round(realized_pnl, 2),
        "unrealized_pnl_eur": round(unrealized_total, 2),
        "total_pnl_eur": round(total_nav_final - initial_capital, 2),
        "cumulative_return_pct": round(((total_nav_final / initial_capital) - 1.0) * 100.0, 2),
        "cash_weight_pct": round((cash / max(1.0, total_nav_final)) * 100.0, 2),
        "positions": [asdict(p) for p in final_positions.values()],
        "positions_obj": final_positions,
        "trade_records": trade_records,
        "snapshots": snapshots,
        "daily_nav_series": daily_nav_series,
    }


def recalculate_portfolio_from_journal(
    journal_path: Path = DEFAULT_JOURNAL_JSONL,
    prices_df: Optional[pd.DataFrame] = None,
    initial_capital: float = 10000.0,
    valuation_date: Optional[str] = None,
    sync_ledger: bool = True,
    ledger: Optional[PortfolioLedger] = None,
    active_session_only: bool = True,
) -> Dict[str, Any]:
    """
    Replays all actually executed (`executed_orders`) HITL trades from the active session
    (or all sessions if `active_session_only=False`), recalculates exact Portfolio NAV & Positions
    at `valuation_date` (or latest market close), computes HITL Value-Add vs. unmodified AI proposals,
    and optionally syncs `PortfolioLedger`.
    """
    df = _load_prices(prices_df)
    active_sid = get_active_session_id(journal_path)
    entries = load_journal_entries(
        journal_path, deduplicate_by_date=True, active_session_only=active_session_only
    )
    all_entries = load_journal_entries(
        journal_path, deduplicate_by_date=True, active_session_only=False
    )
    archived_sessions = sorted({
        str(e.get("portfolio_session_id", "session-001"))
        for e in all_entries
        if str(e.get("portfolio_session_id", "session-001")) != active_sid
    })

    actual_res = _simulate_order_stream(
        entries, "executed_orders", df, initial_capital=initial_capital, valuation_date=valuation_date
    )
    ai_shadow_res = _simulate_order_stream(
        entries, "proposed_orders", df, initial_capital=initial_capital, valuation_date=valuation_date
    )

    if sync_ledger:
        target_ledger = ledger or PortfolioLedger(initial_capital=initial_capital)
        target_ledger.cash = actual_res["cash_eur"]
        target_ledger.positions = actual_res["positions_obj"]
        target_ledger.trade_history = actual_res["trade_records"]
        target_ledger.snapshots = actual_res["snapshots"]
        target_ledger._save_trade_history()
        if hasattr(target_ledger, "_save_to_parquet"):
            try:
                target_ledger._save_to_parquet()
            except Exception:
                pass
        elif target_ledger.snapshots:
            # Persist parquet directly if helper name differs
            rows = []
            for s in target_ledger.snapshots:
                rows.append({
                    "trade_date": s.trade_date,
                    "cash": s.cash,
                    "invested_value": s.invested_value,
                    "total_nav": s.total_nav,
                    "period_pnl": s.period_pnl,
                    "period_return_pct": s.period_return_pct,
                    "cumulative_return_pct": s.cumulative_return_pct,
                    "var_95_pct": s.var_95_pct,
                    "cvar_95_pct": s.cvar_95_pct,
                    "holdings_json": json.dumps(s.holdings),
                })
            Path(target_ledger.ledger_path).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(target_ledger.ledger_path, index=False)

    hitl_val_add_eur = round(actual_res["total_nav_eur"] - ai_shadow_res["total_nav_eur"], 2)
    hitl_val_add_pct = round(actual_res["cumulative_return_pct"] - ai_shadow_res["cumulative_return_pct"], 2)

    return {
        "active_session_id": active_sid,
        "archived_sessions_count": len(archived_sessions),
        "archived_session_ids": archived_sessions,
        "sessions_logged": len(entries),
        "actual_portfolio": {k: v for k, v in actual_res.items() if k not in ("positions_obj", "trade_records", "snapshots")},
        "ai_proposed_shadow_portfolio": {
            "total_nav_eur": ai_shadow_res["total_nav_eur"],
            "cumulative_return_pct": ai_shadow_res["cumulative_return_pct"],
            "cash_eur": ai_shadow_res["cash_eur"],
        },
        "hitl_value_add_eur": hitl_val_add_eur,
        "hitl_value_add_pct": hitl_val_add_pct,
        "entries": entries,
    }


def export_journal_csv(
    journal_path: Path = DEFAULT_JOURNAL_JSONL,
    csv_path: Path = DEFAULT_JOURNAL_CSV,
) -> Path:
    """Exports ALL HITL journal sessions (archived + active) to a flat CSV with Portfolio_Session_ID."""
    entries = load_journal_entries(journal_path, deduplicate_by_date=True, active_session_only=False)
    return _write_entries_csv(entries, Path(csv_path))


def record_hitl_session(
    trading_date: str,
    as_of_date: str,
    proposed_orders: List[Dict[str, Any]],
    executed_orders: List[Dict[str, Any]],
    human_notes: str = "",
    risk_profile: str = "MODERATE",
    mode: str = "ADVISE",
    prices_df: Optional[pd.DataFrame] = None,
    initial_capital: float = 10000.0,
    journal_path: Path = DEFAULT_JOURNAL_JSONL,
    csv_path: Path = DEFAULT_JOURNAL_CSV,
    sync_ledger: bool = True,
    ledger: Optional[PortfolioLedger] = None,
) -> Dict[str, Any]:
    """
    Logs a complete HITL trading session (AI Proposed vs. Human-Adjusted Executed orders)
    strictly into the currently active portfolio session, recalculates portfolio NAV & positions
    from actually executed ETFs in this session, and updates CSV + Ledger.
    """
    if len(executed_orders) > 5:
        raise ValueError(f"QDC Rule Violation: At most 5 executed orders allowed per session, got {len(executed_orders)}.")

    df = _load_prices(prices_df)
    ref_px = _resolve_as_of_prices(df, as_of_date)

    j_path = Path(journal_path)
    active_sid = get_active_session_id(j_path)

    # Pre-trade NAV estimate strictly from prior trades within the ACTIVE session
    prior_entries = [
        e for e in load_journal_entries(j_path, deduplicate_by_date=True, active_session_only=True)
        if str(e.get("trading_date", ""))[:10] < trading_date[:10]
    ]
    prior_state = _simulate_order_stream(prior_entries, "executed_orders", df, initial_capital=initial_capital, valuation_date=as_of_date)
    pre_nav = prior_state["total_nav_eur"]

    norm_proposed = [normalize_order_dict(o, ref_px, nav_eur=pre_nav) for o in proposed_orders[:5]]
    norm_executed = [normalize_order_dict(o, ref_px, nav_eur=pre_nav) for o in executed_orders[:5]]

    decision, diff_summary = compute_order_diff(norm_proposed, norm_executed)

    entry = {
        "portfolio_session_id": active_sid,
        "session_id": f"hitl-{active_sid}-{trading_date[:10]}-{datetime.now(timezone.utc).strftime('%H%M%S')}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "trading_date": trading_date[:10],
        "as_of_date": as_of_date[:10],
        "risk_profile": risk_profile.upper(),
        "mode": mode.upper(),
        "human_decision": decision,
        "human_notes": human_notes.strip(),
        "proposed_orders": norm_proposed,
        "executed_orders": norm_executed,
        "order_diff": diff_summary,
        "pre_trade_nav_eur": pre_nav,
    }

    j_path.parent.mkdir(parents=True, exist_ok=True)
    with open(j_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # Recalculate active-session portfolio strictly from actually executed orders up to latest close
    reval = recalculate_portfolio_from_journal(
        journal_path=j_path,
        prices_df=df,
        initial_capital=initial_capital,
        sync_ledger=sync_ledger,
        ledger=ledger,
        active_session_only=True,
    )

    # Compute session-date post-trade snapshot within the active session
    post_at_as_of = _simulate_order_stream(
        [
            e for e in load_journal_entries(j_path, deduplicate_by_date=True, active_session_only=True)
            if str(e.get("trading_date", ""))[:10] <= trading_date[:10]
        ],
        "executed_orders",
        df,
        initial_capital=initial_capital,
        valuation_date=as_of_date[:10],
    )
    entry["post_trade_valuation"] = {
        "as_of_date": as_of_date[:10],
        "total_nav_eur": post_at_as_of["total_nav_eur"],
        "cash_eur": post_at_as_of["cash_eur"],
        "invested_eur": post_at_as_of["invested_eur"],
        "cumulative_return_pct": post_at_as_of["cumulative_return_pct"],
        "positions": post_at_as_of["positions"],
    }

    # Append updated record with post_trade_valuation so deduplicated reads & CSV have exact post-trade NAV
    with open(j_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    saved_csv = export_journal_csv(journal_path=j_path, csv_path=csv_path)

    return {
        "portfolio_session_id": active_sid,
        "entry": entry,
        "recalculated_portfolio": reval["actual_portfolio"],
        "ai_proposed_shadow_portfolio": reval["ai_proposed_shadow_portfolio"],
        "hitl_value_add_eur": reval["hitl_value_add_eur"],
        "hitl_value_add_pct": reval["hitl_value_add_pct"],
        "journal_jsonl_path": str(j_path),
        "journal_csv_path": str(saved_csv),
    }
