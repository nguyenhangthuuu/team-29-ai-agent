# src/orchestration/graph.py
import os
import json
from pathlib import Path
import pandas as pd
from typing import Dict, Any, List
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRICES_PARQUET_PATH = str(PROJECT_ROOT / "data" / "etf_prices_eur.parquet")
MAX_RISK_CRITIQUE_ITERS = 3

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.orchestration.state import AgentState, PortfolioProposal, OrderItem
from src.orchestration.logger import log_event
from src.agents.technical import evaluate_all_etfs, retrain_if_new_data
from src.agents.risk import RiskManager
from src.agents.macro import evaluate_macro_agent, MacroBriefing
from src.agents.portfolio import PortfolioManagerAgent
from src.agents.human_loop import HumanInTheLoopAgent
from src.pipeline.portfolio_ledger import PortfolioLedger, Position
from src.pipeline.etf_universe import ETF_UNIVERSE

load_dotenv()
risk_engine = RiskManager()
ledger = PortfolioLedger()
portfolio_engine = PortfolioManagerAgent(risk_manager=risk_engine)
hitl_engine = HumanInTheLoopAgent(risk_manager=risk_engine, ledger=ledger)

# ==========================================
# 1. NODE IMPLEMENTATIONS (IN EXACT ORDER)
# ==========================================

def data_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 1: Loads EUR closing prices for all 50 ETFs strictly up to `as_of_date` (Day T-1 Close)
    and updates Mark-to-Market NAV with zero lookahead.
    """
    price_file = PRICES_PARQUET_PATH
    requested_trade_date = state.get("trading_date")
    requested_as_of = state.get("as_of_date") or state.get("reference_date")

    if os.path.exists(price_file):
        df = pd.read_parquet(price_file)
        date_slice = df.loc[:requested_as_of] if requested_as_of else df
        if date_slice.empty:
            date_slice = df
        latest_prices = {
            col: float(date_slice[col].dropna().iloc[-1])
            for col in date_slice.columns
            if not date_slice[col].dropna().empty
        }
        resolved_as_of = str(date_slice.index[-1].date())
        trade_date = requested_trade_date or resolved_as_of
    else:
        latest_prices = {etf.ticker: 100.0 for etf in ETF_UNIVERSE}
        resolved_as_of = requested_as_of or "2026-12-04"
        trade_date = requested_trade_date or resolved_as_of

    # Preserve caller-provided NAV (e.g. from active FastAPI ledger) when provided; otherwise MTM local ledger
    if state.get("portfolio_nav") is not None and float(state["portfolio_nav"]) > 0:
        current_nav = float(state["portfolio_nav"])
    else:
        current_nav = ledger.mark_to_market(latest_prices)
    active_capital = current_nav if current_nav > 0 else float(state.get("starting_capital_eur", 10000.0))

    log_event(
        event_type="DATA_INGESTION",
        node_name="data_node",
        payload={
            "trading_date": trade_date,
            "as_of_date": resolved_as_of,
            "etf_count": len(latest_prices),
            "nav": round(current_nav, 2),
        }
    )
    return {
        "trading_date": trade_date,
        "as_of_date": resolved_as_of,
        "reference_date": resolved_as_of,
        "prices": latest_prices,
        "portfolio_nav": current_nav,
        "starting_capital_eur": active_capital,
        "execution_status": "DATA_LOADED"
    }

def technical_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 2: Slices prices strictly <= `as_of_date` (zero lookahead), optionally auto-retrains
    walk-forward Random Forest model, and computes technical + ML signals across all 50 ETFs.
    """
    price_file = PRICES_PARQUET_PATH
    df = pd.read_parquet(price_file)
    as_of_date = state.get("as_of_date") or state.get("reference_date")
    date_slice = df.loc[:as_of_date] if as_of_date else df
    if date_slice.empty:
        date_slice = df

    # 1. Self-updating ML: Auto-retrain if fresh prices detected (can be skipped on rapid web calls)
    ml_msg = "Skipped (managed via /api/data/refresh)"
    if not state.get("skip_retrain", False):
        retrained, ml_msg, _ = retrain_if_new_data(date_slice, force=False)
        if retrained:
            log_event(
                event_type="MODEL_RETRAINED",
                node_name="technical_node",
                payload={"message": ml_msg, "as_of_date": as_of_date}
            )

    # 2. Compute signals across 50 ETFs strictly on data <= as_of_date
    signals = evaluate_all_etfs(date_slice)
    signal_dict = {ticker: sig.model_dump() for ticker, sig in signals.items()}

    log_event(
        event_type="TECHNICAL_ANALYSIS",
        node_name="technical_node",
        payload={"as_of_date": as_of_date, "ranked_count": len(signal_dict), "ml_status": ml_msg}
    )
    return {
        "tech_signals": signal_dict,
        "execution_status": "TECHNICAL_COMPLETED"
    }

def macro_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 3: Evaluates macro regime using Fed & ECB Communication, Live Headline Stream (Sources A, B, C),
    and point-in-time market indicators (VIX, 10Y Yields, Oil, DXY, EUR/USD).
    Stores the full serialized `MacroBriefing` in state so downstream nodes never re-invoke macro evaluation.
    """
    trade_date = state.get("trading_date", "2026-12-07")
    ref_date = state.get("as_of_date") or state.get("reference_date")
    briefing_obj = evaluate_macro_agent(trading_date=trade_date, reference_date=ref_date)

    log_event(
        event_type="MACRO_ANALYSIS",
        node_name="macro_node",
        payload={
            "trading_date": trade_date,
            "as_of_date": ref_date,
            "regime": briefing_obj.macro_regime,
            "sentiment_score": briefing_obj.market_sentiment_score,
            "fed_hd_score": briefing_obj.fed_hawkish_dovish_score,
            "fed_uncertainty": briefing_obj.fed_uncertainty_score,
            "ecb_hd_score": briefing_obj.ecb_hawkish_dovish_score,
            "ecb_uncertainty": briefing_obj.ecb_uncertainty_score,
            "transatlantic_policy_spread": briefing_obj.transatlantic_policy_spread,
            "headline_sentiment": briefing_obj.headline_stream.headline_sentiment_score,
            "headline_regime": briefing_obj.headline_stream.news_regime,
            "news_latency_minutes": briefing_obj.headline_stream.news_latency_minutes,
            "latest_scraped_timestamp": briefing_obj.headline_stream.latest_scraped_timestamp,
            "timeframe_window": briefing_obj.headline_stream.timeframe_window_used,
            "theme_tilts": briefing_obj.theme_macro_tilts,
            "tail_risks": briefing_obj.tail_risk_alerts
        }
    )
    # Optional Trigger: Export all collected headlines as-is to CSV if enabled (default: False)
    export_trigger = state.get("export_headlines_csv", False)
    if export_trigger:
        try:
            from src.pipeline.headline_audit import export_headlines_csv
            csv_path = str(export_trigger) if isinstance(export_trigger, str) else str(PROJECT_ROOT / "data" / "headlines_collected.csv")
            saved_csv = export_headlines_csv(output_path=csv_path)
            log_event(
                event_type="HEADLINES_EXPORTED",
                node_name="macro_node",
                payload={"csv_path": saved_csv}
            )
        except Exception as e:
            print(f"Notice during headline CSV export: {e}")

    return {
        "macro_briefing": briefing_obj.executive_summary,
        "macro_briefing_obj": briefing_obj.model_dump(),
        "agent_limit_notification": briefing_obj.agent_limit_notification,
        "execution_status": "MACRO_COMPLETED"
    }

def risk_node(state: AgentState) -> Dict[str, Any]:
    """Node 4: Configures risk guardrails based on state risk_profile."""
    risk_profile = state.get("risk_profile", "MODERATE").upper()
    risk_engine.set_risk_profile(risk_profile)
    constraints = {
        "risk_profile": risk_profile,
        "max_single_weight": risk_engine.max_single_weight,
        "max_leveraged_total": risk_engine.max_leveraged_total,
        "max_single_leveraged": risk_engine.max_single_leveraged,
        "min_cash_buffer": risk_engine.min_cash_buffer,
        "max_theme_weight": risk_engine.max_theme_weight,
        "max_daily_orders": 5  # Official QDC Rule
    }

    log_event(
        event_type="RISK_CONSTRAINTS_ESTABLISHED",
        node_name="risk_node",
        payload=constraints
    )
    return {
        "risk_constraints": constraints,
        "execution_status": "RISK_CONSTRAINTS_SET"
    }

def portfolio_manager_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 5: Constructs high-conviction net rebalancing orders + CIO memo with profile & argument adaptation.
    Reuses the structured `MacroBriefing` produced by `macro_node` (no redundant macro calls).
    """
    tech_signals = state["tech_signals"]
    capital = float(state.get("starting_capital_eur", 10000.0))
    trade_date = state.get("trading_date", "2026-12-07")
    as_of_date = state.get("as_of_date") or state.get("reference_date") or trade_date
    risk_profile = state.get("risk_profile", "MODERATE")
    user_args = state.get("user_arguments", None)
    critique_fb = state.get("risk_critique_feedback")
    effective_args = f"{user_args}; {critique_fb}" if (user_args and critique_fb) else (critique_fb or user_args)

    # Reuse MacroBriefing produced by macro_node (eliminate duplicate evaluate_macro_agent call)
    raw_macro = state.get("macro_briefing_obj")
    if isinstance(raw_macro, dict) and raw_macro:
        macro_briefing_obj = MacroBriefing(**raw_macro)
    else:
        macro_briefing_obj = evaluate_macro_agent(trading_date=trade_date, reference_date=as_of_date)

    # Reconstruct live holdings from caller state (if passed by FastAPI) or fallback to graph ledger
    raw_holdings = state.get("current_holdings")
    if raw_holdings is not None:
        active_holdings: Dict[str, Position] = {}
        for tkr, val in raw_holdings.items():
            if isinstance(val, Position):
                active_holdings[tkr] = val
            elif isinstance(val, dict):
                active_holdings[tkr] = Position(**val)
    else:
        active_holdings = ledger.positions

    # Ensure RiskManager is aligned with requested risk_profile
    risk_engine.set_risk_profile(risk_profile)
    proposal, risk_eval = portfolio_engine.construct_portfolio(
        trading_date=trade_date,
        tech_signals=tech_signals,
        macro_briefing=macro_briefing_obj,
        starting_capital_eur=capital,
        risk_profile=risk_profile,
        user_arguments=effective_args,
        current_holdings=active_holdings,
        as_of_date=as_of_date
    )

    orders_dict = [o.model_dump() for o in proposal.orders]

    log_event(
        event_type="PORTFOLIO_CONSTRUCTION",
        node_name="portfolio_manager_node",
        payload={
            "trading_date": trade_date,
            "as_of_date": as_of_date,
            "orders": orders_dict,
            "is_risk_approved": risk_eval.is_approved,
            "risk_profile": risk_profile,
            "var_95_daily_pct": risk_eval.var_95_daily_pct,
            "warnings": risk_eval.warnings,
            "memo": proposal.executive_memo
        }
    )
    return {
        "proposed_orders": orders_dict,
        "proposal_obj": proposal.model_dump(),
        "portfolio_memo": proposal.executive_memo,
        "risk_evaluation": risk_eval.model_dump(),
        "execution_status": "PORTFOLIO_PROPOSED"
    }

def risk_audit_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 5b (Adversarial Risk Critic): Independently audits Portfolio Manager's proposed orders
    and post-trade risk evaluation. If hard violations exist and critique_iteration < 3, emits
    actionable `risk_critique_feedback` and routes back to `portfolio_manager_node` for revision.
    """
    risk_eval = state.get("risk_evaluation") or {}
    is_approved = bool(risk_eval.get("is_approved", True))
    violations = list(risk_eval.get("violations") or [])
    cur_iter = int(state.get("critique_iteration") or 0)

    feedback: str | None = None
    next_iter = cur_iter
    status = "RISK_AUDIT_PASSED"

    if not is_approved and cur_iter < MAX_RISK_CRITIQUE_ITERS:
        next_iter = cur_iter + 1
        status = f"RISK_CRITIQUE_REVISION_{next_iter}"
        v_text = " ".join(violations).lower()
        hints: List[str] = []
        if "leveraged" in v_text:
            hints.append("avoid leveraged")
        if "cash" in v_text or "over-allocation" in v_text:
            hints.append("increase conservative cash buffer")
        feedback = "; ".join(hints) if hints else f"Address risk violations: {'; '.join(violations[:2])}"

    log_event(
        event_type="RISK_CRITIQUE_AUDIT",
        node_name="risk_audit_node",
        payload={
            "iteration": next_iter,
            "is_approved": is_approved,
            "violation_count": len(violations),
            "violations": violations[:4],
            "critique_feedback": feedback,
            "decision": "REVISE" if (not is_approved and cur_iter < MAX_RISK_CRITIQUE_ITERS) else "PROCEED",
        },
    )
    return {
        "critique_iteration": next_iter,
        "risk_critique_feedback": feedback,
        "execution_status": status,
    }


def _route_after_risk_audit(state: AgentState) -> str:
    """Conditional edge router enforcing bounded Adversarial Critique Loop (max_iter=3)."""
    risk_eval = state.get("risk_evaluation") or {}
    is_approved = bool(risk_eval.get("is_approved", True))
    cur_iter = int(state.get("critique_iteration") or 0)
    if (not is_approved) and (cur_iter < MAX_RISK_CRITIQUE_ITERS) and state.get("risk_critique_feedback"):
        return "revise_portfolio"
    return "proceed"


def human_approval_node(state: AgentState) -> Dict[str, Any]:
    """Node 6: Interactive Review / Mandate Execution & Portfolio Ledger Accounting."""
    decision_obj = hitl_engine.review_and_decide(state)
    
    # Retrieve latest ledger summary
    summary = ledger.get_summary_report()

    return {
        "human_approved": decision_obj.human_approved,
        "human_decision": decision_obj.decision,
        "human_notes": decision_obj.notes,
        "final_orders": decision_obj.final_orders,
        "risk_evaluation": decision_obj.risk_evaluation,
        "portfolio_nav": summary["current_nav"],
        "period_pnl": summary["total_cumulative_pnl"],
        "ledger_summary": summary,
        "execution_status": "COMPLETED"
    }

# ==========================================
# 2. ASSEMBLE LANGGRAPH PIPELINE (WITH ADVERSARIAL RISK CRITIQUE LOOP)
# ==========================================

def build_advisory_graph():
    """
    Builds the LangGraph advisory pipeline used by the Web Cockpit (`/api/rebalance`):
      Data -> Technical -> Macro -> Risk Guardrails -> Portfolio Manager <-> Risk Critic Audit (max 3 iters) -> END.
    Stops before execution so Human-in-the-Loop can inspect, challenge, export Belfius tickets,
    or explicitly execute via `/api/execute`.
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("data_node", data_node)
    workflow.add_node("technical_node", technical_node)
    workflow.add_node("macro_node", macro_node)
    workflow.add_node("risk_node", risk_node)
    workflow.add_node("portfolio_manager_node", portfolio_manager_node)
    workflow.add_node("risk_audit_node", risk_audit_node)

    workflow.set_entry_point("data_node")
    workflow.add_edge("data_node", "technical_node")
    workflow.add_edge("technical_node", "macro_node")
    workflow.add_edge("macro_node", "risk_node")
    workflow.add_edge("risk_node", "portfolio_manager_node")
    workflow.add_edge("portfolio_manager_node", "risk_audit_node")
    workflow.add_conditional_edges(
        "risk_audit_node",
        _route_after_risk_audit,
        {
            "revise_portfolio": "portfolio_manager_node",
            "proceed": END,
        },
    )

    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


def build_qdc_graph():
    """Builds the full QDC pipeline with bounded Adversarial Risk Critique Loop and Human-in-the-Loop."""
    workflow = StateGraph(AgentState)

    workflow.add_node("data_node", data_node)
    workflow.add_node("technical_node", technical_node)
    workflow.add_node("macro_node", macro_node)
    workflow.add_node("risk_node", risk_node)
    workflow.add_node("portfolio_manager_node", portfolio_manager_node)
    workflow.add_node("risk_audit_node", risk_audit_node)
    workflow.add_node("human_approval_node", human_approval_node)

    # Data -> Technical -> Macro -> Risk Guardrails -> Portfolio Manager <-> Risk Critic Audit -> Human Approval
    workflow.set_entry_point("data_node")
    workflow.add_edge("data_node", "technical_node")
    workflow.add_edge("technical_node", "macro_node")
    workflow.add_edge("macro_node", "risk_node")
    workflow.add_edge("risk_node", "portfolio_manager_node")
    workflow.add_edge("portfolio_manager_node", "risk_audit_node")
    workflow.add_conditional_edges(
        "risk_audit_node",
        _route_after_risk_audit,
        {
            "revise_portfolio": "portfolio_manager_node",
            "proceed": "human_approval_node",
        },
    )
    workflow.add_edge("human_approval_node", END)

    checkpointer = MemorySaver()
    app = workflow.compile(checkpointer=checkpointer)
    return app

if __name__ == "__main__":
    app = build_qdc_graph()
    initial_state = {
        "trading_date": "2026-11-13",
        "starting_capital_eur": 10000.0,
        "risk_profile": "MODERATE",
        "service_model": "MANDATE",
        "user_arguments": None,
        "prices": {},
        "tech_signals": {},
        "macro_briefing": "",
        "risk_constraints": {},
        "proposed_orders": [],
        "portfolio_memo": "",
        "risk_evaluation": {},
        "human_approved": False,
        "human_decision": "",
        "human_notes": "",
        "final_orders": [],
        "portfolio_nav": None,
        "period_pnl": None,
        "ledger_summary": None,
        "execution_status": "INIT"
    }
    
    # Run graph with session config
    config = {"configurable": {"thread_id": "qdc-trading-session-1"}}
    final_output = app.invoke(initial_state, config=config)
    print("\nPipeline execution completed with status:", final_output["execution_status"])
