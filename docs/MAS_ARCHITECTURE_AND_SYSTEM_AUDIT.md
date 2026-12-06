# MULTI-AGENT SYSTEM (MAS) ARCHITECTURE & VERIFICATION AUDIT
# KIẾN TRÚC HỆ THỐNG ĐA TÁC TỬ (MAS) & BÁO CÁO KIỂM TOÁN HỆ THỐNG

> **Project / Dự án:** Belfius ReBel × QuantumBlack (AI by McKinsey) — QTEM Data Challenge (QDC) Fall 2026  
> **Team / Đội thi:** Team 29 — *No Fog Finance* | **Scope:** Track A (Quantitative Multi-Agent ETF Trading & Advisory System)  
> **Version / Phiên bản:** Production v2.6 (Pre-Live Verified) | **Updated / Cập nhật:** 2026-12-06 *(Ready for Live Session #1: Mon 2026-12-07)*  
> **Language Order:** [Part I — English Version](#part-i--english-version) | [Part II — Phiên Bản Tiếng Việt](#part-ii--phiên-bản-tiếng-việt)

---

# PART I — ENGLISH VERSION

## Table of Contents (English)
1. [Executive System Overview & Orchestration Topology](#1-executive-system-overview--orchestration-topology)
2. [Module Inventory & Data Contracts](#2-module-inventory--data-contracts)
3. [Detailed Mechanics of Each Agent](#3-detailed-mechanics-of-each-agent)
   - [3.1. Data Pipeline & Causal Time Anchor](#31-data-pipeline--causal-time-anchor)
   - [3.2. Technical Analysis Agent (Random Forest Alpha)](#32-technical-analysis-agent-random-forest-alpha)
   - [3.3. Quantitative Macro Indicator Agent (100% Hard Data, Smooth Sigmoid)](#33-quantitative-macro-indicator-agent-100-hard-data-smooth-sigmoid)
   - [3.4. Qualitative Policy & News Event Agent (HITL Only — 0% Optimizer Weight)](#34-qualitative-policy--news-event-agent-hitl-only--0-optimizer-weight)
   - [3.5. Portfolio Manager Agent (60/40 Smooth Tilts, Inverse-Vol Sizing & Correlation Guard)](#35-portfolio-manager-agent-6040-smooth-tilts-inverse-vol-sizing--correlation-guard)
   - [3.6. Risk Manager Agent (MiFID II Profiles & Method A Hard VaR Guardrail)](#36-risk-manager-agent-mifid-ii-profiles--method-a-hard-var-guardrail)
   - [3.7. LangGraph Adversarial Risk Critique Loop & LLM Router](#37-langgraph-adversarial-risk-critique-loop--llm-router)
   - [3.8. Advisory Copilot, HITL Governance & Portfolio Ledger](#38-advisory-copilot-hitl-governance--portfolio-ledger)
4. [Audit Resolution Ledger (Technical & Financial Logic Fixes)](#4-audit-resolution-ledger-technical--financial-logic-fixes)
5. [Empirical Validation & QDC November 2026 Backtest Results](#5-empirical-validation--qdc-november-2026-backtest-results)

---

## 1. Executive System Overview & Orchestration Topology

Team 29's **No Fog Finance** MAS follows an institutional **Decoupled Quantitative + Qualitative HITL Architecture** orchestrated via **LangGraph** (`src/orchestration/graph.py`) with deterministic audit logging (`logs/qdc_audit_trail.jsonl`) and a FastAPI/Web Cockpit layer (`src/api/server.py`, `app.py`).

Key architectural design principles:
1. **Strict Separation of Quantitative Optimization vs. Qualitative HITL:** Unstructured central bank PDFs and news headlines are isolated inside `news_event.py` (`optimizer_weight = 0.0`) exclusively for Human-in-the-Loop (HITL) decision support. The portfolio optimizer ingests **only 100% structured, point-in-time hard data** (`60% Technical RF + 40% Quantitative Macro Indicator`).
2. **Zero Look-Ahead Bias Across All Layers:** Every price series, rolling 60-day volatility/correlation matrix, Historical VaR/CVaR calculation, ECB/FRED/ALFRED vintage series, ECB MMSR OIS release (`+21d` lag), and Walk-Forward Random Forest model (`<= T-6` label cutoff) is strictly causal relative to decision close `T-1`.
3. **Closed-Loop Adversarial Risk Critique:** LangGraph enforces a bounded feedback cycle (`portfolio_manager_node <-> risk_audit_node`, `MAX_RISK_CRITIQUE_ITERS = 3`) so unapproved proposals receive structured violation feedback and self-correct before reaching the human decision-maker.
4. **Institutional Portfolio Construction (Method A + v2.6 Controls):** Combines **Falling-Knife Guard (`SMA50` + `63d ROC`)**, **Inverse-Volatility Conviction Sizing (Risk Parity)**, **Smooth Sigmoid VIX/HY OAS Stress Transitions**, **Method C Dynamic Soft-Penalty + P90 Correlation Guardrail (`clip(P90, 0.75, 0.85)`)**, **Institutional Passive Drift Tolerance Band (`+2%` / `>= €200`)**, **Anti-Whipsaw Swap Hurdle (`0.10`)**, and a **Hard 1-Day 95% Historical VaR Guardrail**.

```mermaid
flowchart TD
    D["1. Data & Simulation Pipeline<br/>50 EUR ETFs (etf_prices_eur.parquet)<br/>Strict Causal Cutoff: Day T-1 Close"]

    D --> T["2. Technical Analysis Agent<br/>Walk-Forward Random Forest (20 features)<br/>Zero-Lookahead &lt;= T-6 + Falling-Knife Guard"]
    D --> MI["3. Quantitative Macro Indicator Agent<br/>ECB EST/YC + FRED/ALFRED + MMSR OIS (+21d)<br/>Sigmoid Stress Prob (VIX/EMA3 + HY OAS)<br/>10 Asset-Class Smooth Tilts"]
    D --> NE["4. Qualitative Policy &amp; News Agent<br/>Local Fed/ECB Official PDF Archive<br/>4-Axis Redline Diff + Divergence Alerts<br/>optimizer_weight = 0.0 (HITL ONLY)"]

    T -->|"Technical Score [-1, +1]<br/>Weight: 60%"| PM["5. Portfolio Manager Agent<br/>60/40 Conviction + Method C Dynamic Corr Guard<br/>Inv-Vol Risk Parity + Passive Drift Band (+2%)<br/>Swap Hurdle = 0.10 + Max 5 Orders/Session"]
    MI -->|"10 Smooth Macro Tilts<br/>Weight: 40%"| PM

    PM -->|"Proposed Orders &amp; Weights"| RA["6. Risk Audit Node (RiskManager)<br/>MiFID II Caps + Passive Drift Tolerance<br/>Hard 1D 95% VaR Guardrail (Method A)<br/>Soft Vol / Dynamic P90 Corr / Ex-Div Advisories"]

    RA -->|"REJECTED (iter &lt; 3)<br/>risk_critique_feedback"| PM
    RA -->|"APPROVED (or max iters)"| HITL["7. Human-in-the-Loop &amp; Journal<br/>Dark Minimal 3-Step Cockpit + CLI<br/>Session-Archived Proposed vs. Executed NAV"]

    NE -->|"Official PDF Summaries &amp;<br/>Divergence / Binary Event Flags"| HITL
    T --> AC["Advisory Copilot<br/>Gemini 2.5 Flash Chain + Deterministic Fallback"]
    MI --> AC
    NE --> AC
    AC --> HITL
```

---

## 2. Module Inventory & Data Contracts

| Layer / Agent | Primary Source Files | Core Responsibility | Output Contract / Artifact |
| :--- | :--- | :--- | :--- |
| **Data & Universe** | `src/pipeline/etf_universe.py`<br>`src/pipeline/data_loader.py`<br>`src/pipeline/ex_dividend.py` | 50 EUR ETF metadata (ISIN, theme, leverage, ACC/DIST), Yahoo Finance FX-adjusted EUR price/return loader, QDC FAQ Q11 ex-dividend monitor. | `data/etf_prices_eur.parquet`<br>`data/etf_returns.parquet` |
| **Technical Agent** | `src/agents/technical.py` | 20 causal price/momentum/volatility/relative-strength features, pooled `RandomForestClassifier` predicting 5-day excess return over `WORLD`, Fast Reversal Guard + **Falling-Knife Guard** (`SMA50` & `63d ROC`). | `TechnicalSignal` (`composite_score` $\in [-1, 1]$, `rf_probability`) |
| **Quantitative Macro Agent** | `src/agents/macro_indicator.py` | 100% hard-data ECB SDMX (`EST`, `YC`, `MMSR` +21d), FRED/ALFRED point-in-time rates & credit, `yfinance` barometers, Sigmoid `stress_probability`, 10 asset-class tilts. | `MacroIndicatorBriefing` (`recommended_macro_weight = 0.40`, `stress_probability`, `theme_macro_tilts`) |
| **Qualitative News & Policy Agent** | `src/agents/news_event.py`<br>`src/agents/macro.py` (facade) | Downloads & archives latest official Fed & ECB PDFs locally (`data/central_bank_reports/`), verbatim official Summary/Overview offline fallback, 4-axis Redline Diff, Policy-Market Divergence & Binary Event flags. | `QualitativePolicyNewsBriefing` (`optimizer_weight = 0.0`, strictly HITL) |
| **Portfolio Manager** | `src/agents/portfolio.py` | 60/40 conviction blend (`resolve_macro_tilt` with inverse ETF sign-flip), **Method C Dynamic Soft-Penalty + P90 Correlation Guardrail**, Inverse-Volatility Risk Parity sizing, Case-A/B Net Transition Engine (`<= 5` orders, **Passive Drift Band `+2%` / `>= €200`**, Swap Hurdle `0.10`, `[VAR-THROTTLED BUY]`, `[VAR DE-RISK TRIM]`). | `PortfolioProposal` (explicit SELL-then-BUY orders $\le 5$, Executive Memo) |
| **Risk Manager** | `src/agents/risk.py` | MiFID II profiles (`CONSERVATIVE`, `MODERATE`, `AGGRESSIVE`), strict active BUY caps + **Passive Drift Tolerance Bands**, **Method A Hard `max_var_target` Guardrail**, dynamic `P90` correlation bounds, water-filling + proportional VaR de-risking, HITL `validate_user_override()`. | `RiskEvaluation` (`is_approved`, `violations`, `warnings`, `var_95_daily_pct`, `adjusted_weights`) |
| **LangGraph & LLM Router** | `src/orchestration/graph.py`<br>`src/orchestration/state.py`<br>`src/orchestration/logger.py`<br>`src/pipeline/llm_router.py` | Stateful graph with bounded `portfolio_manager_node <-> risk_audit_node` adversarial critique loop (`max 3 iters`), `PROJECT_ROOT`-anchored paths, Gemini 2.5/2.0 Flash failover chain (`gemini-2.5-flash` default). | `AgentState`, `logs/qdc_audit_trail.jsonl` |
| **HITL Trade Journal & Ledger** | `src/pipeline/trade_journal.py`<br>`src/pipeline/portfolio_ledger.py`<br>`scripts/log_hitl_trade.py` | Logs both AI Proposed and Human Executed orders, recalculates exact NAV & HITL Value-Add from actually traded ETFs, seals closed sessions into `logs/sessions/` on portfolio reset. | `logs/hitl_trade_journal.jsonl`, `reports/hitl_trade_journal.csv`, `logs/sessions/` |
| **Automated Validation** | `tests/test_mas_validation.py` | Layer-1 deterministic contract & regression test suite (`pytest` & standalone `python3` compatible). | **23/23 unit & integration tests passing** |

---

## 3. Detailed Mechanics of Each Agent

### 3.1. Data Pipeline & Causal Time Anchor
- **Universe:** 50 EUR-denominated ETFs (`src/pipeline/etf_universe.py`), including equity regions/sectors, thematic assets, fixed income (`US TREASURY 20Y`, `EUR GOVT BOND`, `HIGHY BOND`, `GLOBAL AGG BOND`), money market (`OVERNIGHT CASH` / `XEON.DE`), precious metals, digital assets, and leveraged/inverse products.
- **Path Independence:** All file references (`etf_prices_eur.parquet`, `etf_returns.parquet`, macro caches, audit logs) are anchored to `PROJECT_ROOT = Path(__file__).resolve().parents[2]`, making the MAS completely immune to Working Directory (CWD) changes.
- **Causal Cutoff:** On trading day $T$, every agent evaluates strictly on market data `<= T-1 Close` (`as_of_date`).

### 3.2. Technical Analysis Agent (Random Forest Alpha)
- **Feature Engineering (`src/agents/technical.py`):** 20 strictly causal features per ETF across 5 families: moving average distances (`dist_sma20`, `dist_sma50`, `ema20_sma50_ratio`), multi-horizon momentum & acceleration (`roc_5d/10d/21d/63d`, `mom_accel_5_21`), oscillators (`rsi_14`, `rsi_slope_3d`, `macd_hist_norm`), volatility & Bollinger bands (`realized_vol_20d/63d`, `boll_bandwidth`, `boll_pct_b`, `boll_pct_b_delta`), relative strength vs. `WORLD` (`rel_roc21_vs_world`, `rel_roc63_vs_world`), and metadata (`is_leveraged`, `theme_code`).
- **Target & Walk-Forward Discipline:** Binary outperformance vs. `WORLD` over the next 5 trading days:
  $$y_{i,t} = \mathbb{1}\left[\left(\frac{P_{i,t+5}}{P_{i,t}} - 1\right) - \left(\frac{P_{\text{WORLD},t+5}}{P_{\text{WORLD},t}} - 1\right) > 0\right]$$
  In backtesting, the Random Forest (`200` trees, `max_depth=6`, `min_samples_leaf=25`) is re-trained strictly on observations $t \le T-6$ so every 5-day forward label ends on or before $T-1$ (`Zero_Lookahead_OK = True`).
- **Score Mapping & Falling-Knife Guard:** $\text{composite\_score} = 2 \cdot P(y=1 \mid X_t) - 1 \in [-1, +1]$. The Fast Reversal Tactical Guard applies `-0.08` when `mom_accel_5_21 < -8%` and only grants the `+0.05` acceleration bonus in confirmed uptrends (`dist_sma50 > 0` and `roc_21d > 0`). When an ETF trades below `SMA50` with negative intermediate momentum (`roc_63d < -5%` or `roc_21d < -3% & roc_63d < 0`), the **Falling-Knife Guard** applies a smooth penalty $\min(0.28,\, 0.06 + 0.005|\text{dist\_sma50}| + 0.004|\min(0, \text{roc}_{63d})|)$, eliminating dead-cat bounce traps (`SILVER MINERS`, `PALLADIUM LVG`, `COPPER LVG`).

### 3.3. Quantitative Macro Indicator Agent (100% Hard Data, Smooth Sigmoid)
Source: `src/agents/macro_indicator.py`.
- **4 Structured Data Layers:**
  1. **ECB SDMX Daily Rates:** `EST` (€STR) and `YC` (Euro Area AAA 3M/2Y/10Y yields).
  2. **FRED / ALFRED Daily US Rates & Credit:** `DFF`, `DGS2`, `DGS10`, `T10YIE` (10Y breakeven inflation), `DFII10` (10Y TIPS real yield), `BAMLH0A0HYM2` (US HY OAS). Weekend rows (`dayofweek >= 5`) are stripped *before* `.ffill()` and `.shift(5)/(20)` to preserve exact business-day repricing velocities.
  3. **ECB MMSR Structural OIS:** 1M/12M/2Y/10Y spot OIS shifted forward by `+21` calendar days (~15 TARGET business days publication lag).
  4. **Market Barometers:** `VIX`, `Brent`, `DXY`, `EUR/USD`, `Gold` strictly sliced `<= as_of_date`.
- **Continuous $C^\infty$ Sigmoid Stress Probability (Replaces Binary `VIX > 22.0` Cliff):**
  $$\text{VIX}_{\text{eff}} = 0.60 \cdot \text{VIX}_t + 0.40 \cdot \text{EMA}_3(\text{VIX})_t, \qquad \sigma(x; x_0, s) = \frac{1}{1 + e^{-(x - x_0)/s}}$$
  $$p_{\text{VIX}} = \sigma(\text{VIX}_{\text{eff}}; 22.0, 3.0), \quad p_{\text{credit}} = 1 - \big(1 - \sigma(\text{HY\_OAS}; 4.50, 0.60)\big)\big(1 - \sigma(\Delta_{20d}\text{HY\_OAS}; 50, 20)\big)$$
  $$p_{\text{stress}} = 1 - (1 - p_{\text{VIX}})(1 - p_{\text{credit}}) \in [0, 1]$$
  All **10 granular asset-class tilts** (`Technology`, `European Equities`, `Emerging Markets`, `Energy & Commodities`, `Precious Metals`, `Govt Bonds (Long Duration)`, `High Yield Credit`, `Money Market (Cash)`, `Defensive Equities`, `Digital Assets`) smoothly interpolate between normal macro dynamics and stressed defensive targets via $(1 - p_{\text{stress}})\,\text{tilt}_{\text{normal}} + p_{\text{stress}}\,\text{tilt}_{\text{stress}}$ (plus smooth stagflation blending so long-duration bonds are penalized during oil/inflation shocks).
- **Hysteresis Regime Labeling:** `RISK_OFF` (triggering leverage lock) activates only when $p_{\text{stress}} \ge 0.65$, eliminating single-day flip-flops around `VIX = 22.0`.
- **Production Optimizer Weight:** Fixed at **`40%` Macro / `60%` Technical Smooth Tilts** (`recommended_macro_weight = 0.40`, `enable_regime_budgeting = False`), empirically validated as #1 in the 2024–2026 walk-forward sensitivity study (`+53.43%` return, `0.876` Sharpe, `-18.83%` Max DD, `0.904` Calmar).

### 3.4. Qualitative Policy & News Event Agent (HITL Only — 0% Optimizer Weight)
Source: `src/agents/news_event.py`.
- **Strict Isolation:** `optimizer_weight = 0.0` (hard-enforced in schema & tests). Never injects noisy headline sentiment into portfolio weights.
- **Official Central Bank PDF Archiving & Verbatim Offline Fallback:** Automatically downloads and stores official Fed (`monetary*.pdf`, `mprfullreport.pdf`) and ECB (`ecb.fsr*.pdf`, `eb*.pdf`) reports locally under `data/central_bank_reports/{fed,ecb}/`. When offline or without LLM access, extracts verbatim official *Executive Summary / Overview* sections from the archived PDFs rather than synthetic hardcoded boilerplate.
- **HITL Decision Support Outputs:** 4-Axis Redline Diff Tone Shift (current vs. prior official Fed/ECB statement), Policy-Market Divergence flags (hawkish/dovish central bank tone vs. market-implied 2Y/€STR path), and Binary Event Risk Alerts (FOMC/ECB meeting & CPI/NFP windows).

### 3.5. Portfolio Manager Agent (60/40 Smooth Tilts, Inverse-Vol Sizing & Correlation Guard)
Source: `src/agents/portfolio.py`.
1. **Conviction Synthesis (`60% Tech / 40% Macro`):**
   $$\text{Conviction}_i = 0.60 \cdot \text{TechScore}_i + 0.40 \cdot \text{resolve\_macro\_tilt}(i)$$
   `resolve_macro_tilt()` maps Fixed Income into 3 distinct buckets (`Govt Bonds`, `High Yield Credit`, `Money Market`) and automatically **negates** the underlying macro tilt for Inverse/Short ETFs (`STOXX SHORT`, `S&P 500 SHORT`).
2. **Method C Dynamic Correlation-Aware Selection (Soft Penalty + Dynamic P90 Ceiling):**
   - Computes cross-sectional trailing 60-day correlations strictly `<= as_of_date` across the full 50-ETF universe via `RiskManager.compute_dynamic_corr_bounds()`.
   - Replaces the static `0.75` binary cliff with greedy **Diversification-Adjusted Conviction**:
     $$\text{Score}_{\text{adj}}(i \mid S) = \text{Conviction}_i - \lambda(p_{\text{stress}}) \cdot \max\!\big(0,\; \rho_{\max}(i, S) - 0.50\big), \quad \lambda = 0.18 + 0.22 \cdot p_{\text{stress}}$$
     paired with an adaptive hard ceiling $\rho_{\text{hard}}(t) = \text{clip}(P_{90}(t),\, 0.75,\, 0.85)$ in both Case A and Case B to permanently block false-diversification twins.
   - Caps leveraged slots (`max_lev_slots`) and theme counts upfront so no Top-5 slot is wasted on an ETF that `RiskManager` would zero out.
3. **Inverse-Volatility Conviction Sizing (Risk Parity) + Cap-Aware Water-Filling:**
   $$\text{Score}_i = \frac{\max(0.05,\; \text{Conviction}_i + \text{shift})}{\max(0.08,\; \sigma_{60d,i})}, \qquad \text{Cap}_i = \min\!\left(c_{\max},\; \max\!\left(0.04,\; c_{\max} \cdot \min\!\left(1,\; \frac{1.50\,\sigma_{\text{target}}}{\sigma_{60d,i}}\right)\right)\right)$$
   Water-filling distributes deployable capital proportionally to $\text{Score}_i$ up to $\text{Cap}_i$, eliminating Day-1 dead cash leakage on moderate-volatility baskets while keeping standalone risk contributions balanced across high-volatility assets.
4. **Net Portfolio Transition Engine (Case B — Strict `<= 5` Orders/Session, Zero Silent Liquidation, Institutional Passive Drift Control Band):**
   - **Step B0 / B0b (Passive Drift Tolerance Band):** Active `BUY` orders remain strictly capped at `18%` single / `35%` theme (`MODERATE`). Untouched holdings that drift mildly from market gains (`+2.0%` single/theme band, `+1.0%` leveraged band, or trim `< MIN_RISK_TRIM_EUR = max(€200, 2% NAV)`) trigger a soft `Passive Drift Advisory` instead of uneconomic `€30–€90` micro-trims. Once a holding breaches the band (`> 20%` single or `> 37%` theme), it is trimmed cleanly back to target cap in one institutional order.
   - **Step B1:** Cash buffer restoration with `-1.5%` passive drift tolerance (strictly floored at `5.0%` statutory minimum) so minor cash drift (`9.5%`) does not emit micro-trims.
   - **Step B2–B4:** Excess cash deployment & alpha-positive rotation pairs requiring **`SWAP_CONVICTION_HURDLE = 0.10`** (up from `0.03`), strictly enforcing `SELL` orders before `BUY` orders and `Count(SELL) + Count(BUY) <= 5`.
   - **Step B5 (Post-Trade VaR Guardrail):** Automatically throttles/drops new `BUY` orders (`[VAR-THROTTLED BUY]`) or trims highest risk-contribution incumbents (`w_i · σ_60d,i`, `[VAR DE-RISK TRIM]`) if post-trade 1D 95% VaR exceeds `max_var_target`.

### 3.6. Risk Manager Agent (MiFID II Profiles & Method A Hard VaR Guardrail)
Source: `src/agents/risk.py`.

| Constraint Parameter | `CONSERVATIVE` | `MODERATE` (Default) | `AGGRESSIVE` | Enforcement Mode |
| :--- | :---: | :---: | :---: | :---: |
| Single Asset Cap (`max_single_weight`) | 12.0% | **18.0%** | 20.0% | Hard Violation |
| Thematic Cap (`max_theme_weight`) | 25.0% | **35.0%** | 35.0% | Hard Violation |
| Combined Leveraged Cap (`max_leveraged_total`) | 0.0% | **5.0%** | 15.0% | Hard Violation |
| Single Leveraged Cap (`max_single_leveraged`) | 0.0% | **5.0%** | 8.0% | Hard Violation |
| Minimum Cash Buffer (`min_cash_buffer`) | 20.0% | **10.0%** | 5.0% | Hard Violation |
| Max Orders / Session (`max_daily_orders`) | 5 | **5** | 5 | Hard Violation |
| **1-Day 95% Historical VaR (`max_var_target`)** | **1.20%** | **2.00%** | **3.50%** | **Hard Violation (Method A)** |
| Annualized Vol Target (`max_volatility_target`) | 12.0% | **18.0%** | 28.0% | Soft Advisory Warning |
| Pairwise 60d Correlation (`> Dyn P90 Cap`) | Advisory | Advisory | Advisory | Soft Penalty (`> 0.50`) + Hard Cap `clip(P90, 0.75, 0.85)` |

- **Auto-Projection (`auto_rebalance_to_limits`):** Clamps single/leveraged/theme caps → performs iterative water-filling redistribution → enforces cash buffer → applies **Proportional Hard VaR De-Risking** ($k = 0.985 \cdot \text{max\_var\_target} / |\text{VaR}_{95}|$) into Cash whenever 1D 95% Historical VaR breaches the profile's limit.
- **HITL Override Audit:** `validate_user_override(manual_weights, order_count=..., as_of_date=...)` enforces the exact same causal constraints on human overrides in `ADVISE` mode.

### 3.7. LangGraph Adversarial Risk Critique Loop & LLM Router
- **Bounded Critique Loop (`src/orchestration/graph.py`):** Both `build_advisory_graph()` and `build_qdc_graph()` wire `portfolio_manager_node -> risk_audit_node` with conditional edge `_route_after_risk_audit`: if `is_approved == False` and `critique_iteration < 3`, routes back to `portfolio_manager_node` with structured `risk_critique_feedback` and logs `RISK_CRITIQUE_AUDIT`.
- **LLM Router (`src/pipeline/llm_router.py`):** Uses verified Gemini production chain `["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-2.0-flash-lite"]` with automatic 429/404 failover and 100% deterministic offline fallback.

### 3.8. Advisory Copilot, HITL Governance & Portfolio Ledger
- **`MANDATE` Mode:** Autonomous end-to-end execution with full compliance audit trail.
- **`ADVISE` Mode:** `AdvisoryCopilot` (`src/agents/advisory_copilot.py`) synthesizes a concise 3-sentence quantitative mini-thesis per user-selected ETF using Technical RF + Quantitative Macro + Qualitative HITL alerts; any manual weight adjustments are gated by `RiskManager.validate_user_override()`.

---

## 4. Audit Resolution Ledger (Technical & Financial Logic Fixes)

| Category | ID | Issue Identified in System Audit | Resolution Implemented | Verification |
| :--- | :---: | :--- | :--- | :--- |
| **Technical P0** | T1 | Non-existent `gemini-3.5-flash`..`3.8-flash` defaults | Replaced with `gemini-2.5-flash` → `2.0-flash-lite` chain across 4 files | `test_llm_router_uses_real_gemini_models` |
| **Technical P0** | T2 | Day-1 `45.2%` dead cash leakage (2 leveraged ETFs picked, no water-filling) | Cap-aware `max_lev_slots` selection + iterative water-filling in PM & Risk | `test_portfolio_day1_no_cash_leakage_*` |
| **Technical P0** | T3 | Case-B missing theme/single/leverage drift trims (`Risk_Approved=False`) | Tightened single trim (`+0.1%`), added Step B0 `[THEME CAP TRIM]`, B0b `[LEVERAGE CAP TRIM]`, B1 `[CASH BUFFER TRIM]` | `test_portfolio_case_b_trims_drifted_theme_cap_*` |
| **Technical P1** | T4 | CWD-dependent relative `data/` & `logs/` paths | Anchored all paths to `PROJECT_ROOT` (`0` relative paths remaining) | `test_risk_manager_loads_returns_independent_of_cwd` |
| **Technical P1** | T5 | Linear LangGraph without Risk critique feedback loop | Added `risk_audit_node` + conditional revision loop (`MAX_RISK_CRITIQUE_ITERS = 3`) | `test_langgraph_adversarial_critique_loop_*` |
| **Technical P1** | T6 | `validate_user_override()` dropped `order_count` & `as_of_date` | Updated signature & forwarded both args to `evaluate_portfolio()` | `test_risk_manager_validate_user_override_*` |
| **Technical P1** | T7 | No automated Layer-1 regression test suite | Built `tests/test_mas_validation.py` (**23 tests**) | **23/23 PASSED (exit code 0)** |
| **Financial #1** | F1 | Volatility-blind sizing & dead `max_var_target` parameter | **Method A:** Inverse-Volatility Conviction Sizing + Hard `max_var_target` Guardrail + Case-B `[VAR-THROTTLED BUY]` / `[VAR DE-RISK TRIM]` | 3 dedicated tests + Nov 2026 audit |
| **Financial #2** | F2 | Binary `VIX > 22.0` cliff causing 0.40–0.57 tilt jumps & whipsaw | Continuous $C^\infty$ Sigmoid `stress_probability` (VIX/EMA3 + HY OAS) + Hysteresis (`>= 0.65`) | `test_macro_sigmoid_smooth_transition_across_vix_22` |
| **Financial #3** | F3 | Hidden correlation & static `0.75` cliff | **Method C:** Soft Correlation Penalty ($\rho > 0.50$, $\lambda \in [0.18, 0.40]$) + Dynamic Hard Ceiling `clip(P90, 0.75, 0.85)` | `test_correlation_guardrail_*` & `test_dynamic_method_c_*` |
| **Financial #4** | F4 | Hyper-sensitive `SWAP_CONVICTION_HURDLE = 0.03` | Raised to **`0.10`** to eliminate noisy 3-day round-trips | `test_swap_conviction_hurdle_010_blocks_noisy_whipsaw` |
| **Financial #5** | F5 | Uneconomic `€30–€90` `[RISK TRIM]` micro-orders on mild passive drift | **Institutional Passive Drift Band:** `+2%` single/theme, `-1.5%` cash (floor `5%`), `MIN_RISK_TRIM_EUR >= €200` (strict active BUY caps preserved) | `test_passive_drift_tolerance_band_*` |
| **Financial #6** | F6 | Dead-cat bounce / Falling-Knife trap (`SILVER MINERS`, `PALLADIUM LVG`) | **Falling-Knife Guard:** Gate `mom_accel` bonus to `dist_sma50 > 0 & roc_21d > 0` + smooth downtrend penalty (`<= -0.28`) | `test_falling_knife_guard_*` |
| **Governance #7** | G7 | No HITL Proposed-vs-Executed journal or session-safe reset | Built `trade_journal.py` + `scripts/log_hitl_trade.py` + immutable `logs/sessions/` archiving on €10k reset | `test_hitl_trade_journal_*` & `test_portfolio_reset_*` |

---

## 5. Empirical Validation & QDC November 2026 Backtest Results

Tested under exact **QDC Competition Rules** (Monday & Thursday trading schedule, 9 sessions in November 2026, max 5 orders/session, T-1 Close valuation per QDC FAQ Q1, Walk-Forward Random Forest re-trained strictly `<= T-6` before every session — **100% Zero Look-Ahead Bias**):

| Metric (Nov 2 → Nov 30, 2026 — Exact QDC Q1 T-1 Close) | Pre-Upgrade Baseline | Production v2.5 | **Production v2.6 (Latest)** | Benchmark: MSCI WORLD |
| :--- | :---: | :---: | :---: | :---: |
| **Total Return / Final NAV (€10,000 start)** | `-6.42%` (`€9,357.77`) | `-0.97%` (`€9,903.10`) | **`+1.07%` (`€10,107.42`)** (**`+183 bps` vs. World**) | `-0.76%` (`€9,924.05`) |
| **Conservative Day-T Close Return** | — | — | **`+1.25%` (`€10,125.23`)** | `-0.76%` (`€9,924.05`) |
| **Realized Annualized Volatility** | `39.90%` | `19.14%` | **`16.53%`** *(`-9.68%` lower than MSCI World)* | `26.21%` |
| **Maximum Drawdown** | `-16.03%` | `-6.87%` | **`-5.61%`** *(beats MSCI World by `+152 bps`)* | `-7.13%` |
| **Nov 20 Market Shock / Worst Single Day** | `-5.28%` | `-1.32%` | **`-1.02%`** *(Nov 20, >5× tail cut)* / **`-1.63%`** *(worst)* | `-3.21%` |
| **Sharpe / Sortino Ratio** | `-1.80` / `-1.86` | `-0.52` / `-0.62` | **`+0.85` / `+0.99`** *(Positive risk-adjusted alpha)* | `-0.22` / `-0.22` |
| **Total Orders / Turnover (€)** | `33` / `€36,344` | `23` / `€14,987` | **`12` / `€13,964`** (`-61.6%` churn, `5/9` clean `HOLD`) | `1` / `€10,000` |
| **5-Session QDC Mirror (Nov 2 → Nov 18)** | `-6.24%` | `-3.80%` | **`-1.15%` (`€9,885.21`)** (`+84 bps` vs. World, Vol `16.52%`) | `-1.99%` (`€9,801.06`) |
| **Session Compliance (`Risk_Approved` / `VaR ≤ 2%` / `DynCorr`)** | Partial breaches | `9/9` Approved (`VaR ≤ 1.50%`) | **`9/9` (`100%`) Approved, `0` Violations, `VaR ≤ 1.19%`, `MaxCorr ≤ 0.73`** | N/A |

---
---

# PART II — PHIÊN BẢN TIẾNG VIỆT

## Mục Lục (Tiếng Việt)
1. [Tổng quan Kiến trúc Hệ thống & Luồng Điều phối](#1-tổng-quan-kiến-trúc-hệ-thống--luồng-điều-phối)
2. [Danh mục Module & Hợp đồng Dữ liệu](#2-danh-mục-module--hợp-đồng-dữ-liệu)
3. [Cơ chế Hoạt động Chi tiết của Từng Agent](#3-cơ-chế-hoạt-động-chi-tiết-của-từng-agent)
   - [3.1. Đường ống Dữ liệu & Neo Thời gian Nhân quả](#31-đường-ống-dữ-liệu--neo-thời-gian-nhân-quả)
   - [3.2. Technical Analysis Agent (Random Forest Alpha)](#32-technical-analysis-agent-random-forest-alpha)
   - [3.3. Quantitative Macro Indicator Agent (100% Dữ liệu Cứng, Chuyển tiếp Sigmoid Mượt)](#33-quantitative-macro-indicator-agent-100-dữ-liệu-cứng-chuyển-tiếp-sigmoid-mượt)
   - [3.4. Qualitative Policy & News Event Agent (Chỉ phục vụ HITL — Trọng số Tối ưu hóa 0%)](#34-qualitative-policy--news-event-agent-chỉ-phục-vụ-hitl--trọng-số-tối-ưu-hóa-0)
   - [3.5. Portfolio Manager Agent (60/40 Smooth Tilts, Định cỡ Nghịch đảo Biến động & Chặn Tương quan)](#35-portfolio-manager-agent-6040-smooth-tilts-định-cỡ-nghịch-đảo-biến-động--chặn-tương-quan)
   - [3.6. Risk Manager Agent (Hồ sơ MiFID II & Rào chắn Cứng VaR Phương án A)](#36-risk-manager-agent-hồ-sơ-mifid-ii--rào-chắn-cứng-var-phương-án-a)
   - [3.7. Vòng lặp Phản biện Rủi ro LangGraph & LLM Router](#37-vòng-lặp-phản-biện-rủi-ro-langgraph--llm-router)
   - [3.8. Advisory Copilot, Quản trị HITL & Sổ cái Danh mục](#38-advisory-copilot-quản-trị-hitl--sổ-cái-danh-mục)
4. [Bảng Theo dõi Khắc phục Kiểm toán (Lỗi Kỹ thuật & Lỗ hổng Logic Tài chính)](#4-bảng-theo-dõi-khắc-phục-kiểm-toán-lỗi-kỹ-thuật--lỗ-hổng-logic-tài-chính)
5. [Kết quả Kiểm chứng Thực nghiệm & Backtest QDC Tháng 11/2026](#5-kết-quả-kiểm-chứng-thực-nghiệm--backtest-qdc-tháng-112026)

---

## 1. Tổng quan Kiến trúc Hệ thống & Luồng Điều phối

Hệ thống Đa tác tử **No Fog Finance** của Đội 29 được thiết kế theo **Kiến trúc Tách bạch Định lượng – Định tính HITL** chuẩn tổ chức, điều phối qua **LangGraph** (`src/orchestration/graph.py`) với nhật ký kiểm toán bất biến (`logs/qdc_audit_trail.jsonl`) cùng giao diện Web Cockpit (`src/api/server.py`, `app.py`).

Bốn nguyên tắc kiến trúc cốt lõi:
1. **Tách biệt tuyệt đối Tối ưu hóa Định lượng và Định tính HITL:** Toàn bộ báo cáo PDF của Fed/ECB và luồng tin tức phi cấu trúc được cô lập trong `news_event.py` (`optimizer_weight = 0.0`), chỉ phục vụ **Human-in-the-Loop (HITL)**. Bộ tối ưu hóa danh mục chỉ tiếp nhận **100% dữ liệu cứng có cấu trúc theo thời điểm thực** (`60% Technical RF + 40% Quantitative Macro Indicator`).
2. **Chống Look-Ahead Bias tuyệt đối trên mọi tầng:** Mọi chuỗi giá, ma trận biến động/tương quan 60 phiên, Historical VaR/CVaR, dữ liệu lãi suất/tín dụng ECB/FRED/ALFRED vintage, OIS MMSR của ECB (trễ công bố `+21` ngày lịch) và mô hình Random Forest Walk-Forward (huấn luyện trên `<= T-6`) đều tuân thủ nghiêm ngặt mốc đóng cửa `T-1`.
3. **Vòng lặp Phản biện Rủi ro Khép kín (Adversarial Critique Loop):** LangGraph vận hành chu trình phản biện có chặn trên (`portfolio_manager_node <-> risk_audit_node`, tối đa `3` vòng) để các đề xuất bị từ chối nhận phản hồi vi phạm chi tiết và tự hiệu chỉnh trước khi trình người ra quyết định.
4. **Xây dựng Danh mục Chuẩn Tổ chức (Phương án A + Nâng cấp v2.6):** Kết hợp **Falling-Knife Guard (`SMA50` + `63d ROC`)**, **Inverse-Volatility Conviction Sizing (Risk Parity)**, **Chuyển tiếp Sigmoid mượt theo VIX/HY OAS**, **Chặn tương quan động Phương án C (Phạt mềm + Trần động `clip(P90, 0.75, 0.85)`)**, **Vùng đệm trượt giá thụ động (`+2%` / `>= €200`)**, **Ngưỡng đảo mã chống whipsaw (`0.10`)** và **Rào chắn cứng 1-Day 95% Historical VaR**.

```mermaid
flowchart TD
    D["1. Đường ống Dữ liệu &amp; Mô phỏng<br/>50 ETF EUR (etf_prices_eur.parquet)<br/>Mốc nhân quả nghiêm ngặt: Đóng cửa Day T-1"]

    D --> T["2. Technical Analysis Agent<br/>Walk-Forward Random Forest (20 đặc trưng)<br/>Chống nhìn trước &lt;= T-6 + Falling-Knife Guard"]
    D --> MI["3. Quantitative Macro Indicator Agent<br/>ECB EST/YC + FRED/ALFRED + MMSR OIS (+21d)<br/>Xác suất Stress Sigmoid (VIX/EMA3 + HY OAS)<br/>10 Độ nghiêng Ngành Mượt"]
    D --> NE["4. Qualitative Policy &amp; News Agent<br/>Lưu trữ PDF chính thức Fed/ECB tại máy<br/>Redline Diff 4 trục + Cảnh báo Phân kỳ<br/>optimizer_weight = 0.0 (CHỈ HITL)"]

    T -->|"Điểm Kỹ thuật [-1, +1]<br/>Trọng số: 60%"| PM["5. Portfolio Manager Agent<br/>Conviction 60/40 + Tương quan Động (Phương án C)<br/>Inv-Vol Risk Parity + Vùng đệm Drift (+2%)<br/>Ngưỡng đảo mã = 0.10 + Tối đa 5 lệnh/phiên"]
    MI -->|"10 Macro Tilts mượt<br/>Trọng số: 40%"| PM

    PM -->|"Đề xuất Lệnh &amp; Tỷ trọng"| RA["6. Risk Audit Node (RiskManager)<br/>Trần MiFID II + Passive Drift Tolerance<br/>Rào chắn Cứng VaR 95% (Phương án A)<br/>Cảnh báo mềm Vol / Tương quan P90 / Cổ tức"]

    RA -->|"TỪ CHỐI (vòng &lt; 3)<br/>risk_critique_feedback"| PM
    RA -->|"PHÊ DUYỆT (hoặc hết vòng)"| HITL["7. Human-in-the-Loop &amp; Trade Journal<br/>Dark Minimal 3-Step Cockpit + CLI<br/>Lưu trữ Session Bất biến &amp; Tính lại NAV thực"]

    NE -->|"Tóm tắt PDF gốc &amp;<br/>Cờ Phân kỳ / Sự kiện Nhị phân"| HITL
    T --> AC["Advisory Copilot<br/>Chuỗi Gemini 2.5 Flash + Fallback Tất định"]
    MI --> AC
    NE --> AC
    AC --> HITL
```

---

## 2. Danh mục Module & Hợp đồng Dữ liệu

| Tầng / Tác tử | Tệp nguồn chính | Vai trò cốt lõi | Hợp đồng Đầu ra / Artifact |
| :--- | :--- | :--- | :--- |
| **Data & Universe** | `src/pipeline/etf_universe.py`<br>`src/pipeline/data_loader.py`<br>`src/pipeline/ex_dividend.py` | Metadata 50 ETF EUR (ISIN, theme, đòn bẩy, ACC/DIST), tải giá/lợi suất quy đổi EUR từ Yahoo Finance, giám sát ngày chốt cổ tức (QDC FAQ Q11). | `data/etf_prices_eur.parquet`<br>`data/etf_returns.parquet` |
| **Technical Agent** | `src/agents/technical.py` | 20 đặc trưng kỹ thuật nhân quả, mô hình `RandomForestClassifier` gộp dự đoán xác suất vượt trội `WORLD` sau 5 phiên, Fast Reversal Guard + **Falling-Knife Guard** (`SMA50` & `63d ROC`). | `TechnicalSignal` (`composite_score` $\in [-1, 1]$, `rf_probability`) |
| **Quantitative Macro Agent** | `src/agents/macro_indicator.py` | 100% dữ liệu cứng từ ECB SDMX (`EST`, `YC`, `MMSR` +21 ngày), FRED/ALFRED point-in-time, chỉ báo thị trường `yfinance`, xác suất stress Sigmoid, 10 asset-class tilts. | `MacroIndicatorBriefing` (`recommended_macro_weight = 0.40`, `stress_probability`, `theme_macro_tilts`) |
| **Qualitative News & Policy Agent** | `src/agents/news_event.py`<br>`src/agents/macro.py` (facade) | Tải & lưu bản PDF chính thức mới nhất của Fed & ECB về máy (`data/central_bank_reports/`), trích nguyên văn *Executive Summary / Overview* làm fallback offline, Redline Diff 4 trục, cờ Phân kỳ Chính sách – Thị trường & Sự kiện Nhị phân. | `QualitativePolicyNewsBriefing` (`optimizer_weight = 0.0`, chỉ phục vụ HITL) |
| **Portfolio Manager** | `src/agents/portfolio.py` | Phối trộn 60/40 (`resolve_macro_tilt` đảo dấu cho ETF Inverse/Short), **Tương quan động Phương án C** (phạt mềm `> 0.50` + trần `P90`), định cỡ Inverse-Volatility Risk Parity, động cơ chuyển đổi ròng Case A/B (`<= 5` lệnh, **Vùng đệm Drift `+2%` / `>= €200`**, Swap Hurdle `0.10`, `[VAR-THROTTLED BUY]`, `[VAR DE-RISK TRIM]`). | `PortfolioProposal` (thứ tự SELL trước BUY sau $\le 5$ lệnh, Executive Memo) |
| **Risk Manager** | `src/agents/risk.py` | 3 hồ sơ MiFID II (`CONSERVATIVE`, `MODERATE`, `AGGRESSIVE`), chặn cứng Active BUY + **Vùng đệm Passive Drift**, **Rào chắn cứng `max_var_target` (Phương án A)**, ngưỡng tương quan động `P90`, water-filling + co tỷ trọng theo VaR, `validate_user_override()`. | `RiskEvaluation` (`is_approved`, `violations`, `warnings`, `var_95_daily_pct`, `adjusted_weights`) |
| **LangGraph & LLM Router** | `src/orchestration/graph.py`<br>`src/orchestration/state.py`<br>`src/orchestration/logger.py`<br>`src/pipeline/llm_router.py` | Đồ thị có trạng thái với vòng lặp phản biện `portfolio_manager_node <-> risk_audit_node` (tối đa 3 vòng), đường dẫn neo `PROJECT_ROOT`, chuỗi dự phòng Gemini 2.5/2.0 Flash (`gemini-2.5-flash` mặc định). | `AgentState`, `logs/qdc_audit_trail.jsonl` |
| **HITL Trade Journal & Ledger** | `src/pipeline/trade_journal.py`<br>`src/pipeline/portfolio_ledger.py`<br>`scripts/log_hitl_trade.py` | Ghi nhận đồng thời lệnh Đề xuất & Thực khớp HITL, tính lại chính xác NAV & HITL Value-Add theo ETF đã thực giao dịch, niêm phong session cũ vào `logs/sessions/` khi reset €10,000. | `logs/hitl_trade_journal.jsonl`, `reports/hitl_trade_journal.csv`, `logs/sessions/` |
| **Kiểm thử Tự động** | `tests/test_mas_validation.py` | Bộ kiểm thử hợp đồng & hồi quy Layer-1 (chạy được cả bằng `pytest` lẫn `python3` độc lập). | **23/23 bài kiểm thử PASS** |

---

## 3. Cơ chế Hoạt động Chi tiết của Từng Agent

### 3.1. Đường ống Dữ liệu & Neo Thời gian Nhân quả
- **Vũ trụ đầu tư:** 50 ETF niêm yết bằng EUR (`src/pipeline/etf_universe.py`), bao phủ cổ phiếu khu vực/ngành, chủ đề tăng trưởng, trái phiếu chính phủ & lợi suất cao (`US TREASURY 20Y`, `EUR GOVT BOND`, `HIGHY BOND`, `GLOBAL AGG BOND`), thị trường tiền tệ (`OVERNIGHT CASH` / `XEON.DE`), kim loại quý, tài sản số và ETF đòn bẩy/đảo ngược.
- **Độc lập thư mục làm việc (CWD):** Toàn bộ đường dẫn dữ liệu & log đều neo về `PROJECT_ROOT = Path(__file__).resolve().parents[2]`, loại bỏ hoàn toàn lỗi không tìm thấy parquet khi chạy từ notebook hoặc thư mục bất kỳ.
- **Mốc cắt nhân quả:** Tại phiên giao dịch $T$, mọi tác tử chỉ được phép đọc dữ liệu thị trường `<= Đóng cửa T-1` (`as_of_date`).

### 3.2. Technical Analysis Agent (Random Forest Alpha)
- **Trích xuất 20 đặc trưng nhân quả (`src/agents/technical.py`):** Khoảng cách đường trung bình (`dist_sma20`, `dist_sma50`, `ema20_sma50_ratio`), động lượng đa khung & gia tốc (`roc_5d/10d/21d/63d`, `mom_accel_5_21`), chỉ báo dao động (`rsi_14`, `rsi_slope_3d`, `macd_hist_norm`), biến động & Bollinger (`realized_vol_20d/63d`, `boll_bandwidth`, `boll_pct_b`, `boll_pct_b_delta`), sức mạnh tương đối so với `WORLD` (`rel_roc21_vs_world`, `rel_roc63_vs_world`) và metadata (`is_leveraged`, `theme_code`).
- **Mục tiêu & kỷ luật Walk-Forward:** Dự đoán xác suất vượt trội `WORLD` sau 5 phiên:
  $$y_{i,t} = \mathbb{1}\left[\left(\frac{P_{i,t+5}}{P_{i,t}} - 1\right) - \left(\frac{P_{\text{WORLD},t+5}}{P_{\text{WORLD},t}} - 1\right) > 0\right]$$
  Trong backtest, Random Forest (`200` cây, `max_depth=6`, `min_samples_leaf=25`) được huấn luyện lại hoàn toàn trên các quan sát $t \le T-6$ để mọi nhãn 5 ngày kết thúc muộn nhất tại $T-1$ (`Zero_Lookahead_OK = True`).
- **Quy đổi điểm số & Falling-Knife Guard:** $\text{composite\_score} = 2 \cdot P(y=1 \mid X_t) - 1 \in [-1, +1]$. Bộ lọc Fast Reversal trừ `-0.08` khi `mom_accel_5_21 < -8%` và chỉ cộng thưởng `+0.05` khi xu hướng xác nhận tăng (`dist_sma50 > 0` và `roc_21d > 0`). Khi giá dưới `SMA50` kèm động lượng trung hạn âm (`roc_63d < -5%` hoặc `roc_21d < -3% & roc_63d < 0`), **Falling-Knife Guard** trừ điểm mượt tối đa `-0.28`, loại bỏ bẫy bắt dao rơi (`SILVER MINERS`, `PALLADIUM LVG`, `COPPER LVG`).

### 3.3. Quantitative Macro Indicator Agent (100% Dữ liệu Cứng, Chuyển tiếp Sigmoid Mượt)
Tệp nguồn: `src/agents/macro_indicator.py`.
- **4 tầng dữ liệu cấu trúc:**
  1. **Lãi suất ngày ECB SDMX:** `EST` (€STR) và `YC` (đường cong lợi suất AAA khu vực Euro 3M/2Y/10Y).
  2. **Lãi suất & Tín dụng Mỹ FRED / ALFRED:** `DFF`, `DGS2`, `DGS10`, `T10YIE` (kỳ vọng lạm phát 10Y), `DFII10` (lãi suất thực TIPS 10Y), `BAMLH0A0HYM2` (chênh lệch tín dụng HY OAS). Loại bỏ ngày cuối tuần (`dayofweek >= 5`) *trước* `.ffill()` và `.shift(5)/(20)` để đảm bảo tốc độ biến động ngày làm việc chính xác.
  3. **OIS cấu trúc Eurozone (ECB MMSR):** OIS kỳ hạn 1M/12M/2Y/10Y được dịch tiến `+21` ngày lịch (~15 ngày làm việc TARGET theo độ trễ công bố chính thức).
  4. **Chỉ báo thị trường:** `VIX`, `Brent`, `DXY`, `EUR/USD`, `Gold` cắt chặt `<= as_of_date`.
- **Xác suất Stress Sigmoid Liên tục $C^\infty$ (Thay công tắc nhị phân `VIX > 22.0`):**
  $$\text{VIX}_{\text{eff}} = 0.60 \cdot \text{VIX}_t + 0.40 \cdot \text{EMA}_3(\text{VIX})_t, \qquad \sigma(x; x_0, s) = \frac{1}{1 + e^{-(x - x_0)/s}}$$
  $$p_{\text{VIX}} = \sigma(\text{VIX}_{\text{eff}}; 22.0, 3.0), \quad p_{\text{credit}} = 1 - \big(1 - \sigma(\text{HY\_OAS}; 4.50, 0.60)\big)\big(1 - \sigma(\Delta_{20d}\text{HY\_OAS}; 50, 20)\big)$$
  $$p_{\text{stress}} = 1 - (1 - p_{\text{VIX}})(1 - p_{\text{credit}}) \in [0, 1]$$
  Cả **10 độ nghiêng nhóm tài sản** (`Technology`, `European Equities`, `Emerging Markets`, `Energy & Commodities`, `Precious Metals`, `Govt Bonds (Long Duration)`, `High Yield Credit`, `Money Market (Cash)`, `Defensive Equities`, `Digital Assets`) đều nội suy mượt bằng $(1 - p_{\text{stress}})\,\text{tilt}_{\text{normal}} + p_{\text{stress}}\,\text{tilt}_{\text{stress}}$ (kèm nội suy mượt xác suất đình lạm để luôn phạt trái phiếu dài hạn khi sốc dầu/lạm phát).
- **Hysteresis cho nhãn Regime:** `RISK_OFF` (khóa đòn bẩy) chỉ kích hoạt khi $p_{\text{stress}} \ge 0.65$, triệt tiêu hiện tượng bật/tắt liên tục quanh ngưỡng `VIX = 22.0`.
- **Trọng số Production chốt:** **`40%` Macro / `60%` Technical Smooth Tilts** (`recommended_macro_weight = 0.40`, `enable_regime_budgeting = False`), cấu hình đứng #1 trong Walk-Forward Sensitivity Backtest 2024–2026 (`+53.43%` tổng lợi suất, `0.876` Sharpe, `-18.83%` Max DD, `0.904` Calmar).

### 3.4. Qualitative Policy & News Event Agent (Chỉ phục vụ HITL — Trọng số Tối ưu hóa 0%)
Tệp nguồn: `src/agents/news_event.py`.
- **Cô lập tuyệt đối:** `optimizer_weight = 0.0` (ép cứng trong schema & kiểm thử), không bao giờ làm nhiễu trọng số của bộ tối ưu hóa.
- **Lưu trữ PDF chính thức & Fallback nguyên văn:** Tự động tải và lưu các báo cáo PDF mới nhất của Fed (`monetary*.pdf`, `mprfullreport.pdf`) và ECB (`ecb.fsr*.pdf`, `eb*.pdf`) về `data/central_bank_reports/{fed,ecb}/`. Khi không gọi được LLM, trích xuất trực tiếp đoạn *Executive Summary / Overview* nguyên văn từ file PDF lưu cục bộ thay vì dùng văn bản hardcode.
- **Đầu ra hỗ trợ HITL:** So sánh đổi giọng 4 trục (Redline Diff giữa hai kỳ tuyên bố Fed/ECB liên tiếp), cảnh báo Phân kỳ Chính sách – Thị trường (giọng điệu NHTW đối lập với đường cong 2Y/€STR), và cảnh báo Sự kiện Nhị phân (lịch họp FOMC/ECB, CPI/NFP).

### 3.5. Portfolio Manager Agent (60/40 Smooth Tilts, Định cỡ Nghịch đảo Biến động & Chặn Tương quan)
Tệp nguồn: `src/agents/portfolio.py`.
1. **Tổng hợp Độ tin cậy (`60% Tech / 40% Macro`):**
   $$\text{Conviction}_i = 0.60 \cdot \text{TechScore}_i + 0.40 \cdot \text{resolve\_macro\_tilt}(i)$$
   Hàm `resolve_macro_tilt()` tách riêng 3 nhánh thu nhập cố định (`Govt Bonds`, `High Yield Credit`, `Money Market`) và tự động **đảo dấu** độ nghiêng vĩ mô cho ETF bán khống (`STOXX SHORT`, `S&P 500 SHORT`).
2. **Chọn Top 5 với Tương quan Động — Phương án C (Phạt mềm + Trần động `P90`):**
   - Tính phân phối tương quan 60 phiên toàn bộ 50 ETF strictly `<= as_of_date` qua `RiskManager.compute_dynamic_corr_bounds()`.
   - Thay vách đá cứng `0.75` bằng **Diversification-Adjusted Conviction**:
     $$\text{Score}_{\text{adj}}(i \mid S) = \text{Conviction}_i - \lambda(p_{\text{stress}}) \cdot \max\!\big(0,\; \rho_{\max}(i, S) - 0.50\big), \quad \lambda = 0.18 + 0.22 \cdot p_{\text{stress}}$$
     kết hợp trần chặn cứng động $\rho_{\text{hard}}(t) = \text{clip}(P_{90}(t),\, 0.75,\, 0.85)$ cho cả `Case A` và `Case B`, loại bỏ vĩnh viễn các cặp "sinh đôi giả".
   - Giới hạn trước `max_lev_slots` và số mã/theme để không lãng phí slot Top 5 vào mã đòn bẩy sẽ bị `RiskManager` cắt về `0%`.
3. **Định cỡ Nghịch đảo Biến động (Inverse-Volatility Risk Parity) + Water-Filling:**
   $$\text{Score}_i = \frac{\max(0.05,\; \text{Conviction}_i + \text{shift})}{\max(0.08,\; \sigma_{60d,i})}, \qquad \text{Cap}_i = \min\!\left(c_{\max},\; \max\!\left(0.04,\; c_{\max} \cdot \min\!\left(1,\; \frac{1.50\,\sigma_{\text{target}}}{\sigma_{60d,i}}\right)\right)\right)$$
   Thuật toán Water-filling phân bổ vốn khả dụng tỷ lệ với $\text{Score}_i$ trong giới hạn $\text{Cap}_i$, vừa triệt tiêu rò rỉ tiền mặt Day-1 với giỏ biến động vừa, vừa giữ cân bằng đóng góp rủi ro khi giỏ có các ETF biến động mạnh.
4. **Động cơ Chuyển đổi Ròng (`Case B` — Nghiêm ngặt `<= 5` lệnh/phiên, Không thanh lý ngầm, Vùng đệm Trượt giá Định chế):**
   - **Step B0 / B0b (Passive Drift Tolerance Band):** Mọi lệnh **BUY** mới vẫn bị khóa cứng ở trần `18%` đơn mã / `35%` ngành (`MODERATE`). Với vị thế đang nắm giữ tự trượt giá nhẹ (`+2.0%` đơn mã/ngành, `+1.0%` đòn bẩy, hoặc phần dư `< MIN_RISK_TRIM_EUR = max(€200, 2% NAV)`), hệ thống hiển thị cảnh báo mềm `Passive Drift Advisory` thay vì cắt tỉa vụn `€30–€90`. Khi vượt vùng đệm (`> 20%` đơn mã hoặc `> 37%` ngành), hệ thống cắt một lần dứt khoát về lại trần mục tiêu.
   - **Step B1:** Khôi phục bộ đệm tiền mặt với vùng đệm trượt `-1.5%` (chặn sàn pháp lý `5.0%`), không cắt tỉa vi mô cho mức trượt nhỏ.
   - **Step B2–B4:** Giải ngân tiền mặt dư và đảo mã tạo alpha với **`SWAP_CONVICTION_HURDLE = 0.10`** (tăng từ `0.03`), luôn xếp toàn bộ lệnh `SELL` trước `BUY` và `Count(SELL) + Count(BUY) <= 5`.
   - **Step B5 (Rào chắn VaR sau giao dịch):** Tự động thu nhỏ/hủy lệnh `BUY` mới (`[VAR-THROTTLED BUY]`) hoặc tỉa mã đang giữ có đóng góp rủi ro $w_i \cdot \sigma_{60d,i}$ cao nhất (`[VAR DE-RISK TRIM]`) nếu 1D 95% VaR sau giao dịch vượt `max_var_target`.

### 3.6. Risk Manager Agent (Hồ sơ MiFID II & Rào chắn Cứng VaR Phương án A)
Tệp nguồn: `src/agents/risk.py`.

| Tham số ràng buộc | `CONSERVATIVE` | `MODERATE` (Mặc định) | `AGGRESSIVE` | Chế độ áp đặt |
| :--- | :---: | :---: | :---: | :---: |
| Trần đơn mã (`max_single_weight`) | 12.0% | **18.0%** | 20.0% | Vi phạm cứng (Hard) |
| Trần nhóm ngành (`max_theme_weight`) | 25.0% | **35.0%** | 35.0% | Vi phạm cứng (Hard) |
| Trần tổng đòn bẩy (`max_leveraged_total`) | 0.0% | **5.0%** | 15.0% | Vi phạm cứng (Hard) |
| Trần 1 mã đòn bẩy (`max_single_leveraged`) | 0.0% | **5.0%** | 8.0% | Vi phạm cứng (Hard) |
| Đệm tiền mặt tối thiểu (`min_cash_buffer`) | 20.0% | **10.0%** | 5.0% | Vi phạm cứng (Hard) |
| Số lệnh tối đa/phiên (`max_daily_orders`) | 5 | **5** | 5 | Vi phạm cứng (Hard) |
| **Historical VaR 95% 1 ngày (`max_var_target`)** | **1.20%** | **2.00%** | **3.50%** | **Vi phạm cứng (Phương án A)** |
| Mục tiêu Biến động năm (`max_volatility_target`) | 12.0% | **18.0%** | 28.0% | Cảnh báo mềm (Soft) |
| Tương quan cặp 60 phiên (`> Trần P90 động`) | Cảnh báo | Cảnh báo | Cảnh báo | Phạt mềm (`> 0.50`) + Chặn cứng `clip(P90, 0.75, 0.85)` |

- **Tự động chiếu về vùng hợp lệ (`auto_rebalance_to_limits`):** Cắt trần đơn mã/đòn bẩy/ngành → Water-filling tái phân bổ thặng dư → Đảm bảo đệm tiền mặt → **Co tỷ trọng theo VaR** ($k = 0.985 \cdot \text{max\_var\_target} / |\text{VaR}_{95}|$) đưa phần dư về Tiền mặt nếu VaR vượt trần.
- **Kiểm duyệt chỉnh tay HITL:** `validate_user_override(manual_weights, order_count=..., as_of_date=...)` áp dụng nguyên vẹn bộ luật nhân quả cho thao tác chỉnh tay của người dùng ở chế độ `ADVISE`.

### 3.7. Vòng lặp Phản biện Rủi ro LangGraph & LLM Router
- **Vòng lặp có chặn trên (`src/orchestration/graph.py`):** Cả `build_advisory_graph()` và `build_qdc_graph()` đều nối `portfolio_manager_node -> risk_audit_node` qua nhánh điều kiện `_route_after_risk_audit`: khi `is_approved == False` và `critique_iteration < 3`, quay lại `portfolio_manager_node` kèm `risk_critique_feedback` và ghi nhận `RISK_CRITIQUE_AUDIT`.
- **LLM Router (`src/pipeline/llm_router.py`):** Sử dụng chuỗi Gemini production thật `["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-2.0-flash-lite"]` tự động chuyển dự phòng khi gặp lỗi 429/404 và có fallback tất định 100% khi offline.

### 3.8. Advisory Copilot, Quản trị HITL & Sổ cái Danh mục
- **Chế độ `MANDATE`:** Thực thi tự động trọn quy trình kèm nhật ký kiểm toán đầy đủ.
- **Chế độ `ADVISE`:** `AdvisoryCopilot` (`src/agents/advisory_copilot.py`) tạo luận điểm ngắn 3 câu kết hợp Technical RF + Quantitative Macro + cờ cảnh báo HITL cho từng mã người dùng chọn; mọi điều chỉnh tỷ trọng thủ công đều đi qua `RiskManager.validate_user_override()`.

---

## 4. Bảng Theo dõi Khắc phục Kiểm toán (Lỗi Kỹ thuật & Lỗ hổng Logic Tài chính)

| Nhóm | Mã | Vấn đề phát hiện trong Kiểm toán | Giải pháp đã triển khai | Kiểm chứng |
| :--- | :---: | :--- | :--- | :--- |
| **Kỹ thuật P0** | T1 | Mặc định gọi `gemini-3.5-flash`..`3.8-flash` không tồn tại | Chuyển sang chuỗi `gemini-2.5-flash` → `2.0-flash-lite` trên 4 tệp | `test_llm_router_uses_real_gemini_models` |
| **Kỹ thuật P0** | T2 | Rò rỉ `45.2%` tiền mặt chết Day-1 (chọn 2 ETF đòn bẩy, thiếu water-filling) | Giới hạn `max_lev_slots` khi chọn + Iterative Water-Filling ở PM & Risk | `test_portfolio_day1_no_cash_leakage_*` |
| **Kỹ thuật P0** | T3 | `Case B` thiếu lệnh tỉa khi drift vượt trần ngành/đơn mã/tiền mặt | Siết ngưỡng trim (`+0.1%`), thêm Step B0 `[THEME CAP TRIM]`, B0b `[LEVERAGE CAP TRIM]`, B1 `[CASH BUFFER TRIM]` | `test_portfolio_case_b_trims_drifted_theme_cap_*` |
| **Kỹ thuật P1** | T4 | Đường dẫn tương đối `data/` & `logs/` phụ thuộc CWD | Neo toàn bộ về `PROJECT_ROOT` (`0` đường dẫn tương đối còn sót) | `test_risk_manager_loads_returns_independent_of_cwd` |
| **Kỹ thuật P1** | T5 | LangGraph chạy 1 chiều tuyến tính, thiếu phản biện Rủi ro | Thêm `risk_audit_node` + vòng lặp có chặn trên (`MAX_RISK_CRITIQUE_ITERS = 3`) | `test_langgraph_adversarial_critique_loop_*` |
| **Kỹ thuật P1** | T6 | `validate_user_override()` bỏ sót `order_count` & `as_of_date` | Cập nhật chữ ký hàm & truyền đầy đủ xuống `evaluate_portfolio()` | `test_risk_manager_validate_user_override_*` |
| **Kỹ thuật P1** | T7 | Thiếu bộ kiểm thử hồi quy tự động Layer-1 | Xây dựng `tests/test_mas_validation.py` (**23 test**) | **23/23 PASSED (exit code 0)** |
| **Tài chính #1** | F1 | Định cỡ mù biến động & `max_var_target` là dead code | **Phương án A:** Inverse-Volatility Conviction Sizing + Hard `max_var_target` Guardrail + Case-B `[VAR-THROTTLED BUY]` / `[VAR DE-RISK TRIM]` | 3 bài test chuyên biệt + Kiểm toán 9/9 phiên |
| **Tài chính #2** | F2 | Công tắc nhị phân `VIX > 22.0` gây nhảy tilt `0.40–0.57` & whipsaw | Xác suất stress Sigmoid $C^\infty$ (VIX/EMA3 + HY OAS) + Hysteresis (`>= 0.65`) | `test_macro_sigmoid_smooth_transition_across_vix_22` |
| **Tài chính #3** | F3 | Rủi ro tương quan ẩn & vách đá cứng `0.75` | **Phương án C:** Phạt tương quan mềm ($\rho > 0.50$, $\lambda \in [0.18, 0.40]$) + Trần động `clip(P90, 0.75, 0.85)` | `test_correlation_guardrail_*` & `test_dynamic_method_c_*` |
| **Tài chính #4** | F4 | Ngưỡng đảo mã `SWAP_CONVICTION_HURDLE = 0.03` quá nhạy | Nâng lên **`0.10`** loại bỏ đảo mã nhiễu 3 ngày | `test_swap_conviction_hurdle_010_blocks_noisy_whipsaw` |
| **Tài chính #5** | F5 | Lệnh `[RISK TRIM]` nhỏ lẻ €30–€90 khi vị thế drift nhẹ | **Vùng đệm Passive Drift:** `+2%` đơn mã/ngành, `-1.5%` cash (sàn `5%`), `MIN_RISK_TRIM_EUR >= €200` (giữ chặt trần Active BUY) | `test_passive_drift_tolerance_band_*` |
| **Tài chính #6** | F6 | Bẫy bắt dao rơi / dead-cat bounce (`SILVER MINERS`, `PALLADIUM LVG`) | **Falling-Knife Guard:** Khóa thưởng `mom_accel` khi dưới `SMA50` + phạt downtrend mượt (`<= -0.28`) | `test_falling_knife_guard_*` |
| **Quản trị #7** | G7 | Chưa có nhật ký đối chiếu Đề xuất vs. Thực khớp & reset theo session | Xây dựng `trade_journal.py` + `scripts/log_hitl_trade.py` + lưu trữ bất biến `logs/sessions/` khi reset €10k | `test_hitl_trade_journal_*` & `test_portfolio_reset_*` |

---

## 5. Kết quả Kiểm chứng Thực nghiệm & Backtest QDC Tháng 11/2026

Kiểm chứng theo đúng **Luật thi QDC** (chỉ giao dịch Thứ Hai & Thứ Năm — 9 phiên trong tháng 11/2026, tối đa 5 lệnh/phiên, định giá khớp `T-1 Close` theo QDC FAQ Q1, huấn luyện lại Random Forest strictly `<= T-6` trước mỗi phiên — **100% Zero Look-Ahead Bias**):

| Chỉ tiêu (02/11 → 30/11/2026 — Chuẩn luật QDC Q1 `T-1 Close`) | Baseline cũ (Chưa sửa) | Production v2.5 | **Production v2.6 (Mới nhất)** | Benchmark: MSCI WORLD |
| :--- | :---: | :---: | :---: | :---: |
| **Tổng Lợi suất / NAV cuối (Vốn €10,000)** | `-6.42%` (`€9,357.77`) | `-0.97%` (`€9,903.10`) | **`+1.07%` (`€10,107.42`)** (**`+183 bps` vs. World**) | `-0.76%` (`€9,924.05`) |
| **Lợi suất thận trọng khớp giá Day-T Close** | — | — | **`+1.25%` (`€10,125.23`)** | `-0.76%` (`€9,924.05`) |
| **Biến động Năm hóa Thực tế** | `39.90%` | `19.14%` | **`16.53%`** *(thấp hơn MSCI World `9.68%`)* | `26.21%` |
| **Sụt giảm Tối đa (Max Drawdown)** | `-16.03%` | `-6.87%` | **`-5.61%`** *(tốt hơn MSCI World `+152 bps`)* | `-7.13%` |
| **Phiên sập 20/11 / Ngày tệ nhất tháng** | `-5.28%` | `-1.32%` | **`-1.02%`** *(20/11, giảm >5× rủi ro đuôi)* / **`-1.63%`** *(tệ nhất)* | `-3.21%` |
| **Tỷ số Sharpe / Sortino** | `-1.80` / `-1.86` | `-0.52` / `-0.62` | **`+0.85` / `+0.99`** *(Alpha điều chỉnh rủi ro dương)* | `-0.22` / `-0.22` |
| **Tổng số lệnh / Turnover (€)** | `33` / `€36,344` | `23` / `€14,987` | **`12` / `€13,964`** (`-61.6%` churn, `5/9` phiên `HOLD`) | `1` / `€10,000` |
| **Cửa sổ 5 phiên chuẩn QDC (02/11 → 18/11)** | `-6.24%` | `-3.80%` | **`-1.15%` (`€9,885.21`)** (`+84 bps` vs. World, Vol `16.52%`) | `-1.99%` (`€9,801.06`) |
| **Tuân thủ rủi ro (`Risk_Approved` / `VaR ≤ 2%` / `DynCorr`)** | Có phiên vi phạm drift | `9/9` Approved (`VaR ≤ 1.50%`) | **`9/9` (`100%`) Approved, `0` vi phạm, `VaR ≤ 1.19%`, `MaxCorr ≤ 0.73`** | N/A |
