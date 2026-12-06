# MULTI-AGENT SYSTEM (MAS) ARCHITECTURE & VERIFICATION AUDIT
# KIẾN TRÚC HỆ THỐNG ĐA TÁC TỬ (MAS) & BÁO CÁO KIỂM TOÁN HỆ THỐNG

> **Project / Dự án:** Belfius ReBel × QuantumBlack (AI by McKinsey) — QTEM Data Challenge (QDC) Fall 2026  
> **Team / Đội thi:** Team 29 — *No Fog Finance* | **Scope:** Track A (Quantitative Multi-Agent ETF Trading & Advisory System)  
> **Version / Phiên bản:** Production v2.5 (Pre-Live Verified) | **Updated / Cập nhật:** 2026-12-06 *(Ready for Live Session #1: Mon 2026-12-07)*  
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
4. **Institutional Portfolio Construction (Method A):** Combines **Inverse-Volatility Conviction Sizing (Risk Parity)**, **Smooth Sigmoid VIX/HY OAS Stress Transitions**, **60-Day Pairwise Correlation Guardrail (`<= 0.75`)**, **Anti-Whipsaw Swap Hurdle (`0.10`)**, and a **Hard 1-Day 95% Historical VaR Guardrail**.

```mermaid
flowchart TD
    D["1. Data & Simulation Pipeline<br/>50 EUR ETFs (etf_prices_eur.parquet)<br/>Strict Causal Cutoff: Day T-1 Close"]

    D --> T["2. Technical Analysis Agent<br/>Walk-Forward Random Forest (20 features)<br/>Zero-Lookahead Training &lt;= T-6"]
    D --> MI["3. Quantitative Macro Indicator Agent<br/>ECB EST/YC + FRED/ALFRED + MMSR OIS (+21d)<br/>Sigmoid Stress Prob (VIX/EMA3 + HY OAS)<br/>10 Asset-Class Smooth Tilts"]
    D --> NE["4. Qualitative Policy &amp; News Agent<br/>Local Fed/ECB Official PDF Archive<br/>4-Axis Redline Diff + Divergence Alerts<br/>optimizer_weight = 0.0 (HITL ONLY)"]

    T -->|"Technical Score [-1, +1]<br/>Weight: 60%"| PM["5. Portfolio Manager Agent<br/>60/40 Conviction Synthesis<br/>Corr Guard &lt;= 0.75 + Inv-Vol Risk Parity<br/>Swap Hurdle = 0.10 + Max 5 Orders/Session"]
    MI -->|"10 Smooth Macro Tilts<br/>Weight: 40%"| PM

    PM -->|"Proposed Orders &amp; Weights"| RA["6. Risk Audit Node (RiskManager)<br/>MiFID II Caps + Water-Filling<br/>Hard 1D 95% VaR Guardrail (Method A)<br/>Soft Vol / High-Corr / Ex-Div Advisories"]

    RA -->|"REJECTED (iter &lt; 3)<br/>risk_critique_feedback"| PM
    RA -->|"APPROVED (or max iters)"| HITL["7. Human-in-the-Loop &amp; Ledger<br/>MANDATE vs. ADVISE (Advisory Copilot)<br/>Belfius QDC Order Execution &amp; Audit Trail"]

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
| **Technical Agent** | `src/agents/technical.py` | 20 causal price/momentum/volatility/relative-strength features, pooled `RandomForestClassifier` predicting 5-day excess return over `WORLD`, Fast Reversal Guard. | `TechnicalSignal` (`composite_score` $\in [-1, 1]$, `rf_probability`) |
| **Quantitative Macro Agent** | `src/agents/macro_indicator.py` | 100% hard-data ECB SDMX (`EST`, `YC`, `MMSR` +21d), FRED/ALFRED point-in-time rates & credit, `yfinance` barometers, Sigmoid `stress_probability`, 10 asset-class tilts. | `MacroIndicatorBriefing` (`recommended_macro_weight = 0.40`, `stress_probability`, `theme_macro_tilts`) |
| **Qualitative News & Policy Agent** | `src/agents/news_event.py`<br>`src/agents/macro.py` (facade) | Downloads & archives latest official Fed & ECB PDFs locally (`data/central_bank_reports/`), verbatim official Summary/Overview offline fallback, 4-axis Redline Diff, Policy-Market Divergence & Binary Event flags. | `QualitativePolicyNewsBriefing` (`optimizer_weight = 0.0`, strictly HITL) |
| **Portfolio Manager** | `src/agents/portfolio.py` | 60/40 conviction blend (`resolve_macro_tilt` with inverse ETF sign-flip), 60d pairwise correlation filter (`<= 0.75`), Inverse-Volatility Risk Parity sizing, Case-A/B Net Transition Engine (`<= 5` orders, Swap Hurdle `0.10`, `[THEME CAP TRIM]`, `[VAR-THROTTLED BUY]`, `[VAR DE-RISK TRIM]`). | `PortfolioProposal` (explicit SELL-then-BUY orders $\le 5$, Executive Memo) |
| **Risk Manager** | `src/agents/risk.py` | MiFID II profiles (`CONSERVATIVE`, `MODERATE`, `AGGRESSIVE`), single/theme/leveraged/cash/order limits, **Method A Hard `max_var_target` Guardrail**, water-filling + proportional VaR de-risking, 60d asset volatilities & correlation matrix, HITL `validate_user_override()`. | `RiskEvaluation` (`is_approved`, `violations`, `warnings`, `var_95_daily_pct`, `adjusted_weights`) |
| **LangGraph & LLM Router** | `src/orchestration/graph.py`<br>`src/orchestration/state.py`<br>`src/orchestration/logger.py`<br>`src/pipeline/llm_router.py` | Stateful graph with bounded `portfolio_manager_node <-> risk_audit_node` adversarial critique loop (`max 3 iters`), `PROJECT_ROOT`-anchored paths, Gemini 2.5/2.0 Flash failover chain (`gemini-2.5-flash` default). | `AgentState`, `logs/qdc_audit_trail.jsonl` |
| **Advisory Copilot & HITL** | `src/agents/advisory_copilot.py`<br>`src/agents/human_loop.py`<br>`src/pipeline/portfolio_ledger.py` | Mode Advise mini-thesis generation, human approval/override controls, mark-to-market ledger tracking. | `LedgerSnapshot`, `trade_history.json` |
| **Automated Validation** | `tests/test_mas_validation.py` | Layer-1 deterministic contract & regression test suite (`pytest` & standalone `python3` compatible). | **17/17 unit & integration tests passing** |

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
- **Score Mapping:** $\text{composite\_score} = 2 \cdot P(y=1 \mid X_t) - 1 \in [-1, +1]$, adjusted by the Fast Reversal Tactical Guard (`-0.08` if `mom_accel_5_21 < -8%`, `+0.05` if `> +8%`).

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
2. **Correlation-Aware Top-5 Selection (Anti-False-Diversification):**
   - Computes trailing 60-day return correlation matrix strictly `<= as_of_date`.
   - Enforces `MAX_PAIRWISE_CORR = 0.75` (with fallback `0.88` only if fewer than 5 eligible ETFs exist) across both Case A (fresh deployment) and Case B (active rebalancing against remaining non-exited holdings), preventing correlated twins under distinct theme names from crowding into the portfolio.
   - Caps leveraged slots (`max_lev_slots`) and theme counts upfront so no Top-5 slot is wasted on an ETF that `RiskManager` would zero out.
3. **Inverse-Volatility Conviction Sizing (Risk Parity) + Cap-Aware Water-Filling:**
   $$\text{Score}_i = \frac{\max(0.05,\; \text{Conviction}_i + \text{shift})}{\max(0.08,\; \sigma_{60d,i})}, \qquad \text{Cap}_i = \min\!\left(c_{\max},\; \max\!\left(0.04,\; c_{\max} \cdot \min\!\left(1,\; \frac{1.50\,\sigma_{\text{target}}}{\sigma_{60d,i}}\right)\right)\right)$$
   Water-filling distributes deployable capital proportionally to $\text{Score}_i$ up to $\text{Cap}_i$, eliminating Day-1 dead cash leakage on moderate-volatility baskets while keeping standalone risk contributions balanced across high-volatility assets.
4. **Net Portfolio Transition Engine (Case B — Strict `<= 5` Orders/Session, Zero Silent Liquidation):**
   - **Step B0 / B0b:** Mandatory compliance sells for mandate exits, single-asset drift (`> cap + 0.1%`), theme concentration drift (`> max_theme_weight + 0.1%`, `[THEME CAP TRIM]`), and combined leveraged drift (`[LEVERAGE CAP TRIM]`).
   - **Step B1:** Cash buffer restoration including micro-trim fallback (`[CASH BUFFER TRIM]`) whenever cash drifts below `min_cash_buffer`.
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
| Pairwise 60d Correlation (`> 0.80`) | Advisory | Advisory | Advisory | Soft Advisory (Hard Filtered at `0.75` in PM) |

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
| **Technical P1** | T7 | No automated Layer-1 regression test suite | Built `tests/test_mas_validation.py` (**17 tests**) | **17/17 PASSED (exit code 0)** |
| **Financial #1** | F1 | Volatility-blind sizing & dead `max_var_target` parameter | **Method A:** Inverse-Volatility Conviction Sizing + Hard `max_var_target` Guardrail + Case-B `[VAR-THROTTLED BUY]` / `[VAR DE-RISK TRIM]` | 3 dedicated tests + Nov 2026 audit |
| **Financial #2** | F2 | Binary `VIX > 22.0` cliff causing 0.40–0.57 tilt jumps & whipsaw | Continuous $C^\infty$ Sigmoid `stress_probability` (VIX/EMA3 + HY OAS) + Hysteresis (`>= 0.65`) | `test_macro_sigmoid_smooth_transition_across_vix_22` |
| **Financial #3** | F3 | Hidden correlation ("False Diversification" across theme labels) | Point-in-time 60d correlation matrix + `MAX_PAIRWISE_CORR = 0.75` guard in Case A & Case B | `test_correlation_guardrail_prevents_false_diversification` |
| **Financial #4** | F4 | Hyper-sensitive `SWAP_CONVICTION_HURDLE = 0.03` | Raised to **`0.10`** to eliminate noisy 3-day round-trips | `test_swap_conviction_hurdle_010_blocks_noisy_whipsaw` |

---

## 5. Empirical Validation & QDC November 2026 Backtest Results

Tested under exact **QDC Competition Rules** (Monday & Thursday trading schedule, 9 sessions in November 2026, max 5 orders/session, T-1 Close valuation per QDC FAQ Q1, Walk-Forward Random Forest re-trained strictly `<= T-6` before every session — **100% Zero Look-Ahead Bias**):

| Metric (Nov 2 → Nov 30, 2026 — Exact QDC Q1 T-1 Close) | Pre-Upgrade Baseline | After Flaw #1 (Method A) | **Production v2.5 (All Fixes)** | Benchmark: MSCI WORLD |
| :--- | :---: | :---: | :---: | :---: |
| **Total Return / Final NAV (€10,000 start)** | `-6.42%` (`€9,357.77`) | `-5.22%` (`€9,478.39`) | **`-0.97%` (`€9,903.10`)** (`+545 bps`) | `-0.76%` (`€9,924.05`) |
| **Realized Annualized Volatility** | `39.90%` | `33.91%` | **`19.14%`** *(lower than MSCI World)* | `26.21%` |
| **Maximum Drawdown** | `-16.03%` | `-13.18%` | **`-6.87%`** *(beats MSCI World)* | `-7.13%` |
| **Worst Single-Day Shock (Nov 20)** | `-5.28%` | `-4.29%` | **`-1.32%`** *(4× tail loss reduction)* | `-3.21%` |
| **Sharpe / Sortino Ratio** | `-1.80` / `-1.86` | `-1.73` / `-1.83` | **`-0.52` / `-0.62`** | `-0.22` / `-0.22` |
| **Total Orders / Turnover (€)** | `33` / `€36,344` | `34` / `€26,016` | **`23` / `€14,987`** (`-58.8%` churn) | `1` / `€10,000` |
| **Session Compliance (`Risk_Approved` / `VaR ≤ 2%` / `MaxCorr ≤ 0.75`)** | Partial drift breaches | `9/9` VaR compliant | **`9/9` (`100%`) Approved, `0` Violations, `MaxCorr ≤ 0.73`** | N/A |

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
4. **Xây dựng Danh mục Chuẩn Tổ chức (Phương án A):** Kết hợp **Inverse-Volatility Conviction Sizing (Risk Parity)**, **Chuyển tiếp Sigmoid mượt theo VIX/HY OAS**, **Chặn tương quan cặp 60 phiên (`<= 0.75`)**, **Ngưỡng đảo mã chống whipsaw (`0.10`)** và **Rào chắn cứng 1-Day 95% Historical VaR**.

```mermaid
flowchart TD
    D["1. Đường ống Dữ liệu &amp; Mô phỏng<br/>50 ETF EUR (etf_prices_eur.parquet)<br/>Mốc nhân quả nghiêm ngặt: Đóng cửa Day T-1"]

    D --> T["2. Technical Analysis Agent<br/>Walk-Forward Random Forest (20 đặc trưng)<br/>Huấn luyện chống nhìn trước &lt;= T-6"]
    D --> MI["3. Quantitative Macro Indicator Agent<br/>ECB EST/YC + FRED/ALFRED + MMSR OIS (+21d)<br/>Xác suất Stress Sigmoid (VIX/EMA3 + HY OAS)<br/>10 Độ nghiêng Ngành Mượt"]
    D --> NE["4. Qualitative Policy &amp; News Agent<br/>Lưu trữ PDF chính thức Fed/ECB tại máy<br/>Redline Diff 4 trục + Cảnh báo Phân kỳ<br/>optimizer_weight = 0.0 (CHỈ HITL)"]

    T -->|"Điểm Kỹ thuật [-1, +1]<br/>Trọng số: 60%"| PM["5. Portfolio Manager Agent<br/>Phối trộn Conviction 60/40<br/>Chặn Tương quan &lt;= 0.75 + Inv-Vol Risk Parity<br/>Ngưỡng đảo mã = 0.10 + Tối đa 5 lệnh/phiên"]
    MI -->|"10 Macro Tilts mượt<br/>Trọng số: 40%"| PM

    PM -->|"Đề xuất Lệnh &amp; Tỷ trọng"| RA["6. Risk Audit Node (RiskManager)<br/>Trần MiFID II + Water-Filling<br/>Rào chắn Cứng VaR 95% (Phương án A)<br/>Cảnh báo mềm Vol / Tương quan / Cổ tức"]

    RA -->|"TỪ CHỐI (vòng &lt; 3)<br/>risk_critique_feedback"| PM
    RA -->|"PHÊ DUYỆT (hoặc hết vòng)"| HITL["7. Human-in-the-Loop &amp; Sổ cái<br/>MANDATE vs. ADVISE (Advisory Copilot)<br/>Thực thi Lệnh QDC Belfius &amp; Audit Trail"]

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
| **Technical Agent** | `src/agents/technical.py` | 20 đặc trưng kỹ thuật nhân quả, mô hình `RandomForestClassifier` gộp dự đoán xác suất vượt trội `WORLD` sau 5 phiên, Fast Reversal Guard. | `TechnicalSignal` (`composite_score` $\in [-1, 1]$, `rf_probability`) |
| **Quantitative Macro Agent** | `src/agents/macro_indicator.py` | 100% dữ liệu cứng từ ECB SDMX (`EST`, `YC`, `MMSR` +21 ngày), FRED/ALFRED point-in-time, chỉ báo thị trường `yfinance`, xác suất stress Sigmoid, 10 asset-class tilts. | `MacroIndicatorBriefing` (`recommended_macro_weight = 0.40`, `stress_probability`, `theme_macro_tilts`) |
| **Qualitative News & Policy Agent** | `src/agents/news_event.py`<br>`src/agents/macro.py` (facade) | Tải & lưu bản PDF chính thức mới nhất của Fed & ECB về máy (`data/central_bank_reports/`), trích nguyên văn *Executive Summary / Overview* làm fallback offline, Redline Diff 4 trục, cờ Phân kỳ Chính sách – Thị trường & Sự kiện Nhị phân. | `QualitativePolicyNewsBriefing` (`optimizer_weight = 0.0`, chỉ phục vụ HITL) |
| **Portfolio Manager** | `src/agents/portfolio.py` | Phối trộn 60/40 (`resolve_macro_tilt` đảo dấu cho ETF Inverse/Short), lọc tương quan cặp 60 phiên (`<= 0.75`), định cỡ Inverse-Volatility Risk Parity, động cơ chuyển đổi ròng Case A/B (`<= 5` lệnh, Swap Hurdle `0.10`, `[THEME CAP TRIM]`, `[VAR-THROTTLED BUY]`, `[VAR DE-RISK TRIM]`). | `PortfolioProposal` (thứ tự SELL trước BUY sau $\le 5$ lệnh, Executive Memo) |
| **Risk Manager** | `src/agents/risk.py` | 3 hồ sơ MiFID II (`CONSERVATIVE`, `MODERATE`, `AGGRESSIVE`), kiểm soát trần đơn mã/ngành/đòn bẩy/tiền mặt/số lệnh, **Rào chắn cứng `max_var_target` (Phương án A)**, water-filling + co tỷ trọng theo VaR, hàm tính biến động & tương quan 60 phiên, `validate_user_override()`. | `RiskEvaluation` (`is_approved`, `violations`, `warnings`, `var_95_daily_pct`, `adjusted_weights`) |
| **LangGraph & LLM Router** | `src/orchestration/graph.py`<br>`src/orchestration/state.py`<br>`src/orchestration/logger.py`<br>`src/pipeline/llm_router.py` | Đồ thị có trạng thái với vòng lặp phản biện `portfolio_manager_node <-> risk_audit_node` (tối đa 3 vòng), đường dẫn neo `PROJECT_ROOT`, chuỗi dự phòng Gemini 2.5/2.0 Flash (`gemini-2.5-flash` mặc định). | `AgentState`, `logs/qdc_audit_trail.jsonl` |
| **Advisory Copilot & HITL** | `src/agents/advisory_copilot.py`<br>`src/agents/human_loop.py`<br>`src/pipeline/portfolio_ledger.py` | Sinh luận điểm ngắn 3 câu cho chế độ `ADVISE`, phê duyệt/chỉnh sửa thủ công có kiểm duyệt rủi ro, hạch toán sổ cái mark-to-market. | `LedgerSnapshot`, `trade_history.json` |
| **Kiểm thử Tự động** | `tests/test_mas_validation.py` | Bộ kiểm thử hợp đồng & hồi quy Layer-1 (chạy được cả bằng `pytest` lẫn `python3` độc lập). | **17/17 bài kiểm thử PASS** |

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
- **Quy đổi điểm số:** $\text{composite\_score} = 2 \cdot P(y=1 \mid X_t) - 1 \in [-1, +1]$, kèm bộ lọc đảo chiều nhanh Fast Reversal Guard (`-0.08` nếu `mom_accel_5_21 < -8%`, `+0.05` nếu `> +8%`).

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
2. **Chọn Top 5 có Kiểm soát Tương quan (Chống Đa dạng hóa Giả):**
   - Tính ma trận tương quan lợi suất 60 phiên gần nhất strictly `<= as_of_date`.
   - Áp dụng ngưỡng **`MAX_PAIRWISE_CORR = 0.75`** (chỉ nới dự phòng `0.88` khi không đủ 5 mã) cho cả `Case A` (giải ngân mới) lẫn `Case B` (mua bổ sung so với các mã còn nắm giữ thực tế), ngăn việc mua trùng các cặp tương quan cao dưới tên theme khác nhau.
   - Giới hạn trước `max_lev_slots` và số mã/theme để không lãng phí slot Top 5 vào mã đòn bẩy sẽ bị `RiskManager` cắt về `0%`.
3. **Định cỡ Nghịch đảo Biến động (Inverse-Volatility Risk Parity) + Water-Filling:**
   $$\text{Score}_i = \frac{\max(0.05,\; \text{Conviction}_i + \text{shift})}{\max(0.08,\; \sigma_{60d,i})}, \qquad \text{Cap}_i = \min\!\left(c_{\max},\; \max\!\left(0.04,\; c_{\max} \cdot \min\!\left(1,\; \frac{1.50\,\sigma_{\text{target}}}{\sigma_{60d,i}}\right)\right)\right)$$
   Thuật toán Water-filling phân bổ vốn khả dụng tỷ lệ với $\text{Score}_i$ trong giới hạn $\text{Cap}_i$, vừa triệt tiêu rò rỉ tiền mặt Day-1 với giỏ biến động vừa, vừa giữ cân bằng đóng góp rủi ro khi giỏ có các ETF biến động mạnh.
4. **Động cơ Chuyển đổi Ròng (`Case B` — Nghiêm ngặt `<= 5` lệnh/phiên, Không thanh lý ngầm):**
   - **Step B0 / B0b:** Lệnh bán bắt buộc khi thoát theo mandate, vượt trần đơn mã (`> cap + 0.1%`), vượt trần ngành (`[THEME CAP TRIM]`), hoặc vượt trần tổng đòn bẩy (`[LEVERAGE CAP TRIM]`).
   - **Step B1:** Khôi phục bộ đệm tiền mặt kèm cắt tỉa vi mô (`[CASH BUFFER TRIM]`) nếu tiền mặt trượt dưới `min_cash_buffer`.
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
| Tương quan cặp 60 phiên (`> 0.80`) | Cảnh báo | Cảnh báo | Cảnh báo | Cảnh báo mềm (Lọc cứng `0.75` ở PM) |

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
| **Kỹ thuật P1** | T7 | Thiếu bộ kiểm thử hồi quy tự động Layer-1 | Xây dựng `tests/test_mas_validation.py` (**17 test**) | **17/17 PASSED (exit code 0)** |
| **Tài chính #1** | F1 | Định cỡ mù biến động & `max_var_target` là dead code | **Phương án A:** Inverse-Volatility Conviction Sizing + Hard `max_var_target` Guardrail + Case-B `[VAR-THROTTLED BUY]` / `[VAR DE-RISK TRIM]` | 3 bài test chuyên biệt + Kiểm toán 9/9 phiên |
| **Tài chính #2** | F2 | Công tắc nhị phân `VIX > 22.0` gây nhảy tilt `0.40–0.57` & whipsaw | Xác suất stress Sigmoid $C^\infty$ (VIX/EMA3 + HY OAS) + Hysteresis (`>= 0.65`) | `test_macro_sigmoid_smooth_transition_across_vix_22` |
| **Tài chính #3** | F3 | Rủi ro tương quan ẩn ("Đa dạng hóa giả" qua tên Theme) | Ma trận tương quan 60 phiên nhân quả + Chặn `MAX_PAIRWISE_CORR = 0.75` ở cả Case A & Case B | `test_correlation_guardrail_prevents_false_diversification` |
| **Tài chính #4** | F4 | Ngưỡng đảo mã `SWAP_CONVICTION_HURDLE = 0.03` quá nhạy | Nâng lên **`0.10`** loại bỏ đảo mã nhiễu 3 ngày | `test_swap_conviction_hurdle_010_blocks_noisy_whipsaw` |

---

## 5. Kết quả Kiểm chứng Thực nghiệm & Backtest QDC Tháng 11/2026

Kiểm chứng theo đúng **Luật thi QDC** (chỉ giao dịch Thứ Hai & Thứ Năm — 9 phiên trong tháng 11/2026, tối đa 5 lệnh/phiên, định giá khớp `T-1 Close` theo QDC FAQ Q1, huấn luyện lại Random Forest strictly `<= T-6` trước mỗi phiên — **100% Zero Look-Ahead Bias**):

| Chỉ tiêu (02/11 → 30/11/2026 — Chuẩn luật QDC Q1 `T-1 Close`) | Baseline cũ (Chưa sửa) | Sau Lỗ hổng #1 (Phương án A) | **Production v2.5 (Đủ 4 nâng cấp)** | Benchmark: MSCI WORLD |
| :--- | :---: | :---: | :---: | :---: |
| **Tổng Lợi suất / NAV cuối (Vốn €10,000)** | `-6.42%` (`€9,357.77`) | `-5.22%` (`€9,478.39`) | **`-0.97%` (`€9,903.10`)** (`+545 bps`) | `-0.76%` (`€9,924.05`) |
| **Biến động Năm hóa Thực tế** | `39.90%` | `33.91%` | **`19.14%`** *(thấp hơn MSCI World)* | `26.21%` |
| **Sụt giảm Tối đa (Max Drawdown)** | `-16.03%` | `-13.18%` | **`-6.87%`** *(tốt hơn MSCI World)* | `-7.13%` |
| **Phiên sụt mạnh nhất (20/11)** | `-5.28%` | `-4.29%` | **`-1.32%`** *(giảm 4× rủi ro đuôi)* | `-3.21%` |
| **Tỷ số Sharpe / Sortino** | `-1.80` / `-1.86` | `-1.73` / `-1.83` | **`-0.52` / `-0.62`** | `-0.22` / `-0.22` |
| **Tổng số lệnh / Turnover (€)** | `33` / `€36,344` | `34` / `€26,016` | **`23` / `€14,987`** (`-58.8%` churn) | `1` / `€10,000` |
| **Tuân thủ rủi ro (`Risk_Approved` / `VaR ≤ 2%` / `MaxCorr ≤ 0.75`)** | Có phiên vi phạm drift | `9/9` đạt chuẩn VaR | **`9/9` (`100%`) Approved, `0` vi phạm, `MaxCorr ≤ 0.73`** | N/A |
