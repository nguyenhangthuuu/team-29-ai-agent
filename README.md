# No Fog Finance — ReBel Agentic AI Investment Engine (Production v2.6)
### QTEM Data Challenge (QDC) Fall 2026 | Team 29 (Track A)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/Web%20UI-FastAPI%20Dark%20Minimal-009688.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Validation-23%2F23%20Passed-brightgreen.svg)](tests/test_mas_validation.py)
[![Belfius](https://img.shields.io/badge/Partner-Belfius%20ReBel-red.svg)](https://www.belfius.be)
[![QuantumBlack](https://img.shields.io/badge/Partner-QuantumBlack%20%7C%20McKinsey-black.svg)](https://www.mckinsey.com/capabilities/quantumblack)

---

## 1. Overview — Production v2.6 Architecture

This repository implements **No Fog Finance (Production v2.6)**, a decoupled, zero-lookahead **Multi-Agent System (MAS)** built by **Team 29** for the **Belfius ReBel × QuantumBlack QTEM Data Challenge (QDC) Fall 2026**. It manages a **€10,000** portfolio across **50 EUR-denominated UCITS ETFs** under official QDC Monday/Thursday rules (`<= 5` orders/session, `T-1 Close` execution, `0%` cash yield) and European **MiFID II** suitability profiles.

### Key Quantitative & Architectural Guarantees
* **Strict Decoupling (`60% Tech / 40% Quant Macro` + `0% News`):** Portfolio weights are driven exclusively by structured point-in-time hard data (`60%` Walk-Forward Random Forest Technical Alpha trained on `<= T-6` + `40%` Quantitative Macro Indicator from ECB SDMX `EST`/`YC`/`MMSR` +21d lag & FRED/ALFRED). Unstructured central bank PDFs and news live strictly in `src/agents/news_event.py` (`optimizer_weight = 0.0`, HITL-only) with official Fed/ECB PDFs archived locally in `data/central_bank_reports/`.
* **Falling-Knife Guard (`SMA50` + `63d ROC` Trend Filter):** Gates the `+0.05` `mom_accel` bonus strictly to confirmed uptrends (`dist_sma50 > 0` & `roc_21d > 0`) and applies a smooth bounded trend penalty (`<= -0.28`) when an ETF trades below `SMA50` with negative intermediate momentum — eliminating dead-cat bounce traps (`SILVER MINERS`, `PALLADIUM LVG`, `COPPER LVG`).
* **Continuous Sigmoid Stress Transition:** Replaces brittle `VIX > 22.0` binary cliffs with a smooth $C^\infty$ Sigmoid stress probability blending `VIX/EMA3` and `US HY OAS` + Hysteresis (`RISK_OFF` when $p_{\text{stress}} \ge 0.65$).
* **Method C Dynamic Correlation Guardrail (Soft Penalty + Dynamic P90 Ceiling):** Replaces the static `0.75` binary cliff with continuous **Diversification-Adjusted Conviction** (`Conviction - λ(stress) · max(0, max_corr - 0.50)`, where `λ ∈ [0.18, 0.40]`) plus an adaptive universe hard cap `clip(P90(60d_corr), 0.75, 0.85)` to permanently block false-diversification twins.
* **Institutional Sizing, Hard VaR & Passive Drift Tolerance Band (UCITS / Belfius Re=Bel):** Combines **Inverse-Volatility Conviction Sizing (Risk Parity)**, **Anti-Whipsaw Swap Hurdle (`0.10`)**, **Hard 1-Day 95% Historical VaR Guardrail** (`1.20%` Conservative / `2.00%` Moderate / `3.50%` Aggressive), and **Passive Drift Control Bands** (`+2.0%` single/theme, `-1.5%` cash floored at `5%`, `MIN_RISK_TRIM_EUR >= €200`) to prevent uneconomic `€30–€90` micro-trims on untouched holdings while enforcing strict active caps on every new `BUY`.
* **Bounded LangGraph Adversarial Critique Loop:** `portfolio_manager_node <-> risk_audit_node` (max `3` iterations) self-corrects any hard violation before presenting orders to the human decision-maker.
* **Immutable Session-Separated HITL Trade Journal:** Records both **AI Proposed** and **Human Executed** orders (`logs/hitl_trade_journal.jsonl`, `reports/hitl_trade_journal.csv`), recalculates exact Portfolio NAV & HITL Value-Add strictly from actually traded ETFs, and seals closed sessions into `logs/sessions/` on every €10,000 reset.
* **Verified Performance (Nov 2026 QDC Mon/Thu Out-of-Sample Backtest, Zero Look-Ahead):** Delivered **`+1.07%` (`€10,107.42`)** at exact QDC `T-1 Close` (**`+1.25%`** conservative Day `T` Close), outperforming **MSCI World (`-0.76%`) by `+183 bps`**, with **Sharpe `+0.85`** (vs. MSCI World `-0.22`), **Realized Volatility `16.53%`** (vs. MSCI World `26.21%`), **Max Drawdown `-5.61%`** (vs. MSCI World `-7.13%`), **`-61.6%` turnover reduction** (`12` total orders, `5/9` clean `HOLD` sessions, zero micro-trims), and **`9/9` (`100%`) `Risk_Approved = True`** (`VaR <= 1.19%`, `MaxCorr <= 0.73`).

> **Full Bilingual Architecture Documentation (EN + VI):** See [`docs/MAS_ARCHITECTURE_AND_SYSTEM_AUDIT.md`](docs/MAS_ARCHITECTURE_AND_SYSTEM_AUDIT.md).

---

## 2. One-Time Setup (For All Teammates)

### Prerequisites
* **Python 3.11+** (recommended: Python 3.11 – 3.13)
* **Git** and **VS Code** (with the official Microsoft *Python* and *Jupyter* extensions)

### Step-by-Step Installation
```bash
# 1. Clone the repository and enter the project folder
git clone <YOUR_REPO_URL>
cd team-29-ai-agent

# 2. Create and activate a virtual environment
python3 -m venv .venv

# macOS / Linux:
source .venv/bin/activate

# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Create your local .env file from the template
cp .env.example .env
```

### Configuring `.env` (Optional LLM Key — Works 100% Offline Too!)
Open `.env` and confirm:
```env
GEMINI_MODEL=gemini-2.5-flash
GEMINI_API_KEY=your_gemini_api_key_here   # Optional!
```
* **With `GEMINI_API_KEY`:** Uses the verified Gemini failover chain (`gemini-2.5-flash` -> `gemini-2.5-flash-lite` -> `gemini-2.0-flash` -> `gemini-2.0-flash-lite`) for CIO Executive Memos, Advisory Copilot mini-theses, and headline enrichment.
* **Without an API key (or offline):** The entire MAS, Web UI, Risk Engine, and backtests run seamlessly using **100% deterministic quantitative fallbacks** and verbatim archived Fed/ECB PDF summaries.

---

## 3. Method 1 — Using the Interactive Local Web UI (Dark Minimal 3-Step QDC Cockpit)

The easiest way to run the MAS, inspect live portfolio performance, adjust orders with HITL audit checks, and export Belfius QDC order tickets is through the **FastAPI Dark Minimal Web UI** (original v1 backup preserved at `/legacy`).

### Launching the Local Server

**Option A — One-Command Quickstart (macOS / Linux):**
```bash
chmod +x start.sh
./start.sh
```

**Option B — Direct Uvicorn Launch (Windows / macOS / Linux):**
```bash
# Make sure .venv is activated first!
uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
```

Then open your browser at: **[http://localhost:8000](http://localhost:8000)** *(Legacy backup UI: `http://localhost:8000/legacy`)*

### How to Navigate the 4 Clean Tabs
1. **Top Header Controls:** Select any trading **Session Date** (with live Mon/Thu QDC schedule pill), click **`Refresh Prices`** to update `data/etf_prices_eur.parquet`, or open **`⚙`** to advance to the next session, open `/legacy`, or **Reset Portfolio to €10,000** (which clears the Web UI cleanly while sealing the previous session immutably into `logs/sessions/` and `logs/hitl_trade_journal.jsonl`).
2. **Tab 1 — `Trading Plan` (All-in-One Portfolio Dashboard + 3-Step Guided Workflow):**
   * **4 Non-Overlapping KPI Cards:** `Portfolio Value (NAV)`, `Total Return vs. MSCI World`, `Risk & VaR Gate (Hard 1D 95% VaR)`, and `Diversification & Stress` (live `MaxCorr / Dynamic P90 Cap` + Sigmoid Stress %).
   * **Portfolio Dashboard:** Live `Actual Portfolio NAV vs. MSCI World (EUR)` equity curve and `Current Allocation` donut chart + holdings breakdown.
   * **MiFID II Risk Comfort Selector (`Cautious / Balanced / Growth`) + Judge Quantitative Audit Drawer:** Expand to inspect 60/40 blend, Inv-Vol Risk Parity, LangGraph critique iterations, and Passive Drift advisories.
   * **Step 1 — Review MAS Proposal (`<= 5 orders`):** Inspect every `SELL`-then-`BUY` order with ISIN, EUR amount, fractional units, thesis memo, `σ60d` badge, `DIST Ex-Div Risk (FAQ Q11)` alert, and an inline **ETF Stats Strip** (`30D Price Trend` sparkline + `CAGR`, `Ann. Vol`, `Max DD`, `Sharpe`, `6M Mom`).
   * **Step 2 — Approve or Adjust Orders (`Keep System Proposal` / `Edit Order` / `Hold Today (0)`):** Edit orders in-place with **`€ Amount` / `% Weight`** toggle and optional fill price (`SELL` automatically filters to **currently held ETFs only**; `BUY` opens all **50 ETFs** sorted A→Z; clicking `Keep System Proposal` restores all original MAS orders if you accidentally delete one), and click **`Audit VaR & MiFID II`** for instant pre-trade compliance verification.
   * **Step 3 — Export Belfius Ticket & Record Actual Portfolio:** Click **`Copy Belfius Order Ticket`** and **`Save Executed Trades & Recalculate NAV`** to log both AI Proposed & Actually Executed orders and re-valuate NAV strictly from executed ETFs.
3. **Tab 2 — `Trade Journal`:** Compare `AI Proposed` vs. `Actually Executed (HITL)` orders side-by-side with live **HITL Value-Add (€ / %)** vs. pure AI shadow portfolio, plus full `Executed Trade History` for the active session.
4. **Tab 3 — `Macro & HITL News`:** Inspect the **40% Quantitative Hard Rates & 10 Smooth Asset-Class Tilts** (ECB €STR/YC, FRED/ALFRED US rates/HY OAS, MMSR OIS +21d) cleanly separated from the **0% HITL Archived Official Fed & ECB PDF Summaries**, Policy–Market Divergence alerts, and the clean 4-column **5-Day Financial News Stream**.
5. **Tab 4 — `50 ETF Universe`:** Search & filter all 50 UCITS ETFs. Currently held ETFs are automatically **pinned to the top and highlighted** (`HELD · xx.x%`), with inline **30-Day Price Trend SVG sparklines**, `CAGR`, `Ann. Vol`, `Max DD`, `Sharpe`, and `6M Mom`.

---

## 4. Method 2 — Using VS Code & Terminal (CLI, Tests & Notebooks)

### A. Setting Up VS Code
1. Open the repository folder in VS Code:
   ```bash
   code team-29-ai-agent
   ```
2. Select the project virtual environment as your Python interpreter:
   * Press `Cmd+Shift+P` (macOS) or `Ctrl+Shift+P` (Windows/Linux) → type **`Python: Select Interpreter`** → select **`./.venv/bin/python`** (or `.\.venv\Scripts\python.exe` on Windows).
3. Open an integrated terminal (`Ctrl+\``) — VS Code will automatically activate `.venv`.

### B. Essential Terminal Commands

| Task | Command | Notes |
| :--- | :--- | :--- |
| **Run Interactive CLI HITL Pipeline** | `python run_mas.py` | Runs the full LangGraph pipeline in terminal with interactive `[A]pprove / [M]odify / [R]eject` prompts and logs to `logs/qdc_audit_trail.jsonl`. |
| **Log HITL Proposed vs. Executed Trades (CLI)** | `python scripts/log_hitl_trade.py` | Interactive VS Code CLI to review MAS proposal, enter custom Belfius executed orders, and recalculate actual Portfolio NAV (`--status` to inspect current NAV). |
| **Run All 23 Automated Verification Tests** | `python tests/test_mas_validation.py` | Runs offline in ~5 seconds (zero API keys needed). Also compatible with `pytest tests/test_mas_validation.py -v`. |
| **Refresh 50-ETF EUR Market Data** | `python -m src.pipeline.data_loader` | Downloads latest Yahoo Finance EUR-converted prices & returns into `data/`. |
| **Test Quantitative Macro Agent Standalone** | `python -m src.agents.macro_indicator` | Prints ECB/FRED/ALFRED rates, Sigmoid `stress_probability`, and 10 smooth tilts. |
| **Test Qualitative News & PDF Archive Agent** | `python -m src.agents.news_event` | Syncs/reads archived Fed & ECB PDFs (`optimizer_weight = 0.0`) and prints Redline Diff + HITL alerts. |
| **Test Portfolio Manager Standalone** | `python -m src.agents.portfolio` | Runs 60/40 Inv-Vol Risk Parity sizing + Method C Correlation Guard + RiskManager audit on current data. |
| **Launch Web UI Server from Terminal** | `uvicorn src.api.server:app --reload --port 8000` | Serves the Dark Minimal Web UI at `http://localhost:8000` with live auto-reload. |

### C. Running Jupyter Notebooks in VS Code
Open any notebook under `notebooks/`, click **Select Kernel** (top-right in VS Code) → choose **`.venv`**, and click **Run All**:
1. [`notebooks/01_etf_universe_eda.ipynb`](notebooks/01_etf_universe_eda.ipynb) — 50 UCITS ETF universe EDA, risk/return map, and correlation analysis.
2. [`notebooks/02_technical_ml_experiment.ipynb`](notebooks/02_technical_ml_experiment.ipynb) — Purged 4-Fold Cross-Validation ML Tournament (Random Forest vs. XGBoost vs. CatBoost vs. Rule Baseline) & TreeSHAP explainability.
3. [`notebooks/03_november_2026_mas_backtest.ipynb`](notebooks/03_november_2026_mas_backtest.ipynb) — Full QDC Monday/Thursday November 2026 zero-lookahead backtest (**Production v2.6**: `+1.07%` return, `+0.85` Sharpe, `-5.61%` Max DD, `16.53%` Vol, `9/9` `Risk_Approved = True` with Falling-Knife Guard, Passive Drift Band & Method C Dynamic Correlation).

---

## 5. Repository Structure

```text
team-29-ai-agent/
├── src/
│   ├── agents/
│   │   ├── technical.py              # 20-feature Walk-Forward RF Alpha + Fast Reversal + Falling-Knife Guard
│   │   ├── macro_indicator.py        # 100% hard-data ECB/FRED/ALFRED/MMSR + Sigmoid Stress + 10 Smooth Tilts
│   │   ├── news_event.py             # HITL-only (0% weight) Fed/ECB PDF archive + Redline Diff + Divergence alerts
│   │   ├── macro.py                  # Backward-compatible Macro facade combining quant + HITL layers
│   │   ├── portfolio.py              # 60/40 synthesis, Method C Dynamic Corr Guard, Inv-Vol Risk Parity, Passive Drift Band
│   │   ├── risk.py                   # MiFID II profiles, Method A Hard VaR, Dynamic P90 Corr Bounds, Passive Drift Tolerance
│   │   ├── advisory_copilot.py       # Mode Advise 3-sentence quantitative mini-thesis generator
│   │   └── human_loop.py             # CLI HITL approval & override controls
│   ├── orchestration/
│   │   ├── graph.py                  # LangGraph StateGraph with bounded Risk Critique Loop (max 3 iters)
│   │   ├── state.py                  # Typed AgentState & Pydantic OrderItem / PortfolioProposal schemas
│   │   └── logger.py                 # PROJECT_ROOT-anchored JSONL audit logger
│   ├── pipeline/
│   │   ├── etf_universe.py           # 50 EUR ETF metadata (ISIN, theme, leverage, ACC/DIST)
│   │   ├── data_loader.py            # FX-adjusted EUR price/return/vol downloader
│   │   ├── simulation_engine.py      # Causal T vs T-1 Close simulation clock
│   │   ├── portfolio_ledger.py       # Mark-to-market accounting & immutable audit ledger
│   │   ├── trade_journal.py          # Proposed-vs-Executed HITL journal, session archiving & exact NAV re-valuation
│   │   ├── llm_router.py             # Gemini 2.5/2.0 Flash failover chain + deterministic offline fallback
│   │   ├── ex_dividend.py            # QDC FAQ Q11 Distributing (DIST) ETF ex-dividend risk monitor
│   │   └── etf_stats.py              # 50-ETF trailing metrics + 30-day price history sparklines
│   ├── api/server.py                 # FastAPI backend serving Production v2.6 telemetry, HITL audit & session reset
│   └── web/
│       ├── index.html                # Dark Minimal 3-Step QDC Cockpit Web UI
│       ├── app.js                    # Interactive frontend controller (Charts, Sparklines, HITL Editor)
│       └── index_v1_backup.html      # Preserved original Neo-Terminal UI backup (/legacy)
├── scripts/
│   └── log_hitl_trade.py             # Interactive VS Code CLI for HITL trade logging & NAV recalculation
├── tests/
│   └── test_mas_validation.py        # 23 automated Layer-1 contract, risk, drift, Falling-Knife & session tests
├── notebooks/                        # EDA (01), ML Tournament (02), Nov 2026 QDC Backtest (03)
├── docs/
│   └── MAS_ARCHITECTURE_AND_SYSTEM_AUDIT.md  # Full Bilingual Architecture & Audit Spec (EN + VI)
├── data/                             # Cached parquets & archived official Fed/ECB PDFs
├── reports/                          # Exported backtest CSV logs, HITL trade journal CSV & charts
├── logs/
│   ├── hitl_trade_journal.jsonl      # Immutable append-only HITL journal across all sessions
│   ├── sessions/                     # Sealed frozen archives for each closed session on reset
│   └── qdc_audit_trail.jsonl         # Full LangGraph & API audit trail
├── run_mas.py                        # Terminal CLI entrypoint
├── start.sh                          # One-command macOS/Linux UI launcher
├── .env.example                      # Safe environment variable template
└── requirements.txt                  # Python dependencies
```

---

## 6. Troubleshooting for Teammates

* **`ModuleNotFoundError: No module named 'src'`:** Run commands from inside the `team-29-ai-agent/` directory, or prefix with `PYTHONPATH=.` (e.g., `PYTHONPATH=. python tests/test_mas_validation.py`).
* **Port `8000` already in use:** Run `uvicorn src.api.server:app --port 8001 --reload` and open `http://localhost:8001`.
* **Stale `GEMINI_MODEL=gemini-3.5-flash` in old `.env`:** Update `.env` to `GEMINI_MODEL=gemini-2.5-flash` (Production v2.6 also auto-sanitizes `gemini-3.*` placeholders at runtime).
* **Running completely offline (no internet / no API keys):** Cached market parquets (`data/*.parquet`) and archived Fed/ECB PDFs (`data/central_bank_reports/`) are bundled locally, so both `python tests/test_mas_validation.py` and the Web UI work offline without errors.

---

*Built with precision by **Team 29 (No Fog Finance)** — QTEM Data Challenge Fall 2026.*
