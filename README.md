# No Fog Finance — ReBel Agentic AI Investment Engine (Production v2.5)
### QTEM Data Challenge (QDC) Fall 2026 | Team 29 (Track A)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/Web%20UI-FastAPI%20Neo--Terminal-009688.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Validation-17%2F17%20Passed-brightgreen.svg)](tests/test_mas_validation.py)
[![Belfius](https://img.shields.io/badge/Partner-Belfius%20ReBel-red.svg)](https://www.belfius.be)
[![QuantumBlack](https://img.shields.io/badge/Partner-QuantumBlack%20%7C%20McKinsey-black.svg)](https://www.mckinsey.com/capabilities/quantumblack)

---

## 1. Overview — Production v2.5 Architecture

This repository implements **No Fog Finance (Production v2.5)**, a decoupled, zero-lookahead **Multi-Agent System (MAS)** built by **Team 29** for the **Belfius ReBel × QuantumBlack QTEM Data Challenge (QDC) Fall 2026**. It manages a **€10,000** portfolio across **50 EUR-denominated UCITS ETFs** under official QDC Monday/Thursday rules (`<= 5` orders/session, `T-1 Close` execution, `0%` cash yield) and European **MiFID II** suitability profiles.

### Key Quantitative & Architectural Guarantees
* **Strict Decoupling (`60% Tech / 40% Quant Macro` + `0% News`):** Portfolio weights are driven exclusively by structured point-in-time hard data (`60%` Walk-Forward Random Forest Technical Alpha trained on `<= T-6` + `40%` Quantitative Macro Indicator from ECB SDMX `EST`/`YC`/`MMSR` +21d lag & FRED/ALFRED). Unstructured central bank PDFs and news live strictly in `src/agents/news_event.py` (`optimizer_weight = 0.0`, HITL-only) with official Fed/ECB PDFs archived locally in `data/central_bank_reports/`.
* **Continuous Sigmoid Stress Transition:** Replaces brittle `VIX > 22.0` binary cliffs with a smooth $C^\infty$ Sigmoid stress probability blending `VIX/EMA3` and `US HY OAS` + Hysteresis (`RISK_OFF` when $p_{\text{stress}} \ge 0.65$).
* **Institutional Sizing & Risk Governance (Method A):** Combines **Inverse-Volatility Conviction Sizing (Risk Parity)**, **60-Day Pairwise Correlation Guardrail (`<= 0.75`)** against false diversification, **Anti-Whipsaw Swap Hurdle (`0.10`)**, iterative water-filling, and a **Hard 1-Day 95% Historical VaR Guardrail** (`1.20%` Conservative / `2.00%` Moderate / `3.50%` Aggressive).
* **Bounded LangGraph Adversarial Critique Loop:** `portfolio_manager_node <-> risk_audit_node` (max `3` iterations) self-corrects any hard violation before presenting orders to the human decision-maker.
* **Verified Performance (Nov 2026 QDC Mon/Thu Out-of-Sample Backtest, Zero Look-Ahead):** Improved return by `+545 bps` (`-6.42% -> -0.97%`), halved volatility (`39.90% -> 19.14%`, below MSCI World `26.21%`), improved Max Drawdown to `-6.87%` (beating MSCI World `-7.13%`), cut churn by `-58.8%`, and passed **`9/9` (`100%`) `Risk_Approved = True`** with `VaR <= 1.50%` and `MaxCorr <= 0.73`.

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

## 3. Method 1 — Using the Interactive Local Web UI (Neo-Terminal Cockpit)

The easiest way to interact with the MAS, inspect macro/risk telemetry, customize orders, and export Belfius QDC order tickets is through the **FastAPI Neo-Terminal Web UI**.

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

Then open your browser at: **[http://localhost:8000](http://localhost:8000)**

### How to Interact with the Local UI
1. **Select MiFID II Risk Profile & Trading Session:** Choose `MODERATE` (default, 18% single cap / 2.00% hard VaR), `CONSERVATIVE` (12% / 1.20% VaR / 0% leverage), or `AGGRESSIVE` (20% / 3.50% VaR) in the control bar.
2. **Refresh Prices (Before Live Mon/Thu Sessions):** Click **`Refresh Prices`** to pull the latest EUR closing prices (`T-1 Close`) into `data/etf_prices_eur.parquet`.
3. **Run Multi-Agent Allocation (`MANDATE` Mode):** Click **`Run Multi-Agent Allocation`** to execute the full LangGraph pipeline (`Data -> Technical RF -> Macro Indicator -> Risk -> Portfolio Manager <-> Risk Audit Loop`).
4. **Inspect the Production v2.5 Telemetry Strip:** Immediately verify:
   * **Optimizer Blend & Sizing:** `60% Tech / 40% Macro` (`Inv-Vol Risk Parity · Hurdle 0.10`),
   * **Sigmoid Stress Prob:** Continuous stress probability (`0–100%`) + regime badge,
   * **Hard 1D 95% VaR (Method A):** Actual VaR vs. profile hard limit (`-2.00%` Moderate) + Ex-Ante Vol,
   * **60d Max Pairwise Corr:** Verifies no false diversification (`<= 0.75` cap),
   * **LangGraph Risk Critique:** Number of adversarial revision loops (`0–3`) and `0.0%` News HITL weight.
5. **Explore the 5 Terminal Tabs:**
   * **Tab 1 — Order Blotter:** Review Top-5 `SELL`-then-`BUY` orders, conviction scores, 30-day sparklines, and rationales. Click **`Switch to Advisory Copilot`** to enter **`ADVISE` mode** where you can manually select up to 5 custom `BUY`/`SELL` orders, inspect AI Mini-Theses, and audit overrides via `RiskManager.validate_user_override()`.
   * **Tab 2 — 50 ETF Universe Metrics:** Filter/sort all 50 UCITS ETFs by CAGR, Volatility, Max Drawdown, Sharpe, and 6M Momentum.
   * **Tab 3 — Macro Policy & Central Banks:** Inspect the **40% Quantitative Hard Rates & 10 Smooth Asset-Class Tilts** (ECB €STR/YC, FRED/ALFRED US rates/HY OAS, MMSR OIS +21d) separately from the **0% HITL Archived Official Fed & ECB PDF Summaries** and Policy–Market Divergence alerts.
   * **Tab 4 — 5-Day Intelligence Stream:** Browse audited headlines with source links (HITL context only).
   * **Tab 5 — Execution Blotter & Ledger:** Track live positions, mark-to-market NAV, cash balance, and trade history.
6. **Export & Execute:** Click **`Belfius Ticket`** to copy/export exact ISINs, exchanges, `T-1` close prices, EUR amounts, and fractional units for the QDC submission form, then click **`Execute Orders at Previous Close`** to record the trade in the local ledger.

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
| **Run All 17 Automated Verification Tests** | `python tests/test_mas_validation.py` | Runs offline in ~5 seconds (zero API keys needed). Also compatible with `pytest tests/test_mas_validation.py -v`. |
| **Refresh 50-ETF EUR Market Data** | `python -m src.pipeline.data_loader` | Downloads latest Yahoo Finance EUR-converted prices & returns into `data/`. |
| **Test Quantitative Macro Agent Standalone** | `python -m src.agents.macro_indicator` | Prints ECB/FRED/ALFRED rates, Sigmoid `stress_probability`, and 10 smooth tilts. |
| **Test Qualitative News & PDF Archive Agent** | `python -m src.agents.news_event` | Syncs/reads archived Fed & ECB PDFs (`optimizer_weight = 0.0`) and prints Redline Diff + HITL alerts. |
| **Test Portfolio Manager Standalone** | `python -m src.agents.portfolio` | Runs 60/40 Inv-Vol Risk Parity sizing + RiskManager audit on current data. |
| **Launch Web UI Server from Terminal** | `uvicorn src.api.server:app --reload --port 8000` | Serves the Neo-Terminal UI at `http://localhost:8000` with live auto-reload. |

### C. Running Jupyter Notebooks in VS Code
Open any notebook under `notebooks/`, click **Select Kernel** (top-right in VS Code) → choose **`.venv`**, and click **Run All**:
1. [`notebooks/01_etf_universe_eda.ipynb`](notebooks/01_etf_universe_eda.ipynb) — 50 UCITS ETF universe EDA, risk/return map, and correlation analysis.
2. [`notebooks/02_technical_ml_experiment.ipynb`](notebooks/02_technical_ml_experiment.ipynb) — Purged 4-Fold Cross-Validation ML Tournament (Random Forest vs. XGBoost vs. CatBoost vs. Rule Baseline) & TreeSHAP explainability.
3. [`notebooks/03_november_2026_mas_backtest.ipynb`](notebooks/03_november_2026_mas_backtest.ipynb) — Full QDC Monday/Thursday November 2026 zero-lookahead backtest (Production v2.5) with 9/9 session RF (`<= T-6`), `Risk_Approved`, `VaR_95`, and `Max_Corr_60d` audits.

---

## 5. Repository Structure

```text
team-29-ai-agent/
├── src/
│   ├── agents/
│   │   ├── technical.py              # 20-feature Walk-Forward Random Forest Alpha + Fast Reversal Guard
│   │   ├── macro_indicator.py        # 100% hard-data ECB/FRED/ALFRED/MMSR + Sigmoid Stress + 10 Smooth Tilts
│   │   ├── news_event.py             # HITL-only (0% weight) Fed/ECB PDF archive + Redline Diff + Divergence alerts
│   │   ├── macro.py                  # Backward-compatible Macro facade combining quant + HITL layers
│   │   ├── portfolio.py              # 60/40 synthesis, 60d Corr Cap (0.75), Inv-Vol Risk Parity, Net Transition (<=5 orders)
│   │   ├── risk.py                   # MiFID II profiles, Method A Hard VaR Guardrail, Water-Filling, HITL override audit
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
│   │   ├── portfolio_ledger.py       # Mark-to-market accounting & trade blotter
│   │   ├── llm_router.py             # Gemini 2.5/2.0 Flash failover chain + deterministic offline fallback
│   │   ├── ex_dividend.py            # QDC FAQ Q11 Distributing (DIST) ETF ex-dividend risk monitor
│   │   └── etf_stats.py              # 50-ETF trailing performance metrics
│   ├── api/server.py                 # FastAPI backend serving Production v2.5 telemetry & order endpoints
│   └── web/index.html                # Belfius ReBel Neo-Terminal Interactive Web UI
├── tests/
│   └── test_mas_validation.py        # 17 automated Layer-1 contract, risk, macro & LangGraph tests
├── notebooks/                        # EDA (01), ML Tournament (02), Nov 2026 QDC Backtest (03)
├── docs/
│   └── MAS_ARCHITECTURE_AND_SYSTEM_AUDIT.md  # Full Bilingual Architecture & Audit Spec (EN + VI)
├── data/                             # Cached parquets & archived official Fed/ECB PDFs
├── reports/                          # Exported backtest CSV logs, ALFRED audits & charts
├── logs/                             # Immutable JSONL audit trail (qdc_audit_trail.jsonl)
├── run_mas.py                        # Terminal CLI entrypoint
├── start.sh                          # One-command macOS/Linux UI launcher
├── .env.example                      # Safe environment variable template
└── requirements.txt                  # Python dependencies
```

---

## 6. Troubleshooting for Teammates

* **`ModuleNotFoundError: No module named 'src'`:** Run commands from inside the `team-29-ai-agent/` directory, or prefix with `PYTHONPATH=.` (e.g., `PYTHONPATH=. python tests/test_mas_validation.py`).
* **Port `8000` already in use:** Run `uvicorn src.api.server:app --port 8001 --reload` and open `http://localhost:8001`.
* **Stale `GEMINI_MODEL=gemini-3.5-flash` in old `.env`:** Update `.env` to `GEMINI_MODEL=gemini-2.5-flash` (Production v2.5 also auto-sanitizes `gemini-3.*` placeholders at runtime).
* **Running completely offline (no internet / no API keys):** Cached market parquets (`data/*.parquet`) and archived Fed/ECB PDFs (`data/central_bank_reports/`) are bundled locally, so both `python tests/test_mas_validation.py` and the Web UI work offline without errors.

---

*Built with precision by **Team 29 (No Fog Finance)** — QTEM Data Challenge Fall 2026.*
