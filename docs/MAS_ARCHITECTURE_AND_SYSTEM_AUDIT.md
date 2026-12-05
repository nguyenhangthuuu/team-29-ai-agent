# KIẾN TRÚC CHI TIẾT HỆ THỐNG ĐA TÁC TỬ (MAS) & BÁO CÁO KIỂM TOÁN LỖI HỆ THỐNG

> **Dự án:** Belfius ReBel × QuantumBlack (AI by McKinsey) — QTEM Data Challenge (QDC) Fall 2026  
> **Đội thi:** Team 29 (No Fog Finance) | **Phạm vi:** Track A (Quantitative Multi-Agent Trading System)  
> **Ngày kiểm toán:** 04/12/2026 *(Còn 3 ngày trước phiên giao dịch live đầu tiên: Thứ Hai 07/12/2026)*  

---

## MỤC LỤC
1. [Tổng quan Kiến trúc Hệ thống Đa tác tử](#1-tổng-quan-kiến-trúc-hệ-thống-đa-tác-tử)
2. [Giải thích Chi tiết Cơ chế Hoạt động của Từng Agent](#2-giải-thích-chi-tiết-cơ-chế-hoạt-động-của-từng-agent)
   - [2.1. Data Agent & Simulation Pipeline](#21-data-agent--simulation-pipeline)
   - [2.2. Technical Analysis Agent (Random Forest Alpha)](#22-technical-analysis-agent-random-forest-alpha)
   - [2.3. Macro & News Agent (Central Bank NLP + News + Market)](#23-macro--news-agent-central-bank-nlp--news--market)
   - [2.4. Risk Manager Agent (MiFID II Compliance Gate)](#24-risk-manager-agent-mifid-ii-compliance-gate)
   - [2.5. Portfolio Manager Agent (Synthesis & Conviction Sizing)](#25-portfolio-manager-agent-synthesis--conviction-sizing)
   - [2.6. Advisory Copilot Agent (Mode Advise Mini-Thesis)](#26-advisory-copilot-agent-mode-advise-mini-thesis)
   - [2.7. Human-in-the-Loop (HITL) & Portfolio Ledger](#27-human-in-the-loop-hitl--portfolio-ledger)
3. [Báo cáo Kiểm toán: Toàn bộ Lỗi & Thiếu sót Hệ thống](#3-báo-cáo-kiểm-toán-toàn-bộ-lỗi--thiếu-sót-hệ-thống)
   - [3.1. Nhóm P0 — KHẨN CẤP (Ảnh hưởng trực tiếp phiên giao dịch 07/12)](#31-nhóm-p0--khẩn-cấp-ảnh-hưởng-trực-tiếp-phiên-giao-dịch-0712)
   - [3.2. Nhóm P1 — NGHIÊM TRỌNG (Lookahead Bias & Lỗi logic toán học)](#32-nhóm-p1--nghiêm-trọng-lookahead-bias--lỗi-logic-toán-học)
   - [3.3. Nhóm P2 — KIẾN TRÚC & BẢN CHẤT AGENTIC AI](#33-nhóm-p2--kiến-trúc--bản-chất-agentic-ai)
   - [3.4. Nhóm P3 — THIẾU SÓT CHIẾN LƯỢC THI ĐẤU QDC](#34-nhóm-p3--thiếu-sót-chiến-lược-thi-đấu-qdc)
4. [Lộ trình Khắc phục Ưu tiên trước Giao dịch Live](#4-lộ-trình-khắc-phục-ưu-tiên-trước-giao-dịch-live)

---

## 1. Tổng quan Kiến trúc Hệ thống Đa tác tử

Hệ thống được thiết kế theo mô hình tham chiếu 5-Agent của **QuantumBlack** cộng thêm lớp **Human-in-the-Loop (HITL)** và **Advisory Copilot**. Hiện tại trong codebase có **2 luồng điều phối chạy song song**:
1. **Luồng CLI (LangGraph):** `run_mas.py` $\rightarrow$ `src/orchestration/graph.py` (gồm 6 node tuần tự có ghi log `qdc_audit_trail.jsonl`).
2. **Luồng Web Cockpit (FastAPI):** `src/api/server.py` + `src/web/index.html` (gọi trực tiếp các hàm Agent theo trình tự thủ tục, **không đi qua LangGraph**).

```mermaid
flowchart TD
    D["1. Data Pipeline<br/>etf_prices_eur.parquet (50 ETFs)<br/>Neo theo giá đóng cửa Day T-1"]
    
    D --> T["2. Technical Analysis Agent<br/>Random Forest Classifier (20 features)<br/>+ Fast Reversal Tactical Guard"]
    D --> M["3. Macro & News Agent<br/>Fed/ECB RSS + 3 nguồn News RSS<br/>+ VIX, US10Y, DXY, Brent, Gold"]
    
    T -->|"Technical Score [-1, +1]<br/>Trọng số 85%"| P["5. Portfolio Manager Agent<br/>Phối trộn Conviction (85/15)<br/>Chọn 4 Top + 1 Defensive<br/>Conviction-Weighted Sizing"]
    M -->|"Macro Regime & 7 Theme Tilts<br/>Trọng số 15%"| P
    
    R["4. Risk Manager Agent<br/>MiFID II Profiles (Cons / Mod / Agg)<br/>Caps, Historical VaR/CVaR 95%"] <-->|"Kiểm duyệt vòng kín &<br/>auto_rebalance_to_limits()"| P
    
    T --> C["6. Advisory Copilot Agent<br/>(Mode Advise)<br/>Sinh Mini-Thesis 3 câu"]
    M --> C
    
    P --> H["7. Human-in-the-Loop & Ledger<br/>MANDATE (tự động) vs ADVISE (duyệt/sửa)<br/>PortfolioLedger & Mark-to-Market"]
    C --> H
```

### Bảng tóm tắt các Module & Vai trò

| Thành phần | Tệp nguồn chính | Vai trò cốt lõi | Đầu vào $\rightarrow$ Đầu ra |
| :--- | :--- | :--- | :--- |
| **Data & Universe** | `src/pipeline/etf_universe.py`<br>`src/pipeline/data_loader.py`<br>`src/pipeline/etf_stats.py` | Định danh 50 ETF, tải giá từ Yahoo Finance, quy đổi EUR, tính 6 chỉ số thống kê (CAGR, Vol, MaxDD, Sharpe, Mom 6M, 30d trend). | Yahoo Finance $\rightarrow$ `etf_prices_eur.parquet`, `etf_returns.parquet` |
| **Simulation Engine** | `src/pipeline/simulation_engine.py` | Quản lý thời gian phiên giao dịch (Day $T$ vs Day $T-1$ Close), bước nhảy ngày (`step`, `jump`), giữ trạng thái `simulation_state.json`. | Ngày giao dịch $T$ $\rightarrow$ Ngày dữ liệu $T-1$, NAV telemetry |
| **Technical Agent** | `src/agents/technical.py` | Trích xuất 20 chỉ báo kỹ thuật, dự đoán xác suất ETF vượt trội `WORLD` sau 5 ngày bằng Random Forest. | Chuỗi giá lịch sử $\rightarrow$ `TechnicalSignal` (`composite_score` $\in [-1, 1]$) |
| **Macro & News Agent** | `src/agents/macro.py`<br>`src/pipeline/headline_audit.py`<br>`src/pipeline/headline_llm.py` | Phân tích văn bản Fed/ECB (Apel-Blix Grimaldi & Loughran-McDonald), cào & chấm điểm tin tức RSS, tổng hợp chỉ báo thị trường. | RSS Feeds + yfinance $\rightarrow$ `MacroBriefing` (`macro_regime`, `theme_macro_tilts`) |
| **Risk Manager Agent** | `src/agents/risk.py` | Kiểm tra ràng buộc MiFID II (tỷ trọng đơn lẻ, nhóm ngành, đòn bẩy, tiền mặt, số lệnh $\le 5$) và tính 95% Historical VaR/CVaR. | `proposed_weights` $\rightarrow$ `RiskEvaluation` (`is_approved`, `adjusted_weights`) |
| **Portfolio Manager** | `src/agents/portfolio.py` | Kết hợp tín hiệu 85% Technical + 15% Macro, lọc theo yêu cầu khách hàng, chọn tối đa 5 ETF và phân bổ tỷ trọng theo độ tin cậy. | Tech + Macro + Risk $\rightarrow$ `PortfolioProposal` (tối đa 5 lệnh + Memo + 5 ứng viên dự bị) |
| **Advisory Copilot** | `src/agents/advisory_copilot.py` | Tạo nhận định ngắn (2–3 câu) cho từng ETF khi người dùng tự chọn lệnh mua/bán ở chế độ **ADVISE**. | Tech + Macro + Action $\rightarrow$ `executive_mini_thesis` & `advise_conviction` |
| **HITL & Ledger** | `src/agents/human_loop.py`<br>`src/pipeline/portfolio_ledger.py` | Giao diện phê duyệt/phản biện `[A]/[C]/[M]/[R]`, hạch toán giao dịch, lưu `trade_history.json` và `portfolio_ledger.parquet`. | Lệnh đã duyệt $\rightarrow$ `LedgerSnapshot` & Audit Logs |

---

## 2. Giải thích Chi tiết Cơ chế Hoạt động của Từng Agent

### 2.1. Data Agent & Simulation Pipeline
- **Định danh vũ trụ (`src/pipeline/etf_universe.py`):** Lưu danh sách 50 `ETFMeta` (id, theme, ticker, ISIN, Yahoo symbol `yf_symbol`, tên đầy đủ, tiền tệ, hệ số đòn bẩy `leverage`, cờ `is_leveraged_or_short`).
- **Tải dữ liệu (`src/pipeline/data_loader.py`):**
  - Tải 3 năm giá lịch sử (`period="3y"`, `auto_adjust=False`) cho toàn bộ `yf_symbol` kèm tỷ giá `EURUSD=X`.
  - Nếu `etf.currency == "USD"`, quy đổi sang EUR bằng phép chia `series / eur_usd`; sau đó dùng `.ffill()` để lấp ngày nghỉ lễ và lưu ra `data/etf_prices_eur.parquet`, `data/etf_returns.parquet`, `data/etf_volatility.parquet`, `data/etf_correlation_matrix.csv`.
- **Neo thời gian chống nhìn trước (`src/pipeline/simulation_engine.py`):**
  - Hàm `resolve_dates(trading_date_str)` tìm ngày giao dịch gần nhất trong tập dữ liệu giá **nhỏ hơn hẳn** ngày $T$ để làm `as_of_market_date` ($T-1$). Mọi tính toán giá khớp lệnh và thống kê đều cắt dữ liệu tại `df.loc[:as_of_date]`.

---

### 2.2. Technical Analysis Agent (Random Forest Alpha)
Tệp nguồn: `src/agents/technical.py`

#### Cơ chế trích xuất đặc trưng (20 Features)
Với mỗi ETF có ít nhất 65 phiên giao dịch, hàm `extract_features_single_series()` tính toán 5 nhóm đặc trưng:
1. **Xu hướng đường trung bình (3 features):** `dist_sma20` ($P/\text{SMA}_{20}-1$), `dist_sma50` ($P/\text{SMA}_{50}-1$), `ema20_sma50_ratio`.
2. **Động lượng đa khung & gia tốc đảo chiều (5 features):** `roc_5d`, `roc_10d`, `roc_21d`, `roc_63d`, và `mom_accel_5_21` ($\text{ROC}_{5d} - \text{ROC}_{21d}$).
3. **Dao động & suy kiệt xu hướng (3 features):** `rsi_14` (Wilder RSI 14 ngày), `rsi_slope_3d` (độ dốc RSI 3 ngày chia 100), `macd_hist_norm` (MACD histogram chuẩn hóa theo giá).
4. **Biến động & dải Bollinger (5 features):** `realized_vol_20d`, `realized_vol_63d` (độ lệch chuẩn log-return năm hóa), `boll_bandwidth`, `boll_pct_b`, `boll_pct_b_delta` (biến thiên %B trong 3 ngày).
5. **Sức mạnh tương đối & Metadata (4 features):** `rel_roc21_vs_world`, `rel_roc63_vs_world` (vượt trội so với `WORLD`), `is_leveraged` (0/1), `theme_code` (mã hóa số nguyên của 20 theme).

#### Mô hình Machine Learning & Chuyển đổi Điểm số
- **Bài toán phân loại nhị phân (`train_rf_model()`):**
  - Nhãn mục tiêu: ETF có sinh lời vượt trội `WORLD` trong 5 phiên tiếp theo hay không:
    $$y_{i,t} = \mathbb{1}\left[\left(\frac{P_{i,t+5}}{P_{i,t}} - 1\right) - \left(\frac{P_{\text{WORLD},t+5}}{P_{\text{WORLD},t}} - 1\right) > 0\right]$$
  - Thuật toán: `RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=25, max_features='sqrt', random_state=42)` huấn luyện gộp (pooled panel) trên toàn bộ 50 ETF và lưu cache tại `data/rf_technical_model.joblib`.
- **Ánh xạ xác suất thành điểm số (`evaluate_etf_technical()`):**
  - Lấy xác suất lớp 1: $p = P(y=1 \mid X_t)$.
  - Chuyển về thang $[-1, +1]$: $\text{composite\_score} = 2p - 1$.
  - **Fast Reversal Tactical Guard (dòng 344–347):**
    - Nếu $\text{mom\_accel\_5\_21} < -8\%$ và $\text{score} > 0$: trừ phạt `-0.08` (giữ sàn `0.01`).
    - Nếu $\text{mom\_accel\_5\_21} > +8\%$ và $\text{score} > 0$: thưởng thêm `+0.05` (trần `1.0`).
  - Phân loại nhãn xu hướng: `BULLISH` ($p \ge 0.56$), `BEARISH` ($p \le 0.44$), `NEUTRAL` (còn lại).
  - Tự động sinh chuỗi lý do giải thích (`summary_reason`) và lưu kết quả theo ngày trong `_TECH_SIGNALS_CACHE`.

---

### 2.3. Macro & News Agent (Central Bank NLP + News + Market)
Tệp nguồn: `src/agents/macro.py`, `src/pipeline/headline_audit.py`, `src/pipeline/headline_llm.py`

Agent này tổng hợp 4 nguồn thông tin độc lập với bộ nhớ đệm TTL 15 phút (in-memory) và 30 phút (disk):

#### Trụ cột 1: Phân tích Diễn văn Ngân hàng Trung ương (Fed & ECB)
- Tự động cào RSS chính thức của **Fed** (`federalreserve.gov/feeds/press_monetary.xml`) và **ECB** (`ecb.europa.eu/rss/press.html`), lưu cache cục bộ (`central_bank_cache.json`, `ecb_central_bank_cache.json`), có văn bản dự phòng (fallback) nếu mất mạng.
- Chấm điểm định lượng bằng hàm `analyze_central_bank_text()` dựa trên 2 bộ từ điển học thuật kèm cửa sổ phủ định 3 từ (`NEGATION_WORDS`) và kiểm tra từ ghép (bigram):
  - **Apel & Blix Grimaldi (2014) Hawkish-Dovish Index:**
    $$\text{HD} = \frac{\text{Hawk} - \text{Dove}}{\text{Hawk} + \text{Dove} + 10^{-6}} \in [-1.0, +1.0]$$
  - **Loughran-McDonald (2011) Uncertainty %:** Tỷ lệ từ bất định (`LM_UNCERTAINTY`) trên tổng số token.
  - **Transatlantic Policy Spread:** $\text{Spread} = \text{Fed\_HD} - \text{ECB\_HD}$.

#### Trụ cột 2: Luồng Tin Tức Thời Gian Thực (3 Nguồn RSS + Backtest Fallback)
- Cửa sổ thời gian mặc định **5 ngày** (tối đa **30 ngày**), lọc nghiêm ngặt các bài báo có `pub_date` nằm trong $[T - \text{lookback}, T]$.
- Nếu $T$ cách hiện tại $< 3$ ngày, cào trực tiếp từ:
  - **Source A:** 4 truy vấn Google News RSS (Monetary Policy, Macro & Inflation, Geopolitics & Energy, Markets & Equities).
  - **Source B:** Yahoo Finance news của 12 mã đại diện (`SPY`, `QQQ`, `CSX5.L`, `SMH`, `GLD`, `BZ=F`, `XLE`, `URA`, `XLF`, `EEM`, `INDA`, `^VIX`).
  - **Source C:** CNBC Economy & CNBC Finance RSS.
- Nếu số tin thu thập $< 15$ (ví dụ khi backtest quá khứ), đọc lại từ `logs/news_headlines_audit.jsonl`; nếu vẫn thiếu thì gọi `generate_historical_backtest_headlines()` để tạo tin tức mô phỏng nhất quán từ biến động giá lịch sử 5 ngày của các ETF.
- **Chấm điểm tin tức (`analyze_headline_stream()`):**
  - **Tier 1 (Nếu có `GEMINI_API_KEY`):** Gửi tối đa 25 tiêu đề trong 1 batch tới `ChatGoogleGenerativeAI` với Structured Output Pydantic (`HeadlineStreamAnalysis`).
  - **Tier 2 (Deterministic Fallback):** Đếm từ điển `LM_POSITIVE` / `LM_NEGATIVE` và cộng/trừ `±0.08` cho từng cụm ngành khớp từ khóa (`THEME_KEYWORDS`), giới hạn trong $[-0.30, +0.30]$.

#### Trụ cột 3: Chỉ báo Thị trường Định lượng (`fetch_market_macro_indicators()`)
- Tải 5 ngày gần nhất từ `yfinance` cho 6 chỉ số: **VIX** (`^VIX`), **US10Y** (`^TNX`), **DXY** (`DX-Y.NYB`), **BRENT** (`BZ=F`), **GOLD** (`GC=F`), **EURUSD** (`EURUSD=X`).

#### Trụ cột 4: Tổng hợp Chế độ Vĩ mô (Regime) & Độ nghiêng Ngành (Theme Tilts)
- **Phân loại Regime (dòng 916–934):**
  - `RISK_OFF` (sentiment `-0.40`): nếu $\text{VIX} > 22$, hoặc ($\max(\text{Fed\_HD}, \text{ECB\_HD}) > 0.4$ và $\text{US10Y} > 4.6$), hoặc `news_regime == "HEADLINE_PANIC"`.
  - `RISK_ON` (sentiment `+0.50`): nếu $\text{VIX} < 16$, $\max(\text{Fed\_HD}, \text{ECB\_HD}) \le 0.25$, và `headline_sentiment >= 0`.
  - `NEUTRAL` (sentiment `+0.15`): các trường hợp còn lại.
- **Tính `theme_macro_tilts` cho 7 cụm ngành** (`Technology`, `European Equities`, `Emerging Markets`, `Energy & Commodities`, `Precious Metals`, `Defensive Sectors`, `Digital Assets`):
  $$\text{FinalTilt}_k = \text{clip}\Big(\text{StructuralTilt}_k + 0.35 \times \text{HeadlineTilt}_k,\; -1.0,\; +1.0\Big)$$

---

### 2.4. Risk Manager Agent (MiFID II Compliance Gate)
Tệp nguồn: `src/agents/risk.py`

Đóng vai trò "người gác cổng" tuân thủ nội bộ theo 3 hồ sơ rủi ro MiFID II:

| Tham số ràng buộc | `CONSERVATIVE` | `MODERATE` (Mặc định) | `AGGRESSIVE` |
| :--- | :---: | :---: | :---: |
| Tỷ trọng tối đa 1 ETF (`max_single_weight`) | 12% | 18% | 20% |
| Tỷ trọng tối đa 1 Theme (`max_theme_weight`) | 25% | 35% | 35% |
| Tổng đòn bẩy / bán khống (`max_leveraged_total`) | 0% | 5% | 15% |
| Đòn bẩy tối đa 1 mã (`max_single_leveraged`) | 0% | 5% | 8% |
| Đệm tiền mặt tối thiểu (`min_cash_buffer`) | 20% | 10% | 5% |
| Mục tiêu Biến động năm (`max_volatility_target`) | 12% | 18% | 28% |
| Số lệnh tối đa mỗi phiên (`max_daily_orders`) | 5 | 5 | 5 |

- **Kiểm tra (`evaluate_portfolio()`):** Kiểm tra lần lượt 6 điều kiện cứng (số lệnh $\le 5$, tổng đầu tư $\le 100\%$, đệm tiền mặt, trần 1 mã, trần đòn bẩy, trần nhóm ngành). Nếu có bất kỳ vi phạm nào (`len(violations) > 0`), gán `is_approved = False` và gọi `auto_rebalance_to_limits()` để cắt gọt trọng số về vùng hợp lệ.
- **Đo lường rủi ro đuôi (`compute_portfolio_var()`):** Dùng ma trận lợi nhuận lịch sử `data/etf_returns.parquet` tính lợi nhuận danh mục $r_p = R \cdot w$, từ đó suy ra **Annualized Volatility**, **1-Day 95% Historical VaR** (phân vị 5%) và **CVaR / Expected Shortfall** (trung bình các ngày tệ hơn phân vị 5%).

---

### 2.5. Portfolio Manager Agent (Synthesis & Conviction Sizing)
Tệp nguồn: `src/agents/portfolio.py`

Quy trình ra quyết định của `construct_portfolio()` gồm 7 bước:
1. **Phân tích ý kiến khách hàng (`parse_user_arguments()`):** Quét chuỗi văn bản `user_arguments` bằng từ khóa để xác định danh sách loại trừ (`excluded_tickers`), ưu tiên (`boosted_tickers`), cấm đòn bẩy (`avoid_leveraged`) và tăng đệm tiền mặt (`+8%`).
2. **Tính điểm tin cậy (`compute_conviction_scores()`):**
   - Ánh xạ 20 theme của `ETF_UNIVERSE` về 7 cụm ngành vĩ mô thông qua từ điển `THEME_NORM_MAP`.
   - Phối trộn **85% Technical + 15% Macro**:
     $$\text{Conviction}_i = \text{clip}\big(0.85 \times \text{TechScore}_i + 0.15 \times \text{MacroTilt}_{\text{cluster}(i)} + 0.30 \cdot \mathbb{1}_{\text{boosted}},\; -1.0,\; +1.0\big)$$
3. **Đặt Đệm tiền mặt động & Quyền dùng đòn bẩy:** Thay đổi theo cặp `(risk_profile, macro_regime)`. Ví dụ ở `MODERATE`: `RISK_ON` lấy 8% cash (cho phép đòn bẩy), `NEUTRAL` lấy 10% (cấm đòn bẩy), `RISK_OFF` lấy 12% (cấm đòn bẩy).
4. **Chọn 4 ETF tốt nhất + Vị trí số 5 (Defensive Pool):**
   - Chọn 4 ETF có điểm Conviction cao nhất sau khi lọc các mã bị cấm / quá rủi ro.
   - Với vị trí thứ 5: Nếu ở chế độ `RISK_OFF`, `STAGFLATION`, hoặc hồ sơ `CONSERVATIVE`, hệ thống chọn ETF có Conviction $\ge 0$ cao nhất từ **Defensive Pool** (`EUR GOVT BOND`, `GLOBAL AGG BOND`, `US TREASURY 20Y`, `WORLD MIN VOL`, `STAPLES`, `HEALTH CARE`, `GOLD`, `OVERNIGHT CASH`). Nếu tất cả đều âm thì chọn `OVERNIGHT CASH`. Nếu ở `RISK_ON`/`NEUTRAL`, chọn tiếp ETF xếp hạng cao kế tiếp.
5. **Phân bổ tỷ trọng theo độ tin cậy (Conviction-Weighted Sizing):**
   - Dịch chuyển điểm để dương hóa (`shift = max(0, -min_c + 0.05)`), chia vốn khả dụng tỷ lệ thuận với điểm số dương, kẹp trong khoảng $[5\%, \text{max\_single\_cap}]$, rồi chuẩn hóa lại nếu vượt vốn khả dụng.
6. **Kiểm duyệt vòng kín với Risk Manager:** Gọi `risk_manager.evaluate_portfolio(raw_weights)`. Nếu bị từ chối, nhận `adjusted_weights` và kiểm duyệt lại.
7. **Tạo lệnh, Memo & 5 Ứng viên dự bị (Rank 6–10):** Xuất danh sách tối đa 5 `OrderItem` (hiện luôn gắn `action="BUY"`), ghép chuỗi `executive_memo` và đóng gói `alternative_candidates` cho tính năng đổi mã (`Swap`).

---

### 2.6. Advisory Copilot Agent (Mode Advise Mini-Thesis)
Tệp nguồn: `src/agents/advisory_copilot.py`

- Chỉ dùng trong **Mode Advise** khi người dùng tự chọn 5 slot ETF và hành động `BUY` / `SELL` trên Dashboard.
- Tính `advise_conviction = 0.85 * composite_score + 0.15 * macro_tilt`.
- Dùng câu lệnh điều kiện `if/elif/else` theo `action`, `trend`, `rsi_14`, và `macro_tilt` để ghép ra một đoạn **Mini-Thesis gồm 3 câu** (1 câu kỹ thuật + 1 câu vĩ mô + 1 câu lưu ý rủi ro).

---

### 2.7. Human-in-the-Loop (HITL) & Portfolio Ledger
Tệp nguồn: `src/agents/human_loop.py`, `src/pipeline/portfolio_ledger.py`, `src/orchestration/graph.py`

- **HumanInTheLoopAgent (luồng CLI LangGraph):**
  - Nếu `service_model == "MANDATE"`: tự động khớp lệnh vào sổ cái (`PortfolioLedger`) và ghi log `MANDATE_EXECUTION`.
  - Nếu `service_model == "ADVISE"`: hiển thị Memo, lệnh, báo cáo rủi ro và chờ người dùng chọn `[A]` Approve, `[C]` Challenge (nhập lập luận để `PortfolioManagerAgent` tính lại), `[M]` Modify (chỉnh sửa có kiểm duyệt lại rủi ro), hoặc `[R]` Reject (giữ 100% tiền mặt).
- **PortfolioLedger:**
  - Theo dõi `self.cash`, `self.positions`, `self.trade_history` (lưu `data/trade_history.json`), và `self.snapshots` (lưu `data/portfolio_ledger.parquet` + `logs/portfolio_ledger_audit.jsonl`).
  - Hỗ trợ tính giá trị thị trường hiện tại `mark_to_market()`, ghi nhận snapshot cuối ngày `record_daily_snapshot()`, và thực thi tái cân bằng `execute_rebalancing()`.

---

## 3. Báo cáo Kiểm toán: Toàn bộ Lỗi & Thiếu sót Hệ thống

Qua rà soát trực tiếp toàn bộ mã nguồn và đối chiếu với quy chế chính thức (`CommonQuestions_QDC_Fall2026.pdf`, `20261027 QTEM Data Challenge - Belfius session.pdf`), hệ thống hiện có **11 nhóm lỗi & thiếu sót quan trọng** được phân tầng ưu tiên dưới đây.

---

### 3.1. Nhóm P0 — KHẨN CẤP (Ảnh hưởng trực tiếp phiên giao dịch 07/12)

#### Lỗi #1: Sai Sàn Giao Dịch, Lỗi Quy Đổi Tiền Tệ GBX (Lệch giá ~100 lần!) và Sai Mã ETF/ISIN
- **Vị trí:** `src/pipeline/etf_universe.py` (dòng 18–82), `src/pipeline/data_loader.py` (dòng 29–39).
- **Quy chế chính thức QDC (FAQ Q2 & Q10):**
  - **47/50 ETF** khớp lệnh theo giá đóng cửa trên sàn **Xetra (Deutsche Börse, `.DE`) bằng EUR**.
  - Ngoại lệ duy nhất: `BEL 20` trên **Euronext Brussels (`.BR`)**; `COPPER LVG` và `PALLADIUM LVG` trên **Euronext Milan (`.MI`)**.
  - **Tất cả 50 mã đều niêm yết bằng EUR — không áp dụng bất kỳ tỷ giá quy đổi FX nào.**
- **Lỗi nghiêm trọng phát hiện trong code & dữ liệu `etf_prices_eur.parquet`:**
  1. **4 ETF bị lệch giá ~100 lần và sai ngoại tệ (GBX xu Anh bị chia nhầm cho tỷ giá EUR/USD):** Trên sàn London (`.L`), các mã này niêm yết bằng **GBX (pence = 1/100 GBP)**, nhưng `etf_universe.py` gắn `currency="USD"` và `data_loader.py` chia cho `EURUSD=X`:
     | # | Ticker | Mã Yahoo đang dùng | Giá trong parquet (EUR) | Giá thực tế ước tính | Hậu quả nếu đặt lệnh theo số cổ phiếu |
     | :---: | :--- | :---: | :---: | :---: | :--- |
     | 33 | `GOLD` | `SGLN.L` | **€4,808.43** | ~€48 | Đặt mua €1,800 $\rightarrow$ ra `0.37` cp thay vì `37` cp (**hụt 100 lần!**) |
     | 13 | `CYBERSEC` | `ISPY.L` | **€3,228.37** | ~€32 | Hụt số cổ phiếu **100 lần!** |
     | 27 | `OIL & GAS E&P` | `SPOG.L` | **€2,287.21** | ~€23 | Hụt số cổ phiếu **100 lần!** (Đã thấy rõ ở `trade_history.json` dòng 16!) |
     | 29 | `CLEAN ENERGY` | `INRG.L` | **€568.37** | ~€6 | Hụt số cổ phiếu **100 lần!** |
  2. **Sai hoàn toàn sản phẩm ETF / Sai ISIN so với danh sách Belfius:**
     - **#29 `CLEAN ENERGY`:** Danh sách chính thức là **`IE00BK5BCH80` — L&G Clean Energy UCITS ETF (Xetra)**. Code gõ nhầm ISIN thành `IE00BKSBCH80` (chữ `S` thay số `5`) và trỏ nhầm sang `INRG.L` (**iShares Global Clean Energy** — sai hẳn tổ chức phát hành và rổ cổ phiếu!).
     - **#37 `US TREASURY 20Y`:** Danh sách chính thức là **`LU1407890620` — Amundi US Treasury Bond Long Dated (Xetra)**. Code trỏ nhầm sang `DTLA.L` (**iShares $ Treasury Bond 20+yr** — sai hẳn ETF!).
     - **#17 `QUANTUM`:** Danh sách chính thức là **VanEck Quantum Computing (`IE0007Y8Y157`, Xetra)**, nhưng code đặt tên nhầm thành "Defiance Quantum Computing" và lấy mã `QNTM.L`.
  3. **21/50 ETF đang lấy giá từ sai sàn** (`.L` London, `.PA` Paris, `.AS` Amsterdam, `.SW` Thụy Sĩ thay vì `.DE` Xetra và `.MI` Milan cho `COPPER LVG`, `PALLADIUM LVG`), làm sai lệch giá khớp T-1 và sai ngày nghỉ lễ giữa các sàn.
- **Cách sửa:** Ánh xạ lại toàn bộ 50 `yf_symbol` sang đúng mã Xetra (`.DE`), Brussels (`.BR`), Milan (`.MI`) khớp 100% với 50 ISIN chính thức, đổi tất cả `currency` sang `"EUR"`, bỏ phép chia `EURUSD=X`, và tải lại toàn bộ dữ liệu giá.

---

#### Lỗi #2: Lỗi "Silent Liquidation", Lệnh SELL bị Nuốt Mất & Vi phạm Luật 5 Lệnh/Ngày
- **Vị trí:** `src/agents/portfolio.py` (dòng 183, 356–365) & `src/pipeline/portfolio_ledger.py` (dòng 224–300).
- **Quy chế chính thức QDC (FAQ Q5, Q7, Q9):**
  - Tối đa **5 lệnh/ngày** tính gộp **cả BUY và SELL** ($\text{Count}(\text{BUY}) + \text{Count}(\text{SELL}) \le 5$).
  - Tiền mặt không được âm; tiền bán trong ngày có thể dùng để mua trong ngày; lệnh vượt quá tiền mặt sẽ bị tự động cắt giảm từ lệnh mua cuối danh sách.
- **3 lỗi chồng chéo trong code:**
  1. **Portfolio Agent bỏ quên danh mục đang nắm giữ:** `construct_portfolio()` nhận `current_holdings` nhưng không hề sử dụng; luôn xuất ra 5 lệnh `action="BUY"`. Nếu đang giữ 5 ETF từ phiên 07/12 mà đến phiên 10/12 muốn đổi sang 5 ETF mới, nộp 5 lệnh BUY sẽ bị hủy sạch vì tiền mặt $\approx 0$, còn nộp 5 SELL + 5 BUY = 10 lệnh thì vi phạm luật!
  2. **Silent Liquidation trong `portfolio_ledger.py` (dòng 226–231):** Tự động `.pop()` xóa sạch các ETF cũ không có trong danh sách mua mới và cộng tiền vào `self.cash` mà **không hề ghi nhận lệnh SELL** vào `trade_history.json` (hiện có **0 lệnh SELL** trong toàn bộ lịch sử!).
  3. **Bug nuốt lệnh SELL tường minh (`portfolio_ledger.py` dòng 227 vs 234–245):**
     ```python
     # Dòng 227: Xóa trước vị thế nếu nó nằm trong sell_orders!
     if tkr not in target_buy_tickers or any(o["ticker"] == tkr for o in sell_orders):
         ...
         self.positions.pop(tkr, None)
     # Dòng 239-241: Ngay sau đó vòng lặp SELL tìm vị thế vừa bị xóa -> không thấy -> bỏ qua!
     current_pos = self.positions.get(tkr)
     if not current_pos or current_pos.shares <= 1e-4:
         continue
     ```
     Hậu quả: Dù người dùng ở Mode Advise chọn lệnh `SELL` tường minh, lệnh đó vẫn **không bao giờ được ghi vào `trade_history`**!
  4. **Công thức tính `self.cash` sai ở dòng 300:** `self.cash = max(0.0, prev_nav - total_allocated)` giả định toàn bộ tài sản cũ đều bị bán hết, thay vì trừ tiền mua vào `self.cash` khả dụng sau khi thực hiện các lệnh SELL thực tế.
- **Cách sửa:** Xây dựng **Portfolio Transition / Net Rebalancing Engine**: so sánh `target_weights` với `current_holdings`, tính $\Delta w_i$, chọn tối đa 5 lệnh (ưu tiên SELL các vị thế suy yếu trước để giải phóng tiền mặt, sau đó BUY các vị thế mới tốt nhất trong phạm vi $\text{SELL} + \text{BUY} \le 5$, giữ nguyên `HOLD` các mã còn tốt không tốn slot lệnh). Sửa triệt để `execute_rebalancing()` để chỉ thanh lý những mã có lệnh SELL tường minh và kiểm soát $\text{Cash} \ge 0$.

---

#### Lỗi #3: Dữ liệu Giá Lỗi Thời (Chậm 2 Tuần) & Rủi Ro `auto_adjust=False`
- **Vị trí:** `data/etf_prices_eur.parquet`, `src/pipeline/data_loader.py` (dòng 17).
- **Vấn đề:**
  - Hôm nay là **04/12/2026**, nhưng `etf_prices_eur.parquet` chỉ có dữ liệu đến **20/11/2026** (thiếu 10 phiên giao dịch gần nhất). Để ra quyết định cho phiên **Thứ Hai 07/12/2026**, hệ thống bắt buộc phải có giá đóng cửa của **Thứ Sáu 04/12/2026**.
  - `data_loader.py` dùng `auto_adjust=False`: dễ tái diễn lỗi chia tách chứng chỉ quỹ như sự cố `EURO BANKS` bị `-98.9%` trước đây. Lưu ý: để **khớp lệnh live** ta cần giá đóng cửa thực tế (`Close`), nhưng để **tính return/feature cho ML** ta cần giá đã điều chỉnh chia tách (`Adj Close` hoặc xử lý split sạch sẽ).
  - Server FastAPI chưa có cơ chế tự làm mới (`POST /api/data/refresh`) để kéo giá mới nhất trước mỗi phiên giao dịch tháng 12.

---

### 3.2. Nhóm P1 — NGHIÊM TRỌNG (Lookahead Bias & Lỗi logic toán học)

#### Lỗi #4: Lookahead Bias (Rò rỉ Dữ liệu Tương lai) tại 4 Điểm Khác Nhau
Dù tài liệu tuyên bố "Strictly Zero-Lookahead", kiểm toán mã nguồn cho thấy **4 nguồn rò rỉ dữ liệu tương lai** khi backtest / mô phỏng:
1. **Technical Agent (`src/agents/technical.py`, dòng 157–201):** `train_rf_model()` huấn luyện Random Forest trên toàn bộ lịch sử đến `2026-11-20` với nhãn `shift(-5)`. Khi chạy mô phỏng cho các ngày tháng 10–11, mô hình đã biết trước giá tương lai. *(Cần áp dụng Expanding Walk-Forward: chỉ train đến $T-6$ để dự đoán ngày $T$).*
2. **Risk Agent (`src/agents/risk.py`, dòng 89–94 & 268–286):** `self.returns_df` tải toàn bộ `data/etf_returns.parquet` mà **không cắt theo `as_of_date`**. VaR/CVaR của ngày 26/10 đang bị tính bằng lợi nhuận của tháng 11.
3. **Macro Agent — Fed, ECB & Market Indicators (`src/agents/macro.py`, dòng 164, 251, 646, 889–908):** Cả `fetch_live_fed_communication()`, `fetch_live_ecb_communication()`, và `fetch_market_macro_indicators()` (VIX, US10Y, DXY, BRENT...) đều kéo số liệu **LIVE hôm nay**, hoàn toàn bỏ qua `reference_date`.
4. **Macro Agent — Disk Cache không kiểm tra ngày (`src/agents/macro.py`, dòng 413–425):** Khi đọc `data/news_headlines_cache.json`, code chỉ kiểm tra tuổi file `< 1800s` (30 phút) rồi trả về ngay mà **không kiểm tra xem ngày lưu trong cache có khớp `reference_date` không**! Nếu chạy live trước rồi chuyển sang backtest quá khứ trong vòng 30 phút, tin tức của ngày hôm nay sẽ rò rỉ vào quá khứ.

---

#### Lỗi #5: Các Lỗi Logic Toán Học & Chi Tiết Trong Risk, Portfolio, Technical và Copilot

| # | Tệp & Dòng | Lỗi cụ thể | Tác động |
| :-: | :--- | :--- | :--- |
| **5a** | `src/agents/risk.py`<br>L231–266 | `auto_rebalance_to_limits()` **không hề cắt giới hạn Theme Cap (`max_theme_weight`)** dù docstring tuyên bố có làm. | Nếu 3 ETF cùng nhóm vượt 35% (ví dụ 45%), sau khi tự điều chỉnh vẫn bị `REJECTED` nhưng Portfolio Agent vẫn xuất lệnh vi phạm! |
| **5b** | `src/agents/risk.py`<br>L277–284 | `sub_ret.dot(w_vec)` không xử lý `NaN` của các ETF mới thành lập (`GOLD MINERS` 24 phiên, `QUANTUM` 391 phiên, `BITCOIN` 431 phiên). | Nếu danh mục chứa các mã này, `port_daily_ret` có nhiều `NaN` $\rightarrow$ `np.percentile(..., 5)` trả về **`NaN`**, làm hỏng chỉ số VaR/CVaR và gây lỗi JSON API! |
| **5c** | `portfolio.py` L219 vs `risk.py` L40 vs `server.py` L387 | **Xung đột thông số Cash Buffer:** `MODERATE + RISK_ON` trong `portfolio.py` đặt `base_cash = 0.08` (8%), trong khi `risk.py` yêu cầu `min_cash_buffer = 0.10` (10%); còn `server.py` (Advise) lại hardcode `0.12` (Moderate) và `0.08` (Aggressive). | Portfolio Agent tự kích hoạt vi phạm rủi ro ở trạng thái RISK_ON; chế độ Advise và Mandate áp dụng chuẩn tiền mặt khác nhau. |
| **5d** | `advisory_copilot.py` L61 & `portfolio.py` L403 | Gọi `macro_briefing.theme_macro_tilts.get(theme, 0.0)` **trực tiếp mà không qua `THEME_NORM_MAP`**. | Vì `ETF_UNIVERSE` có 20 tên theme (vd `"Equity / Tech"`, `"Financials"`) còn `theme_macro_tilts` chỉ có 7 key (vd `"Technology"`), nên **`macro_tilt` trong Mode Advise và bảng Runner-up gần như LUÔN BẰNG `0.0`**! |
| **5e** | `portfolio.py`<br>L122–143 | **Ánh xạ sai bản chất trong `THEME_NORM_MAP`:**<br>• `"global equity (benchmark)"` $\rightarrow$ `"European Equities"` (MSCI World có ~70% cổ phiếu Mỹ!).<br>• `"leveraged & inverse"` $\rightarrow$ `"Technology"` (áp dụng tilt của Tech cho cả `COPPER LVG`, `PALLADIUM LVG`, `STOXX SHORT`, `S&P 500 SHORT`!). | `STOXX SHORT` (-2x châu Âu) và `S&P 500 SHORT` (-1x Mỹ) nhận sai hoàn toàn hướng vĩ mô (đáng lẽ ETF bán khống phải **đảo dấu** tilt của tài sản cơ sở!). |
| **5f** | `portfolio.py`<br>L63–72 | `parse_user_arguments()` chỉ kiểm tra có chứa chữ `"tech"`, `"crypto"`, `"leverage"` hay không rồi **tự động LOẠI TRỪ (exclude)**, không kiểm tra từ phủ định (`no`, `avoid`, `exclude`). | Nếu người dùng gõ *"I want more tech and crypto"*, hệ thống sẽ hiểu ngược thành **cấm toàn bộ Tech và Crypto**! |
| **5g** | `human_loop.py`<br>L104 & L281 | Truyền `"weight": o["target_weight_pct"]` (dạng phần trăm `18.0`) thay vì thập phân `0.18` vào `execute_rebalancing()`, nơi `portfolio_ledger.py` L270 nhân `target_weight * prev_nav`. | Nếu `amount` bị thiếu hoặc bằng 0, giá trị đặt mua sẽ bị nhân lên **1800% NAV**! |
| **5h** | `technical.py`<br>L254 & L435 | `retrain_if_new_data(prices_df)` không truyền `prices_df` vào `train_rf_model()` (đọc lại file mặc định) và không xóa `_TECH_SIGNALS_CACHE` sau khi retrain. | Model mới train xong nhưng hệ thống vẫn có thể trả ra tín hiệu cũ nằm trong cache RAM. |
| **5i** | `portfolio.py`<br>L239 | Biến `defensive_themes` khai báo sai tên theme so với `ETF_UNIVERSE` và không bao giờ được sử dụng (dead code). | Trong hồ sơ `CONSERVATIVE`, hệ thống không thực sự ưu tiên nhóm phòng thủ ở 4 vị trí đầu mà chỉ loại trừ crypto/đòn bẩy. |

---

### 3.3. Nhóm P2 — KIẾN TRÚC & BẢN CHẤT AGENTIC AI

#### Lỗi #6: Đứt gãy Kiến trúc (Dual Architecture) — FastAPI Bỏ Qua Hoàn Toàn LangGraph
- **Vị trí:** `src/api/server.py` vs `src/orchestration/graph.py`.
- **Vấn đề:**
  - `graph.py` xây dựng LangGraph `StateGraph` gồm 6 node và gọi `log_event()` ghi toàn bộ quyết định vào `logs/qdc_audit_trail.jsonl`.
  - Tuy nhiên, Web Cockpit (`server.py`, endpoint `/api/rebalance` và `/api/execute`) **không gọi LangGraph và không gọi `log_event()`**. Toàn bộ lịch sử tương tác trên giao diện web không được lưu vào audit trail để làm minh chứng cho AI Appendix.
  - Ngoài ra, trong `graph.py` (dòng 94 & 171), `macro_node` chỉ lưu chuỗi text `executive_summary` vào state, buộc `portfolio_manager_node` phải gọi lại `evaluate_macro_agent()` lần thứ 2 (dư thừa).

#### Lỗi #7: Bản chất "Agentic AI" Còn Mỏng, Model LLM Cũ & Nội Dung Hardcode
- **Model LLM lỗi thời (`macro.py` L771, `headline_llm.py` L79):** Hardcode mặc định `gemini-1.5-flash` (đã deprecated trên Gemini API, dễ gây lỗi 404 khiến hệ thống âm thầm rơi xuống Fallback từ điển mà người dùng không hay biết). Nên chuyển mặc định sang `gemini-2.5-flash` (hoặc cấu hình động qua `.env`) và ghi rõ trạng thái `LLM_ACTIVE` vs `FALLBACK` lên giao diện.
- **Chế độ `STAGFLATION` không bao giờ xảy ra (`macro.py` L915–934):** Dù `portfolio.py` và `server.py` đều có nhánh xử lý `STAGFLATION`, hàm `evaluate_macro_agent()` chỉ có 3 nhánh `RISK_OFF`, `RISK_ON`, `NEUTRAL`.
- **Nội dung Vĩ mô bị Hardcode cứng (`server.py` L650–655):** 4 đoạn phân tích `central_bank_sectors` ("Interest Rates & Inflation", "Corporate Growth & Credit", "Energy & Green Transition", "Trade, FX & Global Spreads") là chuỗi tĩnh cố định, không thay đổi theo thời gian hay diễn biến thị trường.
- **Template tĩnh thay cho suy luận LLM:** `executive_memo` (`portfolio.py`), `natural_summary` (`server.py`), và `executive_mini_thesis` (`advisory_copilot.py`) đều là chuỗi `f-string` cố định; chưa có vòng phản biện thực sự giữa các Agent (ví dụ Risk Agent phản biện bằng ngôn ngữ tự nhiên để Portfolio Agent điều chỉnh có lý do) và chưa log `prompt`/`response`/`token_usage` phục vụ AI Appendix của QDC.

#### Lỗi #8: Các Lỗi Kỹ Thuật Ở Server & Simulation Engine
- **Cache key thiếu tham số (`server.py` L339):** `cache_key` chỉ gồm `t_date`, `as_of_date`, `risk_profile`, `mode`, và `len(_ledger.positions)`. Thiếu `user_arguments` (nhập yêu cầu khác vẫn trả kết quả cũ trong 10 phút!) và thiếu danh sách mã đang giữ (đổi từ 5 mã A sang 5 mã B thì `len` vẫn là 5).
- **Lệch đơn vị phần trăm (`server.py` L633–634 & L736):** `leveraged_weight_pct` nhân `* 100` (ra `5.0`), trong khi `cash_buffer_pct` không nhân `* 100` (ra `0.10` thay vì `10.0`).
- **Tự thêm ngày Thứ Bảy / Chủ Nhật (`simulation_engine.py` L78–86):** Vòng lặp `cur_date += timedelta(days=1)` đẩy cả cuối tuần vào `available_trading_dates`.
- **Rủi ro tụt NAV về chỉ còn tiền mặt (`simulation_engine.py` L243–244):** `if df.empty or self.as_of_market_date not in df.index: return self.ledger.cash` — nếu `as_of_market_date` không khớp chính xác index của `df`, hàm trả về chỉ `self.ledger.cash` (bỏ quên toàn bộ giá trị ETF đang nắm giữ!).

---

### 3.4. Nhóm P3 — THIẾU SÓT CHIẾN LƯỢC THI ĐẤU QDC

#### Thiếu sót #9: Cash Drag (Lãng phí Lãi suất 0% trên Tiền mặt Nhàn rỗi)
- **Quy chế QDC (FAQ Q6):** Tiền mặt nhàn rỗi hưởng **0% lãi suất**; để hưởng lãi suất tiền gửi qua đêm (€STR), đội thi có thể phân bổ vào `OVERNIGHT CASH` (`LU1190417599`, `XEON.DE`).
- **Thực trạng:** Risk Manager và Portfolio Manager đang bắt giữ **5%–20% tiền mặt chết** (€500–€2,000), chịu thiệt hại cơ hội so với các đội tận dụng `OVERNIGHT CASH`. Cần tùy chọn tự động quét phần đệm tiền mặt dư (khi còn dư slot trong 5 lệnh) vào `OVERNIGHT CASH`.

#### Thiếu sót #10: Bẫy Ngày Chốt Cổ Tức (Ex-Dividend Trap)
- **Quy chế QDC (FAQ Q11):** **Cổ tức KHÔNG được cộng vào tiền mặt**, danh mục chỉ định giá theo giá đóng cửa. Do đó, nếu nắm giữ một ETF phân phối cổ tức (**Distributing — `Dist`**) đúng ngày giao dịch không hưởng quyền trong giai đoạn **07–21/12**, giá ETF sẽ rớt đúng bằng tỷ suất cổ tức và đội thi mất trắng khoản tiền đó!
- **Các ETF dạng `Dist` trong vũ trụ 50 ETF cần gắn cờ cảnh báo:**
  - `BEL 20` (`FR0000021842`), `NASDAQ INCOME` (`IE000U9J8HX9`), `CHINA LC` (`IE00B02KXK85`), `BRAZIL` (`IE00B0M63516`), `HIGHY BOND` (`LU1109942653`), `US TREASURY 20Y` (`LU1407890620`), `EUR GOVT BOND` (`IE00B4WXJJ64`), và `DIVIDEND LEADERS` (`NL0011683594`).
- **Cần bổ sung:** Thêm trường `distribution_policy` (`ACC` / `DIST`) vào `ETFMeta` và cảnh báo tự động trong Risk Agent cho lịch chia cổ tức tháng 12 (nhiều quỹ UCITS chia cổ tức quý 4 vào giữa tháng 12!).

#### Thiếu sót #11: Thiếu Công cụ Xuất Lệnh Chuẩn Form Belfius & Trình Xuất AI-Use Appendix
- Để giảm sai sót thủ công trước hạn nộp (dự kiến trước 14:00 CET các ngày **07, 10, 14, 17, 21/12**), cần bổ sung:
  1. **Belfius Order Ticket Exporter:** Xuất bảng kiểm tra chính xác: `Action (BUY/SELL)`, `Ticker`, `ISIN`, `Exchange`, `T-1 Close Price (EUR)`, `Amount (EUR)`, `Fractional Units`, `Post-trade Cash >= 0`, `Total Orders <= 5`.
  2. **AI-Use Appendix Logger:** Tự động lưu cặp `(AI Proposal, LLM Prompt/Response, Human Decision, Override Reason)` của từng phiên vào file markdown/JSON để đính kèm Báo cáo Cuối kỳ (hạn **17/01/2027**).

---

## 4. Lộ trình Khắc phục Ưu tiên trước Giao dịch Live

```
 [04/12 - 06/12: TRƯỚC PHIÊN LIVE ĐẦU TIÊN 07/12]  ──►  Giai đoạn 1 (P0): Sửa sống còn
   [ ] 1. Chuẩn hóa 50 yf_symbol sang đúng Xetra (.DE) / Brussels (.BR) / Milan (.MI) (tất cả EUR),
          sửa nhầm ISIN/ETF của CLEAN ENERGY, US TREASURY 20Y, QUANTUM.
   [ ] 2. Tải lại dữ liệu giá mới nhất đến hết phiên Thứ Sáu 04/12/2026 & kiểm tra không còn giá lỗi GBX.
   [ ] 3. Xây dựng Net Rebalancing Engine (BUY + SELL <= 5, không Silent Liquidation, sửa bug nuốt SELL).
   [ ] 4. Gắn cờ ETF Distributing (Ex-Dividend Guard) & kiểm tra lịch chia cổ tức 07-21/12.

 [08/12 - 20/12: TRONG KỲ THI ĐẤU & TỐI ƯU HÓA]     ──►  Giai đoạn 2 (P1): Chuẩn hóa định lượng
   [ ] 5. Loại bỏ 4 nguồn Lookahead Bias (Walk-forward RF đến T-6, Risk cắt theo as_of_date,
          Macro disk cache theo reference_date).
   [ ] 6. Sửa bug toán học: Theme Cap trong auto_rebalance, xử lý NaN trong VaR, đồng bộ min_cash_buffer,
          đưa THEME_NORM_MAP vào Advisory Copilot & sửa ánh xạ WORLD / Leveraged & Inverse.
   [ ] 7. Sửa parse_user_arguments() (phân biệt thích vs cấm) và đơn vị cash_buffer_pct / weight.

 [22/12 - 15/01: HOÀN THIỆN BÁO CÁO CUỐI KỲ 17/01]  ──►  Giai đoạn 3 (P2 & P3): Chuẩn QuantumBlack
   [ ] 8. Đấu nối FastAPI trực tiếp vào LangGraph StateGraph & ghi đầy đủ qdc_audit_trail.jsonl.
   [ ] 9. Nâng cấp LLM lên gemini-2.5-flash cho Macro/Portfolio Memo/Copilot + lưu log cho AI Appendix.
   [ ] 10. Bổ sung Overnight Cash Sweep & Belfius Order Form Exporter.
```
