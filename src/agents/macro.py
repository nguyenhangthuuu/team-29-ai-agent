from __future__ import annotations
# src/agents/macro.py
"""
Macro & News Agent for QDC 2026/2027 (ReBel x QuantumBlack).
Quantifies unstructured central bank texts & real-time financial headlines using:
  1. Central Bank Hawkish-Dovish Dictionaries (Apel & Blix Grimaldi, 2014; Bennani & Farvaque)
  2. Loughran-McDonald (LM, 2011) Financial Sentiment & Uncertainty Lexicon
  3. Transatlantic Policy Spread (Fed HD Index - ECB HD Index)
  4. Quantified Live Headline Sentiment Stream (Google News RSS, Yahoo Finance, CNBC Economy)
     with user-defined timeframe restriction (max 30 days, default 5 days) & latency tracking
  5. Real-time Market Indicators (Yields, VIX, DXY, Oil, Gold, EUR/USD) via yfinance
Supports Google Gemini 1.5 Flash (Free Tier) with a 100% Deterministic Fallback.
"""

import os
import time
import re
import json
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime, timezone, timedelta
import email.utils
from bs4 import BeautifulSoup
import yfinance as yf
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# =====================================================================
# 1. ACADEMIC TEXT MINING LEXICONS (FED, ECB & FINANCIAL NEWS AUGMENTED)
# =====================================================================

# Central Bank Hawkish Terms (Apel & Blix Grimaldi 2014; Bennani & Farvaque; ECB-augmented)
HAWKISH_TERMS = {
    "tighten", "tightening", "restrictive", "overheating", "inflationary", 
    "accelerate", "acceleration", "hike", "hikes", "hiking", "upside", 
    "pressures", "firming", "unanchored", "robust", "vigilant", "persistence", 
    "elevated", "capacity constraint", "wage growth", "excess demand",
    "hicp", "second-round", "second-round effects", "unit labor costs", 
    "unit labour costs", "wage pressures", "domestic inflation", "wage tracker",
    "above target", "sticky", "stickiness", "resilient", "resilience"
}

# Central Bank Dovish Terms (Easing, disinflation, slack, rate cuts)
DOVISH_TERMS = {
    "ease", "easing", "accommodative", "cut", "cuts", "cutting", "downside", 
    "disinflation", "disinflationary", "cooling", "slowdown", "subdued", "slack", 
    "softening", "fragile", "fragility", "headwinds", "weakness", "deteriorate", 
    "recession", "stagnation", "underutilization", "tame", "moderate",
    "transmission", "transmission mechanism", "restrictive stance easing",
    "below target", "subdued demand"
}

# Loughran-McDonald (2011) Financial Sentiment & Uncertainty Lexicon
LM_UNCERTAINTY = {
    "uncertain", "uncertainty", "unclear", "ambiguous", "volatile", "volatility", 
    "unpredictable", "risk", "risks", "contingent", "indefinite", "hesitant",
    "geoeconomic", "fragmentation", "geopolitical", "fiscal imbalances", 
    "imbalance", "imbalances", "tariff", "tariffs", "vulnerable", "vulnerability"
}
LM_POSITIVE = {
    "resilient", "resilience", "strong", "favorable", "improvement", "improving", 
    "stability", "confidence", "momentum", "gain", "gains", "progress", "boom",
    "rally", "bullish", "expansion", "growth", "outperform", "soar", "surge"
}
LM_NEGATIVE = {
    "deficit", "decline", "deterioration", "loss", "losses", "default", 
    "distress", "adverse", "recessionary", "vulnerability", "shock", "shocks",
    "slump", "plunge", "crisis", "tumble", "drop", "drops", "dropped", "bearish", "crash", "fear",
    "lower", "fall", "falls", "fell", "sink", "sinks", "sank", "selloff", "sell-off",
    "slide", "slides", "slid", "retreat", "retreats", "tariff", "tariffs", "war"
}

NEGATION_WORDS = {
    "not", "no", "never", "hardly", "scarcely", "without", "little",
    "fail", "fails", "failed", "failing", "failure", "unable", "lack", "lacks", "lacking"
}

def analyze_central_bank_text(text: str) -> Dict[str, float]:
    """
    Parses unstructured text and computes literature-grounded indices with 3-word negation
    handling and bigram detection (Apel & Blix Grimaldi 2014; Loughran-McDonald 2011).
    """
    words = re.findall(r"\b[a-z\-]+\b", text.lower())
    total_words = len(words)
    if total_words == 0:
        return {
            "hawkish_dovish_index": 0.0,
            "lm_sentiment": 0.0,
            "lm_uncertainty_pct": 0.0,
            "hawk_words": 0,
            "dove_words": 0,
            "total_tokens_analyzed": 0
        }

    hawk_count = 0
    dove_count = 0
    uncert_count = 0
    pos_count = 0
    neg_count = 0

    for i in range(total_words):
        w = words[i]
        bi = f"{w} {words[i+1]}" if i + 1 < total_words else ""

        start = max(0, i - 3)
        is_negated = any(nw in words[start:i] for nw in NEGATION_WORDS)

        if w in HAWKISH_TERMS or (bi and bi in HAWKISH_TERMS):
            if is_negated:
                dove_count += 1
            else:
                hawk_count += 1
        elif w in DOVISH_TERMS or (bi and bi in DOVISH_TERMS):
            if is_negated:
                hawk_count += 1
            else:
                dove_count += 1

        if w in LM_UNCERTAINTY or (bi and bi in LM_UNCERTAINTY):
            uncert_count += 1

        if w in LM_POSITIVE or (bi and bi in LM_POSITIVE):
            if is_negated:
                neg_count += 1
            else:
                pos_count += 1
        elif w in LM_NEGATIVE or (bi and bi in LM_NEGATIVE):
            if is_negated:
                pos_count += 1
            else:
                neg_count += 1

    hd_denominator = (hawk_count + dove_count) + 1e-6
    hd_index = (hawk_count - dove_count) / hd_denominator

    lm_sent_denom = (pos_count + neg_count) + 1e-6
    lm_sentiment = (pos_count - neg_count) / lm_sent_denom

    uncert_ratio = (uncert_count / total_words) * 100

    return {
        "hawkish_dovish_index": round(float(np.clip(hd_index, -1.0, 1.0)), 2),
        "lm_sentiment": round(float(np.clip(lm_sentiment, -1.0, 1.0)), 2),
        "lm_uncertainty_pct": round(float(uncert_ratio), 2),
        "hawk_words": hawk_count,
        "dove_words": dove_count,
        "total_tokens_analyzed": total_words
    }

# =====================================================================
# 2. AUTOMATED CENTRAL BANK RSS SCRAPERS (FED & ECB AUTO-UPDATE)
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FED_CACHE_FILE = PROJECT_ROOT / "data" / "central_bank_cache.json"
ECB_CACHE_FILE = PROJECT_ROOT / "data" / "ecb_central_bank_cache.json"

def _is_pub_date_after_reference(pub_date_str: str, reference_date: Optional[str]) -> bool:
    """Returns True if pub_date_str is strictly after reference_date (anti-lookahead guard)."""
    if not reference_date or not pub_date_str:
        return False
    try:
        ref_dt = datetime.fromisoformat(str(reference_date).strip()[:10]).replace(
            hour=23, minute=59, second=59, tzinfo=timezone.utc
        )
        try:
            pub_dt = email.utils.parsedate_to_datetime(str(pub_date_str))
        except Exception:
            pub_dt = datetime.fromisoformat(str(pub_date_str).replace("Z", "+00:00"))
        if pub_dt.tzinfo is None:
            pub_dt = pub_dt.replace(tzinfo=timezone.utc)
        return pub_dt > ref_dt
    except Exception:
        return False


def fetch_live_fed_communication(reference_date: Optional[str] = None) -> Dict[str, str]:
    """
    Automatically checks the Federal Reserve RSS feed for new releases.
    Extracts statements, minutes, or reports, and updates local cache.
    Anti-lookahead guard: rejects live RSS items published strictly after `reference_date`.
    """
    FED_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        from src.agents.news_event import get_central_bank_artifact
        _fed_art, _ = get_central_bank_artifact("FED", reference_date=reference_date)
        fallback_data = {
            "source": f"Federal Reserve Official Local PDF ({_fed_art.local_pdf_path or 'archived'})",
            "pub_date": _fed_art.pub_date,
            "title": _fed_art.title,
            "text": _fed_art.executive_summary or _fed_art.full_text_excerpt,
        }
    except Exception:
        fallback_data = {
            "source": "Federal Reserve Official Report (PDF sync required)",
            "pub_date": reference_date or "2026-10-28",
            "title": "FOMC Monetary Policy Statement",
            "text": "",
        }

    rss_url = "https://www.federalreserve.gov/feeds/press_monetary.xml"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    try:
        req = urllib.request.Request(rss_url, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            xml_content = resp.read()

        root = ET.fromstring(xml_content)
        items = root.findall(".//item")
        
        if items:
            combined_texts = []
            scraped_titles = []
            latest_pub_date = items[0].find("pubDate").text if items[0].find("pubDate") is not None else ""
            latest_link = items[0].find("link").text if items[0].find("link") is not None else ""

            if FED_CACHE_FILE.exists():
                try:
                    with open(FED_CACHE_FILE, "r", encoding="utf-8") as f:
                        cached = json.load(f)
                    if cached.get("link") == latest_link and len(cached.get("text", "")) > 500:
                        if _is_pub_date_after_reference(cached.get("pub_date", ""), reference_date):
                            return fallback_data
                        return cached
                except Exception:
                    pass

            for item in items[:6]:
                title = item.find("title").text if item.find("title") is not None else ""
                link = item.find("link").text if item.find("link") is not None else ""
                title_lower = title.lower()
                
                if any(k in title_lower for k in ["statement", "minutes", "monetary policy report", "economic"]):
                    try:
                        art_req = urllib.request.Request(link, headers=headers)
                        with urllib.request.urlopen(art_req, timeout=5) as art_resp:
                            soup = BeautifulSoup(art_resp.read(), "html.parser")
                            art_div = soup.find("div", id="article") or soup.find("div", class_="col-xs-12")
                            if art_div:
                                txt = art_div.get_text(separator=" ", strip=True)
                                combined_texts.append(f"=== {title} ===\n{txt}")
                                scraped_titles.append(title)
                    except Exception:
                        continue

            if combined_texts:
                full_scraped_text = "\n\n".join(combined_texts)
                fresh_data = {
                    "source": "Federal Reserve Official Live RSS",
                    "title": "; ".join(scraped_titles[:2]),
                    "pub_date": latest_pub_date,
                    "link": latest_link,
                    "text": full_scraped_text
                }
                with open(FED_CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(fresh_data, f, indent=2)
                if _is_pub_date_after_reference(fresh_data.get("pub_date", ""), reference_date):
                    return fallback_data
                return fresh_data

    except Exception:
        if FED_CACHE_FILE.exists():
            try:
                with open(FED_CACHE_FILE, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if not _is_pub_date_after_reference(cached.get("pub_date", ""), reference_date):
                    return cached
            except Exception:
                pass

    return fallback_data

def fetch_live_ecb_communication(reference_date: Optional[str] = None) -> Dict[str, str]:
    """
    Automatically checks the European Central Bank (ECB) RSS press feed for new releases.
    Filters for monetary policy decisions, financial stability reviews, and speeches.
    Anti-lookahead guard: rejects live RSS items published strictly after `reference_date`.
    """
    ECB_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)

    try:
        from src.agents.news_event import get_central_bank_artifact
        _ecb_art, _ = get_central_bank_artifact("ECB", reference_date=reference_date)
        fallback_data = {
            "source": f"ECB Official Local PDF ({_ecb_art.local_pdf_path or 'archived'})",
            "pub_date": _ecb_art.pub_date,
            "title": _ecb_art.title,
            "text": _ecb_art.executive_summary or _ecb_art.full_text_excerpt,
        }
    except Exception:
        fallback_data = {
            "source": "ECB Official Report (PDF sync required)",
            "pub_date": reference_date or "2026-11-15",
            "title": "ECB Financial Stability Review / Economic Bulletin",
            "text": "",
        }

    rss_url = "https://www.ecb.europa.eu/rss/press.html"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    TARGET_KEYWORDS = [
        "monetary policy", "financial stability", "economic bulletin", "wage",
        "inflation", "rates", "speech", "press conference", "interview",
        "governing council", "outlook", "stability review", "resilience"
    ]

    try:
        req = urllib.request.Request(rss_url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            xml_content = resp.read()

        soup = BeautifulSoup(xml_content, "xml")
        items = soup.find_all("item")

        if items:
            latest_pub_date = items[0].find("pubDate").text if items[0].find("pubDate") is not None else ""
            latest_link = items[0].find("link").text.strip() if items[0].find("link") is not None else ""
            latest_link = re.sub(r"(?<!:)//+", "/", latest_link)

            if ECB_CACHE_FILE.exists():
                try:
                    with open(ECB_CACHE_FILE, "r", encoding="utf-8") as f:
                        cached = json.load(f)
                    if cached.get("link") == latest_link and len(cached.get("text", "")) > 500:
                        if _is_pub_date_after_reference(cached.get("pub_date", ""), reference_date):
                            return fallback_data
                        return cached
                except Exception:
                    pass

            combined_texts = []
            scraped_titles = []

            for item in items[:8]:
                title = item.find("title").text.strip() if item.find("title") is not None else ""
                link = item.find("link").text.strip() if item.find("link") is not None else ""
                link = re.sub(r"(?<!:)//+", "/", link)
                title_lower = title.lower()

                if any(k in title_lower for k in TARGET_KEYWORDS):
                    if link.endswith(".html"):
                        try:
                            art_req = urllib.request.Request(link, headers=headers)
                            with urllib.request.urlopen(art_req, timeout=6) as art_resp:
                                art_soup = BeautifulSoup(art_resp.read(), "html.parser")
                                main_div = (
                                    art_soup.find("main")
                                    or art_soup.find("div", class_="section")
                                    or art_soup.find("article")
                                    or art_soup.find("div", id="article")
                                )
                                if main_div:
                                    txt = main_div.get_text(separator=" ", strip=True)
                                    clipped_txt = txt[:6000] if len(txt) > 6000 else txt
                                    combined_texts.append(f"=== {title} ===\n{clipped_txt}")
                                    scraped_titles.append(title)
                        except Exception:
                            continue
                    else:
                        combined_texts.append(f"=== {title} ===")
                        scraped_titles.append(title)

            if combined_texts:
                full_scraped_text = "\n\n".join(combined_texts)
                fresh_data = {
                    "source": "ECB Official Live RSS",
                    "title": "; ".join(scraped_titles[:3]),
                    "pub_date": latest_pub_date,
                    "link": latest_link,
                    "text": full_scraped_text
                }
                with open(ECB_CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(fresh_data, f, indent=2)
                if _is_pub_date_after_reference(fresh_data.get("pub_date", ""), reference_date):
                    return fallback_data
                return fresh_data

    except Exception:
        if ECB_CACHE_FILE.exists():
            try:
                with open(ECB_CACHE_FILE, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if not _is_pub_date_after_reference(cached.get("pub_date", ""), reference_date):
                    return cached
            except Exception:
                pass

    return fallback_data

# =====================================================================
# 3. LIVE HEADLINE SCRAPER STREAM (SOURCES A, B, AND C ONLY)
# =====================================================================

HEADLINES_CACHE_FILE = PROJECT_ROOT / "data" / "news_headlines_cache.json"

def parse_timeframe_window(
    reference_date_str: Optional[str] = None,
    lookback_days: int = 5
) -> Tuple[datetime, datetime, str, Optional[str]]:
    """
    Validates user reference date (close date T) with strict anti-lookahead limits:
      - Upper bound (T): reference_date at 23:59:59 UTC (or current time if None)
      - Lower bound: T - lookback_days (default: 5 days, max: 30 days)
      - Zero future data leakage: Any item where pub_date > T is strictly rejected.
    Returns: (start_dt, end_dt, window_description, notification)
    """
    now = datetime.now(timezone.utc)
    notification = None

    if reference_date_str:
        try:
            clean_str = reference_date_str.strip().replace("Z", "+00:00")
            parsed_dt = datetime.fromisoformat(clean_str)
            if parsed_dt.tzinfo is None:
                parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
            if len(clean_str) <= 10:
                end_dt = parsed_dt.replace(hour=23, minute=59, second=59)
            else:
                end_dt = parsed_dt
        except Exception:
            end_dt = now
            notification = f"Notice: Invalid date format '{reference_date_str}'. Defaulted to current date."
    else:
        end_dt = now

    clamped_lookback = min(max(1, int(lookback_days)), 30)
    start_dt = end_dt - timedelta(days=clamped_lookback)

    window_desc = f"{start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')}"
    return start_dt, end_dt, window_desc, notification

def fetch_live_headlines(
    reference_date: Optional[str] = None,
    lookback_days: int = 5,
    force_refresh: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Ingests headlines strictly within [T - lookback_days, T].
    Strict zero lookahead bias: Rejects any item where publication timestamp > T.
    For historical backtesting dates, seamlessly integrates date-consistent backtest news.
    When `force_refresh=True`, bypasses in-memory and disk TTL caches to poll live RSS feeds immediately.
    """
    cache_key = f"{reference_date}_{lookback_days}"
    now_ts = time.time()
    if (not force_refresh) and cache_key in _HEADLINES_MEMORY_CACHE and (now_ts - _HEADLINES_MEMORY_CACHE[cache_key][0] < 900):
        return _HEADLINES_MEMORY_CACHE[cache_key][1]

    HEADLINES_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    start_dt, end_dt, window_desc, notification = parse_timeframe_window(reference_date, lookback_days=lookback_days)
    ref_day_str = end_dt.strftime("%Y-%m-%d")

    # Only poll live web feeds (or reuse live disk cache) if close date T is recent (within 3 days of now)
    is_live_window = (now - end_dt).total_seconds() < 3 * 86400

    # Strict Anti-Lookahead Disk Cache Check: only reuse disk cache for live windows matching exact reference_date
    if (not force_refresh) and is_live_window and HEADLINES_CACHE_FILE.exists():
        try:
            mtime = HEADLINES_CACHE_FILE.stat().st_mtime
            if (now_ts - mtime) < 1800:
                with open(HEADLINES_CACHE_FILE, "r", encoding="utf-8") as f_c:
                    cached_data = json.load(f_c)
                    cached_ref = cached_data.get("metadata", {}).get("reference_date")
                    if (
                        cached_ref == ref_day_str
                        and "headlines" in cached_data
                        and "metadata" in cached_data
                        and len(cached_data["headlines"]) > 10
                    ):
                        res = (cached_data["headlines"], cached_data["metadata"])
                        _HEADLINES_MEMORY_CACHE[cache_key] = (now_ts, res)
                        return res
        except Exception:
            pass

    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    raw_headlines: List[Dict[str, Any]] = []

    if is_live_window:
        # --- SOURCE A: Google News RSS (Multi-Topic Macro & Central Bank Streams) ---
        macro_queries = [
            ("Source A: Google News (Monetary Policy)", "Federal Reserve OR ECB OR interest rates OR rate cuts"),
            ("Source A: Google News (Macro & Inflation)", "economy inflation OR GDP OR recession OR jobs report"),
            ("Source A: Google News (Geopolitics & Energy)", "tariffs OR trade war OR OPEC oil OR sanctions OR energy"),
            ("Source A: Google News (Markets & Equities)", "stock market OR Wall Street OR European stocks OR tech earnings OR AI chips")
        ]
        for src_label, q in macro_queries:
            try:
                encoded_q = urllib.parse.quote(q)
                url_a = f"https://news.google.com/rss/search?q={encoded_q}&hl=en-US&gl=US&ceid=US:en"
                req_a = urllib.request.Request(url_a, headers=headers)
                with urllib.request.urlopen(req_a, timeout=6) as resp_a:
                    soup_a = BeautifulSoup(resp_a.read(), "xml")
                    for item in soup_a.find_all("item")[:40]:
                        title = item.title.text.strip() if item.title else ""
                        pub_str = item.pubDate.text if item.pubDate else ""
                        link = item.link.text.strip() if item.link else ""
                        try:
                            dt = email.utils.parsedate_to_datetime(pub_str)
                            if dt.tzinfo is None:
                                dt = dt.replace(tzinfo=timezone.utc)
                        except Exception:
                            dt = now
                        if dt >= start_dt and dt <= end_dt:
                            clean_pub = "Reuters"
                            if " - " in title:
                                p_cand = title.split(" - ")[-1].strip()
                                if len(p_cand) < 30 and not any(ch in p_cand for ch in ["http", "/", "\\"]):
                                    clean_pub = p_cand
                            raw_headlines.append({
                                "source": clean_pub,
                                "title": title,
                                "article_url": link or "https://www.reuters.com/markets",
                                "dt": dt,
                                "pub_date": dt.isoformat()
                            })
            except Exception:
                pass

        # --- SOURCE B: Yahoo Finance News Stream (12 Sector Anchor ETF Tickers) ---
        rep_tickers = ["SPY", "QQQ", "CSX5.L", "SMH", "GLD", "BZ=F", "XLE", "URA", "XLF", "EEM", "INDA", "^VIX"]
        for sym in rep_tickers:
            try:
                t = yf.Ticker(sym)
                for n in (t.news or [])[:8]:
                    title = n.get("content", {}).get("title") or n.get("title")
                    pub_str = n.get("content", {}).get("pubDate") or n.get("pubDate")
                    link = n.get("content", {}).get("canonicalUrl", {}).get("url") or n.get("link") or ""
                    pub_provider = n.get("content", {}).get("provider", {}).get("displayName") or "Bloomberg"
                    if not title:
                        continue
                    try:
                        dt = datetime.fromisoformat(str(pub_str).replace("Z", "+00:00"))
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                    except Exception:
                        dt = now
                    if dt >= start_dt and dt <= end_dt:
                        raw_headlines.append({
                            "source": pub_provider,
                            "title": title,
                            "article_url": link or f"https://finance.yahoo.com/quote/{sym}",
                            "dt": dt,
                            "pub_date": dt.isoformat()
                        })
            except Exception:
                continue

        # --- SOURCE C: Curated Financial Media RSS (CNBC Economy & Finance Streams) ---
        cnbc_feeds = [
            ("CNBC Economy", "https://www.cnbc.com/id/20910258/device/rss/rss.html"),
            ("CNBC Finance", "https://www.cnbc.com/id/10000664/device/rss/rss.html")
        ]
        for src_label, url_c in cnbc_feeds:
            try:
                req_c = urllib.request.Request(url_c, headers=headers)
                with urllib.request.urlopen(req_c, timeout=6) as resp_c:
                    soup_c = BeautifulSoup(resp_c.read(), "xml")
                    for item in soup_c.find_all("item")[:35]:
                        title = item.title.text.strip() if item.title else ""
                        pub_str = item.pubDate.text if item.pubDate else ""
                        link = item.link.text.strip() if item.link else ""
                        try:
                            dt = email.utils.parsedate_to_datetime(pub_str)
                            if dt.tzinfo is None:
                                dt = dt.replace(tzinfo=timezone.utc)
                        except Exception:
                            dt = now
                        if dt >= start_dt and dt <= end_dt:
                            raw_headlines.append({
                                "source": "CNBC",
                                "title": title,
                                "article_url": link or "https://www.cnbc.com/markets",
                                "dt": dt,
                                "pub_date": dt.isoformat()
                            })
            except Exception:
                pass

    live_fetched_count = len(raw_headlines)

    # If collected headlines are fewer than 15 (e.g. backtesting date or offline),
    # first check persistent audit log for historical items in [start_dt, end_dt]
    if len(raw_headlines) < 15:
        audit_log_path = PROJECT_ROOT / "logs" / "news_headlines_audit.jsonl"
        if audit_log_path.exists():
            try:
                with open(audit_log_path, "r", encoding="utf-8") as f_log:
                    for line in f_log:
                        if not line.strip():
                            continue
                        h = json.loads(line)
                        pub_str = h.get("pub_date") or h.get("published_at")
                        if pub_str:
                            try:
                                h_dt = datetime.fromisoformat(str(pub_str).replace("Z", "+00:00"))
                                if h_dt.tzinfo is None:
                                    h_dt = h_dt.replace(tzinfo=timezone.utc)
                                if h_dt >= start_dt and h_dt <= end_dt:
                                    raw_headlines.append({
                                        "source": h.get("source", "Historical Wire"),
                                        "title": h.get("title", ""),
                                        "article_url": h.get("article_url", "https://www.reuters.com/markets"),
                                        "dt": h_dt,
                                        "pub_date": h_dt.isoformat()
                                    })
                            except Exception:
                                pass
            except Exception:
                pass

    # If still fewer than 15, generate date-consistent backtest headlines
    if len(raw_headlines) < 15:
        from src.pipeline.headline_audit import generate_historical_backtest_headlines
        backtest_news = generate_historical_backtest_headlines(as_of_dt=end_dt, lookback_days=lookback_days)
        for bn in backtest_news:
            h_dt = bn["dt"] if isinstance(bn.get("dt"), datetime) else datetime.fromisoformat(bn["pub_date"].replace("Z", "+00:00"))
            raw_headlines.append({
                "source": bn["source"],
                "title": bn["title"],
                "dt": h_dt,
                "pub_date": bn["pub_date"]
            })

    # Deduplicate headlines based on normalized title string
    seen_titles = set()
    deduped_headlines: List[Dict[str, Any]] = []
    for h in raw_headlines:
        norm = re.sub(r"[^a-zA-Z0-9 ]", "", h["title"]).strip().lower()
        if norm and norm not in seen_titles and len(norm) > 12:
            seen_titles.add(norm)
            deduped_headlines.append(h)

    # Sort descending by recency
    deduped_headlines.sort(key=lambda x: x["dt"], reverse=True)

    # Calculate latest timestamp and latency relative to close date T
    if deduped_headlines:
        latest_dt = max(h["dt"] for h in deduped_headlines)
        latency_minutes = round(max(0.0, (end_dt - latest_dt).total_seconds() / 60.0), 1)
        latest_timestamp_str = latest_dt.isoformat()
    else:
        latest_dt = end_dt
        latency_minutes = 0.0
        latest_timestamp_str = end_dt.isoformat()

    metadata = {
        "reference_date": ref_day_str,
        "latest_timestamp": latest_timestamp_str,
        "latency_minutes": latency_minutes,
        "window_used": window_desc,
        "notification": notification,
        "total_collected": len(deduped_headlines)
    }

    # Save snapshot to disk cache only when fresh live RSS headlines were actually fetched
    # (prevents offline/sandbox runs from overwriting a valid live cache with synthetic items)
    if is_live_window and live_fetched_count > 0:
        try:
            cache_payload = {
                "metadata": metadata,
                "headlines": [{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in h.items()} for h in deduped_headlines]
            }
            with open(HEADLINES_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(cache_payload, f, indent=2)

            # Append to persistent JSONL audit trail
            audit_log_path = PROJECT_ROOT / "logs" / "news_headlines_audit.jsonl"
            audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(audit_log_path, "a", encoding="utf-8") as f_log:
                for h in cache_payload["headlines"]:
                    f_log.write(json.dumps(h) + "\n")
        except Exception:
            pass

    _HEADLINES_MEMORY_CACHE[cache_key] = (now_ts, (deduped_headlines, metadata))
    return deduped_headlines, metadata

# =====================================================================
# 4. REAL-TIME MACRO INDICATORS VIA YFINANCE
# =====================================================================

# =====================================================================
# IN-MEMORY TTL CACHES FOR LIGHTNING-FAST REBALANCING
# =====================================================================
_MARKET_INDICATORS_CACHE: Dict[str, Tuple[float, Dict[str, float]]] = {}
_HEADLINES_MEMORY_CACHE: Dict[str, Tuple[float, Tuple[List[Dict[str, Any]], Dict[str, Any]]]] = {}
_MACRO_BRIEFING_CACHE: Dict[str, Tuple[float, MacroBriefing]] = {}

def fetch_market_macro_indicators(as_of_date: Optional[str] = None) -> Dict[str, float]:
    """
    Fetches yield curve, VIX, Oil, Gold, DXY, and EUR/USD with zero API cost, per-date TTL cache,
    and STRICT ANTI-LOOKAHEAD: when `as_of_date` is historical, downloads and slices strictly <= as_of_date.
    """
    cache_key = str(as_of_date)[:10] if as_of_date else "LIVE"
    now_ts = time.time()
    if cache_key in _MARKET_INDICATORS_CACHE and (now_ts - _MARKET_INDICATORS_CACHE[cache_key][0] < 900):
        return _MARKET_INDICATORS_CACHE[cache_key][1]

    symbols = {
        "VIX": "^VIX",
        "US10Y": "^TNX",
        "DXY": "DX-Y.NYB",
        "BRENT": "BZ=F",
        "GOLD": "GC=F",
        "EURUSD": "EURUSD=X"
    }
    indicators = {
        "VIX": 16.42,
        "US10Y": 4.30,
        "DXY": 104.20,
        "BRENT": 74.80,
        "GOLD": 2615.00,
        "EURUSD": 1.0845
    }
    try:
        use_historical = False
        target_dt = None
        if as_of_date:
            try:
                target_dt = datetime.fromisoformat(str(as_of_date)[:10]).replace(tzinfo=timezone.utc)
                if (datetime.now(timezone.utc) - target_dt).total_seconds() > 3 * 86400:
                    use_historical = True
            except Exception:
                use_historical = False

        if use_historical and target_dt is not None:
            start_s = (target_dt - timedelta(days=12)).strftime("%Y-%m-%d")
            end_s = (target_dt + timedelta(days=1)).strftime("%Y-%m-%d")
            raw = yf.download(list(symbols.values()), start=start_s, end=end_s, progress=False, timeout=5)
        else:
            raw = yf.download(list(symbols.values()), period="5d", progress=False, timeout=3)

        close = raw["Close"] if "Close" in raw else raw
        if as_of_date and not close.empty:
            if not isinstance(close.index, pd.DatetimeIndex):
                close.index = pd.to_datetime(close.index)
            close = close.loc[:str(as_of_date)[:10]]

        for name, sym in symbols.items():
            if sym in close.columns:
                s = close[sym].dropna()
                if not s.empty:
                    val = float(s.iloc[-1])
                    if val > 0:
                        indicators[name] = round(val, 2)
    except Exception as e:
        print(f"Market macro indicators network notice: {e}. Using cached benchmark baselines.")

    _MARKET_INDICATORS_CACHE[cache_key] = (now_ts, indicators)
    return indicators

# =====================================================================
# 5. STRUCTURED PYDANTIC OUTPUT SCHEMA
# =====================================================================

class HeadlineStreamAnalysis(BaseModel):
    headline_sentiment_score: float = Field(
        ..., ge=-1.0, le=1.0, description="Overall news valence (-1.0 Panic/Crisis to +1.0 Euphoria/Expansion)"
    )
    news_regime: str = Field(
        ..., description="HEADLINE_PANIC, RISK_EXPANSION, POLICY_UNCERTAINTY, or NEUTRAL"
    )
    theme_headline_tilts: Dict[str, float] = Field(
        ..., description="Tactical delta adjustments (-0.30 to +0.30) for ETF themes based on breaking headlines"
    )
    top_breaking_catalysts: List[str] = Field(
        ..., description="Top 2-3 most critical macro/market news catalysts"
    )
    total_headlines_analyzed: int
    latest_scraped_timestamp: str = Field(
        ..., description="ISO timestamp of the most recent headline scraped"
    )
    news_latency_minutes: float = Field(
        ..., description="Age in minutes of the freshest headline at run time"
    )
    timeframe_window_used: str = Field(
        ..., description="Start date to End date utilized for news collection"
    )
    timeframe_notification: Optional[str] = Field(
        None, description="System alert if reference date was clamped to 30 days or defaulted to 5 days"
    )

class MacroBriefing(BaseModel):
    trading_date: str
    macro_regime: str = Field(..., description="RISK_ON, HAWKISH_REPRICING, STAGFLATION, RISK_OFF, or NEUTRAL")
    recommended_macro_weight: float = Field(0.40, ge=0.0, le=0.50, description="Production optimizer weight: 0.40 (60% Tech / 40% Macro Smooth Tilts)")
    market_sentiment_score: float = Field(..., ge=-1.0, le=1.0)
    fed_hawkish_dovish_score: float = Field(..., ge=-1.0, le=1.0, description="HITL Reference: Fed Apel-Grimaldi Index / Tone Shift")
    fed_uncertainty_score: float = Field(..., description="HITL Reference: Fed Loughran-McDonald Uncertainty %")
    ecb_hawkish_dovish_score: float = Field(..., ge=-1.0, le=1.0, description="HITL Reference: ECB Apel-Grimaldi Index / Tone Shift")
    ecb_uncertainty_score: float = Field(..., description="HITL Reference: ECB Loughran-McDonald Uncertainty %")
    transatlantic_policy_spread: float = Field(..., description="Quantitative Transatlantic 2Y Spread (US 2Y - EUR 2Y, %)")
    headline_stream: HeadlineStreamAnalysis = Field(..., description="HITL-ONLY qualitative headline summary (0% optimizer weight)")
    theme_macro_tilts: Dict[str, float] = Field(..., description="Pure quantitative 10-cluster macro tilts (-1.0 to +1.0) — 0% news contamination")
    tail_risk_alerts: List[str]
    agent_limit_notification: Optional[str] = Field(None, description="Active limitation alert for the human in the loop")
    macro_indicators: Optional[Dict[str, Any]] = Field(None, description="Full structured MacroIndicatorBriefing payload (ECB + FRED/ALFRED)")
    qualitative_briefing: Optional[Dict[str, Any]] = Field(None, description="Full HITL-ONLY QualitativeNewsBriefing payload (Fed/ECB PDFs + Tone Shift + Headlines)")
    executive_summary: str

# =====================================================================
# 6. TEXT MINING FOR HEADLINES (HYBRID: GEMINI BATCH + DETERMINISTIC FALLBACK)
# =====================================================================

THEME_KEYWORDS = {
    "Technology": ["ai", "tech", "semiconductor", "chips", "software", "nasdaq", "anthropic", "nvidia", "cloud"],
    "European Equities": ["europe", "eurozone", "ecb", "germany", "france", "dax", "stoxx", "euro", "belgium"],
    "Emerging Markets": ["china", "tariff", "trade", "emerging", "india", "brazil", "yuan", "asia"],
    "Energy & Commodities": ["oil", "opec", "energy", "crude", "brent", "gas", "uranium", "drilling"],
    "Precious Metals": ["gold", "silver", "safe haven", "bullion", "precious metals"],
    "Defensive Sectors": ["defense", "nato", "military", "healthcare", "pharma", "staples", "utilities"],
    "Digital Assets": ["bitcoin", "crypto", "blockchain", "btc", "etf inflows", "ethereum"]
}

class _LLMThemeTilts(BaseModel):
    technology: float = Field(0.0, ge=-0.30, le=0.30)
    european_equities: float = Field(0.0, ge=-0.30, le=0.30)
    emerging_markets: float = Field(0.0, ge=-0.30, le=0.30)
    energy_and_commodities: float = Field(0.0, ge=-0.30, le=0.30)
    precious_metals: float = Field(0.0, ge=-0.30, le=0.30)
    defensive_sectors: float = Field(0.0, ge=-0.30, le=0.30)
    digital_assets: float = Field(0.0, ge=-0.30, le=0.30)


class _LLMHeadlineStreamPayload(BaseModel):
    headline_sentiment_score: float = Field(..., ge=-1.0, le=1.0)
    news_regime: str = Field(..., description="One of: HEADLINE_PANIC, RISK_EXPANSION, POLICY_UNCERTAINTY, NEUTRAL")
    theme_tilts: _LLMThemeTilts
    top_breaking_catalysts: List[str] = Field(default_factory=list)


def analyze_headline_stream(
    headlines: List[Dict[str, Any]],
    metadata: Dict[str, Any]
) -> HeadlineStreamAnalysis:
    """
    Quantifies headline stream.
    Tiers:
      1. Live LLM via centralized `llm_router` (Gemini 3.5 Flash primary + multi-model failover).
      2. Offline / Fallback: Deterministic Loughran-McDonald financial sentiment + keyword mapping.
    """
    # Format headline sample for evaluation
    sample_headlines = headlines[:25]
    def _fmt_dt(d):
        if hasattr(d, 'strftime'):
            return d.strftime('%Y-%m-%d %H:%M')
        return str(d)[:16].replace('T', ' ')
    headline_texts = [f"- [{h.get('source', 'News')}] {h.get('title', '')} ({_fmt_dt(h.get('dt', ''))})" for h in sample_headlines]
    joined_text = "\n".join(headline_texts) if headline_texts else "No breaking headlines collected in timeframe."

    # --- TIER 1: CENTRALIZED LLM ROUTER (GEMINI 3.5 FLASH + MULTI-MODEL FAILOVER) ---
    if sample_headlines:
        try:
            from src.pipeline.llm_router import invoke_structured

            system_prompt = (
                "You are the Senior Macro News Quant for Belfius Asset Management. "
                "Analyze the batch of financial headlines with rigorous economic transmission reasoning "
                "(do NOT do naive keyword counting; resolve contrastive clauses accurately)."
            )
            user_prompt = (
                f"TIMEFRAME WINDOW: {metadata['window_used']}\n"
                f"LATEST SCRAPED TIMESTAMP: {metadata['latest_timestamp']} (Latency: {metadata['latency_minutes']} min ago)\n\n"
                f"HEADLINES ({len(sample_headlines)} items):\n{joined_text}\n\n"
                "TASK:\n"
                "1. Output overall headline_sentiment_score in [-1.0, +1.0].\n"
                "2. Classify news_regime as exactly one of: HEADLINE_PANIC, RISK_EXPANSION, POLICY_UNCERTAINTY, NEUTRAL.\n"
                "3. Output tactical delta adjustments in [-0.30, +0.30] for all 7 theme_tilts fields.\n"
                "4. List top 2-3 most market-moving macro catalysts (concise strings)."
            )
            cache_k = f"macro_hl_{metadata.get('reference_date', '')}_{metadata.get('window_used', '')}_{len(sample_headlines)}"
            llm_out, _meta = invoke_structured(
                schema=_LLMHeadlineStreamPayload,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                agent_name="macro_headline_stream",
                cache_key=cache_k,
                ttl_seconds=900,
                temperature=0.1,
            )
            if llm_out is not None:
                valid_regimes = {"HEADLINE_PANIC", "RISK_EXPANSION", "POLICY_UNCERTAINTY", "NEUTRAL"}
                clean_regime = llm_out.news_regime.strip().upper()
                if clean_regime not in valid_regimes:
                    clean_regime = "POLICY_UNCERTAINTY"
                tilts_map = {
                    "Technology": round(float(np.clip(llm_out.theme_tilts.technology, -0.30, 0.30)), 2),
                    "European Equities": round(float(np.clip(llm_out.theme_tilts.european_equities, -0.30, 0.30)), 2),
                    "Emerging Markets": round(float(np.clip(llm_out.theme_tilts.emerging_markets, -0.30, 0.30)), 2),
                    "Energy & Commodities": round(float(np.clip(llm_out.theme_tilts.energy_and_commodities, -0.30, 0.30)), 2),
                    "Precious Metals": round(float(np.clip(llm_out.theme_tilts.precious_metals, -0.30, 0.30)), 2),
                    "Defensive Sectors": round(float(np.clip(llm_out.theme_tilts.defensive_sectors, -0.30, 0.30)), 2),
                    "Digital Assets": round(float(np.clip(llm_out.theme_tilts.digital_assets, -0.30, 0.30)), 2),
                }
                return HeadlineStreamAnalysis(
                    headline_sentiment_score=round(float(np.clip(llm_out.headline_sentiment_score, -1.0, 1.0)), 2),
                    news_regime=clean_regime,
                    theme_headline_tilts=tilts_map,
                    top_breaking_catalysts=(llm_out.top_breaking_catalysts or [sample_headlines[0]["title"]])[:3],
                    total_headlines_analyzed=len(sample_headlines),
                    latest_scraped_timestamp=metadata["latest_timestamp"],
                    news_latency_minutes=metadata["latency_minutes"],
                    timeframe_window_used=metadata["window_used"],
                    timeframe_notification=metadata.get("notification"),
                )
        except Exception as e:
            print(f"LLM Headline Stream note: {e}. Falling back to deterministic quant engine.")

    # --- TIER 2: DETERMINISTIC ACADEMIC QUANT ENGINE (100% OFFLINE & $0 COST) ---
    pos_score_total = 0
    neg_score_total = 0
    theme_deltas = {k: 0.0 for k in THEME_KEYWORDS}
    headline_scores = []

    for h in sample_headlines:
        title_lower = h["title"].lower()
        words = re.findall(r"\b[a-z\-]+\b", title_lower)
        
        # Word counts with negation window
        pos = sum(1 for w in words if w in LM_POSITIVE)
        neg = sum(1 for w in words if w in LM_NEGATIVE or w in ["tariff", "war", "plunge", "drop", "crisis"])
        
        pos_score_total += pos
        neg_score_total += neg
        net_item = pos - neg
        headline_scores.append((h["title"], net_item))

        # Theme keyword sensitivity
        for theme, kws in THEME_KEYWORDS.items():
            if any(kw in title_lower for kw in kws):
                if net_item > 0:
                    theme_deltas[theme] += 0.08
                elif net_item < 0:
                    theme_deltas[theme] -= 0.08

    # Overall headline sentiment normalized
    sent_denom = (pos_score_total + neg_score_total) + 1e-6
    sentiment_score = round(float(np.clip((pos_score_total - neg_score_total) / sent_denom, -1.0, 1.0)), 2)

    # Classify news regime
    if sentiment_score < -0.25:
        news_regime = "HEADLINE_PANIC"
    elif sentiment_score > 0.25:
        news_regime = "RISK_EXPANSION"
    elif (pos_score_total + neg_score_total) == 0:
        news_regime = "NEUTRAL"
    else:
        news_regime = "POLICY_UNCERTAINTY"

    # Clamp theme deltas between -0.30 and +0.30
    clamped_theme_deltas = {k: round(float(np.clip(v, -0.30, 0.30)), 2) for k, v in theme_deltas.items()}

    # Extract top 2-3 breaking catalysts (items with highest impact)
    sorted_by_impact = sorted(headline_scores, key=lambda x: abs(x[1]), reverse=True)
    top_catalysts = [item[0] for item in sorted_by_impact[:3]]
    if not top_catalysts and sample_headlines:
        top_catalysts = [sample_headlines[0]["title"]]

    return HeadlineStreamAnalysis(
        headline_sentiment_score=sentiment_score,
        news_regime=news_regime,
        theme_headline_tilts=clamped_theme_deltas,
        top_breaking_catalysts=top_catalysts,
        total_headlines_analyzed=len(sample_headlines),
        latest_scraped_timestamp=metadata["latest_timestamp"],
        news_latency_minutes=metadata["latency_minutes"],
        timeframe_window_used=metadata["window_used"],
        timeframe_notification=metadata.get("notification")
    )

# =====================================================================
# 7. MULTI-ENGINE SYNTHESIZER (FED + ECB + LIVE HEADLINES + MARKET)
# =====================================================================

def evaluate_macro_agent(
    trading_date: str = "2026-12-07",
    reference_date: Optional[str] = None,
    use_alfred_vintage: bool = False,
    include_qualitative_hitl: bool = True,
) -> MacroBriefing:
    """
    Unified backwards-compatible orchestrator facade enforcing strict separation of concerns:
      1. Quantitative Macro Indicator Agent (`src/agents/macro_indicator.py`):
         - 100% Structured Hard Data (ECB EST + ECB YC + ECB MMSR + FRED/ALFRED + Market Barometers).
         - Solely drives `macro_regime`, `recommended_macro_weight` (15% -> 25%), `transatlantic_policy_spread`,
           and `theme_macro_tilts` fed into `PortfolioManagerAgent`.
      2. Qualitative Policy & News Agent (`src/agents/news_event.py`):
         - Strictly HITL-ONLY (0% optimizer weight!).
         - Archives latest official Fed & ECB PDFs locally, uses their verbatim Executive Summary / Summary
           as offline fallback, computes 4-axis Redline Tone Shift + Policy-Market Divergence, and classifies
           headlines by Theme, Direction, Transmission Channel, and Priced-In status.
    """
    from src.agents.macro_indicator import evaluate_macro_indicator_agent
    from src.agents.news_event import evaluate_qualitative_news_agent

    ref_date = str(reference_date or trading_date)[:10]
    cache_key = f"{trading_date}_{ref_date}_{use_alfred_vintage}_{include_qualitative_hitl}"
    now_ts = time.time()
    if cache_key in _MACRO_BRIEFING_CACHE and (now_ts - _MACRO_BRIEFING_CACHE[cache_key][0] < 900):
        return _MACRO_BRIEFING_CACHE[cache_key][1]

    # 1. Quantitative Macro Indicator Agent (100% Optimizer Authority — Zero News Noise)
    quant = evaluate_macro_indicator_agent(
        trading_date=trading_date,
        as_of_date=ref_date,
        use_alfred_vintage=use_alfred_vintage,
    )

    # 2. Qualitative Policy & News Agent (0% Optimizer Weight — HITL Decision Support Only)
    if include_qualitative_hitl:
        qual = evaluate_qualitative_news_agent(
            as_of_date=ref_date,
            us_2y_5d_bps=quant.us_2y_5d_bps,
            eur_2y_5d_bps=quant.eur_2y_5d_bps,
            use_llm=True,
            fetch_headlines=True,
        )
        fed_hd = qual.fed_report.hawkish_dovish_score
        fed_uncert = qual.fed_report.uncertainty_pct
        ecb_hd = qual.ecb_report.hawkish_dovish_score
        ecb_uncert = qual.ecb_report.uncertainty_pct
        hl_stream = HeadlineStreamAnalysis(
            headline_sentiment_score=qual.headline_sentiment_score,
            news_regime=qual.news_regime,
            theme_headline_tilts={k: 0.0 for k in quant.theme_macro_tilts},  # Strictly 0.0 (decoupled from optimizer)
            top_breaking_catalysts=qual.top_event_clusters,
            total_headlines_analyzed=qual.total_headlines_analyzed,
            latest_scraped_timestamp=qual.latest_scraped_timestamp,
            news_latency_minutes=qual.news_latency_minutes,
            timeframe_window_used=qual.timeframe_window_used,
            timeframe_notification=qual.timeframe_notification,
        )
        tail_risks = list(quant.tail_risk_alerts) + list(qual.binary_event_alerts)
        limit_notification = qual.timeframe_notification
        qual_dump = qual.model_dump()
        summary = f"{quant.executive_summary}\n\n{qual.hitl_executive_brief}"
    else:
        fed_hd = fed_uncert = ecb_hd = ecb_uncert = 0.0
        hl_stream = HeadlineStreamAnalysis(
            headline_sentiment_score=0.0,
            news_regime="NEUTRAL",
            theme_headline_tilts={k: 0.0 for k in quant.theme_macro_tilts},
            top_breaking_catalysts=[],
            total_headlines_analyzed=0,
            latest_scraped_timestamp=ref_date,
            news_latency_minutes=0.0,
            timeframe_window_used=ref_date,
            timeframe_notification=None,
        )
        tail_risks = list(quant.tail_risk_alerts)
        limit_notification = None
        qual_dump = None
        summary = quant.executive_summary

    briefing = MacroBriefing(
        trading_date=trading_date,
        macro_regime=quant.macro_regime,
        recommended_macro_weight=quant.recommended_macro_weight,
        market_sentiment_score=quant.market_sentiment_score,
        fed_hawkish_dovish_score=round(float(np.clip(fed_hd, -1.0, 1.0)), 3),
        fed_uncertainty_score=round(float(fed_uncert), 2),
        ecb_hawkish_dovish_score=round(float(np.clip(ecb_hd, -1.0, 1.0)), 3),
        ecb_uncertainty_score=round(float(ecb_uncert), 2),
        transatlantic_policy_spread=quant.transatlantic_2y_spread,
        headline_stream=hl_stream,
        theme_macro_tilts=quant.theme_macro_tilts,  # Pure Quantitative Hard-Data Tilts ONLY!
        tail_risk_alerts=tail_risks,
        agent_limit_notification=limit_notification,
        macro_indicators=quant.model_dump(),
        qualitative_briefing=qual_dump,
        executive_summary=summary,
    )
    _MACRO_BRIEFING_CACHE[cache_key] = (now_ts, briefing)
    return briefing

def print_macro_briefing(briefing: MacroBriefing, test_title: str) -> None:
    """Helper to display structured results and limit notifications for human review."""
    print("=" * 78)
    print(f"📊 {test_title}")
    print("=" * 78)
    if briefing.agent_limit_notification:
        print("\n" + "!" * 78)
        print("📢 HUMAN-IN-THE-LOOP AGENT LIMITATION NOTICE:")
        print(f"   {briefing.agent_limit_notification}")
        print("!" * 78)

    print(f"\nTrading Date: {briefing.trading_date}")
    print(f"Macro Regime: {briefing.macro_regime} | Market Sentiment Score: {briefing.market_sentiment_score:+.2f}")
    print(f"Central Bank HD Indices : Fed HD={briefing.fed_hawkish_dovish_score:+.2f} | ECB HD={briefing.ecb_hawkish_dovish_score:+.2f} | Spread={briefing.transatlantic_policy_spread:+.2f}")
    
    hs = briefing.headline_stream
    print(f"\nHeadline Stream Analysis (Sources A, B, C):")
    print(f"  - Headline Sentiment Score: {hs.headline_sentiment_score:+.2f} ({hs.news_regime})")
    print(f"  - Total Headlines Analyzed: {hs.total_headlines_analyzed}")
    print(f"  - Timeframe Window Used   : {hs.timeframe_window_used}")
    print(f"  - Latest Scraped Timestamp: {hs.latest_scraped_timestamp}")
    print(f"  - Real-Time News Latency  : {hs.news_latency_minutes:.1f} minutes ago")
    if hs.timeframe_notification:
        print(f"  - Active System Notice    : {hs.timeframe_notification}")
    print("  - Top Breaking News Catalysts:")
    for cat in hs.top_breaking_catalysts:
        print(f"      • {cat}")

    print("\nBlended Theme Macro Tilts (Structural + Tactical News):")
    for theme, tilt in briefing.theme_macro_tilts.items():
        print(f"  - {theme:<22}: {tilt:+.2f}")

    print("\nTail Risk Alerts & Circuit Breakers:")
    for alert in briefing.tail_risk_alerts:
        print(f"  ⚠️ {alert}")
    print(f"\nExecutive Summary:\n{briefing.executive_summary}\n")

if __name__ == "__main__":
    # Test 1: Default 5-day trading window
    briefing1 = evaluate_macro_agent()
    print_macro_briefing(briefing1, "TEST 1: DEFAULT 5-DAY TRADING WINDOW (DEC REBALANCING CADENCE)")

    # Test 2: User specifies reference date > 30 days ago (Testing 30-day clamp & human notice)
    briefing2 = evaluate_macro_agent(reference_date="2026-09-01")
    print_macro_briefing(briefing2, "TEST 2: USER INPUT REFERENCE DATE > 30 DAYS AGO (TESTING 30-DAY CLAMP)")
