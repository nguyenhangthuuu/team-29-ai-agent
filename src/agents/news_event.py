from __future__ import annotations
# src/agents/news_event.py
"""
Qualitative Policy & News Agent (HITL-ONLY — 0% Automated Weight in Optimizer).

Responsibilities:
  1. Official Central Bank PDF Archival & Real Summary Extraction (Fed & ECB):
     - Discovers and downloads the latest official PDFs from Federal Reserve
       (Monetary Policy Report & FOMC Statement) and European Central Bank
       (Economic Bulletin & Financial Stability Review) into `data/central_bank_reports/`.
     - Extracts the verbatim Summary / Executive Summary / Overview directly from the
       downloaded local PDFs via `pypdf` so offline/LLM-unavailable fallback ALWAYS uses
       authentic official summaries rather than hardcoded synthetic text.
  2. Central Bank Redline Diff & 4-Axis LLM Tone Shift:
     - Computes sentence-level diff between D_t and D_{t-1} (or SINGLE_DOC mode),
       evaluates Forward Guidance / Inflation / Growth-Labor / Uncertainty shifts via
       structured LLM output with mandatory evidence quotes, cross-checks against
       Apel & Blix Grimaldi (2014) deterministic HD delta, and flags
       POLICY-MARKET DIVERGENCE against `MacroIndicatorBriefing`.
  3. Structured Market Headline Briefing (Sources A, B, C):
     - Groups headlines into concise event clusters, classifies by Theme & Transmission
       Channel, and tags each item as `LIKELY_PRICED_IN` (<= T-1 17:30 CET) vs
       `OVERNIGHT_UNPRICED` (> T-1 17:30 CET) to curb HITL behavioral biases.
     - NEVER modifies optimizer tilts or flips `macro_regime` to `RISK_OFF`.
"""

import difflib
import email.utils
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yfinance as yf
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pydantic import BaseModel, Field

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None  # type: ignore

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CB_REPORTS_DIR = PROJECT_ROOT / "data" / "central_bank_reports"
FED_PDF_DIR = CB_REPORTS_DIR / "fed"
ECB_PDF_DIR = CB_REPORTS_DIR / "ecb"
CB_MANIFEST_FILE = CB_REPORTS_DIR / "manifest.json"
HEADLINES_CACHE_FILE = PROJECT_ROOT / "data" / "news_headlines_cache.json"

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
}

# =====================================================================
# 1. ACADEMIC CENTRAL BANK & FINANCIAL LEXICONS (APEL-GRIMALDI & LM)
# =====================================================================

HAWKISH_TERMS = {
    "tighten", "tightening", "restrictive", "overheating", "inflationary",
    "accelerate", "acceleration", "hike", "hikes", "hiking", "upside",
    "pressures", "firming", "unanchored", "robust", "vigilant", "persistence",
    "elevated", "capacity constraint", "wage growth", "excess demand",
    "hicp", "second-round", "second-round effects", "unit labor costs",
    "unit labour costs", "wage pressures", "domestic inflation", "wage tracker",
    "above target", "sticky", "stickiness", "resilient", "resilience",
}

DOVISH_TERMS = {
    "ease", "easing", "accommodative", "cut", "cuts", "cutting", "downside",
    "disinflation", "disinflationary", "cooling", "slowdown", "subdued", "slack",
    "softening", "fragile", "fragility", "headwinds", "weakness", "deteriorate",
    "recession", "stagnation", "underutilization", "tame", "moderate",
    "transmission", "transmission mechanism", "restrictive stance easing",
    "below target", "subdued demand",
}

LM_UNCERTAINTY = {
    "uncertain", "uncertainty", "unclear", "ambiguous", "volatile", "volatility",
    "unpredictable", "risk", "risks", "contingent", "indefinite", "hesitant",
    "geoeconomic", "fragmentation", "geopolitical", "fiscal imbalances",
    "imbalance", "imbalances", "tariff", "tariffs", "vulnerable", "vulnerability",
}

LM_POSITIVE = {
    "resilient", "resilience", "strong", "favorable", "improvement", "improving",
    "stability", "confidence", "momentum", "gain", "gains", "progress", "boom",
    "rally", "bullish", "expansion", "growth", "outperform", "soar", "surge",
}

LM_NEGATIVE = {
    "deficit", "decline", "deterioration", "loss", "losses", "default",
    "distress", "adverse", "recessionary", "vulnerability", "shock", "shocks",
    "slump", "plunge", "crisis", "tumble", "drop", "drops", "dropped", "bearish",
    "crash", "fear", "lower", "fall", "falls", "fell", "sink", "sinks", "sank",
    "selloff", "sell-off", "slide", "slides", "slid", "retreat", "retreats",
    "tariff", "tariffs", "war",
}

NEGATION_WORDS = {
    "not", "no", "never", "hardly", "scarcely", "without", "little",
    "fail", "fails", "failed", "failing", "failure", "unable", "lack", "lacks", "lacking",
}

THEME_KEYWORDS = {
    "Technology": ["ai", "tech", "semiconductor", "chips", "software", "nasdaq", "anthropic", "nvidia", "cloud"],
    "European Equities": ["europe", "eurozone", "ecb", "germany", "france", "dax", "stoxx", "euro", "belgium"],
    "Emerging Markets": ["china", "tariff", "trade", "emerging", "india", "brazil", "yuan", "asia"],
    "Energy & Commodities": ["oil", "opec", "energy", "crude", "brent", "gas", "uranium", "copper", "drilling"],
    "Precious Metals": ["gold", "silver", "safe haven", "bullion", "precious metals"],
    "Govt Bonds (Long Duration)": ["treasury", "bond yield", "bund", "sovereign debt", "duration", "fed funds", "rate cut", "rate hike"],
    "High Yield Credit": ["credit spread", "high yield", "junk bond", "default", "corporate debt"],
    "Defensive Equities": ["defense", "nato", "military", "healthcare", "pharma", "staples", "utilities"],
    "Digital Assets": ["bitcoin", "crypto", "blockchain", "btc", "etf inflows", "ethereum"],
}

# Known FOMC & ECB scheduled policy meetings for Binary Event Risk Guard (2026)
CENTRAL_BANK_MEETINGS_2026 = [
    ("FOMC", "2026-12-09"),
    ("ECB", "2026-12-17"),
    ("FOMC", "2026-10-28"),
    ("ECB", "2026-10-29"),
]


def analyze_central_bank_text(text: str) -> Dict[str, float]:
    """Apel & Blix Grimaldi (2014) HD index + Loughran-McDonald (2011) uncertainty with 3-token negation."""
    words = re.findall(r"\b[a-z\-]+\b", (text or "").lower())
    total_words = len(words)
    if total_words == 0:
        return {
            "hawkish_dovish_index": 0.0,
            "lm_sentiment": 0.0,
            "lm_uncertainty_pct": 0.0,
            "hawk_words": 0,
            "dove_words": 0,
            "total_tokens_analyzed": 0,
        }

    hawk_count = dove_count = uncert_count = pos_count = neg_count = 0
    for i in range(total_words):
        w = words[i]
        bi = f"{w} {words[i + 1]}" if i + 1 < total_words else ""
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

    hd_index = (hawk_count - dove_count) / ((hawk_count + dove_count) + 1e-6)
    lm_sentiment = (pos_count - neg_count) / ((pos_count + neg_count) + 1e-6)
    uncert_ratio = (uncert_count / total_words) * 100.0
    return {
        "hawkish_dovish_index": round(float(np.clip(hd_index, -1.0, 1.0)), 3),
        "lm_sentiment": round(float(np.clip(lm_sentiment, -1.0, 1.0)), 3),
        "lm_uncertainty_pct": round(float(uncert_ratio), 2),
        "hawk_words": hawk_count,
        "dove_words": dove_count,
        "total_tokens_analyzed": total_words,
    }


# =====================================================================
# 2. STRUCTURED OUTPUT SCHEMAS (HITL-ONLY QUALITATIVE BRIEFING)
# =====================================================================

class CentralBankReportArtifact(BaseModel):
    bank: str = Field(..., description="FED or ECB")
    report_type: str = Field(..., description="e.g., Monetary Policy Report, FOMC Statement, Economic Bulletin, Financial Stability Review")
    title: str
    pub_date: str
    source_url: str
    local_pdf_path: Optional[str] = Field(None, description="Local path to archived official PDF")
    pdf_downloaded: bool = False
    executive_summary: str = Field(..., description="Verbatim official Summary / Overview extracted from the latest PDF")
    full_text_excerpt: str = Field("", description="Longer extracted text for NLP/diff analysis")
    hawkish_dovish_score: float = 0.0
    uncertainty_pct: float = 0.0


class CentralBankToneShift(BaseModel):
    bank: str
    comparison_mode: str = Field(..., description="REDLINE_DIFF or SINGLE_DOC")
    current_doc_date: str
    previous_doc_date: Optional[str] = None
    forward_guidance_shift: float = Field(0.0, ge=-1.0, le=1.0)
    inflation_shift: float = Field(0.0, ge=-1.0, le=1.0)
    growth_labor_shift: float = Field(0.0, ge=-1.0, le=1.0)
    uncertainty_shift: float = Field(0.0, ge=-1.0, le=1.0)
    llm_tone_shift: float = Field(0.0, ge=-1.0, le=1.0)
    dict_hd_delta: float = Field(0.0, ge=-2.0, le=2.0)
    shift_label: str = Field("UNCHANGED", description="HAWKISH_SHIFT, DOVISH_SHIFT, or UNCHANGED")
    confidence: str = Field("DICT_FALLBACK", description="HIGH_CONFIDENCE, REVIEW_DIFF, or DICT_FALLBACK")
    evidence_quotes: List[str] = Field(default_factory=list)
    fallback_summary: str = Field("", description="Real official Summary / Executive Summary from local PDF when LLM unavailable")
    market_divergence_flag: Optional[str] = None
    divergence_explanation: Optional[str] = None


class ClassifiedHeadlineItem(BaseModel):
    title: str
    source: str
    published_at: str
    themes: List[str]
    direction: str = Field(..., description="POSITIVE, NEGATIVE, MIXED, or NEUTRAL")
    transmission_channel: str = Field(..., description="GROWTH_SHOCK, INFLATION_RATE_SHOCK, GEOPOLITICAL_SUPPLY, CREDIT_STRESS, or SECTOR_CATALYST")
    priced_in_status: str = Field(..., description="LIKELY_PRICED_IN or OVERNIGHT_UNPRICED")


class QualitativeNewsBriefing(BaseModel):
    """
    HITL-ONLY qualitative intelligence briefing.
    Strictly 0% automated weight in PortfolioManagerAgent optimization.
    """
    as_of_date: str
    optimizer_weight: float = Field(0.0, description="Always 0.0 — qualitative news never contaminates optimizer math")
    fed_report: CentralBankReportArtifact
    ecb_report: CentralBankReportArtifact
    fed_tone_shift: CentralBankToneShift
    ecb_tone_shift: CentralBankToneShift
    headline_sentiment_score: float = Field(0.0, ge=-1.0, le=1.0)
    news_regime: str = Field("NEUTRAL")
    classified_headlines: List[ClassifiedHeadlineItem] = Field(default_factory=list)
    top_event_clusters: List[str] = Field(default_factory=list)
    binary_event_alerts: List[str] = Field(default_factory=list)
    total_headlines_analyzed: int = 0
    latest_scraped_timestamp: str = ""
    news_latency_minutes: float = 0.0
    timeframe_window_used: str = ""
    timeframe_notification: Optional[str] = None
    hitl_executive_brief: str = ""


# =====================================================================
# 3. OFFICIAL FED & ECB PDF DOWNLOADER + SUMMARY EXTRACTOR
# =====================================================================

def _http_get_bytes(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers=HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _clean_pdf_text(text: str) -> str:
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"([a-z])-\s+([a-z])", r"\1\2", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\.\s+([A-Z])\s+([a-z])", r". \1\2", text)
    return text.strip()


def _is_front_matter_page(text: str) -> bool:
    """Identifies cover pages, Table of Contents, Data Notes, and Abbreviations pages."""
    t_low = text.lower()
    if len(text) < 350:
        return True
    if text.count(". . .") >= 2 or text.count("...") >= 3:
        return True
    head = t_low[:260]
    if any(tok in head for tok in ["contents", "abbreviations", "data notes", "table of contents", "longer-run goals and monetary policy strategy"]):
        return True
    # High density of numbered TOC items like "1 External environment 7 2 Economic activity 13"
    if len(re.findall(r"\b\d+\.\d+\s+[A-Z]", text)) >= 4 and len(re.findall(r"\b\d{1,3}\s+\d+\.\d+\b", text)) >= 3:
        return True
    return False


def _extract_pdf_summary_and_text(
    pdf_path: Path,
    bank: str,
    max_pages_scan: int = 16,
    max_summary_chars: int = 2400,
) -> Tuple[str, str]:
    """
    Extracts the verbatim official Summary / Overview / Executive Summary directly from a local PDF,
    skipping cover pages, Contents, Data Notes, and Abbreviations.
    Returns (summary_text, full_excerpt_text).
    """
    if PdfReader is None or not pdf_path.exists():
        return "", ""

    try:
        reader = PdfReader(str(pdf_path))
        n_pages = min(len(reader.pages), max_pages_scan)
        all_pages: List[str] = []
        substantive_pages: List[str] = []

        for idx in range(n_pages):
            try:
                raw = reader.pages[idx].extract_text() or ""
                cleaned = _clean_pdf_text(raw)
                if cleaned:
                    all_pages.append(cleaned)
                    if not _is_front_matter_page(cleaned):
                        substantive_pages.append(cleaned)
            except Exception:
                continue

        if not all_pages:
            return "", ""

        # Short documents (e.g., 1-3 page FOMC Statement PDF): the full text IS the policy summary
        if len(reader.pages) <= 3:
            full_text = " ".join(all_pages)
            return full_text[:max_summary_chars].strip(), full_text[:12000].strip()

        # Prefer pages whose header explicitly marks Summary / Overview / Executive summary
        priority_pages: List[str] = []
        for p in substantive_pages:
            head = p[:220].lower()
            if any(k in head for k in ["summary", "overview", "executive summary"]):
                priority_pages.append(p)

        chosen_pages = priority_pages[:2] if priority_pages else substantive_pages[:2]
        summary_candidate = " ".join(chosen_pages) if chosen_pages else " ".join(all_pages[:2])

        # Clean redundant page header prefixes (e.g. "Economic Bulletin, Issue 6 / 2026 – ...")
        summary_candidate = re.sub(
            r"^(?:Financial Stability Review|Economic Bulletin|Monetary Policy Report)[^A-Z]{0,40}(?:Overview|Summary)\s*\d*\s*",
            "",
            summary_candidate,
            flags=re.IGNORECASE,
        ).strip()

        # Trim cleanly at a sentence boundary
        if len(summary_candidate) > max_summary_chars:
            cut = summary_candidate[:max_summary_chars]
            last_dot = cut.rfind(".")
            if last_dot > int(max_summary_chars * 0.6):
                cut = cut[: last_dot + 1]
            summary_candidate = cut

        full_excerpt = "\n\n".join(substantive_pages[:6] if substantive_pages else all_pages[:6])[:12000].strip()
        return summary_candidate.strip(), full_excerpt
    except Exception:
        return "", ""


def _discover_latest_fed_pdf_urls() -> List[Dict[str, str]]:
    """Discovers latest official Federal Reserve PDF URLs (FOMC Statement + Monetary Policy Report)."""
    discovered: List[Dict[str, str]] = []

    # 1. Latest FOMC Statement PDF from official FOMC Calendar (fomccalendars.htm)
    for cal_url in [
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
        "https://www.federalreserve.gov/monetarypolicy/fomc_calendars.htm",
    ]:
        try:
            html = _http_get_bytes(cal_url, timeout=15).decode("utf-8", errors="ignore")
            pdf_matches = re.findall(r'href="([^"]*monetary(\d{8})a1\.pdf)"', html, flags=re.I)
            if pdf_matches:
                pdf_matches = sorted(set(pdf_matches), key=lambda x: x[1], reverse=True)
                for href, dstr in pdf_matches[:2]:
                    full_url = urllib.parse.urljoin("https://www.federalreserve.gov", href)
                    pub_date = f"{dstr[:4]}-{dstr[4:6]}-{dstr[6:8]}"
                    discovered.append({
                        "report_type": "FOMC Statement",
                        "title": f"FOMC Monetary Policy Statement ({pub_date})",
                        "pub_date": pub_date,
                        "pdf_url": full_url,
                    })
                break
        except Exception:
            continue

    # 2. Latest Monetary Policy Report PDF (contains official Summary section)
    try:
        html = _http_get_bytes("https://www.federalreserve.gov/monetarypolicy/mpr_default.htm", timeout=15).decode("utf-8", errors="ignore")
        soup = BeautifulSoup(html, "html.parser")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if re.search(r"mprfullreport\.pdf$", href, re.I):
                full_url = urllib.parse.urljoin("https://www.federalreserve.gov/monetarypolicy/", href)
                m_date = re.search(r"(\d{4})(\d{2})(\d{2})", href)
                pub_date = f"{m_date.group(1)}-{m_date.group(2)}-{m_date.group(3)}" if m_date else ""
                discovered.append({
                    "report_type": "Monetary Policy Report",
                    "title": f"Federal Reserve Monetary Policy Report ({pub_date or 'Latest'})",
                    "pub_date": pub_date,
                    "pdf_url": full_url,
                })
                break
    except Exception:
        pass

    return discovered


def _discover_latest_ecb_pdf_urls() -> List[Dict[str, str]]:
    """Discovers latest official ECB PDF URLs (Financial Stability Review + Economic Bulletin)."""
    discovered: List[Dict[str, str]] = []

    # 1. Latest ECB Financial Stability Review PDF (Nov 2026 / May 2026)
    try:
        html = _http_get_bytes(
            "https://www.ecb.europa.eu/press/financial-stability-publications/fsr/html/index.en.html",
            timeout=15,
        ).decode("utf-8", errors="ignore")
        # Look for direct .pdf links or latest html article link that points to .pdf
        pdf_links = re.findall(r'href="([^"]*fsr[^"]*\.en\.pdf)"', html, flags=re.I)
        if not pdf_links:
            # Find latest FSR html page (e.g. ecb.fsr202611~...en.html) and look for PDF inside it
            html_links = re.findall(r'href="([^"]*ecb\.fsr(\d{6})[^"]*\.en\.html)"', html, flags=re.I)
            if html_links:
                html_links.sort(key=lambda x: x[1], reverse=True)
                art_url = urllib.parse.urljoin("https://www.ecb.europa.eu", html_links[0][0])
                art_html = _http_get_bytes(art_url, timeout=15).decode("utf-8", errors="ignore")
                pdf_links = re.findall(r'href="([^"]*fsr[^"]*\.en\.pdf)"', art_html, flags=re.I)
        if pdf_links:
            # Sort by YYYYMM if present
            def _ym(u: str) -> str:
                m = re.search(r"20\d{4}", u)
                return m.group(0) if m else "000000"
            pdf_links = sorted(set(pdf_links), key=_ym, reverse=True)
            full_url = urllib.parse.urljoin("https://www.ecb.europa.eu", pdf_links[0])
            ym = _ym(full_url)
            pub_date = f"{ym[:4]}-{ym[4:6]}-15" if ym != "000000" else ""
            discovered.append({
                "report_type": "Financial Stability Review",
                "title": f"ECB Financial Stability Review ({ym[:4]}-{ym[4:6] if ym != '000000' else 'Latest'})",
                "pub_date": pub_date,
                "pdf_url": full_url,
            })
    except Exception:
        pass

    # 2. Latest ECB Economic Bulletin PDF (e.g. eb202607.en.pdf)
    try:
        html = _http_get_bytes(
            "https://www.ecb.europa.eu/press/economic-bulletin/html/index.en.html",
            timeout=15,
        ).decode("utf-8", errors="ignore")
        pdf_links = re.findall(r'href="([^"]*eb(\d{6})[^"]*\.en\.pdf)"', html, flags=re.I)
        if not pdf_links:
            # Check latest issue HTML page
            issue_links = re.findall(r'href="([^"]*eb(\d{6})[^"]*\.en\.html)"', html, flags=re.I)
            if issue_links:
                issue_links.sort(key=lambda x: x[1], reverse=True)
                art_url = urllib.parse.urljoin("https://www.ecb.europa.eu", issue_links[0][0])
                art_html = _http_get_bytes(art_url, timeout=15).decode("utf-8", errors="ignore")
                found_pdfs = re.findall(r'href="([^"]*eb(\d{6})[^"]*\.en\.pdf)"', art_html, flags=re.I)
                pdf_links = found_pdfs
        if pdf_links:
            pdf_links.sort(key=lambda x: x[1], reverse=True)
            href, code = pdf_links[0]
            full_url = urllib.parse.urljoin("https://www.ecb.europa.eu", href)
            year, issue_no = code[:4], code[4:6]
            discovered.insert(0, {
                "report_type": "Economic Bulletin",
                "title": f"ECB Economic Bulletin Issue {int(issue_no)} / {year}",
                "pub_date": f"{year}-11-01" if int(issue_no) >= 7 else f"{year}-09-01",
                "pdf_url": full_url,
            })
    except Exception:
        pass

    return discovered


def _load_manifest() -> Dict[str, Any]:
    if CB_MANIFEST_FILE.exists():
        try:
            with open(CB_MANIFEST_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"fed": [], "ecb": [], "updated_at": ""}


def _save_manifest(manifest: Dict[str, Any]) -> None:
    CB_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    with open(CB_MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def sync_latest_central_bank_pdfs(force_download: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    """
    Downloads the latest official Fed & ECB report PDFs to `data/central_bank_reports/{fed,ecb}/`,
    extracts their verbatim Summary / Executive Summary via pypdf, and persists `manifest.json`.
    If offline, cleanly returns the locally archived PDFs and their real extracted summaries.
    """
    FED_PDF_DIR.mkdir(parents=True, exist_ok=True)
    ECB_PDF_DIR.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()

    # Skip network refresh if manifest already has fresh local PDFs (< 12h old) unless forced
    if not force_download and manifest.get("updated_at") and manifest.get("fed") and manifest.get("ecb"):
        try:
            upd = datetime.fromisoformat(manifest["updated_at"].replace("Z", "+00:00"))
            age_h = (datetime.now(timezone.utc) - upd).total_seconds() / 3600.0
            fed_ok = any(Path(r.get("local_pdf_path", "")).exists() for r in manifest["fed"])
            ecb_ok = any(Path(r.get("local_pdf_path", "")).exists() for r in manifest["ecb"])
            if age_h < 12.0 and fed_ok and ecb_ok:
                return {"fed": manifest["fed"], "ecb": manifest["ecb"]}
        except Exception:
            pass

    for bank, discover_fn, out_dir in [
        ("fed", _discover_latest_fed_pdf_urls, FED_PDF_DIR),
        ("ecb", _discover_latest_ecb_pdf_urls, ECB_PDF_DIR),
    ]:
        try:
            candidates = discover_fn()
        except Exception:
            candidates = []

        records: List[Dict[str, Any]] = []
        existing_by_url = {r.get("source_url"): r for r in manifest.get(bank, []) if r.get("source_url")}

        for item in candidates[:3]:
            pdf_url = item["pdf_url"]
            filename = os.path.basename(urllib.parse.urlparse(pdf_url).path) or f"{bank}_latest.pdf"
            filename = re.sub(r"[^a-zA-Z0-9._\-]", "_", filename)
            local_path = out_dir / filename

            downloaded = local_path.exists() and local_path.stat().st_size > 5000
            if force_download or not downloaded:
                try:
                    pdf_bytes = _http_get_bytes(pdf_url, timeout=30)
                    if pdf_bytes[:4] == b"%PDF":
                        with open(local_path, "wb") as f:
                            f.write(pdf_bytes)
                        downloaded = True
                except Exception:
                    pass

            if downloaded:
                summary_txt, full_excerpt = _extract_pdf_summary_and_text(local_path, bank=bank.upper())
                metrics = analyze_central_bank_text(summary_txt or full_excerpt)
                rec = {
                    "bank": bank.upper(),
                    "report_type": item["report_type"],
                    "title": item["title"],
                    "pub_date": item.get("pub_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    "source_url": pdf_url,
                    "local_pdf_path": str(local_path),
                    "pdf_downloaded": True,
                    "executive_summary": summary_txt,
                    "full_text_excerpt": full_excerpt,
                    "hawkish_dovish_score": metrics["hawkish_dovish_index"],
                    "uncertainty_pct": metrics["lm_uncertainty_pct"],
                    "downloaded_at": datetime.now(timezone.utc).isoformat(),
                }
                records.append(rec)
            elif pdf_url in existing_by_url:
                records.append(existing_by_url[pdf_url])

        if records:
            # Merge with older archived records (keeping previous docs for Redline Diff!)
            seen_urls = {r["source_url"] for r in records}
            for old in manifest.get(bank, []):
                if old.get("source_url") not in seen_urls:
                    records.append(old)
            manifest[bank] = records[:6]

    if manifest.get("fed") or manifest.get("ecb"):
        _save_manifest(manifest)

    return {"fed": manifest.get("fed", []), "ecb": manifest.get("ecb", [])}


def get_central_bank_artifact(bank: str, reference_date: Optional[str] = None) -> Tuple[CentralBankReportArtifact, Optional[CentralBankReportArtifact]]:
    """
    Returns (latest_artifact, previous_artifact) for FED or ECB using archived official PDFs
    and their extracted Summary / Executive Summary (zero synthetic fallback when local PDFs exist).
    """
    synced = sync_latest_central_bank_pdfs(force_download=False)
    items = synced.get(bank.lower(), [])

    # Also check any local PDFs on disk in case manifest was deleted
    if not items:
        target_dir = FED_PDF_DIR if bank.lower() == "fed" else ECB_PDF_DIR
        if target_dir.exists():
            for pdf_file in sorted(target_dir.glob("*.pdf"), reverse=True):
                summary_txt, full_excerpt = _extract_pdf_summary_and_text(pdf_file, bank=bank.upper())
                metrics = analyze_central_bank_text(summary_txt or full_excerpt)
                items.append({
                    "bank": bank.upper(),
                    "report_type": "Archived Official PDF",
                    "title": pdf_file.stem,
                    "pub_date": datetime.fromtimestamp(pdf_file.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d"),
                    "source_url": str(pdf_file),
                    "local_pdf_path": str(pdf_file),
                    "pdf_downloaded": True,
                    "executive_summary": summary_txt,
                    "full_text_excerpt": full_excerpt,
                    "hawkish_dovish_score": metrics["hawkish_dovish_index"],
                    "uncertainty_pct": metrics["lm_uncertainty_pct"],
                })

    if items:
        # Filter strictly by reference_date if provided and older records exist
        eligible = items
        if reference_date:
            ref_cut = str(reference_date)[:10]
            dated = [r for r in items if (r.get("pub_date") or "") <= ref_cut]
            if dated:
                eligible = dated

        eligible = sorted(eligible, key=lambda r: str(r.get("pub_date") or ""), reverse=True)
        latest = CentralBankReportArtifact(**{k: v for k, v in eligible[0].items() if k in CentralBankReportArtifact.model_fields})
        prev = None
        if len(eligible) >= 2:
            prev = CentralBankReportArtifact(**{k: v for k, v in eligible[1].items() if k in CentralBankReportArtifact.model_fields})
        return latest, prev

    # Absolute last-resort placeholder ONLY if no internet AND zero PDFs have ever been downloaded
    empty = CentralBankReportArtifact(
        bank=bank.upper(),
        report_type="Unavailable Offline",
        title=f"{bank.upper()} Official Report (No local PDF archived yet)",
        pub_date=reference_date or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        source_url="",
        local_pdf_path=None,
        pdf_downloaded=False,
        executive_summary=f"No local {bank.upper()} PDF archived yet. Run sync_latest_central_bank_pdfs(force_download=True) while online.",
        full_text_excerpt="",
        hawkish_dovish_score=0.0,
        uncertainty_pct=0.0,
    )
    return empty, None


# =====================================================================
# 4. REDLINE DIFF & 4-AXIS LLM TONE SHIFT + POLICY-MARKET DIVERGENCE
# =====================================================================

def _split_sentences(text: str) -> List[str]:
    sents = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [s.strip() for s in sents if len(s.strip()) >= 25]


def build_redline_diff(prev_text: str, curr_text: str, max_items: int = 12) -> Dict[str, List[str]]:
    """Extracts sentence-level ADDED / REMOVED / MODIFIED redline pairs to ground LLM Tone Shift."""
    prev_s = _split_sentences(prev_text)[:60]
    curr_s = _split_sentences(curr_text)[:60]
    matcher = difflib.SequenceMatcher(None, prev_s, curr_s)

    added: List[str] = []
    removed: List[str] = []
    modified: List[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "insert":
            for s in curr_s[j1:j2]:
                added.append(s)
        elif tag == "delete":
            for s in prev_s[i1:i2]:
                removed.append(s)
        elif tag == "replace":
            p_chunk = prev_s[i1:i2]
            c_chunk = curr_s[j1:j2]
            for p_line, c_line in zip(p_chunk, c_chunk):
                modified.append(f"[OLD] {p_line}  --->  [NEW] {c_line}")
            if len(c_chunk) > len(p_chunk):
                added.extend(c_chunk[len(p_chunk):])
            elif len(p_chunk) > len(c_chunk):
                removed.extend(p_chunk[len(c_chunk):])

    return {
        "added": added[:max_items],
        "removed": removed[:max_items],
        "modified": modified[:max_items],
    }


class _LLMToneShiftPayload(BaseModel):
    forward_guidance_shift: float = Field(0.0, ge=-1.0, le=1.0)
    inflation_shift: float = Field(0.0, ge=-1.0, le=1.0)
    growth_labor_shift: float = Field(0.0, ge=-1.0, le=1.0)
    uncertainty_shift: float = Field(0.0, ge=-1.0, le=1.0)
    evidence_quotes: List[str] = Field(default_factory=list)


def compute_central_bank_tone_shift(
    curr_doc: CentralBankReportArtifact,
    prev_doc: Optional[CentralBankReportArtifact],
    rate_2y_5d_bps: Optional[float] = None,
    use_llm: bool = True,
) -> CentralBankToneShift:
    """
    Computes 4-axis Central Bank Tone Shift with:
      - Sentence-level Redline Diff (when prev_doc of same bank is available)
      - Structured LLM evaluation (temperature=0.0) with mandatory evidence quotes
      - Apel-Grimaldi (2014) deterministic HD delta cross-check & offline fallback
      - Authentic official PDF executive_summary preserved as fallback summary
      - POLICY-MARKET DIVERGENCE check against 5-day 2Y sovereign yield repricing
    """
    curr_text = curr_doc.executive_summary or curr_doc.full_text_excerpt
    prev_text = (prev_doc.executive_summary or prev_doc.full_text_excerpt) if prev_doc else ""

    curr_metrics = analyze_central_bank_text(curr_text)
    if prev_doc and prev_text:
        comparison_mode = "REDLINE_DIFF"
        prev_metrics = analyze_central_bank_text(prev_text)
        dict_hd_delta = round(float(curr_metrics["hawkish_dovish_index"] - prev_metrics["hawkish_dovish_index"]), 3)
        redline = build_redline_diff(prev_text, curr_text)
    else:
        comparison_mode = "SINGLE_DOC"
        dict_hd_delta = round(float(curr_metrics["hawkish_dovish_index"]), 3)
        redline = {"added": _split_sentences(curr_text)[:8], "removed": [], "modified": []}

    fg_shift = infl_shift = growth_shift = uncert_shift = 0.0
    llm_shift = float(np.clip(dict_hd_delta, -1.0, 1.0))
    evidence: List[str] = []
    confidence = "DICT_FALLBACK"

    if use_llm and curr_text:
        try:
            from src.pipeline.llm_router import invoke_structured

            diff_block = (
                "MODIFIED SENTENCES:\n" + ("\n".join(redline["modified"]) or "None") + "\n\n"
                "ADDED SENTENCES:\n" + ("\n".join(redline["added"]) or "None") + "\n\n"
                "REMOVED SENTENCES:\n" + ("\n".join(redline["removed"]) or "None")
            )
            system_prompt = (
                f"You are a Senior Central Bank Watcher analyzing {curr_doc.bank} official policy communication. "
                "Score strictly from the provided official text/redline diff on 4 axes in [-1.0, +1.0] "
                "(-1.0 = strongly dovish shift, +1.0 = strongly hawkish shift). "
                "Every non-zero axis MUST be backed by verbatim quotes from the provided text."
            )
            user_prompt = (
                f"BANK: {curr_doc.bank} | MODE: {comparison_mode}\n"
                f"CURRENT REPORT: {curr_doc.title} ({curr_doc.pub_date})\n"
                f"PREVIOUS REPORT: {prev_doc.title if prev_doc else 'None'}\n\n"
                f"{diff_block[:5000]}"
            )
            cache_k = f"cb_tone_{curr_doc.bank}_{curr_doc.pub_date}_{comparison_mode}"
            llm_out, _meta = invoke_structured(
                schema=_LLMToneShiftPayload,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                agent_name=f"cb_tone_shift_{curr_doc.bank.lower()}",
                cache_key=cache_k,
                ttl_seconds=3600,
                temperature=0.0,
            )
            if llm_out is not None:
                fg_shift = round(float(np.clip(llm_out.forward_guidance_shift, -1.0, 1.0)), 3)
                infl_shift = round(float(np.clip(llm_out.inflation_shift, -1.0, 1.0)), 3)
                growth_shift = round(float(np.clip(llm_out.growth_labor_shift, -1.0, 1.0)), 3)
                uncert_shift = round(float(np.clip(llm_out.uncertainty_shift, -1.0, 1.0)), 3)
                llm_shift = round(float(np.clip(0.45 * fg_shift + 0.35 * infl_shift + 0.20 * growth_shift, -1.0, 1.0)), 3)
                evidence = [q.strip() for q in (llm_out.evidence_quotes or []) if q.strip()][:4]

                # Cross-check sign against deterministic Apel-Grimaldi delta
                if (llm_shift * dict_hd_delta) >= 0 or abs(dict_hd_delta) < 0.08:
                    confidence = "HIGH_CONFIDENCE"
                else:
                    confidence = "REVIEW_DIFF"
        except Exception:
            confidence = "DICT_FALLBACK"

    if not evidence:
        # Provide authentic verbatim excerpt sentences from the official PDF summary as fallback evidence
        evidence = (redline["modified"] or redline["added"] or _split_sentences(curr_text))[:2]

    if llm_shift > 0.20:
        shift_label = "HAWKISH_SHIFT"
    elif llm_shift < -0.20:
        shift_label = "DOVISH_SHIFT"
    else:
        shift_label = "UNCHANGED"

    # Cross-check against Market 2Y Yield 5-day repricing for POLICY-MARKET DIVERGENCE
    div_flag = None
    div_expl = None
    if rate_2y_5d_bps is not None:
        if llm_shift < -0.20 and rate_2y_5d_bps > 15.0:
            div_flag = "CREDIBILITY_DIVERGENCE"
            div_expl = (
                f"{curr_doc.bank} communication leaned dovish ({llm_shift:+.2f}), yet 2Y sovereign yields "
                f"jumped +{rate_2y_5d_bps:.1f} bps over 5d — market is questioning disinflation or pricing fiscal risk."
            )
        elif llm_shift > 0.20 and rate_2y_5d_bps < -15.0:
            div_flag = "RECESSION_PRICING_DIVERGENCE"
            div_expl = (
                f"{curr_doc.bank} communication leaned hawkish ({llm_shift:+.2f}), yet 2Y sovereign yields "
                f"fell {rate_2y_5d_bps:.1f} bps over 5d — bond market is pricing growth slowdown / eventual policy pivot."
            )

    return CentralBankToneShift(
        bank=curr_doc.bank,
        comparison_mode=comparison_mode,
        current_doc_date=curr_doc.pub_date,
        previous_doc_date=prev_doc.pub_date if prev_doc else None,
        forward_guidance_shift=fg_shift,
        inflation_shift=infl_shift,
        growth_labor_shift=growth_shift,
        uncertainty_shift=uncert_shift,
        llm_tone_shift=round(llm_shift, 3),
        dict_hd_delta=dict_hd_delta,
        shift_label=shift_label,
        confidence=confidence,
        evidence_quotes=evidence,
        fallback_summary=curr_doc.executive_summary,
        market_divergence_flag=div_flag,
        divergence_explanation=div_expl,
    )


# =====================================================================
# 5. HITL HEADLINE INGESTION & TRANSMISSION CHANNEL CLASSIFICATION
# =====================================================================

def _classify_transmission_channel(title_lower: str) -> str:
    if any(k in title_lower for k in ["inflation", "cpi", "pce", "fed", "ecb", "rate", "yield", "powell", "lagarde", "hawkish", "dovish"]):
        return "INFLATION_RATE_SHOCK"
    if any(k in title_lower for k in ["tariff", "war", "sanction", "oil", "opec", "middle east", "iran", "russia", "geopolit", "supply"]):
        return "GEOPOLITICAL_SUPPLY"
    if any(k in title_lower for k in ["default", "credit", "bank", "liquidity", "spread", "downgrade", "debt crisis"]):
        return "CREDIT_STRESS"
    if any(k in title_lower for k in ["gdp", "payroll", "jobs", "unemployment", "pmi", "recession", "consumer", "retail sales"]):
        return "GROWTH_SHOCK"
    return "SECTOR_CATALYST"


def fetch_hitl_headlines(reference_date: Optional[str] = None, lookback_days: int = 5) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Fetches live market headlines (Sources A, B, C) strictly within [end - lookback, end]
    for HITL review ONLY (zero impact on optimizer math).
    """
    now_utc = datetime.now(timezone.utc)
    if reference_date:
        try:
            end_dt = datetime.fromisoformat(str(reference_date)[:10]).replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)
        except Exception:
            end_dt = now_utc
    else:
        end_dt = now_utc

    clamped_days = min(max(1, int(lookback_days)), 30)
    start_dt = end_dt - timedelta(days=clamped_days)
    notification = None
    if lookback_days > 30:
        notification = "Lookback window clamped to 30 days maximum to prevent stale narrative decay."

    # Check if historical backtest (> 3 days in past) — never scrape live headlines into past dates
    if (now_utc - end_dt).days > 3:
        return [], {
            "window_used": f"{start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')}",
            "latest_timestamp": end_dt.isoformat(),
            "latency_minutes": 0.0,
            "notification": "Historical date requested: live RSS headline scraping disabled to enforce zero lookahead.",
        }

    raw_items: List[Dict[str, Any]] = []
    seen_keys = set()

    def _add(title: str, source: str, dt_obj: datetime):
        if not title:
            return
        key = re.sub(r"[^a-zA-Z0-9 ]", "", title.lower()).strip()
        if len(key) <= 12 or key in seen_keys:
            return
        if dt_obj.tzinfo is None:
            dt_obj = dt_obj.replace(tzinfo=timezone.utc)
        if dt_obj < start_dt or dt_obj > end_dt:
            return
        seen_keys.add(key)
        raw_items.append({"title": title.strip(), "source": source, "dt": dt_obj})

    # Source A: Google News Macro RSS
    queries = [
        "Federal Reserve OR ECB interest rates inflation",
        "Eurozone economy OR US Treasury yields tariffs",
    ]
    for q in queries:
        try:
            url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=en-US&gl=US&ceid=US:en"
            xml_bytes = _http_get_bytes(url, timeout=6)
            root = ET.fromstring(xml_bytes)
            for item in root.findall(".//item")[:10]:
                title = item.findtext("title") or ""
                pub_str = item.findtext("pubDate") or ""
                try:
                    dt_obj = email.utils.parsedate_to_datetime(pub_str)
                except Exception:
                    dt_obj = now_utc
                _add(title, "Source A: Google News RSS", dt_obj)
        except Exception:
            continue

    # Source B: Yahoo Finance anchor ETFs
    for sym in ["SPY", "QQQ", "GLD", "BZ=F"]:
        try:
            news_list = yf.Ticker(sym).news or []
            for n in news_list[:4]:
                content = n.get("content", {}) if isinstance(n, dict) else {}
                title = content.get("title") or n.get("title") or ""
                pub_str = content.get("pubDate") or ""
                if pub_str:
                    dt_obj = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
                elif n.get("providerPublishTime"):
                    dt_obj = datetime.fromtimestamp(int(n["providerPublishTime"]), tz=timezone.utc)
                else:
                    dt_obj = now_utc
                _add(title, f"Source B: Yahoo Finance ({sym})", dt_obj)
        except Exception:
            continue

    # Source C: CNBC Economy RSS
    try:
        xml_bytes = _http_get_bytes("https://www.cnbc.com/id/20910258/device/rss/rss.html", timeout=6)
        root = ET.fromstring(xml_bytes)
        for item in root.findall(".//item")[:10]:
            title = item.findtext("title") or ""
            pub_str = item.findtext("pubDate") or ""
            try:
                dt_obj = email.utils.parsedate_to_datetime(pub_str)
            except Exception:
                dt_obj = now_utc
            _add(title, "Source C: CNBC Economy", dt_obj)
    except Exception:
        pass

    raw_items.sort(key=lambda x: x["dt"], reverse=True)
    latest_ts = raw_items[0]["dt"] if raw_items else end_dt
    latency_min = round(max(0.0, (now_utc - latest_ts).total_seconds() / 60.0), 1)
    return raw_items[:25], {
        "window_used": f"{start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')}",
        "latest_timestamp": latest_ts.isoformat(),
        "latency_minutes": latency_min,
        "notification": notification,
    }


def _check_binary_event_alerts(as_of_date: str) -> List[str]:
    alerts: List[str] = []
    try:
        ref = datetime.fromisoformat(str(as_of_date)[:10]).date()
    except Exception:
        return alerts
    for bank, m_str in CENTRAL_BANK_MEETINGS_2026:
        m_date = datetime.fromisoformat(m_str).date()
        delta_d = (m_date - ref).days
        if 0 <= delta_d <= 5:
            alerts.append(
                f"BINARY EVENT RISK ({bank} meeting on {m_str}, in {delta_d}d): "
                f"Asymmetric rate repricing risk — review leveraged & long-duration exposures carefully at HITL."
            )
    return alerts


def evaluate_qualitative_news_agent(
    as_of_date: Optional[str] = None,
    us_2y_5d_bps: Optional[float] = None,
    eur_2y_5d_bps: Optional[float] = None,
    use_llm: bool = True,
    fetch_headlines: bool = True,
) -> QualitativeNewsBriefing:
    """
    Main entry point for the Qualitative Policy & News Agent (HITL-ONLY).
    """
    ref_date = as_of_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # 1. Official Fed & ECB PDFs (downloaded locally) + Authentic Executive Summaries
    fed_latest, fed_prev = get_central_bank_artifact("FED", reference_date=ref_date)
    ecb_latest, ecb_prev = get_central_bank_artifact("ECB", reference_date=ref_date)

    # 2. Central Bank Redline Diff + 4-Axis Tone Shift + Policy-Market Divergence
    fed_shift = compute_central_bank_tone_shift(fed_latest, fed_prev, rate_2y_5d_bps=us_2y_5d_bps, use_llm=use_llm)
    ecb_shift = compute_central_bank_tone_shift(ecb_latest, ecb_prev, rate_2y_5d_bps=eur_2y_5d_bps, use_llm=use_llm)

    # 3. Market Headlines classified by Theme, Direction, Transmission Channel & Priced-In status
    headlines, meta = fetch_hitl_headlines(reference_date=ref_date) if fetch_headlines else (
        [],
        {"window_used": ref_date, "latest_timestamp": ref_date, "latency_minutes": 0.0, "notification": None},
    )

    # Xetra close cutoff for Priced-In vs Overnight check: as_of_date 16:30 UTC (17:30 CET)
    try:
        t1_close_utc = datetime.fromisoformat(ref_date[:10]).replace(hour=16, minute=30, tzinfo=timezone.utc)
    except Exception:
        t1_close_utc = datetime.now(timezone.utc)

    classified: List[ClassifiedHeadlineItem] = []
    pos_tot = neg_tot = 0
    for h in headlines:
        t_low = h["title"].lower()
        words = re.findall(r"\b[a-z\-]+\b", t_low)
        pos = sum(1 for w in words if w in LM_POSITIVE)
        neg = sum(1 for w in words if w in LM_NEGATIVE)
        pos_tot += pos
        neg_tot += neg

        if pos > neg:
            direction = "POSITIVE"
        elif neg > pos:
            direction = "NEGATIVE"
        elif pos > 0 and neg > 0:
            direction = "MIXED"
        else:
            direction = "NEUTRAL"

        matched_themes = [th for th, kws in THEME_KEYWORDS.items() if any(kw in t_low for kw in kws)]
        if not matched_themes:
            matched_themes = ["Broad Macro"]

        priced_status = "OVERNIGHT_UNPRICED" if h["dt"] > t1_close_utc else "LIKELY_PRICED_IN"
        classified.append(
            ClassifiedHeadlineItem(
                title=h["title"],
                source=h["source"],
                published_at=h["dt"].isoformat(),
                themes=matched_themes,
                direction=direction,
                transmission_channel=_classify_transmission_channel(t_low),
                priced_in_status=priced_status,
            )
        )

    sent_score = round(float(np.clip((pos_tot - neg_tot) / ((pos_tot + neg_tot) + 1e-6), -1.0, 1.0)), 2) if headlines else 0.0
    if sent_score < -0.25:
        news_regime = "HEADLINE_PANIC"
    elif sent_score > 0.25:
        news_regime = "RISK_EXPANSION"
    elif (pos_tot + neg_tot) == 0:
        news_regime = "NEUTRAL"
    else:
        news_regime = "POLICY_UNCERTAINTY"

    # Prioritize OVERNIGHT_UNPRICED headlines at the top of event clusters
    overnight = [c.title for c in classified if c.priced_in_status == "OVERNIGHT_UNPRICED"]
    top_clusters = (overnight + [c.title for c in classified if c.title not in overnight])[:3]

    binary_alerts = _check_binary_event_alerts(ref_date)
    if fed_shift.divergence_explanation:
        binary_alerts.append(f"FED {fed_shift.market_divergence_flag}: {fed_shift.divergence_explanation}")
    if ecb_shift.divergence_explanation:
        binary_alerts.append(f"ECB {ecb_shift.market_divergence_flag}: {ecb_shift.divergence_explanation}")

    hitl_brief = (
        f"[HITL QUALITATIVE BRIEFING — 0% Optimizer Weight]\n"
        f"• FED ({fed_latest.title}, PDF archived: {fed_latest.pdf_downloaded}): "
        f"Tone Shift={fed_shift.llm_tone_shift:+.2f} ({fed_shift.shift_label}, {fed_shift.confidence})\n"
        f"• ECB ({ecb_latest.title}, PDF archived: {ecb_latest.pdf_downloaded}): "
        f"Tone Shift={ecb_shift.llm_tone_shift:+.2f} ({ecb_shift.shift_label}, {ecb_shift.confidence})\n"
        f"• Headlines Analyzed: {len(classified)} ({len(overnight)} overnight unpriced since T-1 Xetra close) | "
        f"Reference Sentiment={sent_score:+.2f} ({news_regime})."
    )

    return QualitativeNewsBriefing(
        as_of_date=ref_date,
        optimizer_weight=0.0,
        fed_report=fed_latest,
        ecb_report=ecb_latest,
        fed_tone_shift=fed_shift,
        ecb_tone_shift=ecb_shift,
        headline_sentiment_score=sent_score,
        news_regime=news_regime,
        classified_headlines=classified,
        top_event_clusters=top_clusters,
        binary_event_alerts=binary_alerts,
        total_headlines_analyzed=len(classified),
        latest_scraped_timestamp=meta["latest_timestamp"],
        news_latency_minutes=meta["latency_minutes"],
        timeframe_window_used=meta["window_used"],
        timeframe_notification=meta.get("notification"),
        hitl_executive_brief=hitl_brief,
    )
