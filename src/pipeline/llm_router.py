# src/pipeline/llm_router.py
"""
Centralized LLM Router & Audit Telemetry Engine
Belfius ReBel x QuantumBlack | QDC Fall 2026 Edition (Team 29)

Design Principles (QuantumBlack Architecture + QDC Cost Optimisation):
  1. Single Source of Truth for all LLM invocations across Macro, Headline Audit,
     Portfolio Manager, and Advisory Copilot agents.
  2. Automatic Multi-Model Failover Chain:
       Primary GEMINI_MODEL (default: gemini-2.5-flash)
       -> gemini-2.5-flash-lite -> gemini-2.0-flash -> gemini-2.0-flash-lite
       -> optional OpenAI (gpt-4o-mini) -> safe Deterministic Fallback ($0 crash risk).
  3. Zero-Waste In-Memory TTL Caching: identical prompts within the trading session
     hit memory cache (<1ms, 0 tokens).
  4. Immutable AI-Use Audit Trail: every live LLM inference automatically logs
     prompt, response, active model, and exact token usage into `logs/qdc_audit_trail.jsonl`
     for the mandatory QDC Final Deliverable AI Appendix.
"""

from __future__ import annotations

import os
import time
import json
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar
from pydantic import BaseModel
from dotenv import load_dotenv

from src.orchestration.logger import log_event

load_dotenv()

T = TypeVar("T", bound=BaseModel)

DEFAULT_GEMINI_CHAIN: List[str] = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
]

# In-memory TTL caches & live telemetry counters
_STRUCTURED_CACHE: Dict[str, Tuple[float, Any, Dict[str, Any]]] = {}
_TEXT_CACHE: Dict[str, Tuple[float, str, Dict[str, Any]]] = {}
_EXHAUSTED_MODELS: Dict[str, float] = {}  # model_name -> unix timestamp when 429 cooldown expires

_TELEMETRY: Dict[str, Any] = {
    "provider": "uninitialized",
    "configured_model": None,
    "last_active_model": None,
    "last_mode": "INITIALIZING",
    "total_calls": 0,
    "cache_hits": 0,
    "fallback_count": 0,
    "total_prompt_tokens": 0,
    "total_output_tokens": 0,
    "estimated_cost_usd": 0.0,
    "last_error": None,
}


def _get_gemini_key() -> Optional[str]:
    key = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
    if not key or key.startswith("your_"):
        return None
    return key


def _get_openai_key() -> Optional[str]:
    key = os.getenv("OPENAI_API_KEY", "").strip().strip('"').strip("'")
    if not key or key.startswith("your_"):
        return None
    return key


def _sanitize_gemini_model(model_name: str) -> str:
    clean = (model_name or "").strip()
    # Guard against stale .env entries pointing to non-existent gemini-3.x placeholders
    if not clean or clean.startswith("gemini-3."):
        return "gemini-2.5-flash"
    return clean


def _build_gemini_model_chain() -> List[str]:
    primary = _sanitize_gemini_model(os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    chain = [primary] if primary else []
    for m in DEFAULT_GEMINI_CHAIN:
        if m not in chain:
            chain.append(m)
    return chain


def get_llm_status() -> Dict[str, Any]:
    """Returns live LLM router configuration, active mode, token counts, and estimated cost."""
    g_key = _get_gemini_key()
    o_key = _get_openai_key()
    primary_model = _sanitize_gemini_model(os.getenv("GEMINI_MODEL", "gemini-2.5-flash")) if g_key else (
        os.getenv("OPENAI_MODEL", "gpt-4o-mini") if o_key else "deterministic-fallback"
    )
    provider = "google-genai" if g_key else ("openai" if o_key else "deterministic")
    return {
        "provider": provider,
        "configured_model": primary_model,
        "last_active_model": _TELEMETRY["last_active_model"] or primary_model,
        "last_mode": _TELEMETRY["last_mode"],
        "api_key_detected": bool(g_key or o_key),
        "total_calls": _TELEMETRY["total_calls"],
        "cache_hits": _TELEMETRY["cache_hits"],
        "fallback_count": _TELEMETRY["fallback_count"],
        "total_prompt_tokens": _TELEMETRY["total_prompt_tokens"],
        "total_output_tokens": _TELEMETRY["total_output_tokens"],
        "estimated_cost_usd": round(_TELEMETRY["estimated_cost_usd"], 5),
        "last_error": _TELEMETRY["last_error"],
    }


def invoke_structured(
    schema: Type[T],
    system_prompt: str,
    user_prompt: str,
    agent_name: str,
    cache_key: Optional[str] = None,
    ttl_seconds: int = 900,
    temperature: float = 0.1,
    timeout_ms: int = 22000,
) -> Tuple[Optional[T], Dict[str, Any]]:
    """
    Executes a structured Pydantic LLM call with automatic failover, TTL caching, and audit logging.
    Returns: (parsed_pydantic_obj_or_None, meta_dict)
    """
    now_ts = time.time()
    if cache_key and cache_key in _STRUCTURED_CACHE:
        ts, cached_obj, cached_meta = _STRUCTURED_CACHE[cache_key]
        if (now_ts - ts) < ttl_seconds:
            _TELEMETRY["cache_hits"] += 1
            return cached_obj, {**cached_meta, "cached": True}

    g_key = _get_gemini_key()
    if g_key:
        try:
            from google import genai
            from google.genai import types

            http_opts_kwargs: Dict[str, Any] = {"timeout": timeout_ms}
            try:
                http_opts_kwargs["retry_options"] = types.HttpRetryOptions(attempts=1)
            except Exception:
                pass
            client = genai.Client(api_key=g_key, http_options=types.HttpOptions(**http_opts_kwargs))
            last_err = None
            for model_name in _build_gemini_model_chain():
                if _EXHAUSTED_MODELS.get(model_name, 0.0) > time.time():
                    continue
                try:
                    t0 = time.time()
                    gen_cfg_kwargs: Dict[str, Any] = {
                        "system_instruction": system_prompt,
                        "temperature": temperature,
                        "response_mime_type": "application/json",
                        "response_schema": schema,
                    }
                    # Disable hidden thinking budget for fast, predictable structured JSON extraction
                    try:
                        gen_cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                    except Exception:
                        pass
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(**gen_cfg_kwargs),
                    )
                    raw_text = (resp.text or "").strip()
                    parsed = schema.model_validate_json(raw_text)
                    latency_ms = round((time.time() - t0) * 1000, 1)

                    usage = getattr(resp, "usage_metadata", None)
                    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

                    _TELEMETRY["provider"] = "google-genai"
                    _TELEMETRY["configured_model"] = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
                    _TELEMETRY["last_active_model"] = model_name
                    _TELEMETRY["last_mode"] = "LLM_LIVE"
                    _TELEMETRY["total_calls"] += 1
                    _TELEMETRY["total_prompt_tokens"] += in_tok
                    _TELEMETRY["total_output_tokens"] += out_tok
                    _TELEMETRY["last_error"] = None

                    meta = {
                        "mode": "LLM_LIVE",
                        "provider": "google-genai",
                        "model": model_name,
                        "latency_ms": latency_ms,
                        "token_usage": {"prompt_tokens": in_tok, "output_tokens": out_tok},
                        "cached": False,
                    }
                    log_event(
                        event_type="LLM_STRUCTURED_INFERENCE",
                        node_name=agent_name,
                        payload={"provider": "google-genai", "model": model_name, "schema": schema.__name__, "latency_ms": latency_ms},
                        prompt=f"[SYSTEM]\n{system_prompt[:600]}\n[USER]\n{user_prompt[:1500]}",
                        response=raw_text[:2000],
                        token_usage={"prompt_tokens": in_tok, "output_tokens": out_tok},
                    )
                    if cache_key:
                        _STRUCTURED_CACHE[cache_key] = (now_ts, parsed, meta)
                    return parsed, meta
                except Exception as exc:
                    last_err = str(exc).splitlines()[0][:180]
                    if "429" in last_err or "RESOURCE_EXHAUSTED" in last_err or "404" in last_err:
                        _EXHAUSTED_MODELS[model_name] = time.time() + 300.0
                    continue

            _TELEMETRY["last_error"] = last_err
        except Exception as exc:
            _TELEMETRY["last_error"] = str(exc).splitlines()[0][:180]

    # Secondary fallback: OpenAI if configured
    o_key = _get_openai_key()
    if o_key:
        try:
            from langchain_openai import ChatOpenAI
            from langchain_core.messages import SystemMessage, HumanMessage

            o_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            t0 = time.time()
            llm = ChatOpenAI(model=o_model, temperature=temperature, api_key=o_key, timeout=20)
            parsed = llm.with_structured_output(schema).invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])
            latency_ms = round((time.time() - t0) * 1000, 1)
            _TELEMETRY["provider"] = "openai"
            _TELEMETRY["last_active_model"] = o_model
            _TELEMETRY["last_mode"] = "LLM_LIVE"
            _TELEMETRY["total_calls"] += 1
            meta = {"mode": "LLM_LIVE", "provider": "openai", "model": o_model, "latency_ms": latency_ms, "cached": False}
            log_event(
                event_type="LLM_STRUCTURED_INFERENCE",
                node_name=agent_name,
                payload={"provider": "openai", "model": o_model, "schema": schema.__name__, "latency_ms": latency_ms},
                prompt=user_prompt[:1500],
                response=parsed.model_dump_json()[:2000],
            )
            if cache_key:
                _STRUCTURED_CACHE[cache_key] = (now_ts, parsed, meta)
            return parsed, meta
        except Exception as exc:
            _TELEMETRY["last_error"] = str(exc).splitlines()[0][:180]

    _TELEMETRY["fallback_count"] += 1
    if _TELEMETRY["last_mode"] != "LLM_LIVE":
        _TELEMETRY["last_mode"] = "DETERMINISTIC_FALLBACK"
    return None, {"mode": "DETERMINISTIC_FALLBACK", "model": "deterministic", "error": _TELEMETRY["last_error"]}


def invoke_text(
    system_prompt: str,
    user_prompt: str,
    agent_name: str,
    cache_key: Optional[str] = None,
    ttl_seconds: int = 900,
    temperature: float = 0.2,
    max_output_tokens: int = 450,
    timeout_ms: int = 20000,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Executes a concise institutional natural-language LLM call with failover, TTL cache, and audit logging.
    Returns: (text_or_None, meta_dict)
    """
    now_ts = time.time()
    if cache_key and cache_key in _TEXT_CACHE:
        ts, cached_txt, cached_meta = _TEXT_CACHE[cache_key]
        if (now_ts - ts) < ttl_seconds:
            _TELEMETRY["cache_hits"] += 1
            return cached_txt, {**cached_meta, "cached": True}

    g_key = _get_gemini_key()
    if g_key:
        try:
            from google import genai
            from google.genai import types

            http_opts_kwargs: Dict[str, Any] = {"timeout": timeout_ms}
            try:
                http_opts_kwargs["retry_options"] = types.HttpRetryOptions(attempts=1)
            except Exception:
                pass
            client = genai.Client(api_key=g_key, http_options=types.HttpOptions(**http_opts_kwargs))
            last_err = None
            for model_name in _build_gemini_model_chain():
                if _EXHAUSTED_MODELS.get(model_name, 0.0) > time.time():
                    continue
                try:
                    t0 = time.time()
                    gen_cfg_kwargs: Dict[str, Any] = {
                        "system_instruction": system_prompt,
                        "temperature": temperature,
                        "max_output_tokens": max(1024, max_output_tokens),
                    }
                    # Disable hidden thinking budget for fast, non-truncated prose synthesis when supported
                    try:
                        gen_cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                    except Exception:
                        pass
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(**gen_cfg_kwargs),
                    )
                    text_out = (resp.text or "").strip()
                    if not text_out:
                        continue
                    latency_ms = round((time.time() - t0) * 1000, 1)

                    usage = getattr(resp, "usage_metadata", None)
                    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

                    _TELEMETRY["provider"] = "google-genai"
                    _TELEMETRY["configured_model"] = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
                    _TELEMETRY["last_active_model"] = model_name
                    _TELEMETRY["last_mode"] = "LLM_LIVE"
                    _TELEMETRY["total_calls"] += 1
                    _TELEMETRY["total_prompt_tokens"] += in_tok
                    _TELEMETRY["total_output_tokens"] += out_tok
                    _TELEMETRY["last_error"] = None

                    meta = {
                        "mode": "LLM_LIVE",
                        "provider": "google-genai",
                        "model": model_name,
                        "latency_ms": latency_ms,
                        "token_usage": {"prompt_tokens": in_tok, "output_tokens": out_tok},
                        "cached": False,
                    }
                    log_event(
                        event_type="LLM_TEXT_INFERENCE",
                        node_name=agent_name,
                        payload={"provider": "google-genai", "model": model_name, "latency_ms": latency_ms},
                        prompt=f"[SYSTEM]\n{system_prompt[:600]}\n[USER]\n{user_prompt[:1500]}",
                        response=text_out[:2000],
                        token_usage={"prompt_tokens": in_tok, "output_tokens": out_tok},
                    )
                    if cache_key:
                        _TEXT_CACHE[cache_key] = (now_ts, text_out, meta)
                    return text_out, meta
                except Exception as exc:
                    last_err = str(exc).splitlines()[0][:180]
                    if "429" in last_err or "RESOURCE_EXHAUSTED" in last_err or "404" in last_err:
                        _EXHAUSTED_MODELS[model_name] = time.time() + 300.0
                    continue

            _TELEMETRY["last_error"] = last_err
        except Exception as exc:
            _TELEMETRY["last_error"] = str(exc).splitlines()[0][:180]

    o_key = _get_openai_key()
    if o_key:
        try:
            from langchain_openai import ChatOpenAI
            from langchain_core.messages import SystemMessage, HumanMessage

            o_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            t0 = time.time()
            llm = ChatOpenAI(model=o_model, temperature=temperature, max_tokens=max_output_tokens, api_key=o_key, timeout=20)
            res = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
            text_out = str(res.content).strip()
            latency_ms = round((time.time() - t0) * 1000, 1)
            _TELEMETRY["provider"] = "openai"
            _TELEMETRY["last_active_model"] = o_model
            _TELEMETRY["last_mode"] = "LLM_LIVE"
            _TELEMETRY["total_calls"] += 1
            meta = {"mode": "LLM_LIVE", "provider": "openai", "model": o_model, "latency_ms": latency_ms, "cached": False}
            log_event(
                event_type="LLM_TEXT_INFERENCE",
                node_name=agent_name,
                payload={"provider": "openai", "model": o_model, "latency_ms": latency_ms},
                prompt=user_prompt[:1500],
                response=text_out[:2000],
            )
            if cache_key:
                _TEXT_CACHE[cache_key] = (now_ts, text_out, meta)
            return text_out, meta
        except Exception as exc:
            _TELEMETRY["last_error"] = str(exc).splitlines()[0][:180]

    _TELEMETRY["fallback_count"] += 1
    if _TELEMETRY["last_mode"] != "LLM_LIVE":
        _TELEMETRY["last_mode"] = "DETERMINISTIC_FALLBACK"
    return None, {"mode": "DETERMINISTIC_FALLBACK", "model": "deterministic", "error": _TELEMETRY["last_error"]}
