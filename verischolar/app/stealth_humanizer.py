"""
VeriScholar Stealth Humanizer Studio — Agentic Multi-Model Humanizer & Deep Scan Engine.

Architecture (per gemini-agent-playbook):
  - Deterministic Code Layer: Markdown & structure parser, placeholder locking,
    unlimited-word chunking, citation/numeric/keyword verification, TF-IDF + content-stem
    semantic similarity, anti-gibberish fluency gate, word-level diff, DOCX export.
  - Multi-Provider Cross-Tokenizer Router: Rotates across Groq open-weights, Mistral
    European tokenizers, and Gemini models so output never inherits a single LLM fingerprint,
    with circuit-breaker failover and a 100% offline deterministic base engine.
  - Independent Adversarial Detector & Bounded Ultra Loop: Evaluates candidates via
    GPTTrace INT8 ONNX + Lukkinen 3x DeBERTa OR-ensemble + DistilGPT-2 PPL/GLTR/Curvature
    + Stylometry & 40-pattern AI-ism audit, enforcing bounded iterations, duration cap,
    repeated-failure stop rule, and strict semantic/fact anchoring to original_text.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime
import difflib
import io
import json
import math
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .ai_detector import (
    DEFAULT_LM_MODEL,
    GPTTRACE_ONNX_REPO,
    _cached_lm_score,
    _compute_stylometry_sentence,
    _load_causal_lm,
    _load_gpttrace_onnx,
    _score_gpttrace_onnx_windows,
    analyze_ai_content,
    audit_academic_ai_isms,
)
from .config import get_gemini_api_key, get_groq_api_key, get_mistral_api_key
from .document_parser import SentenceUnit, parse_document
from .humanizer import (
    _CITE_RE,
    _NUM_RE,
    _OFFLINE_TRANSITION_SWAPS,
    _coerce_text_value,
    _extract_json_dict,
    detect_academic_discipline,
)
from .telemetry_logger import (
    is_provider_available,
    log_diagnostic_event,
    record_provider_success,
)

# ---------------------------------------------------------------------------
# Configuration Profiles (Levels 1..10, Model Tiers, Styles, Readability)
# ---------------------------------------------------------------------------

LEVEL_PROFILES: Dict[int, Dict[str, Any]] = {
    1: {
        "level": 1,
        "label": "Minimal Polish",
        "description": "Light cleanup keeping original wording",
        "temperature": 0.45,
        "top_p": 0.85,
        "burstiness_target_cv": 0.30,
        "min_semantic_sim": 0.72,
        "allow_splits": False,
        "rewrite_directives": "Make minimal targeted edits: remove robotic AI transitions and clichés while keeping 85%+ of the original phrasing and sentence boundaries intact.",
    },
    2: {
        "level": 2,
        "label": "Gentle Flow",
        "description": "Subtle phrasing fixes with low variation",
        "temperature": 0.55,
        "top_p": 0.88,
        "burstiness_target_cv": 0.33,
        "min_semantic_sim": 0.66,
        "allow_splits": False,
        "rewrite_directives": "Smooth stiff phrasing, replace predictable LLM adverbs/verbs, and vary sentence openers gently without altering core structure.",
    },
    3: {
        "level": 3,
        "label": "Light Rewrite",
        "description": "Natural wording polish with mild rhythm shift",
        "temperature": 0.62,
        "top_p": 0.90,
        "burstiness_target_cv": 0.36,
        "min_semantic_sim": 0.60,
        "allow_splits": False,
        "rewrite_directives": "Rephrase passive or formulaic clauses into direct active prose while staying close to the source sentence cadence.",
    },
    4: {
        "level": 4,
        "label": "Balanced Polish",
        "description": "Moderate restructuring with natural tone",
        "temperature": 0.70,
        "top_p": 0.91,
        "burstiness_target_cv": 0.38,
        "min_semantic_sim": 0.55,
        "allow_splits": True,
        "rewrite_directives": "Restructure clauses, break uniform AI rhythm, and substitute human idiomatic transitions while preserving every detail.",
    },
    5: {
        "level": 5,
        "label": "Standard Humanize",
        "description": "Clear rewrite balancing flow and detection safety",
        "temperature": 0.76,
        "top_p": 0.92,
        "burstiness_target_cv": 0.41,
        "min_semantic_sim": 0.50,
        "allow_splits": True,
        "rewrite_directives": "Rebuild sentences from their underlying meaning using varied syntactic templates, concrete subjects, and deliberate short/long pacing contrast.",
    },
    6: {
        "level": 6,
        "label": "Enhanced Variation",
        "description": "Stronger clause restructuring and burstiness",
        "temperature": 0.82,
        "top_p": 0.93,
        "burstiness_target_cv": 0.43,
        "min_semantic_sim": 0.47,
        "allow_splits": True,
        "rewrite_directives": "Transform predictable dependency trees, invert clause order, eliminate participial tails, and inject crisp 6-10 word anchor sentences.",
    },
    7: {
        "level": 7,
        "label": "Deep Stealth",
        "description": "High variation targeting strict AI detectors",
        "temperature": 0.86,
        "top_p": 0.94,
        "burstiness_target_cv": 0.46,
        "min_semantic_sim": 0.43,
        "allow_splits": True,
        "rewrite_directives": "Substantially re-architect sentence cadence: alternate short punchy statements (5-10 words) with analytical 22-34 word sentences; remove all LLM symmetry.",
    },
    8: {
        "level": 8,
        "label": "Heavy Stealth",
        "description": "Heavy rewrite with maximum variation",
        "temperature": 0.90,
        "top_p": 0.95,
        "burstiness_target_cv": 0.48,
        "min_semantic_sim": 0.40,
        "allow_splits": True,
        "rewrite_directives": "Perform a heavy structural rewrite with maximum syntactic diversity. Break multi-clause AI sentences into asymmetric bursts, vary lexical choices unpredictably yet naturally, and keep 100% factual meaning.",
    },
    9: {
        "level": 9,
        "label": "Aggressive Bypass",
        "description": "Aggressive structural overhaul for stubborn text",
        "temperature": 0.94,
        "top_p": 0.96,
        "burstiness_target_cv": 0.50,
        "min_semantic_sim": 0.36,
        "allow_splits": True,
        "rewrite_directives": "Rewrite aggressively from scratch at the clause and discourse level. Avoid every top-100 predictable continuation pattern while remaining crisp, grammatical, and faithful to the facts.",
    },
    10: {
        "level": 10,
        "label": "Maximum Adversarial",
        "description": "Maximum entropy overhaul with strict fact lock",
        "temperature": 0.98,
        "top_p": 0.97,
        "burstiness_target_cv": 0.54,
        "min_semantic_sim": 0.34,
        "allow_splits": True,
        "rewrite_directives": "Apply maximum human-like unpredictability: sharp contrast in sentence lengths (4-word hooks + 30-word deep clauses), fresh non-template phrasing, zero LLM clichés, and 100% preserved facts.",
    },
}

MODEL_TIERS: Dict[str, Dict[str, Any]] = {
    "ghost_mini": {
        "id": "ghost_mini",
        "name": "Stealth Mini",
        "badge": "Fast",
        "description": "Single-pass parallel humanizer ranked with GPTTrace ONNX + Stylometry.",
        "default_drafts": 2,
        "use_deep_v2_final": False,
        "max_iterations": 1,
    },
    "ghost_pro": {
        "id": "ghost_pro",
        "name": "Stealth Pro",
        "badge": "Cross-Tokenizer",
        "description": "Generates diverse drafts across rotated Groq, Mistral, and Gemini tokenizers and scores with V2 Deep Ensemble.",
        "default_drafts": 3,
        "use_deep_v2_final": True,
        "max_iterations": 1,
    },
    "ghost_ultra": {
        "id": "ghost_ultra",
        "name": "Ultra Loop",
        "badge": "Experimental",
        "description": "Bounded adversarial loop (Generate -> Guard -> V2 Detect -> Surgical Re-Humanize) targeting lowest AI score.",
        "default_drafts": 3,
        "use_deep_v2_final": True,
        "max_iterations": 3,
    },
    "offline": {
        "id": "offline",
        "name": "Offline Engine",
        "badge": "Zero-API",
        "description": "100% local deterministic syntactic & burstiness reshaper — works with zero network or API limits.",
        "default_drafts": 2,
        "use_deep_v2_final": False,
        "max_iterations": 1,
    },
}

STYLE_PROFILES: Dict[str, Dict[str, str]] = {
    "auto": {
        "label": "Auto-Detect",
        "instruction": "Match the source text's genre naturally (scholarly if academic, clear editorial if article, crisp prose if general).",
    },
    "academic": {
        "label": "Academic / Research",
        "instruction": "Formal peer-reviewed scholarly tone. Zero slang, zero second-person ('you'), zero contractions, exact disciplinary terms intact.",
    },
    "essay": {
        "label": "Essay / Assignment",
        "instruction": "Clear, thoughtful university essay voice with varied cadence, concrete examples/claims, and natural transitions.",
    },
    "article": {
        "label": "Blog / Article",
        "instruction": "Engaging editorial voice written by a seasoned human journalist: direct openings, active verbs, crisp observations.",
    },
    "business": {
        "label": "Business / Report",
        "instruction": "Crisp executive prose: concrete outcomes, active ownership, zero corporate buzzword fluff.",
    },
    "general": {
        "label": "General / Casual",
        "instruction": "Natural everyday human writing: relaxed rhythm, plain phrasing, contractions allowed where natural, zero robotic stiffness.",
    },
}

READABILITY_PROFILES: Dict[str, Dict[str, str]] = {
    "university": {
        "label": "University",
        "instruction": "Sophisticated yet direct university-level vocabulary without pretentious filler.",
    },
    "high_school": {
        "label": "High School",
        "instruction": "Clear, accessible wording understandable to a high-school reader while keeping all facts accurate.",
    },
    "professional": {
        "label": "Professional",
        "instruction": "Polished domain-expert clarity suited for workplace reports and publications.",
    },
    "conversational": {
        "label": "Conversational",
        "instruction": "Warm, direct, plain-spoken human voice with natural sentence rhythm.",
    },
}

# Extended general/essay/article deterministic de-slop swaps (supplements _OFFLINE_TRANSITION_SWAPS)
_EXTENDED_OFFLINE_SWAPS: List[Tuple[str, str]] = [
    (r"\bin\s+today'?s\s+(?:fast-paced|digital|modern|interconnected|ever-changing)\s+(?:world|era|society|landscape)\b,?\s*", "Today, "),
    (r"\bwith\s+the\s+(?:rapid|advent|rise)\s+(?:advancement|growth|emergence)\s+of\b", "as"),
    (r"\bnavigate\s+the\s+complexities\s+of\b", "handle"),
    (r"\bgame[\-\s]chang(?:er|ing)\b", "major shift"),
    (r"\bcutting[\-\s]edge\b", "modern"),
    (r"\bstate[\-\s]of[\-\s]the[\-\s]art\b", "current"),
    (r"\bparamount\s+importance\b", "central priority"),
    (r"\bin\s+summary,\s*", "Put simply, "),
    (r"\bto\s+summarize,\s*", "In short, "),
    (r"\ball\s+things\s+considered,\s*", "Taken together, "),
    (r"\bon\s+the\s+other\s+hand,\s*", "By contrast, "),
    (r"\bin\s+addition\s+to\s+this,\s*", "Beyond this, "),
    (r"\btherefore,\s*", "For this reason, "),
    (r"\bhowever,\s*", "Still, "),
    (r"\bnevertheless,\s*", "Even so, "),
    (r"\bnonetheless,\s*", "Still, "),
    (r"\bnotably,\s*", "In particular, "),
    (r"\bimportantly,\s*", "Above all, "),
    (r"\bcrucially,\s*", "More to the point, "),
    (r"\bsignificantly,\s*", "Measurably, "),
    (r"\bundoubtedly,\s*", "Clearly, "),
    (r"\bindeed,\s*", "In fact, "),
    (r"\bensur(?:e|es|ing)\s+that\b", "keep"),
    (r"\bcomprehensive\s+(?:understanding|overview|guide|analysis)\b", "full picture"),
    (r"\bdelv(?:e|es|ed|ing)\s+into\b", "look closely at"),
    (r"\bfoster(?:s|ed|ing)?\b", "build"),
    (r"\bleverag(?:e|es|ed|ing)\b", "use"),
    (r"\bstreamlin(?:e|es|ed|ing)\b", "simplify"),
    (r"\bempower(?:s|ed|ing)?\b", "enable"),
    (r"\bseamless(?:ly)?\b", "smooth"),
    (r"\bmyriad\s+of\b", "many"),
    (r"\bplethora\s+of\b", "wide range of"),
]

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "while", "where",
    "in", "on", "at", "by", "for", "with", "from", "to", "of", "as", "into", "through",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "could", "should", "may", "might", "can", "must", "this",
    "that", "these", "those", "it", "its", "they", "them", "their", "we", "our", "you",
    "your", "he", "she", "his", "her", "which", "who", "whom", "what", "such", "also",
    "very", "more", "most", "much", "many", "some", "any", "all", "no", "not", "only",
    "other", "another", "each", "every", "both", "few", "moreover", "furthermore",
    "additionally", "consequently", "however", "therefore", "thus", "hence",
}

HISTORY_PATH = Path(__file__).resolve().parent / "data" / "humanizer_history.json"
_HISTORY_LOCK = threading.Lock()
_MAX_HISTORY = 50
_STUDIO_GENAI_CACHE: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Layer 1: Deterministic Markdown Detection, Structure & Placeholder Locking
# ---------------------------------------------------------------------------

_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S", re.MULTILINE)
_MD_BULLET_RE = re.compile(r"^\s*[-*+]\s+\S", re.MULTILINE)
_MD_NUMBERED_RE = re.compile(r"^\s*\d+[\.\)]\s+\S", re.MULTILINE)
_MD_BOLD_ITALIC_RE = re.compile(r"(\*\*[^*\n]+\*\*|__[^_\n]+__|(?<!\*)\*[^*\n]+\*(?!\*))")
_MD_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_MD_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+|[^)\s]+)\)")
_MD_QUOTE_RE = re.compile(r"^\s*>\s+\S", re.MULTILINE)
_MD_TABLE_RE = re.compile(r"^\s*\|.+\|\s*$", re.MULTILINE)
_URL_RE = re.compile(r"https?://[^\s<>)\]]+")


def detect_markdown_warnings(text: str) -> Dict[str, Any]:
    """Inspect input text for Markdown syntax so UI can warn and offer Preserve vs Strip."""
    if not text:
        return {"has_markdown": False, "count": 0, "elements": [], "warning_message": ""}
    elements: List[str] = []
    checks = [
        ("Headings (#)", _MD_HEADING_RE),
        ("Bullet Lists (- / *)", _MD_BULLET_RE),
        ("Numbered Lists (1.)", _MD_NUMBERED_RE),
        ("Bold / Italic (**text**)", _MD_BOLD_ITALIC_RE),
        ("Code Blocks (```)", _MD_CODE_FENCE_RE),
        ("Inline Code (`code`)", _MD_INLINE_CODE_RE),
        ("Links ([label](url))", _MD_LINK_RE),
        ("Blockquotes (>)", _MD_QUOTE_RE),
        ("Markdown Tables (|...|)", _MD_TABLE_RE),
    ]
    total_hits = 0
    for name, rx in checks:
        hits = rx.findall(text)
        if hits:
            total_hits += len(hits)
            elements.append(f"{name}: {len(hits)}")
    has_md = total_hits > 0
    msg = (
        f"Markdown syntax detected ({', '.join(elements[:4])}{'...' if len(elements) > 4 else ''}). "
        "Formatting preservation is ON by default so headings, lists, and code stay intact — or switch to Strip Markdown for plain prose."
        if has_md
        else ""
    )
    return {
        "has_markdown": has_md,
        "count": total_hits,
        "elements": elements,
        "warning_message": msg,
    }


def strip_markdown_to_plain(text: str) -> str:
    """Strip common Markdown wrappers cleanly while keeping readable paragraphs."""
    out = _MD_CODE_FENCE_RE.sub(lambda m: m.group(0).strip("`").strip(), text)
    out = _MD_LINK_RE.sub(r"\1", out)
    out = re.sub(r"^\s{0,3}#{1,6}\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\s*>\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"\*\*([^*\n]+)\*\*|__([^_\n]+)__", lambda m: m.group(1) or m.group(2), out)
    out = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", out)
    out = re.sub(r"`([^`\n]+)`", r"\1", out)
    return out


def _lock_inline_tokens(text: str) -> Tuple[str, Dict[str, str]]:
    """Mask inline code (`...`), markdown links, and URLs with __LOCK_i__ placeholders."""
    locks: Dict[str, str] = {}
    counter = [0]

    def _add_lock(val: str) -> str:
        key = f"__LOCK_{counter[0]}__"
        counter[0] += 1
        locks[key] = val
        return key

    masked = _MD_INLINE_CODE_RE.sub(lambda m: _add_lock(m.group(0)), text)
    masked = _MD_LINK_RE.sub(lambda m: _add_lock(m.group(0)), masked)
    masked = _URL_RE.sub(lambda m: _add_lock(m.group(0)), masked)
    return masked, locks


def _unlock_inline_tokens(text: str, locks: Dict[str, str]) -> str:
    out = text
    for key, val in locks.items():
        out = out.replace(key, val)
    return out


def segment_structured_blocks(text: str, preserve_formatting: bool = True) -> List[Dict[str, Any]]:
    """
    Segment text into structured blocks:
      code_block, heading, table_row, blockquote, list_item, prose, blank.
    When preserve_formatting=False, strips markdown first and treats paragraphs as prose.
    """
    src = text.replace("\r\n", "\n")
    if not preserve_formatting:
        src = strip_markdown_to_plain(src)

    lines = src.split("\n")
    blocks: List[Dict[str, Any]] = []
    i = 0
    prose_buf: List[str] = []

    def _flush_prose() -> None:
        if prose_buf:
            joined = " ".join(x.strip() for x in prose_buf if x.strip()).strip()
            if joined:
                masked, locks = _lock_inline_tokens(joined)
                blocks.append({
                    "type": "prose",
                    "prefix": "",
                    "text": joined,
                    "masked_text": masked,
                    "locks": locks,
                    "rewritable": True,
                })
            prose_buf.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Fenced code block
        if preserve_formatting and stripped.startswith("```"):
            _flush_prose()
            fence_lines = [line]
            i += 1
            while i < len(lines):
                fence_lines.append(lines[i])
                if lines[i].strip().startswith("```"):
                    i += 1
                    break
                i += 1
            blocks.append({
                "type": "code_block",
                "prefix": "",
                "text": "\n".join(fence_lines),
                "masked_text": "\n".join(fence_lines),
                "locks": {},
                "rewritable": False,
            })
            continue

        if not stripped:
            _flush_prose()
            blocks.append({"type": "blank", "prefix": "", "text": "", "masked_text": "", "locks": {}, "rewritable": False})
            i += 1
            continue

        if preserve_formatting and re.match(r"^\s{0,3}#{1,6}\s+", line):
            _flush_prose()
            blocks.append({"type": "heading", "prefix": "", "text": line, "masked_text": line, "locks": {}, "rewritable": False})
            i += 1
            continue

        if preserve_formatting and re.match(r"^\s*\|.+\|\s*$", line):
            _flush_prose()
            blocks.append({"type": "table_row", "prefix": "", "text": line, "masked_text": line, "locks": {}, "rewritable": False})
            i += 1
            continue

        if preserve_formatting:
            m_quote = re.match(r"^(\s*>\s+)(.+)$", line)
            if m_quote:
                _flush_prose()
                body = m_quote.group(2).strip()
                masked, locks = _lock_inline_tokens(body)
                blocks.append({
                    "type": "blockquote",
                    "prefix": m_quote.group(1),
                    "text": body,
                    "masked_text": masked,
                    "locks": locks,
                    "rewritable": len(body.split()) >= 6,
                })
                i += 1
                continue

            m_list = re.match(r"^(\s*(?:[-*+]|\d+[\.\)])\s+(?:\*\*[^*\n]{2,40}:\*\*\s*)?)(.+)$", line)
            if m_list:
                _flush_prose()
                body = m_list.group(2).strip()
                masked, locks = _lock_inline_tokens(body)
                blocks.append({
                    "type": "list_item",
                    "prefix": m_list.group(1),
                    "text": body,
                    "masked_text": masked,
                    "locks": locks,
                    "rewritable": len(body.split()) >= 6,
                })
                i += 1
                continue

        # Regular prose line (or short standalone title line)
        if len(stripped.split()) <= 8 and stripped.endswith(":"):
            _flush_prose()
            blocks.append({"type": "heading", "prefix": "", "text": line, "masked_text": line, "locks": {}, "rewritable": False})
            i += 1
            continue

        prose_buf.append(stripped)
        i += 1

    _flush_prose()
    return blocks


def reassemble_blocks(blocks: List[Dict[str, Any]], rewritten_by_idx: Dict[int, str]) -> str:
    """Reassemble structured blocks deterministically, preserving blank lines and prefixes."""
    lines_out: List[str] = []
    for idx, blk in enumerate(blocks):
        if blk["type"] == "blank":
            lines_out.append("")
            continue
        txt = rewritten_by_idx.get(idx, blk["text"])
        if idx in rewritten_by_idx and blk.get("locks"):
            txt = _unlock_inline_tokens(txt, blk["locks"])
        lines_out.append(f"{blk.get('prefix', '')}{txt}")
    # Collapse >2 consecutive blank lines
    joined = "\n".join(lines_out)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _chunk_rewritable_indices(
    blocks: List[Dict[str, Any]],
    target_words: int = 290,
    max_items_per_chunk: int = 8,
) -> List[List[int]]:
    """Group rewritable block indices into ~260-340 word batches for unlimited-length documents."""
    chunks: List[List[int]] = []
    cur: List[int] = []
    cur_words = 0
    for idx, blk in enumerate(blocks):
        if not blk.get("rewritable"):
            continue
        wc = len(blk["masked_text"].split())
        if wc < 4:
            continue
        if cur and (cur_words + wc > target_words or len(cur) >= max_items_per_chunk):
            chunks.append(cur)
            cur = []
            cur_words = 0
        cur.append(idx)
        cur_words += wc
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------------------
# Layer 2: Deterministic Quality, Meaning & Anti-Gibberish Guardrails
# ---------------------------------------------------------------------------

def _verify_facts_and_terms(
    orig: str,
    cand: str,
    protected_terms: Optional[List[str]] = None,
) -> Tuple[bool, List[str]]:
    """Verify 100% survival of citations, numbers, __LOCK_i__ tokens, and protected keywords."""
    missing: List[str] = []
    o_cits = set(_CITE_RE.findall(orig))
    n_cits = set(_CITE_RE.findall(cand))
    for c in o_cits:
        if c not in n_cits:
            missing.append(f"citation:{c}")

    orig_clean = re.sub(r"[\u2010-\u2015\u2212]", "-", orig)
    cand_clean = re.sub(r"[\u2010-\u2015\u2212]", "-", cand)
    orig_norm = re.sub(r"(\d+(?:\.\d+)?)\s+per\s*cent\b", r"\1%", orig_clean, flags=re.IGNORECASE)
    cand_norm = re.sub(r"(\d+(?:\.\d+)?)\s+per\s*cent\b", r"\1%", cand_clean, flags=re.IGNORECASE)
    o_nums = set(_NUM_RE.findall(orig_norm))
    raw_n_nums = set(_NUM_RE.findall(cand_norm)) | set(_NUM_RE.findall(cand_clean))
    n_nums_norm = raw_n_nums | {n.rstrip("%") for n in raw_n_nums}
    for num in o_nums:
        base_num = num.rstrip("%")
        if num not in n_nums_norm and base_num not in n_nums_norm:
            missing.append(f"number:{num}")

    for lock_tok in re.findall(r"__LOCK_\d+__", orig):
        if lock_tok not in cand:
            missing.append(f"token:{lock_tok}")

    if protected_terms:
        low_orig = orig.lower()
        low_cand = cand.lower()
        for term in protected_terms:
            t_clean = term.strip()
            if t_clean and t_clean.lower() in low_orig and t_clean.lower() not in low_cand:
                missing.append(f"term:{t_clean}")

    return len(missing) == 0, missing


def _content_stems(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z]{3,}", text.lower())
    return {t[:5] for t in tokens if t not in _STOPWORDS}


def _semantic_similarity(orig: str, cand: str) -> float:
    """Instant offline semantic similarity via TF-IDF (1-2 grams) + content-stem Jaccard."""
    o = (orig or "").strip()
    c = (cand or "").strip()
    if not o or not c:
        return 0.0
    if o == c:
        return 1.0

    # Content-word stem overlap
    s1 = _content_stems(o)
    s2 = _content_stems(c)
    stem_jacc = (len(s1 & s2) / max(1, len(s1 | s2))) if (s1 or s2) else 0.5

    # TF-IDF cosine similarity (char/word n-grams resilient to synonyms + inflection)
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)
        mat = vec.fit_transform([o, c])
        tfidf_cos = float((mat[0] @ mat[1].T).toarray()[0, 0])
    except Exception:
        tfidf_cos = stem_jacc

    # Character trigram overlap helps preserve similarity across morphological rewrites
    try:
        cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), lowercase=True)
        cmat = cvec.fit_transform([o, c])
        char_cos = float((cmat[0] @ cmat[1].T).toarray()[0, 0])
    except Exception:
        char_cos = tfidf_cos

    blended = 0.40 * tfidf_cos + 0.35 * char_cos + 0.25 * stem_jacc
    return round(max(0.0, min(1.0, blended)), 3)


def _fluency_and_gibberish_check(
    orig: str,
    cand: str,
    ppl: Optional[float] = None,
) -> Tuple[bool, float, List[str]]:
    """Reject degenerate rewrites: distortion, stutters, loops, unbalanced punctuation, or extreme PPL."""
    reasons: List[str] = []
    o_words = orig.split()
    c_words = cand.split()
    if not c_words:
        return False, 0.0, ["Empty output"]

    ratio = len(c_words) / max(1, len(o_words))
    if len(o_words) >= 12 and (ratio < 0.50 or ratio > 1.70):
        reasons.append(f"Word count distortion ({ratio:.2f}x)")

    # Adjacent duplicate word stutter (excluding valid numbers)
    low_words = [re.sub(r"^[^\w]+|[^\w]+$", "", w.lower()) for w in c_words]
    for a, b in zip(low_words, low_words[1:]):
        if a and a == b and a.isalpha() and a not in ("had", "that"):
            reasons.append(f"Repeated adjacent word '{a} {b}'")
            break

    # Per-paragraph / 150-word window 4-gram repetition loop (avoids false positives across distant paragraphs)
    if len(low_words) >= 12:
        orig_low = [re.sub(r"^[^\w]+|[^\w]+$", "", w.lower()) for w in o_words]
        orig_paras = [p.strip() for p in re.split(r"\n\s*\n", orig) if p.strip()]
        max_orig_4gram = 0
        for op in orig_paras or [orig]:
            op_w = [re.sub(r"^[^\w]+|[^\w]+$", "", w.lower()) for w in op.split()]
            op_counts: Dict[Tuple[str, ...], int] = {}
            for i in range(max(0, len(op_w) - 3)):
                fg = tuple(op_w[i : i + 4])
                op_counts[fg] = op_counts.get(fg, 0) + 1
                if op_counts[fg] > max_orig_4gram:
                    max_orig_4gram = op_counts[fg]

        cand_paras = [p.strip() for p in re.split(r"\n\s*\n", cand) if p.strip()] or [cand]
        loop_found = False
        for cp in cand_paras:
            cp_w = [re.sub(r"^[^\w]+|[^\w]+$", "", w.lower()) for w in cp.split()]
            for start in range(0, max(1, len(cp_w)), 150):
                win_w = cp_w[start : start + 150]
                if len(win_w) < 12:
                    continue
                counts: Dict[Tuple[str, ...], int] = {}
                for i in range(len(win_w) - 3):
                    fg = tuple(win_w[i : i + 4])
                    counts[fg] = counts.get(fg, 0) + 1
                    if counts[fg] >= 3 and counts[fg] > max(1, max_orig_4gram):
                        reasons.append("Repeated 4-gram phrase loop")
                        loop_found = True
                        break
                if loop_found:
                    break
            if loop_found:
                break

    if abs(cand.count("(") - cand.count(")")) > 1:
        reasons.append("Unbalanced parentheses")

    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", cand):
        reasons.append("Control characters detected")

    # Perplexity sweet-spot check (requires >=45 words for stable LM PPL; markdown/code also raises BPE PPL)
    has_code_or_md = bool("`" in cand or "```" in cand or re.search(r"^\s*#{1,6}\s", cand, re.M))
    if len(c_words) < 45:
        ppl_cap = 550.0
        ppl_warn = 380.0
    elif has_code_or_md:
        ppl_cap = 450.0
        ppl_warn = 320.0
    else:
        ppl_cap = 220.0
        ppl_warn = 145.0
    fluency = 1.0
    if ppl is not None:
        if ppl > ppl_cap:
            reasons.append(f"High perplexity gibberish risk (PPL={ppl:.1f})")
            fluency -= 0.45
        elif ppl > ppl_warn:
            fluency -= 0.15
        elif ppl < 22.0:
            fluency -= 0.10

    fluency -= 0.25 * len(reasons)
    fluency = round(max(0.0, min(1.0, fluency)), 3)
    ok = len(reasons) == 0 and fluency >= 0.45
    return ok, fluency, reasons


_INFLECTION_SWAPS: List[Tuple[str, str]] = [
    (r"\butilized\b", "used"),
    (r"\butilizing\b", "using"),
    (r"\butilizes\b", "uses"),
    (r"\butilize\b", "use"),
    (r"\bfacilitated\b", "aided"),
    (r"\bfacilitating\b", "aiding"),
    (r"\bfacilitates\b", "supports"),
    (r"\bfacilitate\b", "support"),
    (r"\bleveraged\b", "applied"),
    (r"\bleveraging\b", "applying"),
    (r"\bleverages\b", "uses"),
    (r"\bleverage\b", "use"),
]


def _deterministic_deslop(
    text: str,
    style: str = "auto",
    level: int = 5,
    variant_seed: int = 0,
    allow_splits: bool = True,
) -> str:
    """
    Style-aware deterministic syntactic de-slop & burstiness reshaper.
    Works as post-processor for LLM outputs AND as core of the 100% offline base engine.
    """
    out = text.replace("—", ", ").replace("–", "-")
    for pat, rep in _INFLECTION_SWAPS:
        out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    for pat, rep in _OFFLINE_TRANSITION_SWAPS:
        out = re.sub(pat, rep, out, flags=re.IGNORECASE)

    if style != "academic" or level >= 6:
        for pat, rep in _EXTENDED_OFFLINE_SWAPS:
            out = re.sub(pat, rep, out, flags=re.IGNORECASE)

    # Style-specific slight contractions for non-academic casual/article prose
    if style in ("general", "article", "essay") and level >= 5:
        contractions = [
            (r"\bdo not\b", "don't"),
            (r"\bdoes not\b", "doesn't"),
            (r"\bcannot\b", "can't"),
            (r"\bit is\b", "it's"),
            (r"\bthat is\b", "that's"),
            (r"\bthey are\b", "they're"),
        ]
        # Apply selectively based on variant_seed so drafts diverge organically
        for idx, (pat, rep) in enumerate(contractions):
            if (idx + variant_seed) % 2 == 0:
                out = re.sub(pat, rep, out, count=1, flags=re.IGNORECASE)

    # Burstiness clause splitting for uniform long sentences
    if allow_splits and level >= 4:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", out) if s.strip()]
        reshaped_sents: List[str] = []
        for s_idx, s in enumerate(sents):
            wc = len(s.split())
            should_split = (wc >= 24) or (level >= 7 and wc >= 19 and (s_idx + variant_seed) % 2 == 0)
            if should_split:
                pivot_words = ["At the same time,", "In practice,", "Even so,", "Beyond that,"]
                pivot = pivot_words[(s_idx + variant_seed) % len(pivot_words)]
                s_new = re.sub(
                    r",\s+(?:and|while|whereas|whereby|although)\s+([a-z])",
                    lambda m: f". {pivot} {m.group(1).upper()}",
                    s,
                    count=1,
                )
                if s_new == s:
                    s_new = re.sub(
                        r",\s+which\s+([a-z]+s\b)",
                        lambda m: f". This pattern {m.group(1)}",
                        s,
                        count=1,
                    )
                s = s_new
            reshaped_sents.append(s)
        out = " ".join(reshaped_sents)

    # Variant opener shuffling for multi-draft offline diversity
    if variant_seed % 3 == 1 and level >= 5:
        out = re.sub(r"^In addition,\s+", "Alongside this, ", out)
        out = re.sub(r"^Similarly,\s+", "In much the same way, ", out)
    elif variant_seed % 3 == 2 and level >= 5:
        out = re.sub(r"^In addition,\s+", "", out)
        out = re.sub(r"^Similarly,\s+", "", out)
        out = re.sub(r"^As a result,\s+", "Because of that, ", out)

    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()
    if out and out[0].islower():
        out = out[0].upper() + out[1:]
    out = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), out)
    return out


# ---------------------------------------------------------------------------
# Multi-Provider Cross-Tokenizer LLM Router
# ---------------------------------------------------------------------------

def _build_provider_chain(temperature: float, top_p: float) -> List[Dict[str, Any]]:
    """Build ordered list of distinct model families across Groq, Mistral, and Gemini."""
    groq_key = get_groq_api_key()
    mistral_key = get_mistral_api_key()
    gem_key = get_gemini_api_key()

    chain: List[Dict[str, Any]] = []
    if groq_key:
        chain.extend([
            {
                "id": "groq:openai/gpt-oss-120b",
                "family": "openai_oss_120b",
                "kind": "openai_compat",
                "url": "https://api.groq.com/openai/v1/chat/completions",
                "key": groq_key,
                "model": "openai/gpt-oss-120b",
                "params": {
                    "temperature": min(1.05, temperature),
                    "top_p": top_p,
                    "reasoning_effort": "low",
                    "max_completion_tokens": 1800,
                },
                "timeout": 20.0,
            },
            {
                "id": "groq:openai/gpt-oss-20b",
                "family": "openai_oss_20b",
                "kind": "openai_compat",
                "url": "https://api.groq.com/openai/v1/chat/completions",
                "key": groq_key,
                "model": "openai/gpt-oss-20b",
                "params": {
                    "temperature": min(1.0, temperature),
                    "top_p": top_p,
                    "reasoning_effort": "low",
                    "max_completion_tokens": 1600,
                },
                "timeout": 16.0,
            },
            {
                "id": "groq:qwen/qwen3.8-27b",
                "family": "qwen",
                "kind": "openai_compat",
                "url": "https://api.groq.com/openai/v1/chat/completions",
                "key": groq_key,
                "model": "qwen/qwen3.8-27b",
                "params": {
                    "temperature": min(1.0, temperature),
                    "top_p": top_p,
                    "max_tokens": 600,
                    "response_format": {"type": "json_object"},
                },
                "timeout": 18.0,
            },
        ])

    if gem_key:
        chain.extend([
            {
                "id": "gemini:gemini-flash-lite-latest",
                "family": "gemini",
                "kind": "gemini",
                "key": gem_key,
                "model": "gemini-flash-lite-latest",
                "temperature": min(1.0, temperature),
                "timeout": 20.0,
            },
            {
                "id": "gemini:gemini-3.5-flash-lite",
                "family": "gemini",
                "kind": "gemini",
                "key": gem_key,
                "model": "gemini-3.5-flash-lite",
                "temperature": min(1.0, temperature),
                "timeout": 22.0,
            },
        ])

    if mistral_key:
        chain.extend([
            {
                "id": "mistral:open-mistral-nemo",
                "family": "mistral",
                "kind": "openai_compat",
                "url": "https://api.mistral.ai/v1/chat/completions",
                "key": mistral_key,
                "model": "open-mistral-nemo",
                "params": {
                    "temperature": min(1.05, temperature),
                    "top_p": top_p,
                    "response_format": {"type": "json_object"},
                },
                "timeout": 20.0,
            },
            {
                "id": "mistral:ministral-14b-latest",
                "family": "mistral",
                "kind": "openai_compat",
                "url": "https://api.mistral.ai/v1/chat/completions",
                "key": mistral_key,
                "model": "ministral-14b-latest",
                "params": {
                    "temperature": min(1.0, temperature),
                    "top_p": top_p,
                    "response_format": {"type": "json_object"},
                },
                "timeout": 18.0,
            },
            {
                "id": "mistral:mistral-small-latest",
                "family": "mistral",
                "kind": "openai_compat",
                "url": "https://api.mistral.ai/v1/chat/completions",
                "key": mistral_key,
                "model": "mistral-small-latest",
                "params": {
                    "temperature": min(1.0, temperature),
                    "top_p": top_p,
                    "response_format": {"type": "json_object"},
                },
                "timeout": 18.0,
            },
        ])

    return chain


def _call_provider_json(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.85,
    top_p: float = 0.94,
    provider_slot: int = 0,
    prefer_fast: bool = False,
    job_id: Optional[str] = None,
) -> Tuple[Optional[Any], str]:
    """
    Cross-tokenizer provider router with slot rotation & automatic circuit-breaker failover.
    Rotating `provider_slot` distributes drafts across distinct families (Groq, Mistral, Gemini).
    """
    full_chain = _build_provider_chain(temperature, top_p)
    if not full_chain:
        return None, "offline_deterministic"

    # Build rotated order prioritizing distinct model families first when provider_slot > 0
    if prefer_fast:
        ordered = full_chain
    else:
        # Pick primary representatives of each family so slot=0,1,2 hit different tokenizers!
        fam_buckets: Dict[str, List[Dict[str, Any]]] = {}
        for spec in full_chain:
            fam_buckets.setdefault(spec["family"], []).append(spec)
        fam_keys = list(fam_buckets.keys())
        rotated_fams = fam_keys[provider_slot % len(fam_keys) :] + fam_keys[: provider_slot % len(fam_keys)]
        ordered = []
        max_len = max(len(v) for v in fam_buckets.values())
        for depth in range(max_len):
            for fk in rotated_fams:
                if depth < len(fam_buckets[fk]):
                    ordered.append(fam_buckets[fk][depth])

    for idx, spec in enumerate(ordered):
        prov_id = spec["id"]
        if not is_provider_available(prov_id):
            continue
        next_label = ordered[idx + 1]["id"] if idx + 1 < len(ordered) else "offline_deterministic"
        t0 = time.perf_counter()
        try:
            if spec["kind"] == "openai_compat":
                body = {
                    "model": spec["model"],
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    **spec["params"],
                }
                with httpx.Client(timeout=spec["timeout"]) as cl:
                    resp = cl.post(
                        spec["url"],
                        headers={
                            "Authorization": f"Bearer {spec['key']}",
                            "Content-Type": "application/json",
                        },
                        json=body,
                    )
                lat = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    content = (((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                    parsed = _extract_json_dict(content)
                    if parsed is not None:
                        record_provider_success("stealth_humanizer", prov_id, lat, job_id=job_id)
                        return parsed, prov_id
                    log_diagnostic_event(
                        level="WARN_FAILOVER",
                        subsystem="stealth_humanizer",
                        provider=prov_id,
                        message="Non-JSON response; failing over.",
                        status_code=200,
                        latency_ms=lat,
                        error_type="invalid_json",
                        fallback_used=next_label,
                        job_id=job_id,
                    )
                else:
                    sc = resp.status_code
                    cd = 120 if sc == 429 else (1800 if sc in (401, 403) else 30)
                    etype = "rate_limit_429" if sc == 429 else ("auth_or_tier_403" if sc in (401, 403) else f"http_{sc}")
                    log_diagnostic_event(
                        level="WARN_FAILOVER",
                        subsystem="stealth_humanizer",
                        provider=prov_id,
                        message=resp.text[:220],
                        status_code=sc,
                        latency_ms=lat,
                        error_type=etype,
                        fallback_used=next_label,
                        cooldown_seconds=cd,
                        job_id=job_id,
                    )
            else:
                from google import genai
                from google.genai import types

                gem_key = spec["key"]
                client = _STUDIO_GENAI_CACHE.get(gem_key)
                if client is None:
                    client = genai.Client(
                        api_key=gem_key,
                        http_options=types.HttpOptions(
                            timeout=int(spec["timeout"] * 1000),
                            retry_options=types.HttpRetryOptions(attempts=1),
                        ),
                    )
                    _STUDIO_GENAI_CACHE[gem_key] = client
                resp = client.models.generate_content(
                    model=spec["model"],
                    contents=f"{system_prompt}\n\n{user_prompt}",
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=spec["temperature"],
                    ),
                )
                lat = (time.perf_counter() - t0) * 1000.0
                parsed = _extract_json_dict(resp.text or "")
                if parsed is not None:
                    record_provider_success("stealth_humanizer", prov_id, lat, job_id=job_id)
                    return parsed, prov_id
        except Exception as exc:
            lat = (time.perf_counter() - t0) * 1000.0
            err_s = str(exc)
            sc = 429 if ("429" in err_s or "RESOURCE_EXHAUSTED" in err_s) else None
            log_diagnostic_event(
                level="WARN_FAILOVER",
                subsystem="stealth_humanizer",
                provider=prov_id,
                message=f"{type(exc).__name__}: {err_s[:200]}",
                status_code=sc,
                latency_ms=lat,
                error_type="rate_limit_429" if sc == 429 else "network_or_api_error",
                fallback_used=next_label,
                cooldown_seconds=120 if sc == 429 else 25,
                job_id=job_id,
            )

    return None, "offline_deterministic"


# ---------------------------------------------------------------------------
# Prompt Builder
# ---------------------------------------------------------------------------

_PERSONA_DIRECTIVES: List[Tuple[str, str]] = [
    (
        "plain_dry",
        "Write as a plain, understated, matter-of-fact analyst or researcher jotting down clear prose. "
        "Use ordinary direct verbs ('cuts', 'uses', 'shows', 'helps', 'occurs in', 'tends to') and slightly uneven, unpolished natural clause flow (e.g., 'which is why', 'also helps', 'during shaky quarters'). "
        "Keep sentence length close to the original (±20% words), with NO dramatic hooks and NO neat motivational closing sentences.",
    ),
    (
        "plain_conversational",
        "Imagine explaining the exact same facts out loud to a smart colleague in straightforward sentences, then writing it down cleanly without slang or hype. "
        "Start directly with the subject, connect ideas with plain everyday transitions ('which means', 'over time', 'for most teams'), and end plainly without a clincher.",
    ),
    (
        "direct_concise",
        "Write crisp, unadorned factual prose that drops all filler and ornamental adjectives. "
        "Prefer short active clauses, concrete nouns as subjects, and plain numbers/citations kept verbatim.",
    ),
]


def _build_stealth_system_prompt(
    level: int,
    style: str,
    readability: str,
    discipline: str,
    lock_sentence_count: bool,
    protected_terms: List[str],
    extra_feedback: str = "",
    persona_idx: int = 0,
) -> str:
    style_lbl = STYLE_PROFILES.get(style, STYLE_PROFILES["auto"])["label"]
    read_lbl = READABILITY_PROFILES.get(readability, READABILITY_PROFILES["university"])["label"]
    persona_name, persona_rule = _PERSONA_DIRECTIVES[persona_idx % len(_PERSONA_DIRECTIVES)]
    terms_note = f" Keep exact terms: {', '.join(protected_terms)}." if protected_terms else ""
    lock_note = " Keep exact sentence count." if lock_sentence_count else " Vary sentence lengths naturally."
    retry_note = f" Feedback: {extra_feedback}" if extra_feedback else ""

    return (
        f"Rewrite the text into plain, understated, matter-of-fact human prose ({style_lbl}, {read_lbl}, level {level}/10, {persona_name}). "
        f"{persona_rule}{lock_note} "
        "Use ordinary everyday words and direct active sentences; replace stiff Latinate/corporate phrases with plain English "
        "(e.g. 'volatile fiscal quarters'->'shaky quarters', 'mitigates'->'cuts down on', 'facilitating'->'helping', 'utilize'->'use'). "
        "FORBIDDEN: em-dashes, 'not just X, it is Y', 'Moreover/Furthermore/Additionally/Consequently/Ultimately/Notably/Similarly', "
        "participial '-ing' tails, dramatic hooks, or neat closing morals. "
        f"Keep EVERY number, percentage, citation ([1,2], p < 0.01), and __LOCK_i__ token verbatim.{terms_note}{retry_note}"
    )


# ---------------------------------------------------------------------------
# Layer 3 & 4: Independent Multi-Engine Detector & Fast Adversarial Ranker
# ---------------------------------------------------------------------------

def scan_text_ai(text: str, detector_version: str = "v2") -> Dict[str, Any]:
    """
    Scan arbitrary text using:
      - V2 Deep Ensemble: Full analyze_ai_content(mode='deep') (Lukkinen 3x DeBERTa OR-ensemble
        + GPTTrace ONNX + DistilGPT-2 PPL/GLTR/Fast-DetectGPT + Stylometry + 40-pattern AI-ism audit)
      - V1 Fast Scan: GPTTrace INT8 ONNX + Stylometry + Burstiness CV (~0.5s)
    """
    clean_text = (text or "").strip()
    md_info = detect_markdown_warnings(clean_text)
    if not clean_text:
        return {
            "overall_ai_percent": 0.0,
            "human_percent": 100.0,
            "raw_ai_signal_percent": 0.0,
            "turnitin_display": "0%",
            "verdict": "Insufficient Text",
            "detector_version": detector_version,
            "sufficient_text": False,
            "word_count": 0,
            "engines_used": [],
            "document_metrics": {},
            "ai_isms_count": 0,
            "ai_isms": [],
            "markdown_info": md_info,
            "sentences": [],
        }

    parsed = parse_document(raw_text=clean_text, filename="studio_input.txt")
    qual_sents = [s for s in parsed.sentences if s.qualifies_for_ai]
    qual_words = sum(s.word_count for s in qual_sents)
    ai_isms = audit_academic_ai_isms(clean_text)

    if detector_version == "v1" or qual_words < 40:
        # Fast V1 path (also handles short 8-39 word snippets cleanly!)
        b_gpt = _load_gpttrace_onnx()
        lm_bundle = _load_causal_lm() if qual_words >= 12 else None

        sent_lens = [s.word_count for s in qual_sents] or [len(clean_text.split())]
        mean_l = float(np.mean(sent_lens))
        std_l = float(np.std(sent_lens)) if len(sent_lens) > 1 else 4.0
        burst_cv = round(std_l / max(1.0, mean_l), 3)
        words_alpha = re.findall(r"[a-zA-Z]+", clean_text.lower())
        doc_ttr = round(len(set(words_alpha)) / max(1, len(words_alpha)), 3)

        # Build ~160-word overlapping prose windows (fast O(N/4) ONNX calls even on 5,000+ words)
        windows: List[Tuple[List[int], str]] = []
        if qual_sents:
            cur_ids: List[int] = []
            cur_txts: List[str] = []
            cur_w = 0
            for idx, s in enumerate(qual_sents):
                cur_ids.append(s.id)
                cur_txts.append(s.text)
                cur_w += s.word_count
                if cur_w >= 140 or idx == len(qual_sents) - 1:
                    windows.append((list(cur_ids), " ".join(cur_txts)))
                    # 50% overlap for smooth sentence coverage
                    if len(cur_ids) > 2:
                        half = len(cur_ids) // 2
                        cur_ids = cur_ids[half:]
                        cur_txts = cur_txts[half:]
                        cur_w = sum(len(t.split()) for t in cur_txts)
                    else:
                        cur_ids, cur_txts, cur_w = [], [], 0
        else:
            windows.append(([0], clean_text))

        g_scores = _score_gpttrace_onnx_windows([w[1] for w in windows], b_gpt) if b_gpt else [0.25] * len(windows)
        engines = [f"onnx:{GPTTRACE_ONNX_REPO}"] if b_gpt else []
        if lm_bundle:
            engines.append(f"causal_lm:{DEFAULT_LM_MODEL}")

        sent_rows: List[Dict[str, Any]] = []
        ppls: List[float] = []
        top100s: List[float] = []
        curvs: List[float] = []

        g_map_lists: Dict[int, List[float]] = {}
        for (w_sids, _), gs in zip(windows, g_scores):
            for sid in w_sids:
                g_map_lists.setdefault(sid, []).append(gs)
        g_map = {sid: float(np.mean(vals)) for sid, vals in g_map_lists.items()}
        # Compute LM score once per paragraph/window (instead of per sentence) for sub-second speed on 1,500+ word texts
        para_lm_map: Dict[int, Tuple[float, float, float, float]] = {}
        if lm_bundle:
            para_texts: Dict[int, List[str]] = {}
            for s in qual_sents:
                para_texts.setdefault(s.paragraph_id, []).append(s.text)
            for pid, p_list in para_texts.items():
                p_txt = " ".join(p_list)
                para_lm_map[pid] = _cached_lm_score(p_txt, lm_bundle)

        for s in parsed.sentences:
            if not s.qualifies_for_ai and qual_words >= 8:
                sent_rows.append({
                    "sentence_id": s.id,
                    "text": s.text,
                    "word_count": s.word_count,
                    "qualifies": False,
                    "ai_probability": 0.0,
                    "label": "excluded",
                    "signals": [],
                })
                continue
            stylo, sigs = _compute_stylometry_sentence(s, burst_cv, doc_ttr)
            g_val = g_map.get(s.id, g_scores[0] if g_scores else 0.25)
            ppl_v, top100_v, curv_v, lm_p = (
                para_lm_map.get(s.paragraph_id) or _cached_lm_score(clean_text if qual_words < 40 else s.text, lm_bundle)
                if lm_bundle
                else (None, None, None, None)
            )
            if ppl_v is not None:
                ppls.append(ppl_v)
                top100s.append(top100_v)  # type: ignore[arg-type]
                curvs.append(curv_v)  # type: ignore[arg-type]

            fused = (0.62 * g_val + 0.23 * (lm_p if lm_p is not None else g_val) + 0.15 * stylo)
            # Short snippet calibration dampening
            if qual_words < 25:
                fused *= 0.85
            fused = round(max(0.0, min(1.0, fused)), 4)
            lbl = (
                "ai_generated" if fused >= 0.65
                else ("ai_paraphrased" if fused >= 0.50 else ("low_ai_signal" if fused >= 0.30 else "human"))
            )
            sent_rows.append({
                "sentence_id": s.id,
                "text": s.text,
                "word_count": s.word_count,
                "qualifies": True,
                "ai_probability": fused,
                "label": lbl,
                "neural_score": round(g_val, 4),
                "perplexity": ppl_v,
                "stylometry_score": stylo,
                "signals": sigs,
            })

        qual_rows = [r for r in sent_rows if r["qualifies"]]
        denom = max(1, sum(r["word_count"] for r in qual_rows))
        flagged_w = sum(r["word_count"] for r in qual_rows if r["label"] in ("ai_generated", "ai_paraphrased"))
        overall_ai = round(min(100.0, (flagged_w / denom) * 100.0), 1)
        raw_ai = round((sum(r["ai_probability"] * r["word_count"] for r in qual_rows) / denom) * 100.0, 1)
        human_pct = round(max(0.0, 100.0 - overall_ai), 1)
        t_disp = "0%" if overall_ai < 1.0 else ("*%" if overall_ai < 20.0 else f"{round(overall_ai)}%")

        verdict = (
            "Likely Human" if overall_ai < 15.0
            else ("Mixed / Borderline" if overall_ai < 45.0 else "AI-Generated Signal")
        )
        return {
            "overall_ai_percent": overall_ai,
            "human_percent": human_pct,
            "raw_ai_signal_percent": raw_ai,
            "turnitin_display": t_disp,
            "verdict": verdict,
            "detector_version": "v1_short" if (detector_version == "v2" and qual_words < 40) else "v1",
            "sufficient_text": parsed.word_count >= 12,
            "word_count": parsed.word_count,
            "engines_used": engines or ["stylometry"],
            "document_metrics": {
                "mean_sentence_length": round(mean_l, 1),
                "burstiness_cv": burst_cv,
                "lexical_diversity_ttr": doc_ttr,
                "avg_perplexity": round(float(np.mean(ppls)), 2) if ppls else None,
                "avg_gltr_top100": round(float(np.mean(top100s)), 3) if top100s else None,
                "avg_fast_detect_curvature": round(float(np.mean(curvs)), 2) if curvs else None,
            },
            "ai_isms_count": len(ai_isms),
            "ai_isms": ai_isms[:20],
            "markdown_info": md_info,
            "sentences": sent_rows,
        }

    # V2 Deep Ensemble
    ai_res = analyze_ai_content(parsed, mode="deep", enable_gemini_critic=False)
    overall_ai = float(ai_res.get("overall_ai_percent", 0.0))
    human_pct = float(ai_res.get("human_percent", 100.0))
    verdict = (
        "Likely Human" if overall_ai < 15.0
        else ("Mixed / Borderline" if overall_ai < 45.0 else "AI-Generated Signal")
    )
    return {
        "overall_ai_percent": overall_ai,
        "human_percent": human_pct,
        "raw_ai_signal_percent": float(ai_res.get("raw_ai_signal_percent", overall_ai)),
        "turnitin_display": ai_res.get("turnitin_display", "0%"),
        "verdict": verdict,
        "detector_version": "v2",
        "sufficient_text": True,
        "word_count": parsed.word_count,
        "engines_used": ai_res.get("engines_used", []),
        "document_metrics": ai_res.get("document_metrics", {}),
        "ai_isms_count": len(ai_isms),
        "ai_isms": ai_isms[:20],
        "markdown_info": md_info,
        "sentences": ai_res.get("sentences", []),
    }


def _score_candidate_composite(
    orig: str,
    cand: str,
    protected_terms: Optional[List[str]] = None,
    ctx_before: str = "",
    ctx_after: str = "",
    min_semantic_sim: float = 0.40,
    target_cv: float = 0.42,
) -> Dict[str, Any]:
    """
    Fast adversarial scorer for ranking rewrite candidates in context:
      GPTTrace INT8 ONNX + DistilGPT-2 PPL/GLTR/Curvature + 40-pattern AI-ism audit
      + Burstiness CV + TF-IDF Semantic Similarity + Fluency/Anti-Gibberish + Fact Lock.
    """
    b_gpt = _load_gpttrace_onnx()
    lm_bundle = _load_causal_lm()

    framed = " ".join(p for p in (ctx_before.strip(), cand.strip(), ctx_after.strip()) if p)
    has_ctx = len(framed.split()) >= 45
    score_txt = framed if has_ctx else cand

    gpt_prob = _score_gpttrace_onnx_windows([score_txt], b_gpt)[0] if b_gpt else 0.25
    if not has_ctx and len(cand.split()) < 25:
        gpt_prob *= 0.80

    ppl_v, top100_v, curv_v, lm_prob = (
        _cached_lm_score(score_txt, lm_bundle) if lm_bundle else (48.0, 0.80, -1.2, 0.30)
    )

    sub_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cand) if len(s.split()) >= 2]
    w_lens = [len(s.split()) for s in sub_sents] or [len(cand.split())]
    cv_val = (float(np.std(w_lens)) / max(1.0, float(np.mean(w_lens)))) if len(w_lens) >= 3 else 0.40

    dummy = SentenceUnit(
        id=0,
        text=cand,
        page=1,
        section="prose",
        paragraph_id=0,
        word_count=len(cand.split()),
        char_start=0,
        char_end=len(cand),
    )
    stylo_sc, _ = _compute_stylometry_sentence(dummy, doc_burstiness_cv=cv_val, doc_ttr=0.52)

    ai_isms = audit_academic_ai_isms(cand)
    sev3 = sum(1 for h in ai_isms if h["severity"] >= 3)

    sem_sim = _semantic_similarity(orig, cand)
    facts_ok, missing_facts = _verify_facts_and_terms(orig, cand, protected_terms)
    fluency_ok, fluency_sc, fluency_issues = _fluency_and_gibberish_check(orig, cand, ppl=ppl_v)

    # Composite AI probability estimate (0..100)
    ai_prob = 0.54 * gpt_prob + 0.28 * lm_prob + 0.18 * stylo_sc
    ai_pct = round(max(1.0, min(99.0, ai_prob * 100.0)), 1)

    # Composite optimization loss (lower = better human rewrite)
    loss = ai_pct
    loss += sev3 * 6.0 + max(0, len(ai_isms) - sev3) * 2.5
    loss += max(0.0, (target_cv - cv_val) * 18.0) if len(w_lens) >= 3 else 0.0
    if not facts_ok:
        loss += 45.0 * len(missing_facts)
    if not fluency_ok:
        loss += 40.0
    if sem_sim < min_semantic_sim:
        loss += (min_semantic_sim - sem_sim) * 70.0
    if ppl_v > 140.0:
        loss += (ppl_v - 140.0) * 0.25

    return {
        "loss": round(loss, 2),
        "ai_percent": ai_pct,
        "human_percent": round(100.0 - ai_pct, 1),
        "semantic_sim": sem_sim,
        "fluency_score": fluency_sc,
        "fluency_ok": fluency_ok,
        "fluency_issues": fluency_issues,
        "facts_ok": facts_ok,
        "missing_facts": missing_facts,
        "ppl": ppl_v,
        "burstiness_cv": round(cv_val, 3),
        "ai_isms_count": len(ai_isms),
    }


# ---------------------------------------------------------------------------
# Draft Generation & Word-Level Diff
# ---------------------------------------------------------------------------

def compute_word_diff(original: str, humanized: str) -> List[Dict[str, str]]:
    """Compute compact word-level diff ops for visual comparison."""
    o_tokens = re.findall(r"\S+\s*", original or "")
    h_tokens = re.findall(r"\S+\s*", humanized or "")
    sm = difflib.SequenceMatcher(None, o_tokens, h_tokens, autojunk=False)
    ops: List[Dict[str, str]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            ops.append({"op": "equal", "text": "".join(h_tokens[j1:j2])})
        elif tag == "replace":
            ops.append({"op": "delete", "text": "".join(o_tokens[i1:i2])})
            ops.append({"op": "insert", "text": "".join(h_tokens[j1:j2])})
        elif tag == "delete":
            ops.append({"op": "delete", "text": "".join(o_tokens[i1:i2])})
        elif tag == "insert":
            ops.append({"op": "insert", "text": "".join(h_tokens[j1:j2])})
    return ops


def _clean_cloud_output(text: str) -> str:
    """Lightweight punctuation normalization for cloud LLM outputs (never injects boilerplate transitions)."""
    out = (
        (text or "")
        .replace("\u2014", ", ")
        .replace("\u2013", "-")
        .replace("\u2011", "-")
        .replace("\u2010", "-")
        .replace("\u00a0", " ")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _extract_block_candidates(parsed: Any, chunk_items: List[Dict[str, Any]]) -> Dict[int, str]:
    """Tolerantly extract per-block text from single-block or multi-block LLM JSON outputs."""
    out: Dict[int, str] = {}
    if parsed is None:
        return out
    if len(chunk_items) == 1:
        idx = chunk_items[0]["idx"]
        if isinstance(parsed, dict):
            for k in ("rewritten", "text", "output", str(idx), "0"):
                if k in parsed and parsed[k]:
                    val = parsed[k]
                    txt = _coerce_text_value(val.get("text") or val.get("rewritten") or val) if isinstance(val, dict) else _coerce_text_value(val)
                    if txt:
                        out[idx] = txt
                        return out
            # Fallback: first non-empty string value in dict
            for v in parsed.values():
                txt = _coerce_text_value(v)
                if len(txt.split()) >= 4:
                    out[idx] = txt
                    return out
        elif isinstance(parsed, str) and len(parsed.split()) >= 4:
            out[idx] = parsed.strip()
        return out

    # Multi-block extraction
    mapping: Dict[str, Any] = {}
    if isinstance(parsed, dict):
        expected = {str(it["idx"]) for it in chunk_items}
        if expected & set(parsed.keys()):
            mapping = parsed
        else:
            for v in parsed.values():
                if isinstance(v, dict) and (expected & set(v.keys())):
                    mapping = v
                    break
                if isinstance(v, list):
                    for el in v:
                        if isinstance(el, dict) and "id" in el:
                            mapping[str(el["id"])] = el
    elif isinstance(parsed, list):
        for el in parsed:
            if isinstance(el, dict) and "id" in el:
                mapping[str(el["id"])] = el

    for it in chunk_items:
        k = str(it["idx"])
        if k in mapping:
            val = mapping[k]
            txt = _coerce_text_value(val.get("text") or val.get("rewritten") or val.get("output") or val) if isinstance(val, dict) else _coerce_text_value(val)
            if txt:
                out[it["idx"]] = txt
    return out


def _rewrite_chunk_cloud(
    chunk_items: List[Dict[str, Any]],
    system_prompt: str,
    level: int,
    style: str,
    readability: str,
    temperature: float,
    top_p: float,
    provider_slot: int,
    prefer_fast: bool,
    protected_terms: List[str],
    job_id: Optional[str] = None,
) -> Tuple[Dict[int, str], str]:
    """Rewrite one ~300-word chunk of blocks and validate each block against deterministic guardrails."""
    if len(chunk_items) == 1:
        user_prompt = (
            f"Rewrite this text following all rules. Keep every __LOCK_i__ placeholder, citation, and number intact:\n\n"
            f"{chunk_items[0]['masked_text']}\n\n"
            'Return ONLY valid JSON: {"rewritten": "..."}'
        )
    else:
        payload = [{"id": str(it["idx"]), "text": it["masked_text"]} for it in chunk_items]
        user_prompt = (
            f"INPUT BLOCKS:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
            "Rewrite every block's \"text\" following all rules. Keep every __LOCK_i__ placeholder, citation, and number intact.\n"
            'Return ONLY valid JSON mapping each block id to its rewritten string: {"0": "...", "1": "..."}'
        )

    parsed, prov_used = _call_provider_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        top_p=top_p,
        provider_slot=provider_slot,
        prefer_fast=prefer_fast,
        job_id=job_id,
    )

    extracted = _extract_block_candidates(parsed, chunk_items)
    out_map: Dict[int, str] = {}
    prof = LEVEL_PROFILES.get(level, LEVEL_PROFILES[6])
    min_sim_floor = 0.12 if level >= 6 else 0.20
    cloud_accepted = 0

    for it in chunk_items:
        idx = it["idx"]
        orig_masked = it["masked_text"]
        cand = extracted.get(idx, "")

        if cand:
            cand = _clean_cloud_output(cand)
            facts_ok, _ = _verify_facts_and_terms(orig_masked, cand, protected_terms)
            fl_ok, _, _ = _fluency_and_gibberish_check(orig_masked, cand)
            sim = _semantic_similarity(orig_masked, cand)
            if facts_ok and fl_ok and sim >= min_sim_floor:
                out_map[idx] = cand
                cloud_accepted += 1
                continue

        # Deterministic safe fallback for any failed/missing block
        out_map[idx] = _deterministic_deslop(
            orig_masked,
            style=style,
            level=level,
            variant_seed=provider_slot,
            allow_splits=prof["allow_splits"],
        )

    honest_prov = prov_used if cloud_accepted > 0 else "offline_deterministic"
    return out_map, honest_prov


def _generate_multi_variants_single_block(
    blocks: List[Dict[str, Any]],
    block_idx: int,
    level: int,
    style: str,
    readability: str,
    discipline: str,
    lock_sentence_count: bool,
    protected_terms: List[str],
    provider_slot: int,
    prefer_fast: bool = False,
    extra_feedback: str = "",
    job_id: Optional[str] = None,
) -> List[Tuple[str, str]]:
    """Request 3 distinct plain-human variants (v1, v2, v3) in ONE LLM call for a single-block input."""
    prof = LEVEL_PROFILES.get(level, LEVEL_PROFILES[6])
    sys_prompt = _build_stealth_system_prompt(
        level=level,
        style=style,
        readability=readability,
        discipline=discipline,
        lock_sentence_count=lock_sentence_count,
        protected_terms=protected_terms,
        extra_feedback=extra_feedback,
        persona_idx=provider_slot,
    )
    orig_masked = blocks[block_idx]["masked_text"]
    user_prompt = (
        f"Rewrite into 3 distinct natural human versions (v1, v2, v3). Keep every __LOCK_i__, citation, and number intact:\n\n"
        f"{orig_masked}\n\n"
        'Return ONLY JSON: {"v1": "...", "v2": "...", "v3": "..."}'
    )
    parsed, prov_used = _call_provider_json(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        temperature=prof["temperature"],
        top_p=prof["top_p"],
        provider_slot=provider_slot,
        prefer_fast=prefer_fast,
        job_id=job_id,
    )
    min_sim_floor = 0.12 if level >= 6 else 0.20
    results: List[Tuple[str, str]] = []
    if isinstance(parsed, dict):
        for k in ("v1", "v2", "v3", "rewritten", "text"):
            raw_v = parsed.get(k)
            if not raw_v:
                continue
            cand = _clean_cloud_output(_coerce_text_value(raw_v))
            facts_ok, _ = _verify_facts_and_terms(orig_masked, cand, protected_terms)
            fl_ok, _, _ = _fluency_and_gibberish_check(orig_masked, cand)
            sim = _semantic_similarity(orig_masked, cand)
            if cand and facts_ok and fl_ok and sim >= min_sim_floor:
                results.append((reassemble_blocks(blocks, {block_idx: cand}), prov_used))
    if not results:
        fb = _deterministic_deslop(
            orig_masked, style=style, level=level, variant_seed=provider_slot, allow_splits=prof["allow_splits"]
        )
        results.append((reassemble_blocks(blocks, {block_idx: fb}), "offline_deterministic"))
    return results


def _generate_single_draft(
    blocks: List[Dict[str, Any]],
    chunks: List[List[int]],
    level: int,
    style: str,
    readability: str,
    discipline: str,
    lock_sentence_count: bool,
    protected_terms: List[str],
    provider_slot: int,
    force_offline: bool = False,
    prefer_fast: bool = False,
    extra_feedback: str = "",
    job_id: Optional[str] = None,
) -> Tuple[str, str]:
    """Generate one complete document draft across unlimited parallel chunks."""
    prof = LEVEL_PROFILES.get(level, LEVEL_PROFILES[6])

    if force_offline or not chunks:
        rewritten: Dict[int, str] = {}
        for idx, blk in enumerate(blocks):
            if blk.get("rewritable"):
                rewritten[idx] = _deterministic_deslop(
                    blk["masked_text"],
                    style=style,
                    level=level,
                    variant_seed=provider_slot + idx,
                    allow_splits=(prof["allow_splits"] and not lock_sentence_count),
                )
        return reassemble_blocks(blocks, rewritten), "offline_deterministic"

    sys_prompt = _build_stealth_system_prompt(
        level=level,
        style=style,
        readability=readability,
        discipline=discipline,
        lock_sentence_count=lock_sentence_count,
        protected_terms=protected_terms,
        extra_feedback=extra_feedback,
        persona_idx=provider_slot,
    )

    rewritten_all: Dict[int, str] = {}
    providers_hit: List[str] = []

    def _run_one(ch_indices: List[int]) -> Tuple[Dict[int, str], str]:
        items = [{"idx": i, "masked_text": blocks[i]["masked_text"]} for i in ch_indices]
        return _rewrite_chunk_cloud(
            chunk_items=items,
            system_prompt=sys_prompt,
            level=level,
            style=style,
            readability=readability,
            temperature=prof["temperature"],
            top_p=prof["top_p"],
            provider_slot=provider_slot,
            prefer_fast=prefer_fast,
            protected_terms=protected_terms,
            job_id=job_id,
        )

    if len(chunks) == 1:
        m, prov = _run_one(chunks[0])
        rewritten_all.update(m)
        providers_hit.append(prov)
    else:
        with ThreadPoolExecutor(max_workers=min(2, len(chunks))) as pool:
            futs = [pool.submit(_run_one, ch) for ch in chunks]
            for fut in as_completed(futs):
                m, prov = fut.result()
                rewritten_all.update(m)
                providers_hit.append(prov)

    primary_prov = next((p for p in providers_hit if p != "offline_deterministic"), "offline_deterministic")
    return reassemble_blocks(blocks, rewritten_all), primary_prov


def _build_sentence_alternatives_map(
    drafts: List[Dict[str, Any]],
    best_draft_text: str,
    original_text: str,
    protected_terms: List[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Build quick initial alternative candidates for each sentence in the winning draft
    by pairing aligned sentences from sibling drafts + deterministic variants.
    """
    best_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", best_draft_text) if s.strip()]
    orig_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", original_text) if s.strip()]
    other_draft_sents = [
        [s.strip() for s in re.split(r"(?<=[.!?])\s+", d["text"]) if s.strip()]
        for d in drafts
        if d["text"] != best_draft_text
    ]

    alt_map: Dict[str, List[Dict[str, Any]]] = {}
    for idx, sent in enumerate(best_sents):
        if len(sent.split()) < 5:
            continue
        anchor_orig = orig_sents[idx] if idx < len(orig_sents) else sent
        seen = {sent}
        cands: List[str] = []
        for ds in other_draft_sents:
            if idx < len(ds) and ds[idx] not in seen:
                cands.append(ds[idx])
                seen.add(ds[idx])
        det_alt = _deterministic_deslop(sent, style="auto", level=7, variant_seed=idx + 1, allow_splits=False)
        if det_alt not in seen:
            cands.append(det_alt)
            seen.add(det_alt)

        scored_alts: List[Dict[str, Any]] = []
        for c in cands[:4]:
            facts_ok, _ = _verify_facts_and_terms(anchor_orig, c, protected_terms)
            if not facts_ok:
                continue
            sim = _semantic_similarity(anchor_orig, c)
            scored_alts.append({
                "text": c,
                "semantic_sim": sim,
                "source": "sibling_draft",
            })
        if scored_alts:
            alt_map[str(idx)] = scored_alts
    return alt_map


def _evaluate_draft_metrics(
    original_text: str,
    draft_text: str,
    protected_terms: List[str],
    detector_version: str,
    use_deep_v2: bool,
) -> Dict[str, Any]:
    """Evaluate a complete draft with the selected detector plus semantic/fluency/fact checks."""
    scan = scan_text_ai(draft_text, detector_version="v2" if use_deep_v2 else detector_version)
    sem_sim = _semantic_similarity(original_text, draft_text)
    facts_ok, missing_facts = _verify_facts_and_terms(original_text, draft_text, protected_terms)
    ppl_v = (scan.get("document_metrics") or {}).get("avg_perplexity")
    has_md = detect_markdown_warnings(draft_text)["has_markdown"]
    fl_ok, fl_sc, fl_issues = _fluency_and_gibberish_check(
        original_text,
        draft_text,
        ppl=None if has_md else ppl_v,
    )
    return {
        "scan": scan,
        "ai_percent": scan["overall_ai_percent"],
        "human_percent": scan["human_percent"],
        "raw_ai_signal_percent": scan["raw_ai_signal_percent"],
        "semantic_sim": sem_sim,
        "facts_ok": facts_ok,
        "missing_facts": missing_facts,
        "fluency_score": fl_sc,
        "fluency_ok": fl_ok,
        "fluency_issues": fl_issues,
        "ppl": ppl_v,
        "burstiness_cv": (scan.get("document_metrics") or {}).get("burstiness_cv"),
        "ai_isms_count": scan.get("ai_isms_count", 0),
    }


# ---------------------------------------------------------------------------
# Main Agentic Humanizer Workflow (humanize / rehumanize / humanize_more / rehumanize_output)
# ---------------------------------------------------------------------------

def run_stealth_humanizer(
    text: str,
    original_text: Optional[str] = None,
    action: str = "humanize",  # humanize | rehumanize | humanize_more | rehumanize_output
    level: int = 8,
    model_tier: str = "ghost_pro",  # ghost_mini | ghost_pro | ghost_ultra | offline
    style: str = "auto",
    readability: str = "university",
    num_drafts: int = 3,
    detector_version: str = "v2",
    preserve_formatting: bool = True,
    lock_sentence_count: bool = False,
    protected_terms: Optional[List[str]] = None,
    target_ai_percent: float = 10.0,
    seed_offset: int = 0,
    baseline_ai_percent: Optional[float] = None,
    save_to_history: bool = True,
) -> Dict[str, Any]:
    """
    Execute the end-to-end Stealth Humanizer workflow and return drafts, before/after
    detector scores, word diff, sentence alternatives, and structured agent trace.
    """
    t_start = time.perf_counter()
    run_id = f"SH-{uuid.uuid4().hex[:8].upper()}"

    raw_input = (text or "").strip()
    if not raw_input:
        raise ValueError("Input text cannot be empty.")

    anchor_original = (original_text or raw_input).strip()
    terms_list = [t.strip() for t in (protected_terms or []) if t and t.strip()]

    # Action calibration
    effective_level = max(1, min(10, int(level)))
    effective_seed = int(seed_offset)
    working_source = raw_input
    if action == "rehumanize":
        effective_seed += 1
        working_source = anchor_original
    elif action == "humanize_more":
        effective_level = min(10, effective_level + 2)
        working_source = anchor_original
    elif action == "rehumanize_output":
        # Re-humanize Output operates on current output while anchoring facts/meaning to anchor_original
        working_source = raw_input
        effective_level = min(10, max(effective_level, 7))
        effective_seed += 1

    tier_cfg = MODEL_TIERS.get(model_tier, MODEL_TIERS["ghost_pro"])
    force_offline = (model_tier == "offline")
    prefer_fast = (model_tier == "ghost_mini")
    n_drafts = max(1, min(5, int(num_drafts or tier_cfg["default_drafts"])))
    if force_offline:
        n_drafts = min(n_drafts, 3)

    trace: List[Dict[str, Any]] = []
    md_info = detect_markdown_warnings(working_source)
    discipline = detect_academic_discipline(anchor_original)
    if style == "auto":
        # Auto-select academic vs general based on detected citations/keywords
        has_cites = bool(_CITE_RE.search(anchor_original))
        hits = sum(1 for kw in ("methodology", "cohort", "hypothesis", "et al", "p <", "abstract") if kw in anchor_original.lower())
        effective_style = "academic" if (has_cites or hits >= 2) else "essay"
    else:
        effective_style = style

    # Step 1: Baseline scan (reuse provided baseline when doing rehumanize/humanize_more on same original)
    if baseline_ai_percent is not None and action in ("rehumanize", "humanize_more"):
        before_scan = None
        before_ai = float(baseline_ai_percent)
        before_isms = len(audit_academic_ai_isms(anchor_original))
    else:
        t_scan0 = time.perf_counter()
        before_scan = scan_text_ai(working_source, detector_version=detector_version)
        before_ai = float(before_scan["overall_ai_percent"])
        before_isms = int(before_scan["ai_isms_count"])
        trace.append({
            "step": "baseline_scan",
            "model": f"detector:{before_scan['detector_version']}",
            "ai_percent": before_ai,
            "latency_ms": round((time.perf_counter() - t_scan0) * 1000.0, 1),
            "note": f"Scanned {before_scan['word_count']} words ({before_isms} AI-isms detected).",
        })

    # Step 2: Segment structure & chunk for unlimited word counts
    blocks = segment_structured_blocks(working_source, preserve_formatting=preserve_formatting)
    chunks = _chunk_rewritable_indices(blocks)

    # Step 3: Generate N diverse drafts across rotated tokenizers (use 3-variants-per-call when single block!)
    draft_raw_outputs: List[Tuple[str, str]] = []
    t_gen0 = time.perf_counter()
    if n_drafts == 1 or force_offline:
        for d_idx in range(n_drafts):
            txt_d, prov_d = _generate_single_draft(
                blocks=blocks,
                chunks=chunks,
                level=effective_level,
                style=effective_style,
                readability=readability,
                discipline=discipline,
                lock_sentence_count=lock_sentence_count,
                protected_terms=terms_list,
                provider_slot=effective_seed + d_idx,
                force_offline=force_offline,
                prefer_fast=prefer_fast,
                job_id=run_id,
            )
            draft_raw_outputs.append((txt_d, prov_d))
    elif len(chunks) == 1 and len(chunks[0]) == 1:
        # Ultra-efficient 3-variants-per-call mode across up to 2 rotated provider families (up to 6 candidates in 2 calls!)
        b_idx = chunks[0][0]
        slots = [effective_seed, effective_seed + 1] if n_drafts >= 2 else [effective_seed]
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            futs = [
                pool.submit(
                    _generate_multi_variants_single_block,
                    blocks,
                    b_idx,
                    effective_level,
                    effective_style,
                    readability,
                    discipline,
                    lock_sentence_count,
                    terms_list,
                    sl,
                    prefer_fast,
                    "",
                    run_id,
                )
                for sl in slots
            ]
            for fut in as_completed(futs):
                draft_raw_outputs.extend(fut.result())
    else:
        with ThreadPoolExecutor(max_workers=min(2, n_drafts)) as pool:
            futs = [
                pool.submit(
                    _generate_single_draft,
                    blocks,
                    chunks,
                    effective_level,
                    effective_style,
                    readability,
                    discipline,
                    lock_sentence_count,
                    terms_list,
                    effective_seed + d_idx,
                    False,
                    prefer_fast,
                    "",
                    run_id,
                )
                for d_idx in range(n_drafts)
            ]
            for fut in as_completed(futs):
                draft_raw_outputs.append(fut.result())

    gen_ms = round((time.perf_counter() - t_gen0) * 1000.0, 1)

    # Deduplicate identical drafts while keeping at least 1
    unique_drafts: List[Tuple[str, str]] = []
    seen_texts: set[str] = set()
    for txt_d, prov_d in draft_raw_outputs:
        if txt_d not in seen_texts:
            seen_texts.add(txt_d)
            unique_drafts.append((txt_d, prov_d))
    if not unique_drafts and draft_raw_outputs:
        unique_drafts.append(draft_raw_outputs[0])

    # Step 4: Fast pre-rank with V1 if >3 drafts, then run full V2 Deep Ensemble on top candidates!
    if len(unique_drafts) > n_drafts and not force_offline:
        pre_scored = []
        for txt_d, prov_d in unique_drafts:
            ev1 = _evaluate_draft_metrics(anchor_original, txt_d, terms_list, "v1", False)
            pre_scored.append((
                (0 if ev1["facts_ok"] else 1, 0 if ev1["fluency_ok"] else 1, ev1["ai_percent"] + 0.2 * ev1["raw_ai_signal_percent"]),
                txt_d,
                prov_d,
            ))
        pre_scored.sort(key=lambda x: x[0])
        unique_drafts = [(t, p) for _, t, p in pre_scored[:n_drafts]]

    evaluated_drafts: List[Dict[str, Any]] = []
    score_all_v2 = (
        (detector_version == "v2" or tier_cfg["use_deep_v2_final"])
        and not force_offline
        and len(unique_drafts) <= 3
        and len(anchor_original.split()) <= 450
    )
    for d_idx, (txt_d, prov_d) in enumerate(unique_drafts):
        ev = _evaluate_draft_metrics(
            original_text=anchor_original,
            draft_text=txt_d,
            protected_terms=terms_list,
            detector_version="v2" if score_all_v2 else ("v1" if len(unique_drafts) > 1 and not tier_cfg["use_deep_v2_final"] else detector_version),
            use_deep_v2=score_all_v2,
        )
        evaluated_drafts.append({
            "draft_index": d_idx + 1,
            "text": txt_d,
            "provider_used": prov_d,
            **ev,
        })

    # Rank drafts: prefer facts_ok + fluency_ok + cloud_ok + lowest AI %
    def _rank_key(d: Dict[str, Any]) -> Tuple[int, int, float]:
        return (
            0 if d["facts_ok"] else 1,
            0 if d["fluency_ok"] else 1,
            d["ai_percent"] + 0.25 * d["raw_ai_signal_percent"] - (d["semantic_sim"] * 5.0),
        )

    evaluated_drafts.sort(key=_rank_key)
    best = evaluated_drafts[0]

    # Run full V2 Deep Ensemble on winning draft if not already scored with V2
    if (detector_version == "v2" or tier_cfg["use_deep_v2_final"]) and not force_offline and not score_all_v2:
        t_v2 = time.perf_counter()
        v2_ev = _evaluate_draft_metrics(
            original_text=anchor_original,
            draft_text=best["text"],
            protected_terms=terms_list,
            detector_version="v2",
            use_deep_v2=True,
        )
        best.update(v2_ev)
        trace.append({
            "step": "generate_and_score_drafts",
            "model": best["provider_used"],
            "ai_percent": best["ai_percent"],
            "latency_ms": gen_ms + round((time.perf_counter() - t_v2) * 1000.0, 1),
            "note": f"Generated {len(unique_drafts)} draft(s); best V2 score {best['ai_percent']}% AI (meaning {int(best['semantic_sim']*100)}%).",
        })
    else:
        trace.append({
            "step": "generate_and_score_drafts",
            "model": best["provider_used"],
            "ai_percent": best["ai_percent"],
            "latency_ms": gen_ms,
            "note": f"Generated {len(unique_drafts)} draft(s); best score {best['ai_percent']}% AI.",
        })

    # Step 5: Bounded Adversarial Ultra Loop (ghost_ultra or rehumanize_output)
    is_ultra_loop = (model_tier == "ghost_ultra" or action == "rehumanize_output") and not force_offline
    if is_ultra_loop and best["ai_percent"] > target_ai_percent:
        max_iters = 2 if action == "rehumanize_output" and model_tier != "ghost_ultra" else 3
        max_dur_sec = 45.0
        repeated_failures = 0
        best_score_so_far = best["ai_percent"] + 0.2 * best["raw_ai_signal_percent"]

        for it_no in range(1, max_iters + 1):
            if (time.perf_counter() - t_start) > max_dur_sec:
                trace.append({
                    "step": f"ultra_loop_stop_budget",
                    "model": "controller",
                    "ai_percent": best["ai_percent"],
                    "latency_ms": 0.0,
                    "note": "Stopped Ultra Loop at 45s duration budget.",
                })
                break
            if best["ai_percent"] <= target_ai_percent:
                break

            t_it = time.perf_counter()
            flagged_sents = [
                s["text"] for s in (best["scan"].get("sentences") or [])
                if s.get("qualifies") and float(s.get("ai_probability", 0.0)) >= 0.35
            ]
            feedback = (
                f"Previous pass scored {best['ai_percent']}% AI (target <= {target_ai_percent}%). "
                f"{len(flagged_sents)} sentences still look robotic. Aggressively vary sentence lengths (add 5-8 word punchy sentences alongside 22-32 word analytical sentences), invert clause order, and remove all predictable LLM patterns."
            )
            it_blocks = segment_structured_blocks(best["text"], preserve_formatting=preserve_formatting)
            it_chunks = _chunk_rewritable_indices(it_blocks)
            cand_txt, cand_prov = _generate_single_draft(
                blocks=it_blocks,
                chunks=it_chunks,
                level=min(10, effective_level + 1),
                style=effective_style,
                readability=readability,
                discipline=discipline,
                lock_sentence_count=lock_sentence_count,
                protected_terms=terms_list,
                provider_slot=effective_seed + n_drafts + it_no,
                force_offline=False,
                prefer_fast=False,
                extra_feedback=feedback,
                job_id=run_id,
            )
            cand_ev = _evaluate_draft_metrics(
                original_text=anchor_original,
                draft_text=cand_txt,
                protected_terms=terms_list,
                detector_version=detector_version,
                use_deep_v2=(detector_version == "v2"),
            )
            cand_score = cand_ev["ai_percent"] + 0.2 * cand_ev["raw_ai_signal_percent"]
            accepted = (
                cand_ev["facts_ok"]
                and cand_ev["fluency_ok"]
                and cand_ev["semantic_sim"] >= max(0.32, LEVEL_PROFILES[effective_level]["min_semantic_sim"] - 0.06)
                and cand_score < best_score_so_far - 0.5
            )
            if accepted:
                best = {
                    "draft_index": best["draft_index"],
                    "text": cand_txt,
                    "provider_used": cand_prov,
                    **cand_ev,
                }
                best_score_so_far = cand_score
                repeated_failures = 0
                evaluated_drafts[0] = best
                trace.append({
                    "step": f"ultra_loop_iter_{it_no}",
                    "model": cand_prov,
                    "ai_percent": best["ai_percent"],
                    "latency_ms": round((time.perf_counter() - t_it) * 1000.0, 1),
                    "note": f"Accepted improved output: {best['ai_percent']}% AI (meaning {int(best['semantic_sim']*100)}%).",
                })
            else:
                repeated_failures += 1
                trace.append({
                    "step": f"ultra_loop_iter_{it_no}",
                    "model": cand_prov,
                    "ai_percent": cand_ev["ai_percent"],
                    "latency_ms": round((time.perf_counter() - t_it) * 1000.0, 1),
                    "note": f"Rejected pass ({cand_ev['ai_percent']}% AI, facts_ok={cand_ev['facts_ok']}, sim={int(cand_ev['semantic_sim']*100)}%); kept best-so-far {best['ai_percent']}%.",
                })
                if repeated_failures >= 2:
                    break

    # Re-index drafts cleanly (best is Draft 1)
    final_drafts: List[Dict[str, Any]] = []
    for idx, d in enumerate(evaluated_drafts, start=1):
        final_drafts.append({
            "draft_index": idx,
            "is_best": idx == 1,
            "text": d["text"],
            "provider_used": d["provider_used"],
            "ai_percent": d["ai_percent"],
            "human_percent": d["human_percent"],
            "raw_ai_signal_percent": d["raw_ai_signal_percent"],
            "semantic_sim": d["semantic_sim"],
            "facts_ok": d["facts_ok"],
            "missing_facts": d["missing_facts"],
            "fluency_score": d["fluency_score"],
            "fluency_ok": d["fluency_ok"],
            "ppl": d["ppl"],
            "burstiness_cv": d["burstiness_cv"],
            "ai_isms_count": d["ai_isms_count"],
            "ai_isms_removed": max(0, before_isms - d["ai_isms_count"]),
            "scan": d["scan"],
            "diff": compute_word_diff(anchor_original, d["text"]),
        })

    winning = final_drafts[0]
    sentence_alts = _build_sentence_alternatives_map(
        drafts=final_drafts,
        best_draft_text=winning["text"],
        original_text=anchor_original,
        protected_terms=terms_list,
    )

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    result = {
        "run_id": run_id,
        "action": action,
        "level": effective_level,
        "level_info": LEVEL_PROFILES[effective_level],
        "model_tier": model_tier,
        "style": effective_style,
        "readability": readability,
        "detector_version": detector_version,
        "seed_offset": effective_seed,
        "original_text": anchor_original,
        "markdown_info": md_info,
        "before_ai_percent": before_ai,
        "before_human_percent": round(max(0.0, 100.0 - before_ai), 1),
        "after_ai_percent": winning["ai_percent"],
        "after_human_percent": winning["human_percent"],
        "ai_reduction_delta": round(before_ai - winning["ai_percent"], 1),
        "best_text": winning["text"],
        "best_provider": winning["provider_used"],
        "drafts": final_drafts,
        "sentence_alternatives": sentence_alts,
        "trace": trace,
        "duration_ms": total_ms,
        "word_count_input": len(working_source.split()),
        "word_count_output": len(winning["text"].split()),
    }

    if save_to_history:
        save_humanizer_history_entry(result)

    return result


# ---------------------------------------------------------------------------
# Interactive Click-Any-Sentence 5-Alternative Generator
# ---------------------------------------------------------------------------

def generate_sentence_alternatives(
    sentence: str,
    original_sentence: Optional[str] = None,
    context_before: str = "",
    context_after: str = "",
    level: int = 7,
    style: str = "auto",
    readability: str = "university",
    protected_terms: Optional[List[str]] = None,
    count: int = 5,
    force_offline: bool = False,
) -> Dict[str, Any]:
    """
    Generate `count` structurally distinct human alternatives for a single clicked sentence,
    preserving citations/numbers/protected terms and ranking via GPTTrace + PPL + Semantic Sim.
    """
    target_sent = (sentence or "").strip()
    anchor_sent = (original_sentence or target_sent).strip()
    if not target_sent:
        return {"original": anchor_sent, "alternatives": []}

    terms_list = [t.strip() for t in (protected_terms or []) if t and t.strip()]
    prof = LEVEL_PROFILES.get(max(1, min(10, level)), LEVEL_PROFILES[7])
    discipline = detect_academic_discipline(f"{context_before} {anchor_sent} {context_after}")
    eff_style = "academic" if style == "auto" and _CITE_RE.search(anchor_sent) else (style if style != "auto" else "essay")

    sys_prompt = _build_stealth_system_prompt(
        level=level,
        style=eff_style,
        readability=readability,
        discipline=discipline,
        lock_sentence_count=False,
        protected_terms=terms_list,
    )
    user_prompt = (
        f"CONTEXT BEFORE: {context_before[-300:]}\n"
        f"TARGET SENTENCE: {target_sent}\n"
        f"CONTEXT AFTER: {context_after[:300]}\n\n"
        f"Produce {max(4, count)} genuinely different human-sounding alternatives (varying sentence length, active/passive voice, clause order, and word choice) while preserving 100% of facts, citations, and numbers.\n"
        'Return ONLY JSON: {"alternatives": ["alt 1", "alt 2", "alt 3", "alt 4", "alt 5"]}'
    )

    candidates: List[Tuple[str, str]] = []
    if not force_offline:
        # Query two distinct providers/slots if available for richer variety
        parsed1, prov1 = _call_provider_json(
            sys_prompt, user_prompt,
            temperature=prof["temperature"], top_p=prof["top_p"],
            provider_slot=0, prefer_fast=True,
        )
        if isinstance(parsed1, dict):
            alts1 = parsed1.get("alternatives")
            if isinstance(alts1, list):
                for a in alts1:
                    txt_a = _coerce_text_value(a)
                    if txt_a:
                        candidates.append((_clean_cloud_output(txt_a), prov1))

        if len(candidates) < count:
            parsed2, prov2 = _call_provider_json(
                sys_prompt, user_prompt,
                temperature=min(1.0, prof["temperature"] + 0.05), top_p=prof["top_p"],
                provider_slot=1, prefer_fast=False,
            )
            if isinstance(parsed2, dict):
                alts2 = parsed2.get("alternatives")
                if isinstance(alts2, list):
                    for a in alts2:
                        txt_a = _coerce_text_value(a)
                        if txt_a:
                            candidates.append((_clean_cloud_output(txt_a), prov2))

    # Always include deterministic bursty variants as guaranteed fallbacks
    for seed_i in range(3):
        det_a = _deterministic_deslop(target_sent, style=eff_style, level=level, variant_seed=seed_i, allow_splits=(seed_i > 0))
        candidates.append((det_a, "offline_deterministic"))

    dedup: List[Tuple[str, str]] = []
    seen = {target_sent}
    for txt_c, prov_c in candidates:
        cleaned = txt_c.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            dedup.append((cleaned, prov_c))

    scored: List[Dict[str, Any]] = []
    for txt_c, prov_c in dedup:
        sc = _score_candidate_composite(
            orig=anchor_sent,
            cand=txt_c,
            protected_terms=terms_list,
            ctx_before=context_before,
            ctx_after=context_after,
            min_semantic_sim=prof["min_semantic_sim"],
            target_cv=prof["burstiness_target_cv"],
        )
        if not sc["facts_ok"] or not sc["fluency_ok"]:
            continue
        scored.append({
            "text": txt_c,
            "provider": prov_c,
            "ai_percent": sc["ai_percent"],
            "human_percent": sc["human_percent"],
            "semantic_sim": sc["semantic_sim"],
            "ppl": sc["ppl"],
            "loss": sc["loss"],
        })

    scored.sort(key=lambda x: x["loss"])
    return {
        "original": anchor_sent,
        "current": target_sent,
        "alternatives": scored[:count],
    }


# ---------------------------------------------------------------------------
# Clean DOCX Export & Local History Persistence
# ---------------------------------------------------------------------------

def export_humanized_docx_bytes(text: str, title: str = "Humanized Document") -> bytes:
    """Export humanized text (supporting # headings and - / 1. lists) as a clean Word .docx."""
    import docx
    from docx.shared import Pt, RGBColor

    d = docx.Document()
    normal_style = d.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11.5)

    for raw_line in (text or "").replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        m_h = re.match(r"^(#{1,6})\s+(.+)$", line)
        if m_h:
            lvl = min(3, len(m_h.group(1)))
            h = d.add_heading(m_h.group(2).strip(), level=lvl)
            for run in h.runs:
                run.font.color.rgb = RGBColor(15, 23, 42)
            continue
        if re.match(r"^[-*+]\s+", line):
            body = re.sub(r"^[-*+]\s+", "", line)
            d.add_paragraph(strip_markdown_to_plain(body), style="List Bullet")
            continue
        if re.match(r"^\d+[\.\)]\s+", line):
            body = re.sub(r"^\d+[\.\)]\s+", "", line)
            d.add_paragraph(strip_markdown_to_plain(body), style="List Number")
            continue
        d.add_paragraph(strip_markdown_to_plain(line))

    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def load_humanizer_history() -> List[Dict[str, Any]]:
    with _HISTORY_LOCK:
        if not HISTORY_PATH.exists():
            return []
        try:
            data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []


def save_humanizer_history_entry(run_result: Dict[str, Any]) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "id": run_result["run_id"],
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "preview": (run_result["best_text"][:90].replace("\n", " ") + ("..." if len(run_result["best_text"]) > 90 else "")),
        "level": run_result["level"],
        "model_tier": run_result["model_tier"],
        "style": run_result["style"],
        "before_ai_percent": run_result["before_ai_percent"],
        "after_ai_percent": run_result["after_ai_percent"],
        "word_count": run_result["word_count_output"],
        "original_text": run_result["original_text"],
        "best_text": run_result["best_text"],
    }
    with _HISTORY_LOCK:
        items = []
        if HISTORY_PATH.exists():
            try:
                loaded = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    items = loaded
            except Exception:
                items = []
        items.insert(0, entry)
        items = items[:_MAX_HISTORY]
        tmp = HISTORY_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        tmp.replace(HISTORY_PATH)


def delete_humanizer_history_entry(item_id: str) -> bool:
    with _HISTORY_LOCK:
        if not HISTORY_PATH.exists():
            return False
        try:
            items = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
            if not isinstance(items, list):
                return False
            new_items = [x for x in items if x.get("id") != item_id]
            if len(new_items) == len(items):
                return False
            tmp = HISTORY_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(new_items, ensure_ascii=False), encoding="utf-8")
            tmp.replace(HISTORY_PATH)
            return True
        except Exception:
            return False
