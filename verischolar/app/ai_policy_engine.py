"""
WQU Academic AI Policy Governance, Peer-Reviewed Fact Grounding & Weakness Remediation Engine.

Directly addresses the core weaknesses of Generative AI identified in academic policy
(WorldQuant University "Academic Policy - Use of AI", Revised June 2023):
  1. AI does not use authoritative references (mixed Internet blogs vs textbooks/peer-reviewed articles)
     -> Automated Source Authority Classifier (Tier 1 Peer-Reviewed / Tier 2 Edu-Gov-Book / Tier 3 Unverified Web)
     -> Multi-Channel Peer-Reviewed Claim Grounder (OpenAlex, CrossRef, PubMed/Europe PMC, CORE)
  2. AI cannot assess whether its own output is factually or materially correct
     -> Deterministic lexical + numeric claim-to-source verifier with NUMERIC_MISMATCH_WARNING
  3. Verbatim copy-paste from AI is plagiarism
     -> Deterministic <= 3 consecutive word LCS copy-paste gate against raw AI drafts
  4. Missing AI in-text citations, end references, and WQU Advantage Footnotes
     -> Multi-style (MLA 9th, APA 7th, Chicago, Vancouver) AI Disclosure & Footnote generator
  5. AI only identifies/summarizes; it cannot develop critical analysis, reflection, interpretation, or application
     -> Paragraph Critical-Thinking Depth Analyzer + tailored Socratic coaching prompts
  6. Unchecked Group Work Project (GWP) report length & policy currency
     -> Full 8-point WQU AI Policy Compliance Auditor
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import httpx

from .anti_plagiarism import check_paraphrase_overlap, format_all_citations
from .config import get_core_api_key, get_serper_api_key, get_tavily_api_key
from .document_parser import parse_document
from .plagiarism_engine import (
    CandidateSource,
    _search_core_academic,
    _search_crossref,
    _search_europe_pmc,
    _search_openalex,
    _search_serper_google,
    _search_tavily,
)
from .telemetry_logger import is_provider_available

# ---------------------------------------------------------------------------
# 1. Source Authority Classification (Tier 1 / Tier 2 / Tier 3)
# ---------------------------------------------------------------------------

_TIER_1_DOMAINS: Tuple[str, ...] = (
    "doi.org",
    "pubmed.ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "europepmc.org",
    "ncbi.nlm.nih.gov",
    "openalex.org",
    "crossref.org",
    "semanticscholar.org",
    "core.ac.uk",
    "nature.com",
    "science.org",
    "sciencedirect.com",
    "springer.com",
    "link.springer.com",
    "wiley.com",
    "onlinelibrary.wiley.com",
    "ieee.org",
    "ieeexplore.ieee.org",
    "acm.org",
    "dl.acm.org",
    "jstor.org",
    "tandfonline.com",
    "oup.com",
    "academic.oup.com",
    "cambridge.org",
    "sagepub.com",
    "thelancet.com",
    "nejm.org",
    "bmj.com",
    "plos.org",
    "frontiersin.org",
    "mdpi.com",
    "arxiv.org",
    "ssrn.com",
    "nber.org",
    "aeaweb.org",
    "pnas.org",
)

_TIER_2_DOMAINS: Tuple[str, ...] = (
    "imf.org",
    "worldbank.org",
    "bis.org",
    "oecd.org",
    "who.int",
    "cdc.gov",
    "nih.gov",
    "federalreserve.gov",
    "bls.gov",
    "sec.gov",
    "ecb.europa.eu",
    "unesco.org",
    "un.org",
    "wqu.edu",
    "mitpress.mit.edu",
)

_TIER_3_WEB_BLOG_DOMAINS: Tuple[str, ...] = (
    "medium.com",
    "substack.com",
    "blogspot.com",
    "wordpress.com",
    "quora.com",
    "reddit.com",
    "wikipedia.org",
    "investopedia.com",
    "linkedin.com",
    "youtube.com",
    "youtu.be",
    "twitter.com",
    "x.com",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "chatgpt.com",
    "chat.openai.com",
    "deepseek.com",
    "chat.deepseek.com",
    "gemini.google.com",
    "claude.ai",
    "perplexity.ai",
    "copilot.microsoft.com",
)

_TIER_1_PROVIDER_HINTS: Tuple[str, ...] = (
    "pubmed",
    "europe pmc",
    "openalex",
    "crossref",
    "semantic scholar",
    "core",
    "arxiv",
)

_BOOK_PUBLISHER_HINTS: Tuple[str, ...] = (
    "university press",
    "mit press",
    "oxford university press",
    "cambridge university press",
    "princeton university press",
    "harvard university press",
    "mcgraw-hill",
    "pearson",
    "routledge",
    "palgrave",
    "penguin",
    "academic press",
    "springer",
    "wiley",
    "elsevier",
    "edition",
    "textbook",
)

_STOPWORDS_AUDIT: Set[str] = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "was", "are", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "can", "could", "may", "might", "must",
    "that", "this", "these", "those", "it", "its", "they", "their", "them", "we", "our",
    "which", "who", "what", "where", "when", "why", "how", "more", "most", "some", "such",
    "than", "also", "into", "between", "among", "during", "after", "before", "over", "under",
}


def _extract_host(url: str) -> str:
    raw = (url or "").strip().lower()
    if not raw:
        return ""
    if "://" not in raw and "." in raw:
        raw = f"https://{raw}"
    try:
        host = urlparse(raw).netloc.lower()
    except Exception:
        host = ""
    if host.startswith("www."):
        host = host[4:]
    return host


def _host_matches(host: str, domains: Tuple[str, ...]) -> bool:
    if not host:
        return False
    return any(host == d or host.endswith(f".{d}") for d in domains)


def classify_source_authority(
    url: str = "",
    provider: str = "",
    title: str = "",
) -> Dict[str, Any]:
    """
    Classify a reference/source into 3 academic authority tiers:
      - tier_1_peer_reviewed (DOI / PubMed / OpenAlex / CrossRef / CORE / peer-reviewed journals)
      - tier_2_academic_gov_book (.edu / .ac. / .gov / multilaterals / academic textbooks)
      - tier_3_unverified_web (blogs, wikis, forums, generic web, AI chat logs)
    """
    host = _extract_host(url)
    prov_l = (provider or "").strip().lower()
    title_l = (title or "").strip().lower()
    combined_l = f"{prov_l} {title_l} {(url or '').lower()}"

    if _host_matches(host, _TIER_1_DOMAINS) or any(h in prov_l for h in _TIER_1_PROVIDER_HINTS):
        return {
            "tier": "tier_1_peer_reviewed",
            "tier_rank": 1,
            "label": "Tier 1 · Peer-Reviewed / Academic Index",
            "authoritative": True,
            "domain": host or provider or "academic-index",
            "reason": "Indexed DOI, biomedical archive, preprint server, or peer-reviewed academic publisher.",
        }

    # Textual journal cues when no web host or ambiguous host is present
    if (
        re.search(r"\bdoi:\s*10\.\d{4,}", combined_l)
        or (re.search(r"\bvol\.\s*\d+", combined_l) and re.search(r"\bno\.\s*\d+|\bpp\.\s*\d+", combined_l))
        or ("journal of " in title_l and not _host_matches(host, _TIER_3_WEB_BLOG_DOMAINS))
    ):
        return {
            "tier": "tier_1_peer_reviewed",
            "tier_rank": 1,
            "label": "Tier 1 · Peer-Reviewed Journal",
            "authoritative": True,
            "domain": host or "journal-citation",
            "reason": "Structured journal/DOI metadata detected.",
        }

    if _host_matches(host, _TIER_3_WEB_BLOG_DOMAINS):
        return {
            "tier": "tier_3_unverified_web",
            "tier_rank": 3,
            "label": "Tier 3 · Unverified Web / Blog / AI",
            "authoritative": False,
            "domain": host or "web",
            "reason": "General web, blog, wiki, social platform, or AI chat output — must NOT be treated as primary scholarly authority.",
        }

    if (
        _host_matches(host, _TIER_2_DOMAINS)
        or host.endswith(".edu")
        or ".edu." in host
        or ".ac." in host
        or host.endswith(".gov")
        or ".gov." in host
        or any(b in combined_l for b in _BOOK_PUBLISHER_HINTS)
    ):
        return {
            "tier": "tier_2_academic_gov_book",
            "tier_rank": 2,
            "label": "Tier 2 · University / Gov / Textbook",
            "authoritative": True,
            "domain": host or "textbook-or-institution",
            "reason": "University, institutional policy body, government agency, multilateral organization, or academic press.",
        }

    return {
        "tier": "tier_3_unverified_web",
        "tier_rank": 3,
        "label": "Tier 3 · Unverified Web Source",
        "authoritative": False,
        "domain": host or "unspecified",
        "reason": "Unverified non-academic domain or unlinked source — verify independently against textbooks or peer-reviewed literature.",
    }


# ---------------------------------------------------------------------------
# 2. Claim Extraction & Multi-Source Peer-Reviewed Fact Grounding
# ---------------------------------------------------------------------------

_EMPIRICAL_VERB_RE = re.compile(
    r"\b(?:causes?|reduces?|increases?|decreases?|improves?|lowers?|raises?|leads?\s+to|"
    r"results?\s+in|correlates?\s+with|associated\s+with|shows?|demonstrates?|finds?|found|"
    r"outperforms?|predicts?|affects?|impacts?|drives?|exhibits?|significantly)\b",
    re.IGNORECASE,
)
_CLAIM_NUM_RE = re.compile(r"(?:\d+(?:\.\d+)?\s*(?:%|per\s*cent)|\b(?:19|20)\d{2}\b|\b\d+(?:\.\d+)?\b)", re.IGNORECASE)
_INLINE_CITE_ANY_RE = re.compile(
    r"(?:\[\s*\d+(?:\s*[,;\-–]\s*\d+)*\s*\]|"
    r"\([A-Z][A-Za-z\-&\s.,]{1,45},?\s*(?:19|20)\d{2}[a-z]?\)|"
    r"\([A-Z][A-Za-z\-.'&]+(?:\s+(?:and\s+[A-Z][A-Za-z\-.'&]+|et\s+al\.)){0,2}\s+\d{1,4}\))"
)


def _norm_num_token(raw: str) -> str:
    s = re.sub(r"\s+per\s*cent\b", "%", (raw or "").strip().lower(), flags=re.IGNORECASE)
    return s.replace(" ", "")


def extract_verifiable_claims(text: str, max_claims: int = 6) -> List[Dict[str, Any]]:
    """Extract highest-signal factual/empirical sentences suitable for peer-reviewed verification."""
    clean = (text or "").strip()
    if not clean:
        return []

    parsed = parse_document(raw_text=clean, filename="claims_input.txt")
    scored: List[Tuple[int, int, Dict[str, Any]]] = []

    for idx, sent in enumerate(parsed.sentences):
        if sent.section in ("cover", "heading", "reference") or not sent.qualifies_for_plagiarism:
            continue
        if sent.word_count < 7:
            continue
        stxt = sent.text.strip()
        nums = [_norm_num_token(m.group(0)) for m in _CLAIM_NUM_RE.finditer(stxt)]
        has_pct_or_dec = any("%" in n or "." in n for n in nums)
        has_emp = bool(_EMPIRICAL_VERB_RE.search(stxt))
        has_cite = bool(_INLINE_CITE_ANY_RE.search(stxt))

        score = 0
        if has_pct_or_dec:
            score += 4
        elif nums:
            score += 2
        if has_emp:
            score += 2
        if has_cite:
            score += 1
        if 10 <= sent.word_count <= 45:
            score += 1

        if score == 0:
            continue

        # Build concise 6-9 keyword scholarly query
        toks = [
            t for t in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", stxt)
            if t.lower() not in _STOPWORDS_AUDIT
        ]
        # Preserve unique tokens in order
        seen_t: Set[str] = set()
        kw: List[str] = []
        for t in toks:
            tl = t.lower()
            if tl not in seen_t:
                seen_t.add(tl)
                kw.append(t)
            if len(kw) >= 8:
                break
        if nums and len(kw) < 9:
            for n in nums[:2]:
                if re.fullmatch(r"(?:19|20)\d{2}", n):
                    kw.append(n)
        query = " ".join(kw[:9]) if kw else stxt[:90]

        scored.append((
            score,
            -idx,
            {
                "claim_id": sent.id,
                "text": stxt,
                "numbers": nums,
                "has_inline_citation": has_cite,
                "query": query,
            },
        ))

    if not scored:
        # Fallback: pick up to max_claims non-reference sentences >= 6 words
        fallback: List[Dict[str, Any]] = []
        for sent in parsed.sentences:
            if sent.section in ("cover", "heading", "reference") or sent.word_count < 6:
                continue
            toks = [t for t in re.findall(r"[A-Za-z]{4,}", sent.text) if t.lower() not in _STOPWORDS_AUDIT]
            fallback.append({
                "claim_id": sent.id,
                "text": sent.text.strip(),
                "numbers": [],
                "has_inline_citation": bool(_INLINE_CITE_ANY_RE.search(sent.text)),
                "query": " ".join(toks[:8]) or sent.text.strip()[:90],
            })
            if len(fallback) >= max_claims:
                break
        return fallback

    scored.sort(key=lambda x: (-x[0], -x[1]))
    top = [item for _, _, item in scored[:max_claims]]
    top.sort(key=lambda c: c["claim_id"])
    return top


def _stem_token(tok: str) -> str:
    t = re.sub(r"[^a-z0-9]", "", (tok or "").lower())
    if len(t) > 5 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) > 4 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    elif len(t) > 4 and t.endswith("s"):
        t = t[:-1]
    return t


def _score_claim_against_source(claim_text: str, claim_nums: List[str], src: CandidateSource) -> Dict[str, Any]:
    c_toks = {
        _stem_token(t)
        for t in re.findall(r"[A-Za-z]{4,}", claim_text.lower())
        if t not in _STOPWORDS_AUDIT
    }
    s_toks = {
        _stem_token(t)
        for t in re.findall(r"[A-Za-z]{4,}", (src.text or "").lower())
        if t not in _STOPWORDS_AUDIT
    }
    if not c_toks:
        overlap = 0.0
    else:
        overlap = round(len(c_toks & s_toks) / len(c_toks), 3)

    src_nums = {_norm_num_token(m.group(0)) for m in _CLAIM_NUM_RE.finditer(src.text or "")}
    src_base_nums = {n.rstrip("%") for n in src_nums} | src_nums

    # Focus numeric mismatch check on specific statistics (percentages & decimals), not general years
    claim_stats = [n for n in claim_nums if "%" in n or "." in n]
    src_stats = [n for n in src_nums if "%" in n or "." in n]
    matched_stats = [n for n in claim_stats if n in src_base_nums or n.rstrip("%") in src_base_nums]
    numeric_mismatch = bool(claim_stats and src_stats and not matched_stats and overlap >= 0.25)

    # Slight boost when exact years/stats also align
    all_claim_bases = {n.rstrip("%") for n in claim_nums}
    num_match_count = len([n for n in all_claim_bases if n in src_base_nums])
    auth = classify_source_authority(url=src.url, provider=src.provider, title=src.title)

    return {
        "overlap_ratio": overlap,
        "num_match_count": num_match_count,
        "numeric_mismatch": numeric_mismatch,
        "authority": auth,
    }


def _fetch_scholarly_candidates_for_query(query: str, include_web_fallback: bool = True) -> List[CandidateSource]:
    """Query peer-reviewed repositories first in parallel; add web fallback only when scholarly hits are sparse."""
    def _run_one(fn_name: str) -> List[CandidateSource]:
        with httpx.Client(follow_redirects=True, timeout=10.0) as client:
            if fn_name == "openalex":
                return _search_openalex(client, query)
            if fn_name == "crossref":
                return _search_crossref(client, query)
            if fn_name == "epmc":
                return _search_europe_pmc(client, query)
            if fn_name == "core":
                core_key = get_core_api_key()
                return _search_core_academic(client, query, core_key) if core_key else []
            if fn_name == "serper":
                s_key = get_serper_api_key()
                return _search_serper_google(client, query, query, s_key) if (s_key and is_provider_available("serper_google")) else []
            if fn_name == "tavily":
                t_key = get_tavily_api_key()
                return _search_tavily(client, query, t_key) if (t_key and is_provider_available("tavily_search")) else []
        return []

    tier1_channels = ["openalex", "crossref", "epmc"]
    if get_core_api_key():
        tier1_channels.append("core")

    all_hits: List[CandidateSource] = []
    with ThreadPoolExecutor(max_workers=len(tier1_channels)) as pool:
        futs = [pool.submit(_run_one, ch) for ch in tier1_channels]
        for fut in futs:
            try:
                all_hits.extend(fut.result() or [])
            except Exception:
                pass

    if include_web_fallback and len(all_hits) < 2:
        try:
            web_hits = _run_one("serper")
            if not web_hits:
                web_hits = _run_one("tavily")
            all_hits.extend(web_hits)
        except Exception:
            pass

    # Deduplicate by URL/title
    seen: Set[str] = set()
    unique: List[CandidateSource] = []
    for h in all_hits:
        key = (h.url or h.title or "").strip().lower().rstrip("/")
        if key and key not in seen:
            seen.add(key)
            unique.append(h)
    return unique


def ground_and_verify_claims(
    text: str,
    max_claims: int = 5,
    citation_style: str = "mla",
    force_offline: bool = False,
) -> Dict[str, Any]:
    """
    Independently verify factual claims in AI/student text against Tier-1 peer-reviewed literature
    (OpenAlex, CrossRef, PubMed/Europe PMC, CORE) and flag unverified claims or numeric mismatches.
    """
    clean = (text or "").strip()
    if not clean:
        raise ValueError("Text cannot be empty.")

    claims = extract_verifiable_claims(clean, max_claims=max(1, min(8, int(max_claims))))
    urls_in_text = re.findall(r"https?://[^\s)\]>\"']+", clean)
    embedded_url_audit = [classify_source_authority(url=u) for u in dict.fromkeys(urls_in_text)]

    if force_offline:
        offline_claims = [
            {
                **c,
                "status": "UNVERIFIED_OFFLINE",
                "status_label": "Offline Mode — Verification Required",
                "top_overlap": 0.0,
                "supporting_sources": [],
                "recommendation": "Run live Fact Grounder (or search Google Scholar/OpenAlex/textbook) before trusting or citing this claim.",
            }
            for c in claims
        ]
        return {
            "executed_live": False,
            "citation_style": citation_style,
            "total_claims": len(offline_claims),
            "verified_peer_reviewed": 0,
            "partially_supported": 0,
            "numeric_mismatch": 0,
            "unverified_high_risk": 0,
            "grounding_score_percent": 0.0,
            "embedded_url_audit": embedded_url_audit,
            "claims": offline_claims,
            "note": "Offline mode: extracted verifiable claims deterministically; enable live mode to query OpenAlex, CrossRef, and Europe PMC.",
        }

    verified_t1 = 0
    partial_cnt = 0
    mismatch_cnt = 0
    unverified_cnt = 0
    grounded_claims: List[Dict[str, Any]] = []

    for c in claims:
        raw_hits = _fetch_scholarly_candidates_for_query(c["query"], include_web_fallback=True)
        scored_hits: List[Tuple[Tuple[int, int, float], CandidateSource, Dict[str, Any]]] = []
        for h in raw_hits:
            sc = _score_claim_against_source(c["text"], c["numbers"], h)
            # Rank strongly by overlap >= 0.14 first, preferring Tier 1 over Tier 3 at comparable overlap
            tier_bonus = 2 if sc["authority"]["tier_rank"] == 1 else (1 if sc["authority"]["tier_rank"] == 2 else 0)
            usable = 1 if sc["overlap_ratio"] >= 0.14 else 0
            sort_key = (usable, 0 if not sc["numeric_mismatch"] else -1, round(sc["overlap_ratio"] + 0.05 * tier_bonus, 3))
            scored_hits.append((sort_key, h, sc))

        scored_hits.sort(key=lambda x: x[0], reverse=True)
        top_sources_out: List[Dict[str, Any]] = []
        for idx, (_, h, sc) in enumerate(scored_hits[:3], start=1):
            cits = format_all_citations(
                title=h.title or "Scholarly Source",
                authors=h.authors,
                year=h.year,
                url=h.url,
                ref_number=idx,
            )
            style_k = f"{citation_style.lower()}_inline" if f"{citation_style.lower()}_inline" in cits else "mla_inline"
            ref_k = f"{citation_style.lower()}_reference" if f"{citation_style.lower()}_reference" in cits else "mla_reference"
            top_sources_out.append({
                "title": h.title,
                "url": h.url,
                "year": h.year or "",
                "authors": h.authors or "",
                "provider": h.provider,
                "authority": sc["authority"],
                "overlap_ratio": sc["overlap_ratio"],
                "numeric_mismatch": sc["numeric_mismatch"],
                "inline_citation": cits[style_k],
                "full_reference": cits[ref_k],
            })

        best_sc = scored_hits[0][2] if scored_hits else None
        top_ov = best_sc["overlap_ratio"] if best_sc else 0.0

        has_t1_strong = any(
            s["authority"]["tier_rank"] == 1 and s["overlap_ratio"] >= 0.25 and not s["numeric_mismatch"]
            for s in top_sources_out
        )
        has_mismatch = any(s["numeric_mismatch"] and s["authority"]["authoritative"] for s in top_sources_out)
        has_moderate = any(s["overlap_ratio"] >= 0.14 for s in top_sources_out)

        if has_mismatch and not has_t1_strong:
            status = "NUMERIC_MISMATCH_WARNING"
            label = "Numeric Mismatch Warning — Verify Statistics"
            rec = "Matching literature exists, but the cited percentage/number was not confirmed. Verify the exact statistic directly in the source paper."
            mismatch_cnt += 1
        elif has_t1_strong:
            status = "VERIFIED_PEER_REVIEWED"
            label = "Verified in Peer-Reviewed Literature"
            rec = "Supported by authoritative Tier-1 academic metadata/abstract; inspect full text before citing and write analysis in your own words."
            verified_t1 += 1
        elif has_moderate:
            status = "PARTIALLY_SUPPORTED_CHECK_REQUIRED"
            label = "Partially Supported — Human Check Required"
            rec = "Only partial abstract or non-journal web support found. Cross-check against textbooks or peer-reviewed articles."
            partial_cnt += 1
        else:
            status = "UNVERIFIED_HIGH_RISK"
            label = "Unverified Claim — High Hallucination Risk"
            rec = "No supporting scholarly source found. Do NOT rely on this statement without consulting textbooks/peer-reviewed articles."
            unverified_cnt += 1

        grounded_claims.append({
            **c,
            "status": status,
            "status_label": label,
            "top_overlap": top_ov,
            "supporting_sources": top_sources_out,
            "recommendation": rec,
        })

    total = max(1, len(grounded_claims))
    grounding_score = round(((verified_t1 * 1.0 + partial_cnt * 0.45) / total) * 100.0, 1) if grounded_claims else 100.0

    return {
        "executed_live": True,
        "citation_style": citation_style,
        "total_claims": len(grounded_claims),
        "verified_peer_reviewed": verified_t1,
        "partially_supported": partial_cnt,
        "numeric_mismatch": mismatch_cnt,
        "unverified_high_risk": unverified_cnt,
        "grounding_score_percent": grounding_score,
        "embedded_url_audit": embedded_url_audit,
        "claims": grounded_claims,
        "note": "Grounded live against OpenAlex, CrossRef, and Europe PMC (plus CORE/Serper/Tavily fallback when needed).",
    }


# ---------------------------------------------------------------------------
# 3. Critical Thinking, Reflection, Interpretation & Application Analyzer
# ---------------------------------------------------------------------------

_CRITICAL_CUES = (
    "limitation", "limitations", "assumption", "assumptions", "caveat", "caveats",
    "bias", "biases", "trade-off", "tradeoff", "trade-offs", "however", "nevertheless",
    "conversely", "fails to", "shortcoming", "critique", "weakness", "robustness",
    "sensitivity", "counterfactual", "endogeneity", "overstate", "understate",
    "contradict", "skeptical", "constraint", "boundary condition",
)
_INTERPRETATION_CUES = (
    "implies", "suggests that", "indicates that", "demonstrates why", "mechanism",
    "explains why", "underscores", "reflects", "contrasts with", "diverges from",
    "meaning", "significance of", "driven by", "stemming from", "highlights why",
)
_REFLECTION_CUES = (
    "upon reflection", "from this perspective", "raises the question", "warrants scrutiny",
    "cautions against", "reconsider", "critically", "in hindsight", "lesson",
    "broader takeaway", "normative", "ethical", "evaluation shows",
)
_APPLICATION_CUES = (
    "in practice", "applied to", "portfolio", "policy implication", "policymakers",
    "practitioners", "investors", "clinicians", "managers", "organizations", "firms",
    "real-world", "case study", "implementation", "strategic decision", "risk management",
    "hedging", "capital allocation", "decision-makers", "recommend", "concrete scenario",
)
_PASSIVE_SUMMARY_CUES = (
    "is defined as", "refers to", "in summary", "overall", "plays a crucial role",
    "plays a pivotal role", "is an important", "it is worth noting", "furthermore",
    "moreover", "additionally", "in conclusion", "overview of", "concept of",
)


def _count_cues(text_lower: str, cues: Tuple[str, ...]) -> int:
    hits = 0
    for cue in cues:
        if re.search(rf"\b{re.escape(cue)}\b", text_lower):
            hits += 1
    return hits


def _topic_label_for_paragraph(text: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z]{4,}", text.lower()) if w not in _STOPWORDS_AUDIT]
    seen: Set[str] = set()
    uniq = [w for w in words if not (w in seen or seen.add(w))]
    return " / ".join(uniq[:3]) if uniq else "this claim"


def analyze_critical_thinking_depth(text: str) -> Dict[str, Any]:
    """
    Evaluate whether student/draft prose demonstrates Critical Analysis, Interpretation,
    Reflection, and Application rather than AI-like passive summary.
    Generates tailored Socratic coaching prompts for summary-only paragraphs.
    """
    clean = (text or "").strip()
    if not clean:
        return {
            "critical_thinking_score": 0.0,
            "total_prose_paragraphs": 0,
            "high_depth_count": 0,
            "moderate_depth_count": 0,
            "summary_only_count": 0,
            "summary_only_ratio_percent": 0.0,
            "dimension_counts": {"critical_analysis": 0, "interpretation": 0, "reflection": 0, "application": 0, "passive_summary": 0},
            "paragraphs": [],
            "coaching_summary": "Provide body prose to evaluate critical analysis, interpretation, reflection, and application.",
        }

    clean_body = re.split(
        r"(?im)^\s*(?:references|works\s+cited|bibliography|literature\s+cited)\s*:?\s*$",
        clean,
        maxsplit=1,
    )[0].strip() or clean
    parsed = parse_document(raw_text=clean_body, filename="critical_depth.txt")
    para_buckets: Dict[int, List[str]] = {}
    for s in parsed.sentences:
        if s.section in ("cover", "heading", "reference"):
            continue
        para_buckets.setdefault(s.paragraph_id, []).append(s.text.strip())

    raw_paras = [
        " ".join(v).strip()
        for _, v in sorted(para_buckets.items())
        if " ".join(v).strip()
        and not re.match(r"^\s*(?:\[\s*\d+\s*\]|footnote\s+\d+\s*:)?\s*AI\s+Use\s+Disclosure\b", " ".join(v), re.IGNORECASE)
    ]
    long_paras = [p for p in raw_paras if len(p.split()) >= 20]
    target_paras = long_paras if long_paras else (raw_paras if raw_paras else [clean_body])

    dim_totals = {
        "critical_analysis": 0,
        "interpretation": 0,
        "reflection": 0,
        "application": 0,
        "passive_summary": 0,
    }
    para_reports: List[Dict[str, Any]] = []
    scores: List[float] = []
    summary_only_count = 0
    high_count = 0
    mod_count = 0

    for pid, ptxt in enumerate(target_paras, start=1):
        pl = ptxt.lower()
        c_crit = _count_cues(pl, _CRITICAL_CUES)
        c_int = _count_cues(pl, _INTERPRETATION_CUES)
        c_ref = _count_cues(pl, _REFLECTION_CUES)
        c_app = _count_cues(pl, _APPLICATION_CUES)
        c_pas = _count_cues(pl, _PASSIVE_SUMMARY_CUES)

        dim_totals["critical_analysis"] += c_crit
        dim_totals["interpretation"] += c_int
        dim_totals["reflection"] += c_ref
        dim_totals["application"] += c_app
        dim_totals["passive_summary"] += c_pas

        active_dims = sum(1 for x in (c_crit, c_int, c_ref, c_app) if x > 0)
        total_active = c_crit + c_int + c_ref + c_app

        # 0-100 paragraph analytical score: rewards breadth across dimensions + intensity, penalizes passive-only framing
        p_score = min(100.0, max(0.0, (active_dims * 22.0) + (total_active * 8.0) - (max(0, c_pas - total_active) * 8.0)))
        if p_score >= 60.0 and active_dims >= 2:
            tier = "HIGH_ANALYTICAL_DEPTH"
            high_count += 1
            prompts: List[str] = []
        elif p_score >= 30.0 and total_active >= 1:
            tier = "MODERATE_ANALYSIS"
            mod_count += 1
            prompts = []
        else:
            tier = "SUMMARY_ONLY_AI_PASSIVE"
            summary_only_count += 1
            topic = _topic_label_for_paragraph(ptxt)
            prompts = [
                f"Critical Analysis / Limitation: What key assumption, data bias, or failure condition in '{topic}' could break down under real-world stress?",
                f"Interpretation & Application: Why does '{topic}' matter beyond textbook definition, and how would a practitioner or policymaker apply it in a concrete decision?",
            ]

        scores.append(p_score)
        para_reports.append({
            "paragraph_index": pid,
            "word_count": len(ptxt.split()),
            "preview": ptxt[:180] + ("..." if len(ptxt) > 180 else ""),
            "classification": tier,
            "score": round(p_score, 1),
            "cues": {
                "critical_analysis": c_crit,
                "interpretation": c_int,
                "reflection": c_ref,
                "application": c_app,
                "passive_summary": c_pas,
            },
            "socratic_prompts": prompts,
        })

    overall_score = round(sum(scores) / max(1, len(scores)), 1)
    summary_ratio = round((summary_only_count / max(1, len(target_paras))) * 100.0, 1)

    if summary_only_count == 0 and overall_score >= 60.0:
        coaching = "Strong human analytical voice across Critical Analysis, Interpretation, Reflection, and Application."
    elif summary_only_count > 0:
        coaching = (
            f"{summary_only_count} of {len(target_paras)} paragraph(s) read as passive AI-style summary. "
            "Use the Socratic prompts below to add your own critique, assumptions/limitations, and real-world application."
        )
    else:
        coaching = "Moderate analytical depth; strengthen explicit assumptions/limitations critique and applied implications."

    return {
        "critical_thinking_score": overall_score,
        "total_prose_paragraphs": len(target_paras),
        "high_depth_count": high_count,
        "moderate_depth_count": mod_count,
        "summary_only_count": summary_only_count,
        "summary_only_ratio_percent": summary_ratio,
        "dimension_counts": dim_totals,
        "paragraphs": para_reports,
        "coaching_summary": coaching,
    }


# ---------------------------------------------------------------------------
# 4. Mandatory AI Disclosure Citation + WQU Advantage Footnote Generator
# ---------------------------------------------------------------------------

_AI_TOOL_REGISTRY: Dict[str, Dict[str, str]] = {
    "chatgpt": {"name": "ChatGPT", "vendor": "OpenAI", "url": "https://chatgpt.com"},
    "openai": {"name": "ChatGPT", "vendor": "OpenAI", "url": "https://chatgpt.com"},
    "deepseek": {"name": "DeepSeek", "vendor": "DeepSeek", "url": "https://chat.deepseek.com"},
    "gemini": {"name": "Gemini", "vendor": "Google", "url": "https://gemini.google.com"},
    "google": {"name": "Gemini", "vendor": "Google", "url": "https://gemini.google.com"},
    "claude": {"name": "Claude", "vendor": "Anthropic", "url": "https://claude.ai"},
    "anthropic": {"name": "Claude", "vendor": "Anthropic", "url": "https://claude.ai"},
    "copilot": {"name": "Copilot", "vendor": "Microsoft", "url": "https://copilot.microsoft.com"},
    "perplexity": {"name": "Perplexity", "vendor": "Perplexity AI", "url": "https://www.perplexity.ai"},
}

_ADVANTAGE_TEMPLATES: Dict[str, str] = {
    "info_triage_accuracy": (
        "Generative AI assisted by accelerating initial topic exploration and summarizing candidate concepts faster than "
        "manual bibliographical searching alone, while all factual claims, equations, and interpretations were independently "
        "verified against peer-reviewed literature and course textbooks."
    ),
    "outline_structuring": (
        "Generative AI was used to brainstorm an initial organizational outline and identify subtopics for investigation, "
        "reducing preliminary structuring time while leaving all empirical verification, synthesis, and critical analysis to the author."
    ),
    "concept_comparison": (
        "Generative AI supported rapid side-by-side summarization of competing theoretical frameworks prior to consulting "
        "authoritative primary sources and performing independent critical evaluation."
    ),
    "clarity_editing": (
        "Generative AI assisted with non-substantive grammar and structural clarity checks on author-written drafts; "
        "no unverified factual claims or verbatim AI text were retained."
    ),
}


def generate_ai_disclosure_bundle(
    tool_name: str = "ChatGPT",
    model_version: str = "",
    prompt_summary: str = "",
    access_date: str = "",
    url: str = "",
    advantage_category: str = "info_triage_accuracy",
    advantage_detail: str = "",
    citation_style: str = "mla",
    footnote_number: int = 1,
    ref_number: int = 1,
) -> Dict[str, Any]:
    """
    Generate mandatory AI disclosure artifacts required by WQU Academic Policy - Use of AI:
      1. In-text citations (MLA 9th, APA 7th, Chicago, Vancouver)
      2. Full end-of-report Reference / Works Cited entries
      3. WQU Advantage Footnote explaining why AI aided workflow + independent verification
    """
    raw_tool = (tool_name or "ChatGPT").strip()
    reg = _AI_TOOL_REGISTRY.get(raw_tool.lower(), None)
    disp_tool = reg["name"] if reg else raw_tool
    vendor = reg["vendor"] if reg else disp_tool
    clean_url = (url or (reg["url"] if reg else "")).strip()

    now = datetime.now()
    yr = now.strftime("%Y")
    mla_date = (access_date or f"{now.day} {now.strftime('%b')}. {yr}").strip()
    apa_date = (access_date or now.strftime("%Y")).strip()
    ver_str = (model_version or "Large language model").strip()
    prompt_clean = (prompt_summary or f"Summarize and structure background concepts related to the assignment prompt").strip().rstrip(".")
    short_prompt = prompt_clean[:70].rstrip() + ("..." if len(prompt_clean) > 70 else "")

    # MLA 9th Official GenAI Format
    mla_inline = f'("{short_prompt}")' if prompt_summary.strip() else f"({vendor} {disp_tool})"
    mla_ver = f"{disp_tool}, {model_version.strip()} version" if model_version.strip() else disp_tool
    mla_ref = f'"{prompt_clean}" prompt. {mla_ver}, {vendor}, {mla_date}, {clean_url}.'.replace(", .", ".").strip()

    # APA 7th Official GenAI Format
    apa_inline = f"({vendor}, {yr})"
    apa_ver = f"{disp_tool} ({model_version.strip()})" if model_version.strip() else f"{disp_tool} ({yr} version)"
    apa_ref = f"{vendor}. ({apa_date}). {apa_ver} [Large language model]. {clean_url}".strip().rstrip(".") + "."

    # Chicago Notes / Author-Date
    chi_inline = f"({vendor} {yr})"
    chi_ref = f'{vendor}. {yr}. {disp_tool} response to "{prompt_clean}." {mla_date}. {clean_url}'.strip().rstrip(".") + "."

    # Vancouver
    van_inline = f"[{int(ref_number)}]"
    van_ref = f"{int(ref_number)}. {vendor}. {disp_tool} [{ver_str}]. Available from: {clean_url} (Accessed {mla_date})."

    # WQU Advantage Footnote
    base_adv = _ADVANTAGE_TEMPLATES.get(advantage_category, _ADVANTAGE_TEMPLATES["info_triage_accuracy"])
    detail_clean = (advantage_detail or "").strip()
    adv_body = f"{base_adv} Specifically: {detail_clean.rstrip('.')}." if detail_clean else base_adv
    fn_num = max(1, int(footnote_number))
    footnote_text = f"[{fn_num}] AI Use Disclosure ({disp_tool}, {vendor}): {adv_body}"

    st = (citation_style or "mla").strip().lower()
    style_map = {
        "mla": (mla_inline, mla_ref),
        "apa": (apa_inline, apa_ref),
        "chicago": (chi_inline, chi_ref),
        "vancouver": (van_inline, van_ref),
    }
    sel_inline, sel_ref = style_map.get(st, style_map["mla"])

    return {
        "tool_name": disp_tool,
        "vendor": vendor,
        "model_version": model_version.strip(),
        "url": clean_url,
        "citation_style": st,
        "mla_inline": mla_inline,
        "mla_reference": mla_ref,
        "apa_inline": apa_inline,
        "apa_reference": apa_ref,
        "chicago_inline": chi_inline,
        "chicago_reference": chi_ref,
        "vancouver_inline": van_inline,
        "vancouver_reference": van_ref,
        "selected_style_inline": sel_inline,
        "selected_style_reference": sel_ref,
        "footnote_number": fn_num,
        "footnote_text": footnote_text,
    }


# ---------------------------------------------------------------------------
# 5. Full 8-Point WQU Academic AI Policy & Critical-Thinking Auditor
# ---------------------------------------------------------------------------

_AI_INLINE_DETECT_RE = re.compile(
    r"(?:\((?:[^)]*\b(?:OpenAI|ChatGPT|DeepSeek|Google\s+Gemini|Gemini|Anthropic|Claude|Copilot|Perplexity)\b[^)]*|"
    r"\"[^\"]{6,80}\")\)|"
    r"\b(?:OpenAI|ChatGPT|DeepSeek|Google\s+Gemini|Gemini|Anthropic|Claude|Copilot|Perplexity)\b[^.]{0,50}"
    r"(?:\(\s*(?:19|20)\d{2}\s*\)|\[\s*\d+\s*\]))",
    re.IGNORECASE,
)

_AI_REF_DETECT_RE = re.compile(
    r"(?:chatgpt\.com|chat\.deepseek\.com|gemini\.google\.com|claude\.ai|copilot\.microsoft\.com|perplexity\.ai|"
    r"Large\s+language\s+model|prompt\.\s*(?:ChatGPT|DeepSeek|Gemini|Claude|OpenAI|Anthropic|Google))",
    re.IGNORECASE,
)

_FOOTNOTE_ADVANTAGE_DETECT_RE = re.compile(
    r"(?:\[\s*\d+\s*\]|\bfootnote\b|\bAI\s+Use\s+Disclosure\b|\bused\s+AI\b|\badvantage\s+of\s+using\s+AI\b)[^.\n]{0,220}"
    r"\b(?:outline|bibliograph|time|collect|evaluat|accuracy|summariz|explor|brainstorm|assist|efficiency|structured)\b",
    re.IGNORECASE,
)


def audit_ai_policy_compliance(
    job: Optional[Dict[str, Any]] = None,
    raw_text: Optional[str] = None,
    raw_ai_output: Optional[str] = None,
    ai_used: bool = True,
    min_words: Optional[int] = None,
    max_words: Optional[int] = None,
    target_pages: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Audit a VeriScholar job OR raw report text across all 8 WQU Academic AI Policy criteria:
      1. Authoritative References (Tier 1/2 vs Tier 3 web/blog refs)
      2. Zero Verbatim Copy-Paste from AI (<= 3 consecutive words vs raw AI draft)
      3. Mandatory AI In-Text Citation
      4. Full AI Reference at End of Report
      5. Mandatory WQU Advantage Footnote explaining AI's utility
      6. Critical Analysis, Reflection, Interpretation & Application Depth
      7. Group Work Project (GWP) Report Length Compliance
      8. Policy Currency & GWP Exception Reminder
    """
    if job is not None:
        doc = job.get("document") or {}
        sents = doc.get("sentences") or []
        ai_res = job.get("ai_result") or {}
        plag_res = job.get("plagiarism_result") or {}
        full_text = doc.get("full_text") or " ".join(str(s.get("text") or "") for s in sents)
        ref_lines = [str(s.get("text") or "").strip() for s in sents if s.get("section") == "reference" and str(s.get("text") or "").strip()]
        body_words = sum(int(s.get("word_count", 0)) for s in sents if s.get("section") not in ("cover", "heading", "reference"))
    else:
        parsed = parse_document(raw_text=raw_text or "", filename="ai_policy_audit.txt")
        sents = [s.to_dict() for s in parsed.sentences]
        ai_res = {}
        plag_res = {}
        full_text = parsed.full_text or raw_text or ""
        ref_lines = [s.text.strip() for s in parsed.sentences if s.section == "reference" and s.text.strip()]
        body_words = sum(s.word_count for s in parsed.sentences if s.section not in ("cover", "heading", "reference"))

    if body_words == 0:
        body_words = len(full_text.split())
    est_pages = round(body_words / 300.0, 1)

    # Split body vs trailing references/Works Cited section when raw text had unmarked tail refs
    ref_split = re.split(r"(?im)^\s*(?:references|works\s+cited|bibliography|literature\s+cited)\s*:?\s*$", full_text, maxsplit=1)
    body_text = ref_split[0] if ref_split else full_text
    tail_ref_text = ref_split[1] if len(ref_split) > 1 else ""
    if not ref_lines and tail_ref_text.strip():
        ref_lines = [ln.strip() for ln in tail_ref_text.splitlines() if len(ln.strip()) >= 12]

    # 1. Reference Authority Audit (URLs in text + Reference lines + any scanned job sources)
    urls_found = list(dict.fromkeys(re.findall(r"https?://[^\s)\]>\"']+", full_text)))
    ref_entries_audited: List[Dict[str, Any]] = []
    seen_ref_keys: Set[str] = set()

    for ln in ref_lines:
        if _AI_REF_DETECT_RE.search(ln):
            continue  # Mandatory AI disclosure entry, not a factual empirical source
        ln_urls = re.findall(r"https?://[^\s)\]>\"']+", ln)
        u0 = ln_urls[0] if ln_urls else ""
        cls = classify_source_authority(url=u0, title=ln)
        k = ln[:80].lower()
        if k not in seen_ref_keys:
            seen_ref_keys.add(k)
            ref_entries_audited.append({"entry": ln[:160], "url": u0, **cls})

    for u in urls_found:
        if _AI_REF_DETECT_RE.search(u):
            continue
        if any(u == r.get("url") for r in ref_entries_audited):
            continue
        cls = classify_source_authority(url=u)
        ref_entries_audited.append({"entry": u, "url": u, **cls})

    for src in (plag_res.get("sources") or [])[:12]:
        su = str(src.get("url") or "")
        st = str(src.get("title") or "")
        sp = str(src.get("provider") or "")
        if su and any(su == r.get("url") for r in ref_entries_audited):
            continue
        cls = classify_source_authority(url=su, provider=sp, title=st)
        ref_entries_audited.append({"entry": st[:140] or su, "url": su, **cls})

    t1_cnt = sum(1 for r in ref_entries_audited if r["tier_rank"] == 1)
    t2_cnt = sum(1 for r in ref_entries_audited if r["tier_rank"] == 2)
    t3_cnt = sum(1 for r in ref_entries_audited if r["tier_rank"] == 3)

    if not ref_entries_audited:
        auth_status = "WARN"
        auth_summary = "No References section or source links detected; cannot verify authoritative grounding."
        auth_action = "Add peer-reviewed articles, DOI links, or textbooks to a Works Cited / References section and ground AI claims."
    elif t3_cnt > 0 and (t1_cnt + t2_cnt) == 0:
        auth_status = "FAIL"
        auth_summary = f"Found {t3_cnt} unverified web/blog/AI source(s) and 0 peer-reviewed/textbook references."
        auth_action = "Replace blog/unverified web sources with peer-reviewed journal articles or textbooks before submission."
    elif t3_cnt > 0:
        auth_status = "WARN"
        auth_summary = f"{t1_cnt} Tier-1 peer-reviewed, {t2_cnt} Tier-2 edu/gov/book, and {t3_cnt} Tier-3 web/blog source(s) detected."
        auth_action = "Verify any Tier-3 web/blog sources independently against peer-reviewed journals or textbooks."
    else:
        auth_status = "PASS"
        auth_summary = f"All {t1_cnt + t2_cnt} audited source(s) are authoritative ({t1_cnt} Tier-1 peer-reviewed, {t2_cnt} Tier-2 academic/gov/book)."
        auth_action = "Authoritative sourcing criteria met."

    # 2. Verbatim AI Copy-Paste Gate
    copy_paste_check: Dict[str, Any] = {"checked_against_raw_ai": False, "passes": True, "max_consecutive_words": 0, "offending_spans": []}
    if raw_ai_output and raw_ai_output.strip():
        ov_ai = check_paraphrase_overlap(body_text, raw_ai_output.strip())
        copy_paste_check = {
            "checked_against_raw_ai": True,
            "passes": ov_ai["passes_wqu_3word_rule"],
            "max_consecutive_words": ov_ai["max_consecutive_words"],
            "offending_spans": ov_ai["offending_spans"],
        }
        if ov_ai["passes_wqu_3word_rule"]:
            cp_status = "PASS"
            cp_summary = f"Zero verbatim copy-paste vs raw AI draft (max {ov_ai['max_consecutive_words']} consecutive words)."
            cp_action = "Copy-paste check passed."
        else:
            cp_status = "FAIL"
            cp_summary = f"Verbatim AI overlap detected: {ov_ai['max_consecutive_words']} consecutive words match raw AI output ({ov_ai['offending_spans'][:2]})."
            cp_action = "Run 2-Stage Closed-Book Paraphrasing to rewrite offending spans so <= 3 consecutive AI words remain."
    else:
        job_ai_pct = float(ai_res.get("overall_ai_percent") or 0.0)
        if job_ai_pct >= 50.0:
            cp_status = "WARN"
            cp_summary = f"No raw AI draft supplied for comparison, and VeriScholar AI score is elevated ({job_ai_pct:.1f}%)."
            cp_action = "Ensure prose reflects your own reasoning rather than pasted AI wording; verify accuracy against primary sources."
        else:
            cp_status = "PASS" if not ai_used else "WARN"
            cp_summary = (
                "No raw AI draft provided for direct LCS comparison (paste your raw AI prompt response into 'Raw AI Output' to verify <=3 consecutive words)."
                if ai_used
                else "AI marked not used."
            )
            cp_action = "Verify no sentences were copied verbatim from any AI chat window."

    # 3. AI In-Text Citation Check
    has_ai_inline = bool(_AI_INLINE_DETECT_RE.search(body_text))
    if not ai_used:
        in_cite_status = "PASS"
        in_cite_summary = "AI usage disabled for this audit; in-text AI citation not required."
        in_cite_action = "No action needed."
    elif has_ai_inline:
        in_cite_status = "PASS"
        in_cite_summary = "AI in-text citation / attribution detected in report body."
        in_cite_action = "Ensure every specific claim informed by AI carries its in-text citation."
    else:
        in_cite_status = "FAIL"
        in_cite_summary = "Missing mandatory AI in-text citation (using AI without in-text attribution is treated as plagiarism under WQU policy)."
        in_cite_action = "Add an in-text citation wherever AI informed your reasoning (use AI Disclosure Generator to copy MLA/APA/Chicago/Vancouver format)."

    # 4. Full AI Reference at End
    has_ai_ref = bool(_AI_REF_DETECT_RE.search(tail_ref_text or "\n".join(ref_lines) or full_text[-900:]))
    if not ai_used:
        end_ref_status = "PASS"
        end_ref_summary = "AI usage disabled; end AI reference not required."
        end_ref_action = "No action needed."
    elif has_ai_ref:
        end_ref_status = "PASS"
        end_ref_summary = "Full AI reference entry detected in Works Cited / References."
        end_ref_action = "Confirm URL, model version, and prompt description follow your chosen style consistently."
    else:
        end_ref_status = "FAIL"
        end_ref_summary = "Missing full AI reference entry in the Works Cited / References section at the end of the report."
        end_ref_action = "Append the full AI reference (with tool, version, prompt/date, URL) to your Works Cited / References section."

    # 5. Mandatory Advantage Footnote
    has_footnote = bool(_FOOTNOTE_ADVANTAGE_DETECT_RE.search(full_text))
    if not ai_used:
        fn_status = "PASS"
        fn_summary = "AI usage disabled; AI advantage footnote not required."
        fn_action = "No action needed."
    elif has_footnote:
        fn_status = "PASS"
        fn_summary = "AI disclosure / advantage footnote explanation detected."
        fn_action = "Verify the footnote clearly states how AI saved time or structured outlines alongside human verification."
    else:
        fn_status = "FAIL"
        fn_summary = "Missing mandatory WQU footnote explaining the advantage of using AI (e.g., creating an outline or saving research/triage time)."
        fn_action = "Insert the generated WQU Advantage Footnote explaining why AI aided your workflow."

    # 6. Critical Thinking & Application Depth
    ct_report = analyze_critical_thinking_depth(body_text)
    ct_score = ct_report["critical_thinking_score"]
    if ct_score >= 55.0 and ct_report["summary_only_ratio_percent"] <= 40.0:
        ct_status = "PASS"
        ct_action = "Maintain balanced integration of critical limitations, interpretation, reflection, and application."
    elif ct_score >= 35.0:
        ct_status = "WARN"
        ct_action = "Deepen paragraphs flagged as summary-only by answering their Socratic coaching prompts."
    else:
        ct_status = "FAIL"
        ct_action = "Report reads heavily like passive AI summary. Add critical critique of assumptions/limitations, interpretation, and real-world application."

    # 7. GWP Report Length Check
    min_w = int(min_words) if min_words else (int(target_pages) * 255 if target_pages else None)
    max_w = int(max_words) if max_words else (int(target_pages) * 345 if target_pages else None)
    if min_w is not None or max_w is not None:
        too_short = (min_w is not None and body_words < min_w)
        too_long = (max_w is not None and body_words > max_w)
        if too_short or too_long:
            len_status = "FAIL"
            bound_str = f"{min_w or 0}–{max_w or '∞'} words"
            len_summary = f"Body length is {body_words} words (~{est_pages} pages), outside required target ({bound_str})."
            len_action = "Trim redundant summary or expand analytical depth to satisfy GWP submission length limits."
        else:
            len_status = "PASS"
            len_summary = f"Body length is {body_words} words (~{est_pages} pages), within specified GWP bounds."
            len_action = "Length criteria met."
    else:
        len_status = "WARN" if body_words < 120 else "PASS"
        len_summary = f"Measured {body_words} body words (~{est_pages} pages at 300 words/page). Supply min/max words or target pages to enforce strict GWP limits."
        len_action = "Verify against your assignment's specific Group Work Project page/word requirement."

    # 8. Policy Currency & GWP Exception Reminder
    pol_status = "PASS"
    pol_summary = "Baseline policy: WQU Academic Policy - Use of AI (Revised June 2023). Confirm if your current Group Work Project brief overrides default rules."
    pol_action = "Check the latest WQU course syllabus / GWP prompt before final submission."

    checklist = [
        {"id": "authoritative_references", "title": "1. Authoritative References (Peer-Reviewed / Textbooks vs Blogs)", "status": auth_status, "summary": auth_summary, "action": auth_action},
        {"id": "no_verbatim_ai_copy_paste", "title": "2. No Exact Copy-Paste from AI (<= 3 Consecutive Words)", "status": cp_status, "summary": cp_summary, "action": cp_action},
        {"id": "ai_in_text_citation", "title": "3. Mandatory AI In-Text Citations", "status": in_cite_status, "summary": in_cite_summary, "action": in_cite_action},
        {"id": "ai_full_end_reference", "title": "4. Full AI Reference at End of Report", "status": end_ref_status, "summary": end_ref_summary, "action": end_ref_action},
        {"id": "ai_advantage_footnote", "title": "5. Mandatory WQU Footnote Explaining Advantage of AI", "status": fn_status, "summary": fn_summary, "action": fn_action},
        {"id": "critical_thinking_depth", "title": "6. Critical Analysis, Reflection, Interpretation & Application", "status": ct_status, "summary": f"Critical-Thinking Score: {ct_score}% ({ct_report['summary_only_count']}/{ct_report['total_prose_paragraphs']} summary-only paragraphs).", "action": ct_action},
        {"id": "gwp_report_length", "title": "7. GWP Report Length Compliance", "status": len_status, "summary": len_summary, "action": len_action},
        {"id": "policy_currency_check", "title": "8. Latest WQU AI Policy & GWP Exception Check", "status": pol_status, "summary": pol_summary, "action": pol_action},
    ]

    weight_map = {"PASS": 1.0, "WARN": 0.55, "FAIL": 0.0}
    compliance_score = round((sum(weight_map[item["status"]] for item in checklist) / len(checklist)) * 100.0, 1)
    fail_cnt = sum(1 for item in checklist if item["status"] == "FAIL")

    if fail_cnt >= 3 or compliance_score < 50.0:
        overall_status = "HIGH_INTEGRITY_RISK"
    elif fail_cnt >= 1 or compliance_score < 85.0:
        overall_status = "NEEDS_REVISIONS"
    else:
        overall_status = "COMPLIANT"

    remediation_actions = [
        f"[{c['status']}] {c['title']}: {c['action']}"
        for c in checklist
        if c["status"] in ("FAIL", "WARN")
    ]

    return {
        "compliance_score": compliance_score,
        "overall_status": overall_status,
        "ai_used": ai_used,
        "word_count": body_words,
        "estimated_pages": est_pages,
        "fail_count": fail_cnt,
        "checklist": checklist,
        "reference_authority": {
            "total_sources": len(ref_entries_audited),
            "tier_1_peer_reviewed": t1_cnt,
            "tier_2_academic_gov_book": t2_cnt,
            "tier_3_unverified_web": t3_cnt,
            "entries": ref_entries_audited,
        },
        "copy_paste_check": copy_paste_check,
        "critical_thinking": ct_report,
        "remediation_actions": remediation_actions,
    }
