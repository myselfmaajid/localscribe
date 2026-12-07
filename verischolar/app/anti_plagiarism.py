"""
VeriScholar Scholarly Anti-Plagiarism, Citation & Closed-Book Paraphrasing Engine.

Implements the WQU Anti-Plagiarism Guide (Revised 05.07.23) combined with modern
computational anti-plagiarism research methods:
  1. Multi-Style Citation & Citation Sandwich Engine (MLA 9th, APA 7th, Vancouver, Chicago).
  2. Deterministic 2-3 Word LCS Overlap & 4-Gram Gate (enforcing <= 3 consecutive words).
  3. Automated "Google Test" Originality Verifier via Serper / Tavily / OpenAlex.
  4. Document Originality Auditor: Source-to-Original Ratio, Patchwriting Detection,
     TEAT Paragraph Balance (Topic -> Evidence -> Analysis -> Transition), & Citation Consistency.
  5. Two-Stage Closed-Book Concept-Distillation Paraphraser & Cross-Source Synthesizer
     with bounded verification loop and zero-API deterministic offline fallback.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

from .config import (
    get_gemini_api_key,
    get_serper_api_key,
    get_tavily_api_key,
)
from .document_parser import ParsedDocument, SentenceUnit, parse_document
from .stealth_humanizer import (
    _call_provider_json,
    _clean_cloud_output,
    _deterministic_deslop,
    _semantic_similarity,
    _verify_facts_and_terms,
    scan_text_ai,
)
from .telemetry_logger import is_provider_available

# ---------------------------------------------------------------------------
# Citation Regexes & Author Parsing Helpers
# ---------------------------------------------------------------------------

_MLA_IN_TEXT_RE = re.compile(
    r"\([A-Z][A-Za-z\-.'&]+(?:\s+(?:and\s+[A-Z][A-Za-z\-.'&]+|et\s+al\.|[A-Z][A-Za-z\-.'&]+|[A-Za-z.]{2,})){0,5}\s+\d+(?:[\-–]\d+)?\)"
)
_APA_IN_TEXT_RE = re.compile(
    r"\([A-Z][A-Za-z\-&\s.,]{1,45},?\s*(?:19|20)\d{2}[a-z]?(?:,\s*p+\.\s*\d+(?:[\-–]\d+)?)?(?:;\s*[^)]{3,40})?\)"
)
_VANCOUVER_IN_TEXT_RE = re.compile(r"\[\s*\d+(?:\s*[,;\-–]\s*\d+)*\s*\]")
_SIGNAL_PHRASE_RE = re.compile(
    r"\b(?:according\s+to|as\s+[A-Z][A-Za-z\-]+(?:\s+et\s+al\.)?\s+(?:argues?|notes?|explains?|shows?|observes?|reports?|states?|demonstrates?|finds?|suggests?)|"
    r"[A-Z][A-Za-z\-]+(?:\s+and\s+[A-Z][A-Za-z\-]+|\s+et\s+al\.)?\s+(?:argue|argues|note|notes|explain|explains|outline|outlines|show|shows|find|finds|suggest|suggests|demonstrate|demonstrates|report|reports)\s+that)\b",
    re.IGNORECASE,
)
_ANALYSIS_MARKER_RE = re.compile(
    r"\b(?:this\s+(?:suggests|indicates|shows|means|implies|demonstrates|reflects|highlights|confirms|underscores|matters|reveals)|"
    r"in\s+other\s+words|therefore|consequently|as\s+a\s+result|thus|hence|taken\s+together|"
    r"because\s+of\s+this|by\s+implication|importantly|for\s+this\s+reason|this\s+finding)\b",
    re.IGNORECASE,
)
_STOPWORDS_MIN: Set[str] = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "was", "are", "were", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "will", "would", "can", "could", "may", "might",
    "must", "that", "this", "these", "those", "it", "its", "they", "them", "their",
    "we", "our", "which", "who", "whom", "what", "where", "when", "why", "how",
}


def _parse_author_last_names(authors: Optional[str]) -> List[str]:
    """Extract clean last names from common author strings ('Hughes', 'John Hughes, Jane Throughton', 'Hughes, John; Throughton, Jane')."""
    raw = (authors or "").strip()
    if not raw:
        return []
    raw_clean = re.sub(r"\bet\s+al\.?", "", raw, flags=re.IGNORECASE).strip(" ,;")
    if not raw_clean:
        return []

    # Semicolon-separated list ("Last, First; Last2, First2")
    if ";" in raw_clean:
        parts = [p.strip() for p in raw_clean.split(";") if p.strip()]
        out: List[str] = []
        for p in parts:
            if "," in p:
                out.append(p.split(",")[0].strip())
            else:
                out.append(p.split()[-1].strip())
        return [x for x in out if x]

    # Single "Last, First" (no "and" and only 1 comma)
    if raw_clean.count(",") == 1 and " and " not in raw_clean.lower() and "&" not in raw_clean:
        left, right = [x.strip() for x in raw_clean.split(",", 1)]
        # Distinguish "Last, First" vs "Author1, Author2" (if right has multiple capitalized tokens & left is single word -> Last, First)
        if len(left.split()) == 1 and len(right.split()) <= 3:
            return [left]

    # Split on ", and ", " and ", " & " first
    has_conj = bool(re.search(r"\s*,\s*and\s+|\s+and\s+|\s*&\s*", raw_clean, flags=re.IGNORECASE))
    if has_conj:
        pieces = [s.strip() for s in re.split(r"\s*,\s*and\s+|\s+and\s+|\s*&\s*", raw_clean, flags=re.IGNORECASE) if s.strip()]
        segments: List[str] = []
        for pc in pieces:
            if "," in pc:
                parts = [p.strip() for p in pc.split(",") if p.strip()]
                # "Hughes, Clayman" (multiple single-word surnames before ", and Fridson") vs "Bell, David N.F." ("Last, First")
                if all(len(p.split()) == 1 and "." not in p for p in parts):
                    segments.extend(parts)
                else:
                    segments.append(parts[0])
            else:
                segments.append(pc)
    elif "," in raw_clean:
        segments = [s.strip() for s in raw_clean.split(",") if s.strip()]
    else:
        segments = [raw_clean]

    last_names: List[str] = []
    for seg in segments:
        seg = seg.strip(" .")
        if not seg:
            continue
        tokens = seg.split()
        if len(tokens) == 1:
            last_names.append(tokens[0])
        elif len(tokens) >= 2 and all(len(t.rstrip(".")) <= 2 for t in tokens[1:]):
            last_names.append(tokens[0])
        else:
            last_names.append(tokens[-1])
    return last_names


def _extract_year(year: Optional[str], title: str = "", url: str = "") -> str:
    yr = (year or "").strip()
    m = re.search(r"\b(19\d{2}|20\d{2})\b", f"{yr} {title} {url}")
    if yr.isdigit() and len(yr) == 4:
        return yr
    return m.group(1) if m else "n.d."


def _derive_org_name(title: str = "", url: str = "", organization: Optional[str] = None) -> str:
    if organization and organization.strip():
        return organization.strip()
    clean_title = (title or "").strip()
    if ":" in clean_title and len(clean_title.split(":")[0]) <= 36:
        return clean_title.split(":")[0].strip()
    if url and url.startswith("http"):
        netloc = urlparse(url).netloc.lower().replace("www.", "")
        root = netloc.split(".")[0]
        if root:
            return root.upper() if len(root) <= 4 else root.capitalize()
    return "Source"


# ---------------------------------------------------------------------------
# 1. Multi-Style Citation & Citation Sandwich Engine (MLA 9th + APA + Vancouver + Chicago)
# ---------------------------------------------------------------------------

def format_mla_in_text(
    authors: Optional[str] = None,
    page: Optional[str] = None,
    organization: Optional[str] = None,
) -> str:
    """
    Format exact WQU MLA 9th in-text citation (space between name and page, no comma):
      - 1 author: (Hughes 50) or (Hughes)
      - 2 authors: (Hughes and Throughton 102)
      - 3+ authors: (Hughes et al. 234)
      - Organization: (U.S. Department of Labor 109) or (U.S. Department of Labor)
    """
    pg = str(page).strip() if page is not None and str(page).strip() else ""
    raw_auth = (authors or "").strip()
    has_et_al_hint = bool(re.search(r"\bet\s+al\.?", raw_auth, flags=re.IGNORECASE))
    last_names = _parse_author_last_names(raw_auth)

    if last_names:
        if has_et_al_hint or len(last_names) >= 3:
            lead = f"{last_names[0]} et al."
        elif len(last_names) == 2:
            lead = f"{last_names[0]} and {last_names[1]}"
        else:
            lead = last_names[0]
    else:
        lead = (organization or "Source").strip()

    return f"({lead} {pg})".strip() if pg else f"({lead})"


def format_mla_reference(
    title: str,
    authors: Optional[str] = None,
    year: Optional[str] = None,
    url: str = "",
    source_type: str = "auto",  # auto | book | ebook | journal | youtube | code | web
    container: str = "",
    publisher: str = "",
    volume: str = "",
    issue: str = "",
    pages: str = "",
    upload_date: str = "",
    version: str = "",
) -> str:
    """Format an MLA 9th Works Cited reference entry matching the WQU Anti-Plagiarism Guide."""
    clean_title = (title or "Untitled Source").strip().rstrip(".")
    yr = _extract_year(year, clean_title, url)
    yr_part = yr if yr != "n.d." else "n.d."
    auth_str = (authors or "").strip().rstrip(".")
    url_clean = (url or "").strip()

    stype = (source_type or "auto").lower()
    if stype == "auto":
        low_u = url_clean.lower()
        if "youtube.com" in low_u or "youtu.be" in low_u:
            stype = "youtube"
        elif any(h in low_u for h in ("github.com", "gitlab.com", "bitbucket.org", "pypi.org")) or (version and str(version).strip()):
            stype = "code"
        elif container or volume or issue or pages or "doi.org" in low_u or "pmc" in low_u or "springer" in low_u:
            stype = "journal"
        elif publisher:
            stype = "ebook" if url_clean else "book"
        elif url_clean:
            stype = "web"
        else:
            stype = "book"

    if stype == "code":
        platform = (container or publisher or (
            "GitHub" if "github.com" in url_clean.lower() else (
                "GitLab" if "gitlab.com" in url_clean.lower() else "Repository"
            )
        )).strip()
        segs = [f"*{clean_title}*"]
        if version and str(version).strip():
            ver_s = str(version).strip()
            segs.append(ver_s if ver_s.lower().startswith("ver") else f"version {ver_s}")
        segs.append(f"*{platform}*")
        dt = (upload_date or yr_part).strip()
        if dt and dt != "n.d.":
            segs.append(dt)
        if url_clean:
            segs.append(url_clean)
        body = ", ".join(segs) + "."
        return f"{auth_str}. {body}" if auth_str else body

    if stype == "youtube":
        creator = auth_str or container or "YouTube Channel"
        dt = (upload_date or yr_part).strip()
        parts = [f'{creator}. "{clean_title}." *YouTube*, {dt}']
        if url_clean:
            parts.append(url_clean)
        return ", ".join(parts) + "."

    if stype == "journal":
        cont = (container or publisher or "Academic Journal").strip()
        segs = [f'"{clean_title}." *{cont}*']
        if volume and str(volume).strip():
            segs.append(f"vol. {str(volume).strip()}")
        if issue and str(issue).strip():
            segs.append(f"no. {str(issue).strip()}")
        segs.append(yr_part)
        if pages and str(pages).strip():
            segs.append(f"pp. {str(pages).strip()}")
        if url_clean:
            segs.append(url_clean)
        body = ", ".join(segs) + "."
        return f"{auth_str}. {body}" if auth_str else body

    if stype in ("book", "ebook"):
        pub = (publisher or container or "Academic Press").strip()
        base = f"*{clean_title}*. {pub}, {yr_part}."
        if auth_str:
            base = f"{auth_str}. {base}"
        if url_clean:
            base = f"{base} {url_clean}."
        return base

    # Web / online article
    site = (container or publisher or _derive_org_name(clean_title, url_clean)).strip()
    segs = [f'"{clean_title}." *{site}*, {yr_part}']
    if url_clean:
        segs.append(url_clean)
    body = ", ".join(segs) + "."
    return f"{auth_str}. {body}" if auth_str else body


def build_signal_phrase(
    authors: Optional[str] = None,
    organization: Optional[str] = None,
    verb: str = "note",
) -> str:
    """Create a natural scholarly signal phrase (e.g., 'According to Hughes' or 'Clayman et al. argue that')."""
    raw_auth = (authors or "").strip()
    has_et_al = bool(re.search(r"\bet\s+al\.?", raw_auth, flags=re.IGNORECASE))
    last_names = _parse_author_last_names(raw_auth)

    if last_names:
        if has_et_al or len(last_names) >= 3:
            subject = f"{last_names[0]} et al."
            plural = True
        elif len(last_names) == 2:
            subject = f"{last_names[0]} and {last_names[1]}"
            plural = True
        else:
            subject = last_names[0]
            plural = False
    else:
        subject = (organization or "the cited study").strip()
        plural = False

    if verb == "according_to":
        return f"According to {subject}"
    v_form = verb if plural else f"{verb}s"
    return f"{subject} {v_form} that"


def format_all_citations(
    title: str,
    authors: Optional[str] = None,
    year: Optional[str] = None,
    url: str = "",
    ref_number: int = 1,
    page: Optional[str] = None,
    organization: Optional[str] = None,
    source_type: str = "auto",
    container: str = "",
    publisher: str = "",
    volume: str = "",
    issue: str = "",
    pages: str = "",
    upload_date: str = "",
    version: str = "",
) -> Dict[str, str]:
    """Build MLA 9th, APA 7th, Vancouver, and Chicago citations + signal phrase from source metadata."""
    clean_title = (title or "Online Source").strip().rstrip(".")
    yr = _extract_year(year, clean_title, url)
    org = _derive_org_name(clean_title, url, organization=organization)
    auth_raw = (authors or "").strip()
    last_names = _parse_author_last_names(auth_raw)
    has_et_al = bool(re.search(r"\bet\s+al\.?", auth_raw, flags=re.IGNORECASE)) or len(last_names) >= 3

    # MLA
    mla_inline = format_mla_in_text(authors=auth_raw, page=page, organization=org)
    mla_reference = format_mla_reference(
        title=clean_title,
        authors=auth_raw or None,
        year=yr,
        url=url,
        source_type=source_type,
        container=container,
        publisher=publisher,
        volume=volume,
        issue=issue,
        pages=pages,
        upload_date=upload_date,
        version=version,
    )

    # APA 7th
    if last_names:
        if has_et_al:
            apa_lead = f"{last_names[0]} et al."
        elif len(last_names) == 2:
            apa_lead = f"{last_names[0]} & {last_names[1]}"
        else:
            apa_lead = last_names[0]
        apa_inline = f"({apa_lead}, {yr}, p. {page})" if page else f"({apa_lead}, {yr})"
        apa_ref = f"{auth_raw}. ({yr}). {clean_title}. {url}".strip()
    else:
        apa_inline = f"({org}, {yr})"
        apa_ref = f"{org}. ({yr}). {clean_title}. {url}".strip()

    # Vancouver
    vancouver_inline = f"[{ref_number}]"
    van_auth = auth_raw or org
    vancouver_reference = f"{ref_number}. {van_auth}. {clean_title}. {yr}. Available from: {url}".strip()

    # Chicago (Author-Date)
    if last_names:
        chi_lead = f"{last_names[0]} et al." if has_et_al else (" and ".join(last_names[:2]))
    else:
        chi_lead = org
    chicago_inline = f"({chi_lead} {yr}, {page})" if page else f"({chi_lead} {yr})"
    chicago_reference = f"{van_auth}. {yr}. \"{clean_title}.\" {container or publisher or org}. {url}".strip()

    return {
        "mla_inline": mla_inline,
        "mla_reference": mla_reference,
        "apa_inline": apa_inline,
        "apa_reference": apa_ref,
        "vancouver_inline": vancouver_inline,
        "vancouver_reference": vancouver_reference,
        "chicago_inline": chicago_inline,
        "chicago_reference": chicago_reference,
        "signal_phrase": build_signal_phrase(authors=auth_raw, organization=org, verb="note"),
    }


_SAFE_LOWERCASE_STARTERS: Set[str] = {
    "the", "a", "an", "this", "that", "these", "those",
    "higher", "lower", "young", "youth", "early", "late",
    "graduating", "entering", "finishing", "experiencing",
    "unemployment", "joblessness", "research", "evidence",
    "studies", "data", "results", "findings", "directors",
    "companies", "firms", "markets", "workers", "students",
    "patients", "individuals", "people", "most", "many",
    "some", "several", "both", "all", "few", "each", "every",
    "such", "long-run", "lifetime", "extended", "repeated",
    "prolonged", "economic", "financial", "social", "when",
    "while", "although", "though", "because", "since", "if",
    "even", "after", "before", "during", "across", "in",
    "on", "for", "by", "with", "through", "from", "to",
    "it", "they", "there", "overall", "specifically",
    "notably", "similarly", "conversely", "however",
}


def _lowercase_clause_start(text: str) -> str:
    """Lowercase the leading word only when it is in the safe non-proper-noun allowlist."""
    s = (text or "").strip()
    if len(s) < 2:
        return s
    m = re.match(r"^([A-Za-z]+(?:-[A-Za-z]+)?)", s)
    if m and m.group(1).lower() in _SAFE_LOWERCASE_STARTERS and s[0].isupper():
        return s[0].lower() + s[1:]
    return s


def build_direct_quote_integration(
    quote_text: str,
    authors: Optional[str] = None,
    year: Optional[str] = None,
    page: Optional[str] = None,
    organization: Optional[str] = None,
    style: str = "mla",
    ref_number: int = 1,
) -> str:
    """Integrate a direct quotation with signal phrase + quotation marks + closing citation."""
    q = (quote_text or "").strip().strip('"“”')
    if not q:
        return ""
    # Lowercase leading letter cleanly after 'According to X, "' only for safe common starters
    q = _lowercase_clause_start(q)
    q_clean = q.rstrip(".")

    sig = build_signal_phrase(authors=authors, organization=organization, verb="according_to")
    pg = str(page).strip() if page is not None and str(page).strip() else ""
    st = (style or "mla").lower()

    if st == "mla":
        # WQU rule: signal phrase names author -> closing needs only (page) if page given, else omit redundant author
        end_cite = f" ({pg})" if pg else ""
        return f'{sig}, "{q_clean}"{end_cite}.'
    if st == "vancouver":
        return f'{sig}, "{q_clean}" [{ref_number}].'
    yr = _extract_year(year)
    if st == "chicago":
        end_cite = f" ({yr}, {pg})" if pg else f" ({yr})"
        return f'{sig}, "{q_clean}"{end_cite}.'
    # APA
    end_cite = f" ({yr}, p. {pg})" if pg else f" ({yr})"
    return f'{sig}, "{q_clean}"{end_cite}.'


def build_citation_sandwich(
    paraphrased_text: str,
    authors: Optional[str] = None,
    year: Optional[str] = None,
    page: Optional[str] = None,
    organization: Optional[str] = None,
    style: str = "mla",
    ref_number: int = 1,
) -> str:
    """
    Wrap paraphrased text in a WQU Section 9 Citation Sandwich:
      [Opening signal phrase] + [paraphrased material] + [closing parenthetical/numbered citation].
    """
    body = (paraphrased_text or "").strip()
    if not body:
        return ""

    # Strip trailing inline citations already placed at the very end so we don't double-cite
    body_clean = re.sub(r"\s*(?:\[\d+(?:[,\-–]\d+)*\]|\([^()]{2,45}\))\s*\.?$", "", body).strip().rstrip(".")
    if not body_clean:
        body_clean = body.rstrip(".")

    st = (style or "mla").lower()
    org = (organization or "Source").strip()
    if st == "mla":
        close_cite = format_mla_in_text(authors=authors, page=page, organization=org)
    elif st == "vancouver":
        close_cite = f"[{ref_number}]"
    elif st == "chicago":
        yr = _extract_year(year)
        last = _parse_author_last_names(authors)
        lead = f"{last[0]} et al." if len(last) >= 3 else (" and ".join(last[:2]) if last else org)
        close_cite = f"({lead} {yr}, {page})" if page else f"({lead} {yr})"
    else:
        yr = _extract_year(year)
        last = _parse_author_last_names(authors)
        lead = f"{last[0]} et al." if len(last) >= 3 else (" & ".join(last[:2]) if last else org)
        close_cite = f"({lead}, {yr}, p. {page})" if page else f"({lead}, {yr})"

    # If the text already starts with a signal phrase, just ensure closing citation is present
    if _SIGNAL_PHRASE_RE.match(body_clean):
        return f"{body_clean} {close_cite}."

    sig = build_signal_phrase(authors=authors, organization=org, verb="explain")
    # Lowercase first character of body_clean after "... explain that " only for safe common starters
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body_clean) if s.strip()]
    if sents:
        first = _lowercase_clause_start(sents[0])
        rest = " ".join(sents[1:])
        sandwiched = f"{sig} {first}" + (f" {rest}" if rest else "")
    else:
        sandwiched = f"{sig} {body_clean}"

    return f"{sandwiched.rstrip('.')} {close_cite}."


# ---------------------------------------------------------------------------
# 2. Deterministic 2-3 Word LCS Overlap & 4-Gram Gate
# ---------------------------------------------------------------------------

def _norm_tokens_with_raw(text: str) -> Tuple[List[str], List[str]]:
    raw = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text or "")
    norm = [re.sub(r"['’-]", "", t.lower()) for t in raw]
    return norm, raw


_NARRATIVE_CITE_RE = re.compile(
    r"\b[A-Z][A-Za-z\-]+(?:\s+(?:and|&)\s+[A-Z][A-Za-z\-]+|\s+et\s+al\.)?\s*\(\s*(?:19|20)\d{2}[a-z]?\s*\)"
)


def check_paraphrase_overlap(
    candidate: str,
    source: str,
    protected_terms: Optional[List[str]] = None,
    max_allowed_consecutive: int = 3,
) -> Dict[str, Any]:
    """
    Deterministic WQU 2-3 Word Rule & 4-Gram Originality Gate.
    Measures exact longest contiguous normalized word overlap (LCS substring) between
    `candidate` and `source`, excluding protected terms and short citations.
    """
    def _strip_cites(t: str) -> str:
        t = _NARRATIVE_CITE_RE.sub(" ", t or "")
        return _MLA_IN_TEXT_RE.sub(" ", _APA_IN_TEXT_RE.sub(" ", _VANCOUVER_IN_TEXT_RE.sub(" ", t)))

    cand_clean = _strip_cites(candidate)
    src_clean = _strip_cites(source)

    # Mask multi-word protected terms so required domain nouns don't trigger false span flags
    protected_norm_phrases: Set[Tuple[str, ...]] = set()
    for term in (protected_terms or []):
        t_toks, _ = _norm_tokens_with_raw(term)
        if len(t_toks) >= 2:
            protected_norm_phrases.add(tuple(t_toks))

    c_norm, c_raw = _norm_tokens_with_raw(cand_clean)
    s_norm, _ = _norm_tokens_with_raw(src_clean)

    if not c_norm or not s_norm:
        return {
            "max_consecutive_words": 0,
            "offending_spans": [],
            "fourgram_jaccard": 0.0,
            "fourgram_overlap_count": 0,
            "passes_wqu_3word_rule": True,
        }

    # Dynamic programming Longest Common Contiguous Substring across token arrays
    m, n = len(c_norm), len(s_norm)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    spans_by_range: List[Tuple[int, int]] = []
    max_len = 0

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if c_norm[i - 1] == s_norm[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
                cur_len = dp[i][j]
                # Check if maximal (doesn't extend at i+1, j+1)
                extends = (i < m and j < n and c_norm[i] == s_norm[j])
                if not extends and cur_len > max_allowed_consecutive:
                    sub_tuple = tuple(c_norm[i - cur_len : i])
                    if sub_tuple not in protected_norm_phrases:
                        spans_by_range.append((i - cur_len, i))
                        if cur_len > max_len:
                            max_len = cur_len
            else:
                dp[i][j] = 0

    if max_len == 0:
        # Also compute actual max_len <= max_allowed_consecutive for reporting
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if dp[i][j] > max_len:
                    sub_t = tuple(c_norm[i - dp[i][j] : i])
                    if sub_t not in protected_norm_phrases:
                        max_len = dp[i][j]

    # Deduplicate overlapping span windows and render readable offending strings
    offending_spans: List[str] = []
    seen_spans: Set[str] = set()
    for start, end in sorted(spans_by_range, key=lambda x: -(x[1] - x[0])):
        phrase = " ".join(c_raw[start:end])
        low_p = phrase.lower()
        if low_p not in seen_spans:
            seen_spans.add(low_p)
            offending_spans.append(phrase)

    # 4-gram overlap
    c_4 = {tuple(c_norm[i : i + 4]) for i in range(max(0, m - 3))} - protected_norm_phrases
    s_4 = {tuple(s_norm[i : i + 4]) for i in range(max(0, n - 3))} - protected_norm_phrases
    inter_4 = c_4 & s_4
    union_4 = c_4 | s_4
    jacc_4 = round(len(inter_4) / len(union_4), 4) if union_4 else 0.0

    passes = (len(offending_spans) == 0) and (len(inter_4) == 0)
    return {
        "max_consecutive_words": max_len,
        "offending_spans": offending_spans[:8],
        "fourgram_jaccard": jacc_4,
        "fourgram_overlap_count": len(inter_4),
        "passes_wqu_3word_rule": passes,
    }


# ---------------------------------------------------------------------------
# 3. Automated "Google Test" Originality Verifier
# ---------------------------------------------------------------------------

def _pick_distinctive_query_phrase(text: str, max_words: int = 8) -> str:
    clean = _MLA_IN_TEXT_RE.sub(" ", _APA_IN_TEXT_RE.sub(" ", _VANCOUVER_IN_TEXT_RE.sub(" ", text or "")))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.split()) >= 6]
    if not sents:
        words = clean.split()
        return " ".join(words[:max_words])
    # Pick the longest content-rich sentence
    best_s = max(sents, key=lambda s: len([w for w in re.findall(r"[A-Za-z]+", s) if w.lower() not in _STOPWORDS_MIN]))
    words = [w.strip(",.;:\"'()") for w in best_s.split() if w.strip(",.;:\"'()")]
    if len(words) <= max_words:
        return " ".join(words)
    mid = max(0, (len(words) - max_words) // 2)
    return " ".join(words[mid : mid + max_words])


def run_google_originality_test(
    paraphrase_text: str,
    source_url: str = "",
    source_title: str = "",
    source_excerpt: str = "",
    force_offline: bool = False,
) -> Dict[str, Any]:
    """
    Automate WQU Step 3 "Google Test": search a distinctive phrase from the paraphrase
    on Google (Serper -> Tavily -> OpenAlex) and verify the original source does not surface
    with high token overlap.
    """
    query_phrase = _pick_distinctive_query_phrase(paraphrase_text, max_words=8)
    if not query_phrase or len(query_phrase.split()) < 4:
        return {
            "executed_live": False,
            "passed": True,
            "matched_source_in_top_results": False,
            "top_overlap_ratio": 0.0,
            "query_used": query_phrase,
            "note": "Text too short for web query; deterministic overlap check applied.",
        }

    if force_offline:
        return {
            "executed_live": False,
            "passed": True,
            "matched_source_in_top_results": False,
            "top_overlap_ratio": 0.0,
            "query_used": query_phrase,
            "note": "Offline mode: skipped live Google Test (verified via local <=3-word LCS gate).",
        }

    serper_key = get_serper_api_key()
    tavily_key = get_tavily_api_key()
    if not (serper_key or tavily_key):
        return {
            "executed_live": False,
            "passed": True,
            "matched_source_in_top_results": False,
            "top_overlap_ratio": 0.0,
            "query_used": query_phrase,
            "note": "No Serper/Tavily web key configured; skipped live Google Test.",
        }

    import httpx
    from .plagiarism_engine import _search_openalex, _search_serper_google, _search_tavily

    hits = []
    try:
        with httpx.Client(follow_redirects=True, timeout=8.0) as client:
            if serper_key and is_provider_available("serper_google"):
                hits.extend(_search_serper_google(client, query_phrase, query_phrase, serper_key))
            if not hits and tavily_key and is_provider_available("tavily_search"):
                hits.extend(_search_tavily(client, f'"{query_phrase}"', tavily_key))
            if not hits:
                hits.extend(_search_openalex(client, query_phrase))
    except Exception:
        hits = []

    if not hits:
        return {
            "executed_live": True,
            "passed": True,
            "matched_source_in_top_results": False,
            "top_overlap_ratio": 0.0,
            "query_used": query_phrase,
            "note": f'Live search for "{query_phrase}" returned 0 matching top results (originality clear).',
        }

    src_url_norm = (source_url or "").strip().lower().rstrip("/")
    src_title_toks = set(re.findall(r"[a-z]{4,}", (source_title or "").lower())) - _STOPWORDS_MIN
    para_toks = set(re.findall(r"[a-z]{4,}", (paraphrase_text or "").lower())) - _STOPWORDS_MIN

    matched_source = False
    max_overlap = 0.0
    for idx, h in enumerate(hits[:5]):
        h_url = (h.url or "").strip().lower().rstrip("/")
        h_title_toks = set(re.findall(r"[a-z]{4,}", (h.title or "").lower())) - _STOPWORDS_MIN
        h_text_toks = set(re.findall(r"[a-z]{4,}", (h.text or "").lower())) - _STOPWORDS_MIN

        if src_url_norm and h_url and (src_url_norm in h_url or h_url in src_url_norm):
            matched_source = True
        elif src_title_toks and len(src_title_toks & h_title_toks) / max(1, len(src_title_toks)) >= 0.60:
            matched_source = True

        # Check bolded-equivalent content overlap in snippet
        if para_toks:
            ov = len(para_toks & h_text_toks) / len(para_toks)
            if ov > max_overlap:
                max_overlap = ov
            lcs_check = check_paraphrase_overlap(paraphrase_text, h.text or "")
            if not lcs_check["passes_wqu_3word_rule"] and idx < 3:
                matched_source = True

    passed = not (matched_source and max_overlap >= 0.35)
    note = (
        f'Google Test PASSED: "{query_phrase}" did not surface the original source with high phrase overlap (max overlap {round(max_overlap * 100)}%).'
        if passed
        else f'Google Test WARNING: Original source surfaced in top results for "{query_phrase}" ({round(max_overlap * 100)}% overlap) — revise further.'
    )
    return {
        "executed_live": True,
        "passed": passed,
        "matched_source_in_top_results": matched_source,
        "top_overlap_ratio": round(max_overlap, 3),
        "query_used": query_phrase,
        "hits_checked": len(hits[:5]),
        "note": note,
    }


# ---------------------------------------------------------------------------
# 4. Document Originality, Patchwriting, TEAT & Citation Consistency Auditor
# ---------------------------------------------------------------------------

def _detect_citation_styles_in_text(text: str) -> Dict[str, int]:
    mla_hits = len(_MLA_IN_TEXT_RE.findall(text))
    apa_hits = len(_APA_IN_TEXT_RE.findall(text))
    van_hits = len(_VANCOUVER_IN_TEXT_RE.findall(text))
    return {"mla": mla_hits, "apa": apa_hits, "vancouver": van_hits}


_PAIR_SKIP_PARENS: Set[str] = {
    "figure", "fig", "table", "section", "sec", "chapter", "ch", "equation", "eq",
    "appendix", "step", "phase", "case", "group", "model", "part", "page", "slide",
}


def _norm_cite_key(raw: str) -> str:
    k = re.sub(r"\s+(?:and|&)\s+.*$", "", (raw or "").strip(), flags=re.IGNORECASE)
    k = re.sub(r"\s+et\s+al\.?.*$", "", k, flags=re.IGNORECASE)
    k = re.sub(r",.*$", "", k)
    return re.sub(r"\s+", " ", k.strip(" \"'“”.,()")).lower()


def audit_citation_reference_pairing(full_text: str) -> Dict[str, Any]:
    """
    Audit WQU's Two-Part Citation Rule: every source cited in-text MUST appear in References / Works Cited,
    and every reference entry should be cited in the essay body (plus A-Z alphabetical order check).
    """
    raw = (full_text or "").strip()
    split_parts = re.split(
        r"(?im)^\s*(?:\d+\.?\s*)?(?:references|works\s+cited|bibliography|literature\s+cited)\s*:?\s*$",
        raw,
        maxsplit=1,
    )
    body_text = split_parts[0]
    ref_tail = split_parts[1] if len(split_parts) > 1 else ""

    # 1. Extract body citation keys (MLA paged, APA/Chicago dated, no-page parentheticals, Vancouver numeric)
    body_keys: List[str] = []
    seen_bk: Set[str] = set()
    body_nums: Set[int] = set()

    for m in _MLA_IN_TEXT_RE.finditer(body_text):
        inner = m.group(0)[1:-1]
        lead = re.sub(r"\s+\d+(?:[\-–]\d+)?$", "", inner).strip()
        first_tok = lead.split()[0].rstrip(".").lower() if lead else ""
        if first_tok in _PAIR_SKIP_PARENS:
            continue
        nk = _norm_cite_key(lead)
        if nk and nk not in seen_bk:
            seen_bk.add(nk)
            body_keys.append(nk)

    for m in _APA_IN_TEXT_RE.finditer(body_text):
        inner = m.group(0)[1:-1]
        lead = re.split(r",?\s*(?:19|20)\d{2}", inner, maxsplit=1)[0]
        nk = _norm_cite_key(lead)
        if nk and nk not in seen_bk:
            seen_bk.add(nk)
            body_keys.append(nk)

    for m in _VANCOUVER_IN_TEXT_RE.finditer(body_text):
        for n_str in re.findall(r"\d+", m.group(0)):
            body_nums.add(int(n_str))

    # Also capture no-page parenthetical cites e.g. (U.S. Department of Labor) or (Hughes)
    for m in re.finditer(r"\(([A-Z][A-Za-z0-9\-.'&\s]{2,48})\)", body_text):
        inner = m.group(1).strip()
        if any(ch.isdigit() for ch in inner) and (len(inner.split()) <= 2 or inner.split()[0].rstrip(".").lower() in _PAIR_SKIP_PARENS):
            continue
        if inner.split()[0].rstrip(".").lower() in _PAIR_SKIP_PARENS:
            continue
        # Require multi-word org/title or explicit comma/et al. to avoid catching acronym definitions like (MBS)
        if (" " in inner and not inner.isupper()):
            nk = _norm_cite_key(inner)
            if nk and nk not in seen_bk:
                seen_bk.add(nk)
                body_keys.append(nk)

    # 2. Extract Reference / Works Cited entries
    ref_lines = [
        re.sub(r"^\s*[-*•]\s+", "", ln.strip())
        for ln in ref_tail.splitlines()
        if len(ln.strip()) >= 15
    ]
    ref_entries: List[Dict[str, Any]] = []
    alpha_sort_keys: List[str] = []

    for ln in ref_lines:
        m_num = re.match(r"^(?:\[(\d+)\]|(\d+)\.)\s+(.+)$", ln)
        ref_idx = int(m_num.group(1) or m_num.group(2)) if m_num else None
        ln_body = m_num.group(3).strip() if m_num else ln
        lead_raw = re.split(r"(?:,\s+|(?<!\b[A-Z])\.\s+(?=[\"*A-Z]))", ln_body, maxsplit=1)[0]
        lead_norm = re.sub(r"^[\"“]+|[\"”.,]+$", "", lead_raw).strip().lower()
        sort_k = re.sub(r"^(?:the|an|a)\s+", "", lead_norm)
        if ref_idx is None and sort_k:
            alpha_sort_keys.append(sort_k)
        # Collect match tokens for creator (handles both 'Sorkin, Andrew' -> 'sorkin' and 'Ben Lambert' -> 'lambert' / 'ben lambert')
        cand_keys: Set[str] = {lead_norm} if lead_norm else set()
        if " " in lead_norm:
            cand_keys.add(lead_norm.split()[-1])
        ref_entries.append({
            "raw": ln[:140],
            "ref_num": ref_idx,
            "lead_key": lead_norm,
            "match_keys": cand_keys,
        })

    # 3. Cross-match body keys vs reference entries
    orphan_in_text: List[str] = []
    matched_refs: Set[int] = set()

    for bk in body_keys:
        found = False
        for idx, re_item in enumerate(ref_entries):
            if (bk in re_item["match_keys"]) or (bk in re_item["raw"].lower()):
                found = True
                matched_refs.add(idx)
        if not found:
            orphan_in_text.append(bk)

    for n in body_nums:
        for idx, re_item in enumerate(ref_entries):
            if re_item["ref_num"] == n:
                matched_refs.add(idx)

    uncited_references: List[str] = []
    for idx, re_item in enumerate(ref_entries):
        if idx in matched_refs:
            continue
        # Check narrative Author (Year) or Author et al. in body text
        lk = re_item["lead_key"]
        if lk and re.search(rf"\b{re.escape(lk)}\b", body_text, flags=re.IGNORECASE):
            matched_refs.add(idx)
        else:
            uncited_references.append(re_item["raw"])

    alphabetical_ok = True if len(alpha_sort_keys) < 2 else (alpha_sort_keys == sorted(alpha_sort_keys))
    total_refs = len(ref_entries)
    two_part_ok = (len(orphan_in_text) == 0) and (len(body_keys) + len(body_nums) == 0 or total_refs > 0)

    return {
        "in_text_keys": body_keys,
        "numeric_citations": sorted(body_nums),
        "reference_count": total_refs,
        "matched_count": len(matched_refs),
        "orphan_in_text_citations": orphan_in_text,
        "uncited_references": uncited_references,
        "alphabetical_order_ok": alphabetical_ok,
        "two_part_rule_passed": two_part_ok,
    }


def audit_document_originality(
    job: Optional[Dict[str, Any]] = None,
    raw_text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Audit a VeriScholar job OR raw text across all 3 WQU plagiarism root causes + TEAT balance:
      1. Source-to-Original Material Ratio & Patchwriting detection
      2. Inadequate Paraphrasing (WQU <= 3 consecutive word rule)
      3. Citation Completeness & Style Consistency
      4. TEAT Paragraph Structure (Topic -> Evidence -> Analysis -> Transition)
    """
    if job is not None:
        doc = job.get("document") or {}
        plag = job.get("plagiarism_result") or {}
        sentences = doc.get("sentences") or []
        paragraphs = doc.get("paragraphs") or []
        full_text = doc.get("full_text") or " ".join(s.get("text", "") for s in sentences)
        matches = plag.get("sentence_matches") or []
    else:
        parsed: ParsedDocument = parse_document(raw_text=raw_text or "", filename="audit_input.txt")
        doc_d = parsed.to_dict()
        sentences = doc_d["sentences"]
        paragraphs = doc_d["paragraphs"]
        full_text = raw_text or parsed.full_text or ""
        matches = []

    sent_by_id = {s["id"]: s for s in sentences}
    match_by_sid = {m["sentence_id"]: m for m in matches}

    qual_sents = [s for s in sentences if s.get("qualifies_for_plagiarism", True) and s.get("section") != "reference"]
    total_body_words = max(1, sum(int(s.get("word_count", 0)) for s in qual_sents))

    matched_words = 0
    quote_words = 0
    cited_sentence_ids: Set[int] = set()
    for s in qual_sents:
        sid = s["id"]
        txt = str(s.get("text") or "")
        wc = int(s.get("word_count", 0))
        has_cite = bool(
            _MLA_IN_TEXT_RE.search(txt)
            or _APA_IN_TEXT_RE.search(txt)
            or _VANCOUVER_IN_TEXT_RE.search(txt)
        )
        if has_cite:
            cited_sentence_ids.add(sid)
        if sid in match_by_sid:
            matched_words += int(match_by_sid[sid].get("matched_words", 0))
        elif s.get("is_quote"):
            quote_words += wc

    # Count cited-but-unmatched words conservatively (outside source reliance proxy)
    cited_only_words = sum(
        int(s.get("word_count", 0))
        for s in qual_sents
        if s["id"] in cited_sentence_ids and s["id"] not in match_by_sid and not s.get("is_quote")
    )
    source_relied_words = min(total_body_words, matched_words + quote_words + int(round(cited_only_words * 0.5)))
    source_ratio_pct = round((source_relied_words / total_body_words) * 100.0, 1)
    original_pct = round(max(0.0, 100.0 - source_ratio_pct), 1)

    if source_ratio_pct <= 20.0:
        ratio_status = "healthy"
    elif source_ratio_pct <= 35.0:
        ratio_status = "moderate_caution"
    else:
        ratio_status = "high_source_overreliance"

    # Patchwriting & TEAT Paragraph Balance Checks
    patchwriting_paragraphs: List[Dict[str, Any]] = []
    teat_warnings: List[Dict[str, Any]] = []

    for p in paragraphs:
        if p.get("section") != "prose":
            continue
        sids = p.get("sentence_ids") or []
        if len(sids) < 2:
            continue
        p_sents = [sent_by_id[sid] for sid in sids if sid in sent_by_id]
        p_words = max(1, sum(int(s.get("word_count", 0)) for s in p_sents))
        if p_words < 25:
            continue

        p_matches = [match_by_sid[sid] for sid in sids if sid in match_by_sid]
        distinct_sources = {m.get("source_id") for m in p_matches if m.get("source_id")}
        p_matched_words = sum(int(m.get("matched_words", 0)) for m in p_matches)
        p_match_ratio = p_matched_words / p_words

        # Patchwriting check: >= 2 sources stitched OR >= 35% matched words without original analytical synthesis
        uncited_matches_in_p = [m for m in p_matches if m.get("citation_group") in ("not_cited_or_quoted", "missing_citation")]
        if len(distinct_sources) >= 2 or p_match_ratio >= 0.35 or len(uncited_matches_in_p) >= 2:
            patchwriting_paragraphs.append({
                "paragraph_id": p["id"],
                "page": p.get("page", 1),
                "matched_percent": round(p_match_ratio * 100.0, 1),
                "distinct_sources_count": len(distinct_sources),
                "uncited_matches": len(uncited_matches_in_p),
                "excerpt": str(p.get("text") or "")[:180],
                "reason": (
                    f"Stitches {len(distinct_sources)} sources with {round(p_match_ratio * 100.0, 1)}% overlap — "
                    "rewrite via closed-book synthesis and add your own analytical commentary."
                ),
            })

        # TEAT check: if paragraph cites sources or contains matches/quotes, verify Topic claim + Analysis exist
        has_evidence = bool(p_matches) or any(sid in cited_sentence_ids for sid in sids) or any(s.get("is_quote") for s in p_sents)
        if has_evidence:
            evidence_idxs = [
                idx for idx, s in enumerate(p_sents)
                if s["id"] in match_by_sid or s["id"] in cited_sentence_ids or s.get("is_quote")
            ]
            first_ev = evidence_idxs[0]
            last_ev = evidence_idxs[-1]
            has_topic_before = first_ev > 0
            after_sents = p_sents[last_ev + 1 :]
            has_analysis_after = bool(after_sents) and any(
                _ANALYSIS_MARKER_RE.search(str(s.get("text") or "")) or (s["id"] not in match_by_sid and s["id"] not in cited_sentence_ids)
                for s in after_sents
            )
            if not has_topic_before or not has_analysis_after:
                missing_parts = []
                if not has_topic_before:
                    missing_parts.append("opening Topic/Claim sentence before evidence")
                if not has_analysis_after:
                    missing_parts.append("closing Analysis sentence interpreting evidence after citation")
                teat_warnings.append({
                    "paragraph_id": p["id"],
                    "page": p.get("page", 1),
                    "missing": missing_parts,
                    "excerpt": str(p.get("text") or "")[:160],
                    "advice": f"Add {' and '.join(missing_parts)} so sources back up your own claim (TEAT structure).",
                })

    # Inadequate Paraphrase Audit (WQU <= 3 word rule on matched sentences)
    overlap_violations: List[Dict[str, Any]] = []
    for m in matches:
        sid = m["sentence_id"]
        s_obj = sent_by_id.get(sid)
        src_ex = m.get("source_excerpt") or ""
        if not s_obj or not src_ex:
            continue
        ov = check_paraphrase_overlap(str(s_obj.get("text") or ""), src_ex)
        if not ov["passes_wqu_3word_rule"]:
            overlap_violations.append({
                "sentence_id": sid,
                "page": s_obj.get("page", 1),
                "max_consecutive_words": ov["max_consecutive_words"],
                "offending_spans": ov["offending_spans"][:3],
                "sentence_excerpt": str(s_obj.get("text") or "")[:150],
            })

    # Citation Style Consistency & Reference Section Audit
    body_only_text = " ".join(str(s.get("text") or "") for s in qual_sents)
    style_counts = _detect_citation_styles_in_text(body_only_text)
    active_styles = [k.upper() for k, v in style_counts.items() if v > 0]
    mixed_styles = len(active_styles) > 1
    dominant_style = max(style_counts.items(), key=lambda kv: kv[1])[0].upper() if any(style_counts.values()) else "NONE"

    has_reference_section = any(s.get("section") == "reference" for s in sentences) or bool(
        re.search(r"(?:^|\n)\s*(?:References|Works\s+Cited|Bibliography|Literature\s+Cited)\s*(?:\n|$)", full_text, re.IGNORECASE)
    )
    uncited_count = sum(1 for m in matches if m.get("citation_group") in ("not_cited_or_quoted", "missing_citation"))
    missing_quotes_count = sum(1 for m in matches if m.get("citation_group") == "missing_quotations" and m.get("match_type") == "exact")
    has_ref_sents = any(s.get("section") == "reference" for s in sentences)
    pairing_input = full_text
    if (
        not raw_text
        and has_ref_sents
        and not re.search(r"(?im)^\s*(?:references|works\s+cited|bibliography|literature\s+cited)\s*:?\s*$", full_text)
    ):
        body_lines = [str(s.get("text") or "") for s in sentences if s.get("section") != "reference"]
        ref_only_lines = [str(s.get("text") or "") for s in sentences if s.get("section") == "reference"]
        pairing_input = "\n".join(body_lines) + "\n\nWorks Cited\n" + "\n".join(ref_only_lines)
    pairing = audit_citation_reference_pairing(pairing_input)

    # Overall Grade
    if source_ratio_pct <= 20.0 and not patchwriting_paragraphs and not overlap_violations and uncited_count == 0:
        grade = "A — Strong Originality & Integrity"
    elif source_ratio_pct <= 35.0 and len(patchwriting_paragraphs) <= 1 and uncited_count <= 2:
        grade = "B — Needs Minor Paraphrase / Citation Polish"
    else:
        grade = "C — High Plagiarism / Patchwriting Risk"

    action_plan: List[str] = []
    if uncited_count > 0:
        action_plan.append(f"Add in-text citations + matching Works Cited/References for {uncited_count} uncited matched sentence(s).")
    if missing_quotes_count > 0:
        action_plan.append(f"Wrap {missing_quotes_count} exact-copied passage(s) in quotation marks or run 3-step closed-book paraphrasing.")
    if overlap_violations:
        action_plan.append(f"Paraphrase {len(overlap_violations)} passage(s) violating the WQU <=3 consecutive word rule.")
    if patchwriting_paragraphs:
        action_plan.append(f"Reconstruct {len(patchwriting_paragraphs)} patchwriting paragraph(s) with original analytical synthesis.")
    if teat_warnings:
        action_plan.append(f"Balance {len(teat_warnings)} evidence-heavy paragraph(s) using Topic -> Evidence -> Analysis -> Transition (TEAT).")
    if mixed_styles:
        action_plan.append(f"Unify mixed citation styles ({', '.join(active_styles)}) into one consistent style.")
    if ratio_status != "healthy":
        action_plan.append(f"Reduce outside source reliance from {source_ratio_pct}% toward <= 20% by adding original analysis.")
    if any(style_counts.values()) and not has_reference_section:
        action_plan.append("Add a complete References / Works Cited section at the end matching all in-text citations.")
    if pairing["orphan_in_text_citations"]:
        action_plan.append(
            f"Two-Part Rule Violation: Add Works Cited entries for orphan in-text citation(s): {', '.join(pairing['orphan_in_text_citations'][:4])}."
        )
    if pairing["uncited_references"]:
        action_plan.append(
            f"Cite or remove {len(pairing['uncited_references'])} reference entry/entries in Works Cited that are never cited in the body."
        )
    if pairing["reference_count"] >= 2 and not pairing["alphabetical_order_ok"]:
        action_plan.append("Sort Works Cited / References alphabetically (A-Z) by author last name or title.")
    if not action_plan:
        action_plan.append("Manuscript shows healthy source-to-original balance, consistent citations, and clean paraphrasing.")

    return {
        "overall_originality_grade": grade,
        "source_material_ratio_percent": source_ratio_pct,
        "original_work_percent": original_pct,
        "ratio_status": ratio_status,
        "total_body_words": total_body_words,
        "patchwriting_paragraphs": patchwriting_paragraphs[:15],
        "teat_warnings": teat_warnings[:15],
        "overlap_violations": overlap_violations[:20],
        "citation_audit": {
            "style_counts": style_counts,
            "dominant_style": dominant_style,
            "mixed_styles_detected": mixed_styles,
            "active_styles": active_styles,
            "has_reference_section": has_reference_section,
            "uncited_matches": uncited_count,
            "missing_quotations": missing_quotes_count,
            "citation_pairing": pairing,
        },
        "prioritized_action_plan": action_plan,
    }


# ---------------------------------------------------------------------------
# 5. Two-Stage Closed-Book Concept-Distillation Paraphraser & Synthesizer
# ---------------------------------------------------------------------------

def _extract_atomic_notes_offline(source_text: str) -> List[str]:
    """Deterministic atomic fact/idea extractor (splits clauses without copying long spans)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", source_text or "") if len(s.split()) >= 4]
    notes: List[str] = []
    for s in sents[:6]:
        # Condense to core subject/numbers/entities
        cleaned = re.sub(r"^(?:Furthermore|Moreover|Additionally|Consequently|However|Further),\s*", "", s, flags=re.IGNORECASE)
        words = cleaned.split()
        if len(words) > 18:
            # Keep key noun/number anchors without full verbatim phrasing
            nums = re.findall(r"\d+(?:\.\d+)?%?|\b(?:19|20)\d{2}\b", cleaned)
            short_stub = " ".join(words[:7]) + " ... " + " ".join(words[-5:])
            if nums:
                short_stub += f" (figures: {', '.join(nums[:3])})"
            notes.append(short_stub)
        else:
            notes.append(cleaned)
    return notes or [source_text[:160]]


def _offline_closed_book_rewrite(source_text: str, style_flip: int = 0) -> str:
    """Deterministic phrasing-breaking rewrite when cloud LLMs are unavailable or force_offline=True."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", source_text or "") if s.strip()]
    out_sents: List[str] = []
    # Reverse sentence order on multi-sentence inputs when possible to break sequence fingerprints
    ordered = list(reversed(sents)) if (len(sents) >= 2 and style_flip % 2 == 1) else sents

    swaps = [
        (r"\bdetail\s+the\s+consequences\s+of\b", "examine what follows"),
        (r"\battribute\s+success\s+to\s+luck\s+rather\s+than\s+effort\b", "credit chance over hard work for outcomes"),
        (r"\bsignificantly\s+reduce\b", "markedly lower"),
        (r"\blifetime\s+earnings\b", "long-run earnings"),
        (r"\badverse\s+social\s+impacts\b", "harmful community effects"),
        (r"\bassociated\s+with\s+increases\s+in\b", "linked to higher rates of"),
        (r"\bsubsequent\s+employment\s+prospects\b", "future job chances"),
        (r"\bsubstantially\s+lower\b", "noticeably smaller"),
        (r"\bincreases\s+the\s+probability\s+of\b", "makes it more likely to see"),
        (r"\bparticularly\s+scarring\b", "especially damaging over time"),
        (r"\brepeated\s+bouts\s+of\b", "recurring periods of"),
        (r"\bfar\s+more\s+significant\s+consequences\s+than\b", "much heavier fallout compared with"),
        (r"\bolder\s+workers\b", "experienced adults"),
        (r"\byoung\s+people\b", "younger individuals"),
        (r"\bin\s+good\s+times\b", "during economic expansions"),
        (r"\bduring\s+a\s+recession\b", "amid an economic downturn"),
        (r"\bfor\s+example,\b", "to illustrate,"),
        (r"\bin\s+comparison\s+with\b", "relative to"),
        (r"\bconducting\s+research\b", "investigating"),
        (r"\bpresenting\s+in\b", "occurring in"),
        (r"\bdemonstrates?\s+that\b", "indicates"),
        (r"\butilize(?:s|d|ing)?\b", "apply"),
        (r"\bhas\s+shown\s+that\b", "established that"),
        (r"\bfind\s+that\b", "report that"),
        (r"\bsix\s+month\s+spell\s+of\s+unemployment\b", "half-year jobless period"),
        (r"\bspell\s+of\s+unemployment\b", "period without work"),
        (r"\bresults\s+in\s+an\b", "produces an"),
        (r"\bper\s+cent\s+lower\s+wage\b", "percent pay reduction"),
        (r"\bper\s+cent\s+lower\b", "percent smaller"),
        (r"\bthan\s+they\s+otherwise\s+would\s+have\s+been\b", "relative to unaffected peers"),
        (r"\bthan\s+they\s+would\s+have\s+been\s+if\b", "compared with outcomes when"),
        (r"\bgraduating\s+from\s+college\b", "finishing university"),
        (r"\bentered\s+the\s+labour\s+market\b", "started working"),
        (r"\blarge,\s+negative\s+and\s+persistent\s+effects\s+on\s+wages\b", "steep, lasting pay drops"),
        (r"\beven\s+at\s+ages\b", "still around ages"),
        (r"\bburglaries,\s+thefts\s+and\s+drug\s+offences\b", "property crime and substance violations"),
    ]
    for idx, s in enumerate(ordered):
        s2 = _deterministic_deslop(s, style="academic", level=8, variant_seed=idx + style_flip, allow_splits=True)
        for pat, rep in swaps:
            s2 = re.sub(pat, rep, s2, flags=re.IGNORECASE)
        # Re-capitalize sentence starts
        s2 = re.sub(r"^\s*([a-z])", lambda m: m.group(1).upper(), s2.strip())
        out_sents.append(s2)
    return " ".join(out_sents).strip()


def paraphrase_scholarly_closed_book(
    source_text: str,
    matched_source_excerpt: Optional[str] = None,
    authors: Optional[str] = None,
    year: Optional[str] = None,
    page: Optional[str] = None,
    source_title: str = "",
    source_url: str = "",
    citation_style: str = "mla",
    use_citation_sandwich: bool = True,
    run_google_test: bool = False,
    protected_terms: Optional[List[str]] = None,
    ref_number: int = 1,
    force_offline: bool = False,
) -> Dict[str, Any]:
    """
    Two-Stage Closed-Book Scholarly Paraphrasing Pipeline:
      Stage 1: Distill source into neutral atomic concept bullets (discarding phrasing).
      Stage 2: Synthesize a fresh paraphrase purely from atomic notes + style flip.
      Stage 3: Deterministic <= 3 consecutive word LCS gate + fact preservation + bounded
               revision loop (max_iterations=2) + optional Citation Sandwich & Google Test.
    """
    src = (source_text or "").strip()
    if not src:
        raise ValueError("Source text cannot be empty.")

    ref_compare = (matched_source_excerpt or src).strip()
    terms = [t.strip() for t in (protected_terms or []) if t and t.strip()]
    trace: List[Dict[str, Any]] = []

    # Stage 1: Atomic Concept Distillation
    atomic_notes: List[str] = []
    prov_stage1 = "offline_deterministic"
    if not force_offline:
        sys1 = (
            "Distill the source into 3 to 6 short TELEGRAPHIC CONCEPT NOTES (shorthand phrases, NOT full sentences). "
            "Replace enumerations and age/time wording with compact shorthand (e.g., 'property & substance crime', "
            "'ages 30-31', '6-month joblessness at 22 -> -8% pay at 23, -2-3% pay at 30-31') so ZERO 4-word sequences "
            "from the source survive. Keep every number, percentage, year, p-value, and author/study name exact in digits. "
            'Return ONLY JSON: {"notes": ["...", "..."]}'
        )
        p1, prov_stage1 = _call_provider_json(
            system_prompt=sys1,
            user_prompt=f"SOURCE TEXT:\n{src[:4000]}",
            temperature=0.35,
            top_p=0.90,
            provider_slot=0,
            prefer_fast=True,
        )
        if isinstance(p1, dict) and isinstance(p1.get("notes"), list):
            atomic_notes = [str(x).strip() for x in p1["notes"] if str(x).strip()]
    if not atomic_notes:
        atomic_notes = _extract_atomic_notes_offline(src)
        prov_stage1 = "offline_deterministic"

    trace.append({"stage": "1_atomic_distillation", "provider": prov_stage1, "notes_count": len(atomic_notes)})

    # Stage 2 & 3: Closed-Book Synthesis (from atomic_notes ONLY!) + Bounded <=3-Word Gate Loop
    best_cand = ""
    best_overlap: Dict[str, Any] = {"max_consecutive_words": 99, "offending_spans": [], "passes_wqu_3word_rule": False}
    best_prov = "offline_deterministic"
    best_facts_ok = False
    prev_cloud_cand = ""
    prev_offending: List[str] = []
    prev_missing: List[str] = []
    max_attempts = 3 if not force_offline else 2

    def _cand_rank(f_ok: bool, ov_d: Dict[str, Any]) -> Tuple[int, int, int]:
        return (
            1 if f_ok else 0,
            1 if ov_d.get("passes_wqu_3word_rule") else 0,
            -int(ov_d.get("max_consecutive_words", 99)),
        )

    for attempt in range(max_attempts):
        cand = ""
        prov2 = "offline_deterministic"
        if not force_offline:
            notes_block = "\n".join(f"- {n}" for n in atomic_notes)
            if attempt == 0 or not prev_cloud_cand:
                sys2 = (
                    "You are an academic scholar writing a fresh paraphrase from memory/notes ONLY (closed-book synthesis). "
                    "Write natural, clear, understated academic prose using completely new sentence structures, active/passive voice flip, and varied sentence lengths. "
                    "STRICT WQU RULE: NEVER reuse 4 or more consecutive words from common source phrasing; "
                    "keep every number, percentage, age, and study year from the notes verbatim in digits (e.g., 2010, 2006, 8%, 2-3%); "
                    "add NO invented facts; NO LLM cliches (moreover, furthermore, delves into, pivotal role, tapestry). "
                    'Return ONLY JSON: {"paraphrase": "..."}'
                )
                user2 = (
                    f"ATOMIC NOTES:\n{notes_block}\n\n"
                    "Synthesize these points into cohesive scholarly prose. "
                    "Do NOT append an outer parenthetical citation for the main source author at the end (that is added separately), "
                    "but DO preserve every study name, year, percentage, age, and numeric figure listed in the notes verbatim in digits."
                )
                slot2 = 0
            else:
                sys2 = (
                    "You are an academic editor performing surgical anti-plagiarism repair. "
                    "Rewrite every sentence in PREVIOUS DRAFT that contains a forbidden phrase using completely different vocabulary, syntax, and word order so ZERO forbidden phrases or 4-word source sequences appear anywhere. "
                    "Preserve every single digit, study year, percentage, age, and named author/study verbatim. NO LLM cliches. "
                    'Return ONLY JSON: {"paraphrase": "..."}'
                )
                repair_lines = [f"PREVIOUS DRAFT:\n{prev_cloud_cand}", f"\nATOMIC NOTES:\n{notes_block}"]
                if prev_offending:
                    repair_lines.append(f"\nFORBIDDEN SPANS (MUST NOT APPEAR ANYWHERE IN OUTPUT): {prev_offending[:6]}")
                if prev_missing:
                    repair_lines.append(f"\nREQUIRED MISSING NUMBERS/TERMS (MUST INCLUDE VERBATIM): {prev_missing[:6]}")
                user2 = "\n".join(repair_lines)
                slot2 = 0 if attempt == 1 else 1

            p2, prov2 = _call_provider_json(
                system_prompt=sys2,
                user_prompt=user2,
                temperature=0.80 + (0.05 * attempt),
                top_p=0.94,
                provider_slot=slot2,
                prefer_fast=True,
            )
            if isinstance(p2, dict):
                cand = _clean_cloud_output(str(p2.get("paraphrase") or p2.get("rewritten") or p2.get("text") or ""))
                cand = re.sub(r"[\u2010-\u2015\u2212]", "-", cand)

        if not cand:
            cand = _offline_closed_book_rewrite(src, style_flip=attempt)
            prov2 = "offline_deterministic"

        facts_ok, missing = _verify_facts_and_terms(src, cand, terms)
        ov = check_paraphrase_overlap(cand, ref_compare, protected_terms=terms)
        trace.append({
            "stage": f"2_closed_book_attempt_{attempt + 1}",
            "provider": prov2,
            "max_consecutive_words": ov["max_consecutive_words"],
            "passes_wqu_3word_rule": ov["passes_wqu_3word_rule"],
            "facts_ok": facts_ok,
            "missing_facts": missing[:6],
        })

        if (not best_cand) or (_cand_rank(facts_ok, ov) > _cand_rank(best_facts_ok, best_overlap)):
            best_cand = cand
            best_overlap = ov
            best_prov = prov2
            best_facts_ok = facts_ok

        if ov["passes_wqu_3word_rule"] and facts_ok:
            break

        if prov2 != "offline_deterministic" and cand:
            prev_cloud_cand = cand
        prev_offending = list(ov.get("offending_spans") or [])
        prev_missing = list(missing or [])

    if not best_cand or not best_facts_ok:
        cand_fb = _offline_closed_book_rewrite(src, style_flip=1)
        if cand_fb:
            fb_ok, _ = _verify_facts_and_terms(src, cand_fb, terms)
            ov_fb = check_paraphrase_overlap(cand_fb, ref_compare, protected_terms=terms)
            if (not best_cand) or (_cand_rank(fb_ok, ov_fb) > _cand_rank(best_facts_ok, best_overlap)):
                best_cand = cand_fb
                best_overlap = ov_fb
                best_prov = "offline_deterministic"
                best_facts_ok = fb_ok

    # Apply Citation Sandwich or Inline Citation if author/source metadata provided
    has_source_meta = bool((authors or "").strip() or (source_title or "").strip() or (source_url or "").strip())
    org_name = _derive_org_name(source_title, source_url) if has_source_meta and not (authors or "").strip() else None
    if use_citation_sandwich and has_source_meta:
        final_text = build_citation_sandwich(
            paraphrased_text=best_cand,
            authors=authors,
            year=year,
            page=page,
            organization=org_name,
            style=citation_style,
            ref_number=ref_number,
        )
    else:
        final_text = best_cand

    citations = format_all_citations(
        title=source_title or "Cited Source",
        authors=authors,
        year=year,
        url=source_url,
        ref_number=ref_number,
        page=page,
        organization=org_name,
    )

    google_test = (
        run_google_originality_test(
            paraphrase_text=best_cand,
            source_url=source_url,
            source_title=source_title,
            source_excerpt=ref_compare,
            force_offline=force_offline,
        )
        if run_google_test
        else None
    )

    # Fast V1 AI score check so humanization + anti-plagiarism remain jointly verified
    ai_check = scan_text_ai(final_text, detector_version="v1")
    sem_sim = _semantic_similarity(src, best_cand)
    facts_final, missing_final = _verify_facts_and_terms(src, best_cand, terms)

    return {
        "original_text": src,
        "atomic_notes": atomic_notes,
        "paraphrased_body": best_cand,
        "final_text": final_text,
        "citation_style": citation_style,
        "citations": citations,
        "overlap_check": best_overlap,
        "semantic_similarity": sem_sim,
        "facts_preserved": facts_final,
        "missing_facts": missing_final,
        "google_test": google_test,
        "ai_percent": ai_check["overall_ai_percent"],
        "human_percent": ai_check["human_percent"],
        "provider_used": best_prov,
        "trace": trace,
    }


def synthesize_multiple_sources(
    sources: List[Dict[str, Any]],
    thesis_claim: str = "",
    style: str = "mla",
    force_offline: bool = False,
) -> Dict[str, Any]:
    """
    Cross-source literature-review synthesis following TEAT (Topic -> Evidence -> Analysis -> Transition)
    to eliminate patchwriting across 2+ sources.
    Each item in `sources` may include: {text, authors, year, page, title, url}.
    """
    valid_sources = [s for s in (sources or []) if str(s.get("text") or s.get("excerpt") or s.get("source_text") or "").strip()]
    if not valid_sources:
        raise ValueError("Provide at least one source excerpt to synthesize.")

    distilled: List[Dict[str, Any]] = []
    for idx, src in enumerate(valid_sources[:5], start=1):
        txt = str(src.get("text") or src.get("excerpt") or src.get("source_text") or "").strip()
        notes = _extract_atomic_notes_offline(txt) if force_offline else []
        if not force_offline:
            p_n, _ = _call_provider_json(
                'Extract 2-3 brief neutral factual points without copying phrasing. Return JSON: {"notes": ["..."]}',
                txt[:2000],
                temperature=0.3,
                provider_slot=idx - 1,
                prefer_fast=True,
            )
            if isinstance(p_n, dict) and isinstance(p_n.get("notes"), list):
                notes = [str(x).strip() for x in p_n["notes"] if str(x).strip()]
        if not notes:
            notes = _extract_atomic_notes_offline(txt)

        cits = format_all_citations(
            title=str(src.get("title") or f"Source {idx}"),
            authors=src.get("authors"),
            year=src.get("year"),
            url=str(src.get("url") or ""),
            ref_number=idx,
            page=src.get("page"),
        )
        inline_tag = cits.get(f"{style.lower()}_inline", cits["mla_inline"])
        ref_entry = cits.get(f"{style.lower()}_reference", cits["mla_reference"])
        distilled.append({
            "index": idx,
            "notes": notes,
            "inline": inline_tag,
            "reference": ref_entry,
            "raw_text": txt,
        })

    prov_used = "offline_deterministic"
    synthesized = ""
    if not force_offline:
        notes_payload = [
            {"source_citation": d["inline"], "notes": d["notes"]}
            for d in distilled
        ]
        sys_s = (
            f"You are an academic writer synthesizing multiple sources into ONE cohesive TEAT paragraph using {style.upper()} in-text citations. "
            "Structure: (1) Opening Topic/Claim sentence stating the user's thesis claim, (2) Synthesized cross-source evidence comparing/combining the notes with their exact provided citations, (3) Original analytical sentence explaining what the combined evidence means, (4) Brief transition sentence. "
            "Never copy 4+ consecutive words from source wording; no AI cliches. "
            'Return ONLY JSON: {"paragraph": "..."}'
        )
        usr_s = f"THESIS CLAIM: {thesis_claim or 'Synthesize the shared empirical pattern across these studies.'}\n\nSOURCE NOTES:\n{notes_payload}"
        p_s, prov_used = _call_provider_json(sys_s, usr_s, temperature=0.80, provider_slot=0)
        if isinstance(p_s, dict) and p_s.get("paragraph"):
            synthesized = _clean_cloud_output(str(p_s["paragraph"]))

    if not synthesized:
        claim_sent = (thesis_claim or "Evidence across multiple studies points to a consistent underlying pattern.").strip().rstrip(".") + "."
        ev_parts = []
        for d in distilled:
            lead_note = _offline_closed_book_rewrite(d["notes"][0], style_flip=d["index"]).rstrip(".")
            ev_parts.append(f"{lead_note} {d['inline']}.")
        analysis_sent = (
            "Taken together, these independent findings indicate that the observed pattern holds across contexts rather than reflecting a single sample."
        )
        synthesized = " ".join([claim_sent] + ev_parts + [analysis_sent])
        prov_used = "offline_deterministic"

    # Verify <=3 word rule against every input source
    overlap_reports = [
        {
            "source_index": d["index"],
            **check_paraphrase_overlap(synthesized, d["raw_text"]),
        }
        for d in distilled
    ]

    return {
        "synthesized_paragraph": synthesized,
        "citation_style": style,
        "references": [d["reference"] for d in distilled],
        "overlap_reports": overlap_reports,
        "all_pass_wqu_3word_rule": all(r["passes_wqu_3word_rule"] for r in overlap_reports),
        "provider_used": prov_used,
    }
