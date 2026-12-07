"""
WQU Academic Writing Style, Organization, Voice & Mechanics Engine.

Deterministic, zero-LLM, quote-preserving analyzer and auto-polisher grounded in
WorldQuant University's "Guide to Academic Writing at WQU" (Revised January 2023)
and the MLA Handbook (9th edition):
  1. Introductions (Context + Summary/Outline + Significance) & Conclusions (Mirror + Elaborate + Heading).
  2. Organization (Headings Rule of 2, Title Case, Length Balance, Purposeful Metadiscourse / Forecasting).
  3. Voice & Tone (Objective Academic Register, Active vs Actor-Unknown Passive Voice).
  4. Grammar & Mechanics (American Spelling, Serial Comma, Independent Clause Before Colon,
     Semicolon, Quote/In-Text Citation Punctuation, No Exclamation/Ellipsis, Acronym First-Use,
     Single Space After Sentences).
"""
from __future__ import annotations

import re
import statistics
from typing import Any, Dict, List, Optional, Set, Tuple

from .document_parser import parse_document

# ---------------------------------------------------------------------------
# 1. MLA 9th Title Case Helper
# ---------------------------------------------------------------------------

_MINOR_TITLE_WORDS: Set[str] = {
    "a", "an", "the", "and", "but", "for", "nor", "or", "so", "yet",
    "as", "at", "by", "in", "of", "off", "on", "per", "to", "up", "via",
    "with", "from", "into", "over",
}

_UNIVERSAL_ACRONYMS: Set[str] = {
    "US", "USA", "UK", "EU", "UN", "AI", "ML", "MLA", "APA", "PDF", "URL",
    "DOI", "HTML", "JSON", "API", "HTTP", "HTTPS", "CEO", "CFO", "PHD",
    "WQU", "GWP", "IMF", "OECD", "WHO", "SEC", "FED", "II", "III", "IV",
    "VI", "AM", "PM", "VS", "OK", "GDP", "CPI", "ROI", "IT", "PC", "TV",
}


def _has_internal_caps(word: str) -> bool:
    """Detect intentional camelCase / mixed-case proper names (e.g., CryptoKitty, iOS, LaTeX)."""
    alpha = [c for c in word if c.isalpha()]
    if len(alpha) < 2:
        return False
    if word.isupper() and len(alpha) <= 6:
        return True
    return any(c.isupper() for c in alpha[1:]) and any(c.islower() for c in alpha)


def _cap_word_mla(core: str, force_cap: bool) -> str:
    if not core:
        return core
    if _has_internal_caps(core):
        return core
    if "-" in core:
        parts = core.split("-")
        return "-".join(_cap_word_mla(p, idx == 0 or idx == len(parts) - 1 or p.lower() not in _MINOR_TITLE_WORDS) for idx, p in enumerate(parts))
    low = core.lower()
    if not force_cap and low in _MINOR_TITLE_WORDS:
        return low
    return low[0].upper() + low[1:]


def to_mla_title_case(heading: str) -> str:
    """Convert a heading or title string to MLA 9th Title Case."""
    raw = (heading or "").strip()
    if not raw:
        return ""
    tokens = raw.split()
    out: List[str] = []
    after_colon = False
    for idx, tok in enumerate(tokens):
        m = re.match(r"^([^A-Za-z0-9]*)([A-Za-z0-9][A-Za-z0-9'\-–]*)([^A-Za-z0-9]*)$", tok)
        if not m:
            out.append(tok)
            after_colon = tok.endswith((":", "—"))
            continue
        lead, core, trail = m.group(1), m.group(2), m.group(3)
        is_edge = (idx == 0) or (idx == len(tokens) - 1) or after_colon
        fixed_core = _cap_word_mla(core, force_cap=is_edge)
        out.append(f"{lead}{fixed_core}{trail}")
        after_colon = trail.endswith((":", "—"))
    return " ".join(out)


def is_title_case(heading: str) -> bool:
    """Check whether a heading matches MLA 9th Title Case."""
    clean = re.sub(r"^\s*(?:#{1,6}\s+|\d+(?:\.\d+)*\.?\s+)", "", (heading or "").strip())
    if not clean:
        return True
    return clean == to_mla_title_case(clean)


# ---------------------------------------------------------------------------
# Shared Masks (Quotes & Reference Section Tail)
# ---------------------------------------------------------------------------

_REF_TAIL_SPLIT_RE = re.compile(
    r"(?im)^\s*(?:\d+\.?\s*)?(?:references|works\s+cited|bibliography|literature\s+cited)\s*:?\s*$"
)
_QUOTE_SPAN_RE = re.compile(r'(?:"[^"\n]{2,500}"|“[^”\n]{2,500}”)')


def _split_body_and_refs(text: str) -> Tuple[str, str]:
    parts = _REF_TAIL_SPLIT_RE.split(text or "", maxsplit=1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return (text or ""), ""


def _mask_quotes(text: str) -> Tuple[str, Dict[str, str]]:
    """Replace direct quotations with stable placeholders so checks/polishers never mutate quoted sources."""
    quotes: Dict[str, str] = {}

    def _rep(m: re.Match[str]) -> str:
        key = f"__QMASK_{len(quotes)}__"
        quotes[key] = m.group(0)
        return key

    masked = _QUOTE_SPAN_RE.sub(_rep, text or "")
    return masked, quotes


def _unmask_quotes(text: str, quotes: Dict[str, str]) -> str:
    out = text
    for k, v in quotes.items():
        out = out.replace(k, v)
    return out


# ---------------------------------------------------------------------------
# 2. Passive Voice Detector (Actor-Unknown vs By-Agent)
# ---------------------------------------------------------------------------

_ADJECTIVAL_PARTICIPLES: Set[str] = {
    "interested", "concerned", "related", "based", "located", "limited", "united",
    "advanced", "balanced", "expected", "required", "needed", "associated",
    "supposed", "used", "known", "compared", "involved", "committed", "focused",
    "prepared", "finished", "organized", "structured", "balanced", "crowded",
    "specialized", "standardized", "diversified", "correlated", "aligned",
}

_IRREGULAR_PARTICIPLES: Tuple[str, ...] = (
    "shown", "found", "seen", "made", "done", "taken", "given", "built", "driven",
    "written", "held", "known", "sold", "bought", "paid", "sent", "kept", "led",
    "drawn", "broken", "chosen", "spoken", "told", "heard", "lost", "brought",
    "thought", "taught", "caught", "begun", "run", "set", "put", "cut", "let",
    "read", "spread", "struck", "spent", "understood", "proven", "proved",
    "forbidden", "forgotten", "hidden", "fallen", "risen", "grown", "thrown",
    "worn", "torn", "borne", "sworn", "overcome", "undergone",
)

_BE_VERB_RE = r"\b(?:am|is|are|was|were|be|been|being)\b"
_ADV_OPT_RE = r"(?:\s+(?:[a-z]+ly|not|never|also|often|always|rarely|still|frequently|generally|commonly|widely|drastically|significantly|largely|partially|primarily))*"
_PARTICIPLE_RE = rf"((?:[a-z]{{3,}}ed|{'|'.join(_IRREGULAR_PARTICIPLES)}))"
_PASSIVE_PHRASE_RE = re.compile(
    rf"({_BE_VERB_RE}{_ADV_OPT_RE}\s+{_PARTICIPLE_RE}\b(?:\s+by\b)?)",
    re.IGNORECASE,
)


def detect_passive_voice(text: str) -> Dict[str, Any]:
    """
    Detect passive voice in body prose (skipping headings, references, and direct quotations),
    distinguishing priority 'actor_unknown' cases (no 'by ...' agent) from 'attributed_by_agent'.
    """
    body, _ = _split_body_and_refs(text)
    masked_body, _ = _mask_quotes(body)
    parsed = parse_document(raw_text=masked_body, filename="voice_check.txt")

    prose_sents = [
        s for s in parsed.sentences
        if s.section not in ("cover", "heading", "reference") and s.word_count >= 4
    ]
    instances: List[Dict[str, Any]] = []
    passive_sent_ids: Set[int] = set()
    actor_unknown_cnt = 0

    for s in prose_sents:
        stxt = s.text.strip()
        if re.match(r"^\s*#{1,6}\s+", stxt):
            continue
        for m in _PASSIVE_PHRASE_RE.finditer(stxt):
            phrase = m.group(1).strip()
            participle = m.group(2).lower()
            if participle in _ADJECTIVAL_PARTICIPLES:
                # Permit when explicitly followed by "by <agent>" (e.g., "was used by researchers")
                tail_check = stxt[m.end() : m.end() + 25].lower()
                if not (phrase.lower().endswith(" by") or re.match(r"^\s*by\b", tail_check)):
                    continue

            tail = stxt[m.end() : m.end() + 55]
            has_by_agent = bool(phrase.lower().endswith(" by") or re.match(r"^\s*(?:by)\b", tail, flags=re.IGNORECASE))
            ptype = "attributed_by_agent" if has_by_agent else "actor_unknown"
            if ptype == "actor_unknown":
                actor_unknown_cnt += 1
            passive_sent_ids.add(s.id)
            if len(instances) < 12:
                tip = (
                    "Identify who performs the action and rewrite as Subject -> Action -> Recipient (e.g., 'Inflation impacted prices')."
                    if ptype == "actor_unknown"
                    else "Move the 'by ...' actor to the front as sentence subject for direct active voice unless the recipient is more important."
                )
                instances.append({
                    "sentence_id": s.id,
                    "matched_phrase": phrase,
                    "type": ptype,
                    "sentence_preview": stxt[:160] + ("..." if len(stxt) > 160 else ""),
                    "suggestion": tip,
                })
            break  # count at most once per sentence for ratio clarity

    total_sents = len(prose_sents)
    passive_cnt = len(passive_sent_ids)
    ratio = round((passive_cnt / max(1, total_sents)) * 100.0, 1) if total_sents else 0.0
    if ratio <= 15.0:
        status = "PASS"
    elif ratio <= 30.0:
        status = "WARN"
    else:
        status = "FAIL"

    return {
        "passive_sentence_count": passive_cnt,
        "total_prose_sentences": total_sents,
        "passive_ratio_percent": ratio,
        "actor_unknown_count": actor_unknown_cnt,
        "status": status,
        "instances": instances,
    }


# ---------------------------------------------------------------------------
# 3. Organization, Introductions, Conclusions, Headings & Metadiscourse
# ---------------------------------------------------------------------------

_INTRO_OUTLINE_CUES = (
    "first,", "first ", "then,", "then ", "finally", "second,", "next,",
    "will explain", "will examine", "will discuss", "will analyze", "will explore",
    "will compare", "this paper", "this assignment", "this report", "this study",
    "this essay", "overview", "the remainder", "structured as follows",
)
_SIGNIFICANCE_CUES = (
    "important", "importance", "significance", "significant", "implication", "implications",
    "illuminate", "help ", "helps ", "stabilize", "critical", "impact", "matters",
    "insight", "insights", "takeaway", "role in", "integral role", "matter ", "useful",
    "policy", "decision", "why this", "future",
)
_CONCLUSION_MIRROR_CUES = (
    "in conclusion", "to conclude", "in summary", "this assignment", "this paper",
    "this report", "we first", "i first", "provided", "discussed", "examined",
    "explored", "demonstrated", "showed", "found that", "afterwards", "finally",
    "overall", "takeaway", "implications",
)
_METADISCOURSE_RE = re.compile(
    r"\b(?:first(?:ly)?|second(?:ly)?|third(?:ly)?|finally|moreover|furthermore|additionally|"
    r"however|nevertheless|therefore|consequently|accordingly|meanwhile|subsequently|"
    r"afterwards|next|in\s+conclusion|to\s+conclude|to\s+summarize|in\s+this\s+(?:paper|assignment|report|section)|"
    r"we\s+will|i\s+will|on\s+the\s+other\s+hand|for\s+instance|for\s+example)\b",
    re.IGNORECASE,
)


def _extract_headings_and_paragraphs(body_text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    lines = (body_text or "").splitlines()
    headings: List[Dict[str, Any]] = []
    para_blocks: List[str] = []
    cur_buf: List[str] = []

    def _flush() -> None:
        nonlocal cur_buf
        if cur_buf:
            para_blocks.append(" ".join(cur_buf).strip())
            cur_buf = []

    for ln in lines:
        s = ln.strip()
        if not s:
            _flush()
            continue
        m_md = re.match(r"^(#{1,6})\s+(.+)$", s)
        if m_md:
            _flush()
            lvl = len(m_md.group(1))
            htxt = m_md.group(2).strip()
            headings.append({"level": lvl, "text": htxt, "is_title_case": is_title_case(htxt), "suggested_title_case": to_mla_title_case(htxt)})
            continue
        # Detect non-markdown standalone short heading lines (no ending period, >= 1 and <= 9 words, capitalized start)
        if (
            len(s.split()) <= 9
            and not s.endswith((".", "!", "?", ";", ","))
            and s[0].isupper()
            and not re.match(r"^(?:http|https)://", s, re.IGNORECASE)
            and (
                re.match(r"^(?:\d+(?:\.\d+)*\.?\s+|[A-Z]\.\s+)", s)
                or re.match(r"^(?:conclusion|credit\s+risk|capacity|capital|character|collateral|conditions|introduction|methodology|results|discussion|background|overview)\b", s, re.IGNORECASE)
                or (len(cur_buf) == 0 and all(w[0].isupper() or w.lower() in _MINOR_TITLE_WORDS for w in re.findall(r"[A-Za-z]+", s)))
            )
        ):
            _flush()
            lvl = 2 if re.match(r"^\d+\.\d+", s) else 1
            clean_h = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", s)
            headings.append({"level": lvl, "text": clean_h, "is_title_case": is_title_case(clean_h), "suggested_title_case": to_mla_title_case(clean_h)})
            continue
        cur_buf.append(s)

    _flush()
    return headings, para_blocks


def audit_organization_and_structure(text: str) -> Dict[str, Any]:
    """Audit WQU organization rules: 3-part Intro, Conclusion mirroring & heading, Headings Rule of 2, length balance, Metadiscourse."""
    body, _ = _split_body_and_refs(text)
    headings, paras = _extract_headings_and_paragraphs(body)

    # 1. Introduction 3-part check
    intro_text = paras[0] if paras else ""
    intro_l = intro_text.lower()
    has_context = len(intro_text.split()) >= 15 and not bool(re.match(r"^\s*(?:first|second|finally|in conclusion)\b", intro_l))
    has_outline = any(c in intro_l for c in _INTRO_OUTLINE_CUES)
    has_significance = any(c in intro_l for c in _SIGNIFICANCE_CUES)
    intro_missing = [
        name for ok, name in (
            (has_context, "background context"),
            (has_outline, "summary/outline of assignment order"),
            (has_significance, "significance / why the reader should care"),
        )
        if not ok
    ]

    # 2. Conclusion mirroring & heading check
    has_conclusion_heading = any(re.match(r"^conclusion\b", h["text"].strip(), re.IGNORECASE) for h in headings)
    unnecessary_intro_heading = any(re.match(r"^introduction\b", h["text"].strip(), re.IGNORECASE) for h in headings)
    conc_text = paras[-1] if len(paras) >= 2 else (paras[0] if paras else "")
    conc_l = conc_text.lower()
    conc_mirrors = any(c in conc_l for c in _CONCLUSION_MIRROR_CUES)
    conc_elaborated = len(conc_text.split()) >= 35
    conc_significance = any(c in conc_l for c in _SIGNIFICANCE_CUES)

    # 3. Headings hierarchy: Rule of 2 + Title Case
    level_counts: Dict[int, int] = {}
    for h in headings:
        level_counts[h["level"]] = level_counts.get(h["level"], 0) + 1
    rule_of_2_violations = [
        {"level": lvl, "count": cnt, "message": f"Heading level {lvl} appears only once (WQU Rule of 2: include >=2 headings at any level used)."}
        for lvl, cnt in sorted(level_counts.items())
        if cnt == 1
    ]
    non_title_case_headings = [h for h in headings if not h["is_title_case"]]

    # 4. Paragraph length balance
    p_lens = [len(p.split()) for p in paras]
    length_outliers: List[Dict[str, Any]] = []
    if len(p_lens) >= 3:
        med = max(15.0, float(statistics.median(p_lens)))
        for idx, wc in enumerate(p_lens, start=1):
            if wc > med * 2.8 and (wc - med) >= 50:
                length_outliers.append({"paragraph": idx, "words": wc, "issue": f"Disproportionately long paragraph ({wc}w vs median {int(med)}w) — consider splitting."})
            elif wc < med * 0.25 and (med - wc) >= 40 and wc < 18:
                length_outliers.append({"paragraph": idx, "words": wc, "issue": f"Abruptly short paragraph ({wc}w vs median {int(med)}w) — expand or merge."})

    # 5. Metadiscourse / signposting density
    parsed = parse_document(raw_text=body, filename="org_check.txt")
    body_sents = [s.text for s in parsed.sentences if s.section not in ("cover", "heading", "reference") and s.word_count >= 4]
    meta_hits = sum(len(_METADISCOURSE_RE.findall(st)) for st in body_sents)
    total_s = max(1, len(body_sents))
    meta_ratio = round((meta_hits / total_s) * 100.0, 1)
    if len(body_sents) < 4:
        meta_status = "balanced"
    elif meta_ratio > 40.0:
        meta_status = "overused"
    elif meta_ratio < 4.0 and len(body_sents) >= 6:
        meta_status = "underused"
    else:
        meta_status = "balanced"

    return {
        "paragraph_count": len(paras),
        "headings": headings,
        "heading_level_counts": level_counts,
        "rule_of_2_violations": rule_of_2_violations,
        "non_title_case_headings": non_title_case_headings,
        "introduction": {
            "has_context": has_context,
            "has_outline_forecast": has_outline,
            "has_significance": has_significance,
            "missing": intro_missing,
            "passes": len(intro_missing) == 0,
        },
        "conclusion": {
            "has_conclusion_heading": has_conclusion_heading,
            "unnecessary_intro_heading": unnecessary_intro_heading,
            "mirrors_introduction": conc_mirrors,
            "reinforces_significance": conc_significance,
            "sufficient_elaboration": conc_elaborated,
            "passes": (len(paras) == 1 or (conc_mirrors and conc_significance)),
        },
        "length_outliers": length_outliers,
        "metadiscourse": {
            "marker_hits": meta_hits,
            "total_sentences": len(body_sents),
            "density_percent": meta_ratio,
            "status": meta_status,
        },
    }


# ---------------------------------------------------------------------------
# 4. Grammar, Punctuation, American Spelling & Mechanics Auditor
# ---------------------------------------------------------------------------

_UK_TO_US_MAP: Dict[str, str] = {
    "labour": "labor",
    "labours": "labors",
    "summarise": "summarize",
    "summarises": "summarizes",
    "summarised": "summarized",
    "summarising": "summarizing",
    "analyse": "analyze",
    "analyses": "analyzes",
    "analysed": "analyzed",
    "analysing": "analyzing",
    "colour": "color",
    "colours": "colors",
    "behaviour": "behavior",
    "behaviours": "behaviors",
    "behavioural": "behavioral",
    "centre": "center",
    "centres": "centers",
    "favour": "favor",
    "favours": "favors",
    "favorable": "favorable",
    "favourable": "favorable",
    "organise": "organize",
    "organises": "organizes",
    "organised": "organized",
    "organising": "organizing",
    "organisation": "organization",
    "organisational": "organizational",
    "optimise": "optimize",
    "optimised": "optimized",
    "optimising": "optimizing",
    "recognise": "recognize",
    "recognises": "recognizes",
    "recognised": "recognized",
    "characterise": "characterize",
    "characterised": "characterized",
    "emphasise": "emphasize",
    "emphasised": "emphasized",
    "minimise": "minimize",
    "minimised": "minimized",
    "maximise": "maximize",
    "maximised": "maximized",
    "utilise": "utilize",
    "utilised": "utilized",
    "utilising": "utilizing",
    "standardise": "standardize",
    "standardised": "standardized",
    "globalisation": "globalization",
    "securitisation": "securitization",
    "collateralisation": "collateralization",
    "prioritise": "prioritize",
    "modelling": "modeling",
    "modelled": "modeled",
    "cancelled": "canceled",
    "programme": "program",
    "defence": "defense",
    "offence": "offense",
    "offences": "offenses",
    "catalogue": "catalog",
    "dialogue": "dialog",
    "judgement": "judgment",
    "fulfil": "fulfill",
    "skilful": "skillful",
    "enrol": "enroll",
}

_CONTRACTION_EXPAND_MAP: Dict[str, str] = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "cannot",
    "won't": "will not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "hasn't": "has not",
    "haven't": "have not",
    "hadn't": "had not",
    "shouldn't": "should not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "they're": "they are",
    "we're": "we are",
    "you're": "you are",
    "we'll": "we will",
    "i'll": "I will",
    "i've": "I have",
    "we've": "we have",
}

_INFORMAL_SLANG_RE = re.compile(
    r"\b(?:a\s+lot\s+of|kind\s+of|sort\s+of|pretty\s+much|super\s+\w+|stuff|gonna|wanna|awesome|basically)\b",
    re.IGNORECASE,
)
_SERIAL_COMMA_RE = re.compile(r"\b([a-z]{3,}),\s+([a-z]{3,})\s+(and|or)\s+([a-z]{3,})\b")
_BAD_COLON_RE = re.compile(
    r"\b(?:covers|cover|includes|include|are|is|was|were|consists\s+of|consist\s+of|such\s+as|including)\s*:",
    re.IGNORECASE,
)
_CITE_QUOTE_PERIOD_RE = re.compile(r'(?:\."|”\.)\s*(\([A-Z][A-Za-z\-.\'&\s]{1,40}\s+\d+(?:[\-–]\d+)?\))')
_DOUBLE_SPACE_RE = re.compile(r"[.!?] {2,}[A-Za-z0-9\"“]")
_ACRONYM_DEF_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-\s]{3,45}\(\s*([A-Z]{2,6})\s*\)")


def _preserve_word_case(source_word: str, target_word: str) -> str:
    if source_word.isupper():
        return target_word.upper()
    if source_word and source_word[0].isupper():
        return target_word[0].upper() + target_word[1:]
    return target_word


def audit_grammar_and_mechanics(text: str) -> Dict[str, Any]:
    """Audit WQU Grammar & Mechanics rules while preserving direct quotations & Works Cited."""
    body, _ = _split_body_and_refs(text)
    masked_body, _ = _mask_quotes(body)

    # 1. American spelling checks (UK variants + 'per cent')
    uk_hits: List[Dict[str, str]] = []
    seen_uk: Set[str] = set()
    for uk, us in _UK_TO_US_MAP.items():
        if re.search(rf"\b{uk}\b", masked_body, flags=re.IGNORECASE) and uk not in seen_uk:
            seen_uk.add(uk)
            uk_hits.append({"found": uk, "suggested": us})
    if re.search(r"\bper\s+cent\b", masked_body, flags=re.IGNORECASE):
        uk_hits.append({"found": "per cent", "suggested": "percent"})

    # 2. Serial (Oxford) comma omissions in simple lowercase lists
    serial_comma_misses = [
        f"{m.group(1)}, {m.group(2)} {m.group(3)} {m.group(4)}"
        for m in _SERIAL_COMMA_RE.finditer(masked_body)
        if m.group(1) not in ("however", "therefore", "moreover", "first", "second", "third")
    ][:8]

    # 3. Colons not preceded by an independent clause
    bad_colons = [m.group(0) for m in _BAD_COLON_RE.finditer(masked_body)][:6]

    # 4. Quote + In-Text Citation period placement (." (Hughes 54) -> " (Hughes 54).)
    # Run on unmasked body so we inspect actual quotes right before citations
    bad_quote_cites = [f'...{m.group(0)}' for m in _CITE_QUOTE_PERIOD_RE.finditer(body)][:6]

    # 5. Exclamation points & ellipses
    excl_count = len(re.findall(r"!", masked_body))
    ellipsis_count = len(re.findall(r"\.\.\.|…", masked_body))

    # 6. Informal tone & contractions
    contractions_found: List[str] = []
    for c_word in _CONTRACTION_EXPAND_MAP:
        if re.search(rf"\b{re.escape(c_word)}\b", masked_body, flags=re.IGNORECASE):
            contractions_found.append(c_word)
    slang_found = list(dict.fromkeys(m.group(0) for m in _INFORMAL_SLANG_RE.finditer(masked_body)))[:6]

    # 7. Double spaces after end-of-sentence punctuation
    double_spaces_count = len(_DOUBLE_SPACE_RE.findall(body))

    # 8. Acronym first-use check (must write full term before (ACRONYM))
    defined_order: Dict[str, int] = {}
    for m in _ACRONYM_DEF_RE.finditer(masked_body):
        ac = m.group(1)
        if ac not in defined_order:
            defined_order[ac] = m.start()

    undefined_acronyms: List[str] = []
    seen_undef: Set[str] = set()
    # Skip markdown headings when scanning body acronyms
    prose_no_headings = re.sub(r"(?m)^\s*#{1,6}\s+.*$", "", masked_body)
    for m in re.finditer(r"\b([A-Z]{2,6})\b", prose_no_headings):
        ac = m.group(1)
        if ac in _UNIVERSAL_ACRONYMS or ac in seen_undef:
            continue
        def_pos = defined_order.get(ac)
        if def_pos is None or m.start() < def_pos - 2:
            # Exclude if THIS match itself is inside the defining parentheses `(ACRONYM)`
            window = prose_no_headings[max(0, m.start() - 1) : m.end() + 1]
            if window == f"({ac})" and def_pos is not None:
                continue
            seen_undef.add(ac)
            undefined_acronyms.append(ac)

    total_issues = (
        len(uk_hits)
        + len(serial_comma_misses)
        + len(bad_colons)
        + len(bad_quote_cites)
        + (1 if excl_count else 0)
        + (1 if ellipsis_count else 0)
        + len(contractions_found)
        + len(slang_found)
        + (1 if double_spaces_count else 0)
        + len(undefined_acronyms)
    )

    return {
        "total_issues": total_issues,
        "american_spelling_issues": uk_hits,
        "serial_comma_misses": serial_comma_misses,
        "colon_incomplete_clause": bad_colons,
        "quote_citation_punctuation_issues": bad_quote_cites,
        "exclamation_points_count": excl_count,
        "ellipses_count": ellipsis_count,
        "contractions": contractions_found,
        "informal_phrases": slang_found,
        "double_spaces_count": double_spaces_count,
        "undefined_acronyms": undefined_acronyms[:8],
    }


# ---------------------------------------------------------------------------
# 5. Unified 9-Point WQU Academic Writing Audit
# ---------------------------------------------------------------------------

def audit_academic_writing(
    job: Optional[Dict[str, Any]] = None,
    raw_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the complete 9-point WQU Guide to Academic Writing audit on a job or raw text."""
    if job is not None:
        doc = job.get("document") or {}
        sents = doc.get("sentences") or []
        paras_list = doc.get("paragraphs") or []
        text = doc.get("full_text") or "\n\n".join(str(p.get("text") or "") for p in paras_list if p.get("text")) or " ".join(str(s.get("text") or "") for s in sents)
    else:
        text = (raw_text or "").strip()

    if not text:
        raise ValueError("Text cannot be empty.")

    org = audit_organization_and_structure(text)
    voice = detect_passive_voice(text)
    mech = audit_grammar_and_mechanics(text)

    # Build 9-item WQU Quick Revision Checklist
    # 1. Intro
    intro = org["introduction"]
    c1_status = "PASS" if intro["passes"] else ("WARN" if len(intro["missing"]) == 1 else "FAIL")
    c1_sum = "Introduction includes context, outline/forecast, and significance." if intro["passes"] else f"Missing: {', '.join(intro['missing'])}."

    # 2. Conclusion
    conc = org["conclusion"]
    if org["paragraph_count"] <= 1:
        c2_status = "WARN"
        c2_sum = "Single-paragraph input — no separate conclusion section to audit."
    else:
        c2_status = "PASS" if conc["passes"] else ("WARN" if conc["mirrors_introduction"] or conc["reinforces_significance"] else "FAIL")
        c2_sum = "Conclusion mirrors outline and reinforces significance." if conc["passes"] else "Strengthen past-tense summary mirroring, key takeaways, and larger implications."

    # 3. Headings balanced + Conclusion heading + Rule of 2
    h_issues: List[str] = []
    if org["paragraph_count"] >= 3 and org["headings"] and not conc["has_conclusion_heading"]:
        h_issues.append("missing 'Conclusion' heading")
    if conc["unnecessary_intro_heading"]:
        h_issues.append("unnecessary 'Introduction' heading")
    if org["rule_of_2_violations"]:
        h_issues.append(f"{len(org['rule_of_2_violations'])} Rule-of-2 single heading(s)")
    if org["length_outliers"]:
        h_issues.append(f"{len(org['length_outliers'])} paragraph length outlier(s)")
    c3_status = "PASS" if not h_issues else ("WARN" if len(h_issues) == 1 else "FAIL")
    c3_sum = "Headings and section lengths are well balanced." if not h_issues else f"Structure alerts: {'; '.join(h_issues)}."

    # 4. Metadiscourse
    md = org["metadiscourse"]
    c4_status = "PASS" if md["status"] == "balanced" else "WARN"
    c4_sum = f"Metadiscourse density is {md['density_percent']}% ({md['status']})."

    # 5. Active voice
    c5_status = voice["status"]
    c5_sum = f"Passive voice in {voice['passive_sentence_count']}/{voice['total_prose_sentences']} sentences ({voice['passive_ratio_percent']}%, {voice['actor_unknown_count']} actor-unknown)."

    # 6. Punctuation (serial comma, colon, quote/cite, ! / ...)
    punc_cnt = len(mech["serial_comma_misses"]) + len(mech["colon_incomplete_clause"]) + len(mech["quote_citation_punctuation_issues"]) + mech["exclamation_points_count"] + mech["ellipses_count"]
    c6_status = "PASS" if punc_cnt == 0 else ("WARN" if punc_cnt <= 2 else "FAIL")
    c6_sum = "Punctuation follows serial comma, colon, quote-citation, and academic tone rules." if punc_cnt == 0 else f"Found {punc_cnt} punctuation issue(s) (serial comma / colon / citation period / ! / ...)."

    # 7. Title Case headings + American Spelling + Academic Register
    style_cnt = len(org["non_title_case_headings"]) + len(mech["american_spelling_issues"]) + len(mech["contractions"]) + len(mech["informal_phrases"])
    c7_status = "PASS" if style_cnt == 0 else ("WARN" if style_cnt <= 2 else "FAIL")
    c7_sum = "Title case headings, American spelling, and formal tone verified." if style_cnt == 0 else f"Found {len(org['non_title_case_headings'])} heading case, {len(mech['american_spelling_issues'])} UK spelling, {len(mech['contractions']) + len(mech['informal_phrases'])} informal/contraction issue(s)."

    # 8. Acronym first-use
    ac_cnt = len(mech["undefined_acronyms"])
    c8_status = "PASS" if ac_cnt == 0 else "WARN"
    c8_sum = "All domain acronyms defined at first use." if ac_cnt == 0 else f"Acronym(s) used before full definition: {', '.join(mech['undefined_acronyms'])}."

    # 9. Single space after sentences
    ds_cnt = mech["double_spaces_count"]
    c9_status = "PASS" if ds_cnt == 0 else "FAIL"
    c9_sum = "Single space used after sentences." if ds_cnt == 0 else f"Found {ds_cnt} double-space sentence boundary/boundaries."

    checklist = [
        {"id": "intro_3part", "title": "1. Introduction (Context + Outline + Significance)", "status": c1_status, "summary": c1_sum},
        {"id": "conclusion_mirror", "title": "2. Conclusion Mirrors Intro & Reinforces Takeaways", "status": c2_status, "summary": c2_sum},
        {"id": "headings_balance", "title": "3. Headings Rule of 2, Conclusion Heading & Balance", "status": c3_status, "summary": c3_sum},
        {"id": "metadiscourse", "title": "4. Metadiscourse / Signposting Purposeful & Not Overused", "status": c4_status, "summary": c4_sum},
        {"id": "active_voice", "title": "5. Active Voice Preferred (Revise Actor-Unknown Passive)", "status": c5_status, "summary": c5_sum},
        {"id": "punctuation", "title": "6. Serial Comma, Colon, Quote-Citation & No ! / ...", "status": c6_status, "summary": c6_sum},
        {"id": "title_case_us_tone", "title": "7. Title Case Headings, American Spelling & Formal Tone", "status": c7_status, "summary": c7_sum},
        {"id": "acronyms_first_use", "title": "8. Acronyms Spelled Out on First Use", "status": c8_status, "summary": c8_sum},
        {"id": "single_space", "title": "9. Single Space After Sentences", "status": c9_status, "summary": c9_sum},
    ]

    weights = {"PASS": 1.0, "WARN": 0.55, "FAIL": 0.0}
    writing_score = round((sum(weights[c["status"]] for c in checklist) / len(checklist)) * 100.0, 1)
    fail_cnt = sum(1 for c in checklist if c["status"] == "FAIL")

    if writing_score >= 85.0 and fail_cnt == 0:
        grade_band = "GRADUATE_READY"
    elif writing_score >= 60.0 and fail_cnt <= 2:
        grade_band = "NEEDS_POLISH"
    else:
        grade_band = "MAJOR_REVISION"

    remediation_actions = [f"[{c['status']}] {c['title']}: {c['summary']}" for c in checklist if c["status"] != "PASS"]

    return {
        "writing_score": writing_score,
        "grade_band": grade_band,
        "fail_count": fail_cnt,
        "checklist": checklist,
        "organization": org,
        "voice": voice,
        "mechanics": mech,
        "remediation_actions": remediation_actions,
    }


# ---------------------------------------------------------------------------
# 6. Quote-Preserving Deterministic Academic Auto-Polisher
# ---------------------------------------------------------------------------

def polish_academic_writing(
    text: str,
    fix_spelling: bool = True,
    fix_spacing: bool = True,
    fix_headings: bool = True,
    fix_punctuation: bool = True,
    expand_contractions: bool = True,
) -> Dict[str, Any]:
    """
    Deterministically polish safe WQU mechanics (American spelling, single sentence spacing,
    MLA Title Case on headings, citation-quote period placement, exclamation/ellipsis cleanup,
    and formal contraction expansion) while preserving direct quotes and Works Cited untouched.
    """
    orig = (text or "").strip()
    if not orig:
        raise ValueError("Text cannot be empty.")

    before_audit = audit_academic_writing(raw_text=orig)
    body, tail_refs = _split_body_and_refs(orig)
    ref_header_match = re.search(
        r"(?im)^(\s*(?:\d+\.?\s*)?(?:references|works\s+cited|bibliography|literature\s+cited)\s*:?\s*)$",
        orig,
    )
    ref_header = ref_header_match.group(1) if ref_header_match else ""

    changes: List[str] = []

    # Fix misplaced periods inside quotes BEFORE parenthetical citation (on unmasked body):
    # ..." (Hughes 54) -> " (Hughes 54).
    if fix_punctuation:
        def _fix_cite_p(m: re.Match[str]) -> str:
            qmark = '"' if m.group(0).startswith('."') else "”"
            changes.append(f"Moved period after in-text citation: {m.group(1)}")
            return f"{qmark} {m.group(1)}."

        body = re.sub(
            r'(?:\."|”\.)\s*(\([A-Z][A-Za-z\-.\'&\s]{1,40}\s+\d+(?:[\-–]\d+)?\))(?!\.)',
            _fix_cite_p,
            body,
        )

    masked_body, quotes = _mask_quotes(body)

    if fix_headings:
        fixed_lines: List[str] = []
        for ln in masked_body.splitlines():
            m_h = re.match(r"^(\s*#{1,6}\s+)(.+)$", ln)
            if m_h:
                tc = to_mla_title_case(m_h.group(2))
                if tc != m_h.group(2).strip():
                    changes.append(f"Title-cased heading: '{m_h.group(2).strip()}' -> '{tc}'")
                fixed_lines.append(f"{m_h.group(1)}{tc}")
            else:
                fixed_lines.append(ln)
        masked_body = "\n".join(fixed_lines)

    if fix_spelling:
        for uk, us in _UK_TO_US_MAP.items():
            pat = re.compile(rf"\b({uk})\b", flags=re.IGNORECASE)
            if pat.search(masked_body):
                masked_body = pat.sub(lambda m, u=us: _preserve_word_case(m.group(1), u), masked_body)
                changes.append(f"US spelling: '{uk}' -> '{us}'")
        pc_pat = re.compile(r"\b(per)\s+(cent)\b", flags=re.IGNORECASE)
        if pc_pat.search(masked_body):
            masked_body = pc_pat.sub(lambda m: _preserve_word_case(m.group(1), "percent"), masked_body)
            changes.append("US spelling: 'per cent' -> 'percent'")

    if expand_contractions:
        for con, exp in _CONTRACTION_EXPAND_MAP.items():
            pat = re.compile(rf"\b({re.escape(con)})\b", flags=re.IGNORECASE)
            if pat.search(masked_body):
                masked_body = pat.sub(lambda m, e=exp: _preserve_word_case(m.group(1), e), masked_body)
                changes.append(f"Formal tone: '{con}' -> '{exp}'")

    if fix_punctuation:
        if "!" in masked_body:
            masked_body = re.sub(r"!+", ".", masked_body)
            changes.append("Replaced exclamation point(s) with academic period.")
        if re.search(r"\.\.\.|…", masked_body):
            masked_body = re.sub(r"\s*(?:\.\.\.|…)\s*", ". ", masked_body)
            changes.append("Removed academic ellipsis (...).")

    if fix_spacing:
        if _DOUBLE_SPACE_RE.search(masked_body):
            masked_body = re.sub(r"([.!?]) {2,}(?=[A-Za-z0-9\"“_])", r"\1 ", masked_body)
            changes.append("Normalized double spaces after sentences to single space.")

    polished_body = _unmask_quotes(masked_body, quotes)
    # Also fix double spacing outside quotes across unmasked joins
    if fix_spacing:
        polished_body = re.sub(r"([.!?]) {2,}", r"\1 ", polished_body)

    if ref_header:
        polished_full = f"{polished_body.rstrip()}\n\n{ref_header.strip()}\n{tail_refs.lstrip()}".strip()
    else:
        polished_full = polished_body.strip()

    after_audit = audit_academic_writing(raw_text=polished_full)
    unique_changes = list(dict.fromkeys(changes))

    return {
        "original_text": orig,
        "polished_text": polished_full,
        "changes_applied": unique_changes,
        "changes_count": len(unique_changes),
        "before_score": before_audit["writing_score"],
        "after_score": after_audit["writing_score"],
        "after_grade_band": after_audit["grade_band"],
    }
