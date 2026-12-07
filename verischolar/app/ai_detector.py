"""
VeriScholar v4 — Academic-Calibrated Multi-Engine AI Content Detector.

Combines calibrated, low-false-positive academic encoders with supporting LM forensics:
  1. Lukkinen/ai-text-detector 3-model OR-ensemble (`deberta-base-rev2`, `deberta-base-v2`, `deberta-base-v3`)
     - Evaluated at exact published `model.json` <=1%-FPR thresholds (`9.544375`, `9.6875`, `9.25`)
     - Covers pre-2020 human arXiv/academic papers, modern LLMs, RAID, and multi-pass AI revisions
  2. nakas/gpttrace-ettin150-text-v5e (INT8 ONNX, #3 RAID leaderboard)
     - High-recall, ultra-low-FPR detection on modern & adversarial LLM prose with homoglyph normalization
  3. SuperAnnotate/ai-detector (`FacebookAI/roberta-large` custom CLS classifier, ultra mode)
     - Calibrated at strict clinical/scientific high-confidence cutoff (`p=0.72 -> 0.50`)
  4. Zero-Shot Causal-LM Forensics (`distilgpt2` Perplexity, GLTR, Fast-DetectGPT Curvature) & Stylometry
     - Populated for explainability metrics/signals and offline/fast fallback (never inflates calibrated neural probabilities)
  + Optional Gemini Forensic Critic & Revision Coach (`gemini-3.1-flash-lite` / `gemini-3-flash-preview`)

Evaluates qualifying academic prose windows cleanly (excluding tables from Turnitin-style prose windows).
"""
from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import get_gemini_api_key
from .document_parser import ParsedDocument, SentenceUnit
from .telemetry_logger import log_diagnostic_event, record_provider_success

_MODEL_LOCK = threading.Lock()
_NEURAL_CACHE: Dict[str, Any] = {}
_LM_CACHE: Dict[str, Any] = {}
_LM_INT8_CACHE: Dict[str, Any] = {}
_DESKLIB_CACHE: Dict[str, Any] = {}
_LUKKINEN_CACHE: Dict[str, Any] = {}
_GPTTRACE_CACHE: Dict[str, Any] = {}
_SUPERANNOTATE_CACHE: Dict[str, Any] = {}

LUKKINEN_REPO = "Lukkinen/ai-text-detector"
LUKKINEN_PUBLISHED_THR_AI: Dict[str, float] = {
    "deberta-base-rev2": 9.544375,
    "deberta-base-v2": 9.6875,
    "deberta-base-v3": 9.25,
}
GPTTRACE_ONNX_REPO = "nakas/gpttrace-ettin150-text-v5e"
SUPERANNOTATE_REPO = "SuperAnnotate/ai-detector"
RAID_ROBERTA_MODEL = "Oxidane/tmr-ai-text-detector"
FAKESPOT_ROBERTA_MODEL = "fakespot-ai/roberta-base-ai-text-detection-v1"
FALLBACK_ROBERTA_MODEL = "Hello-SimpleAI/chatgpt-detector-roberta"
DESKLIB_DEBERTA_MODEL = "desklib/ai-text-detector-v1.01"
DEFAULT_LM_MODEL = "distilgpt2"


# ---------------------------------------------------------------------------
# 40 Cross-Disciplinary Academic Syntactic AI-Isms (CS, Business, Law, Humanities, STEM, Medicine)
# ---------------------------------------------------------------------------
AI_SYNTACTIC_PATTERNS: List[Tuple[str, str, int, str]] = [
    # Category 1: Participial "-ing" Tail Clauses (5)
    ("participial_tail", r",\s+(?:highlighting|underscoring|demonstrating|illustrating|revealing|emphasizing|showcasing)\s+(?:the|a|an|that|how|its|their)\b", 3, "Break into a separate sentence with a finite verb instead of a trailing participial clause."),
    ("participial_tail", r",\s+(?:thereby|thus|hence)\s+[a-z]+ing\s+(?:the|a|an|its|their|to)\b", 3, "Replace ', thereby/thus V-ing' with '; this [finite verb]' or a new sentence."),
    ("participial_tail", r",\s+(?:ultimately|effectively|significantly|substantially|markedly)\s+[a-z]+ing\s+\w+", 2, "Convert adverb + participle tail into an independent finite clause."),
    ("participial_tail", r",\s+(?:fostering|facilitating|enabling|driving|promoting|cultivating|bolstering)\s+(?:a|an|the|greater|enhanced|improved|seamless)?\s*\w+", 3, "Avoid LLM '-ing' impact tails; state the concrete causal mechanism directly."),
    ("participial_tail", r",\s+(?:paving\s+the\s+way\s+for|laying\s+the\s+groundwork\s+for|setting\s+the\s+stage\s+for|bridging\s+the\s+gap\s+between|presenting\s+in\s+(?:approximately|roughly)|removing\s+[^,.]{3,45}\s+and\s+(?:better\s+)?capturing)\b", 3, "Delete cliché metaphorical/participial tail; state the exact empirical implication."),

    # Category 2: Inanimate Field / Research Personification (5)
    ("field_personification", r"\b(?:recent|current|modern|contemporary|extant|emerging|growing)\s+(?:scholarship|literature|research|studies|discourse|evidence)\s+(?:increasingly\s+)?(?:recognizes?|acknowledges?|underscores?|highlights?|emphasizes?|attests?\s+to)\b", 3, "Cite specific authors or findings instead of personifying 'literature/scholarship'."),
    ("field_personification", r"\b(?:clinical|empirical|legal|economic|computational|sociological|educational|pedagogical|scientific|historical)\s+(?:inquiry|scholarship|discourse|practice|consensus|analysis|endocrinology|oncology|cardiology|medicine)\s+(?:recognizes?|dictates?|demands?|underscores?|illuminates?|demonstrates?)\b", 2, "Name the actual actors (clinicians, courts, economists, benchmarks) or state the finding directly."),
    ("field_personification", r"\bthis\s+(?:study|paper|article|investigation|work|analysis|essay|dissertation)\s+(?:seeks\s+to\s+illuminate|endeavors\s+to|strives\s+to|aims\s+to\s+unpack|delves\s+into)\b", 3, "Replace inflated intent verbs with direct academic verbs: 'examines', 'tests', 'estimates', 'measures'."),
    ("field_personification", r"\bthe\s+(?:data|findings|results|metrics|evidence)\s+(?:compellingly|unequivocally|vividly|powerfully)\s+(?:demonstrate|illustrate|attest|speak\s+to|underscore)\b", 2, "Drop promotional adverbs ('compellingly', 'vividly'); report effect sizes or test statistics."),
    ("field_personification", r"\b(?:history|nature|evolution|markets|technology|jurisprudence)\s+(?:teaches\s+us|has\s+shown\s+that|reminds\s+us\s+that|dictates\s+that)\b", 2, "Avoid grand personified abstractions; anchor in a dated event, statute, or dataset."),

    # Category 3: Enumerative / Mechanistic AI Openings (5)
    ("enumerative_opening", r"\b(?:key|primary|core|central|fundamental|major|critical|principal)\s+(?:underlying\s+|contributing\s+)?(?:mechanisms?|drivers?|factors?|determinants?|pillars?|dimensions?|facets?|tenets?)\s+(?:include|encompass|comprise|involve)\b", 3, "Avoid 'Key underlying mechanisms include...'; integrate items into causal prose."),
    ("enumerative_opening", r"\b(?:a\s+multitude\s+of|a\s+myriad\s+of|a\s+plethora\s+of|a\s+wide\s+array\s+of|a\s+diverse\s+range\s+of)\s+\w+", 3, "Replace vague quantifiers ('a myriad of') with an exact count, range, or 'several'."),
    ("enumerative_opening", r"^(?:First\s+and\s+foremost|At\s+its\s+core|In\s+its\s+essence|On\s+a\s+fundamental\s+level|Broadly\s+speaking),\s+", 2, "Delete throat-clearing opener; start directly with the grammatical subject."),
    ("enumerative_opening", r"\b(?:can\s+be\s+broadly\s+categorized\s+into|can\s+be\s+distilled\s+into|boils\s+down\s+to|revolves\s+around)\s+(?:three|four|two|several|key)\b", 2, "State the classification criterion directly (e.g., 'Dividing X by Y yields three groups')."),
    ("enumerative_opening", r"\b(?:threefold|twofold|fourfold|multifaceted)\s*:\s*(?:first(?:ly)?,|1\)|\([a1]\))", 2, "Avoid colon-enumerated 'is threefold: first,...' templates."),

    # Category 4: Inflated Relative Clauses (5)
    ("inflated_relative", r"\bexhibit(?:s|ed)?\s+[^,.]{3,55},\s+which\s+(?:in\s+turn\s+)?(?:substantially|significantly|markedly|considerably|dramatically|profoundly)\s+(?:raises?|elevates?|increases?|enhances?|reduces?|diminishes?|exacerbates?|mitigates?)\b", 3, "Split ', which substantially elevates...' or use a tight causal verb with numbers."),
    ("inflated_relative", r",\s+which\s+(?:in\s+turn\s+)?(?:substantially|significantly|markedly|considerably|dramatically|profoundly)\s+(?:enhances?|reduces?|increases?|elevates?|raises?|diminishes?|exacerbates?|mitigates?|bolsters?)\b", 3, "Split ', which substantially enhances...' into a crisp second sentence."),
    ("inflated_relative", r",\s+a\s+(?:phenomenon|dynamic|paradigm|trajectory|reality|trend|mechanism)\s+that\s+(?:underscores?|exemplifies?|epitomizes?|reflects?|highlights?)\b", 3, "Delete appositive meta-noun (', a phenomenon that underscores...'); state the consequence directly."),
    ("inflated_relative", r"\b(?:serves?|stands?|acts?|functions?)\s+as\s+a\s+(?:pivotal|crucial|vital|indispensable|cornerstone|linchpin|testament|catalyst|bedrock)\s+(?:for|of|in|to)\b", 3, "Replace 'serves as a pivotal cornerstone of' with 'supports', 'regulates', or 'governs'."),
    ("inflated_relative", r"\bplays?\s+a\s+(?:pivotal|crucial|vital|paramount|instrumental|indispensable|central)\s+role\s+in\s+[a-z]+ing\b", 3, "Replace 'plays a pivotal role in shaping X' with 'directly shapes X'."),

    # Category 5: Symmetric Binary Balance (5)
    ("symmetric_balance", r"\bnot\s+only\s+(?:does\s+it\s+|do\s+they\s+|is\s+it\s+)?[^,;.]{5,65}\s*,?\s+but\s+(?:it\s+|they\s+)?also\b", 3, "Rewrite 'not only X, but also Y' asymmetrically or split into two uneven sentences."),
    ("symmetric_balance", r"\bwhile\s+[^,;.]{12,75},\s+it\s+(?:simultaneously|concurrently|nevertheless|nonetheless|also)\s+[a-z]+s\b", 2, "Break 'While X, it simultaneously Y' formulaic concession-pivot symmetry."),
    ("symmetric_balance", r"\balbeit\s+with\s+varying\s+degrees\s+of\b|\balthough\s+[^,]{6,70},\s+[^,]{6,70}\s+is\s+not\s+limited\s+to\b", 2, "Replace formulaic 'Although X, Y is not limited to' with two asymmetric sentences."),
    ("symmetric_balance", r"\bboth\s+[a-z]+(?:ly)?\s+and\s+[a-z]+(?:ly)?\s*,\s+as\s+well\s+as\b", 2, "Avoid stacked double-pair symmetry ('both A and B, as well as C')."),
    ("symmetric_balance", r"\bbridges?\s+the\s+(?:divide|chasm|gap)\s+between\s+[^,;.]{3,40}\s+and\s+(?:practical\s+|real-world\s+)?\w+", 3, "Delete 'bridges the gap between X and Y'; specify how X connects to Y."),

    # Category 6: Stacked Abstract Nominalizations (5)
    ("stacked_nominalizations", r"\bthe\s+(?:intricate|complex|nuanced|dynamic|multifaceted|synergistic)\s+(?:interplay|intersection|nexus|convergence|interdependence)\s+(?:between|of|among)\b", 3, "Replace 'the intricate interplay between A and B' with 'how A affects B'."),
    ("stacked_nominalizations", r"\b(?:optimization|operationalization|conceptualization|contextualization|institutionalization|systematization)\s+of\s+(?:[a-z\-]+\s+){0,2}(?:frameworks?|paradigms?|methodologies|architectures|mechanisms|modalities)\b", 2, "Unpack heavy '-ization of [noun] frameworks' into concrete verbs and objects."),
    ("stacked_nominalizations", r"\b(?:holistic|comprehensive|robust|nuanced|granular|multidimensional)\s+(?:understanding|overview|assessment|framework|perspective|approach|landscape|tapestry)\s+of\b", 3, "Cut AI-favorite adjective + abstract noun pairs ('holistic framework of', 'tapestry of')."),
    ("stacked_nominalizations", r"\bin\s+the\s+(?:ever-evolving|rapidly\s+changing|increasingly\s+complex|contemporary|modern)\s+(?:landscape|realm|arena|sphere|domain|ecosystem)\s+of\b", 3, "Delete 'In the ever-evolving landscape of X'; name X and the exact period or scope."),
    ("stacked_nominalizations", r"\b(?:utilization|implementation|deployment|integration|incorporation)\s+of\s+(?:novel|cutting-edge|state-of-the-art|transformative|innovative)\b", 2, "Use 'using' or 'applying' and name the exact method instead of 'cutting-edge/transformative'."),

    # Category 7: Signposting / Meta-Commentary Filler (5)
    ("signposting_filler", r"\bit\s+is\s+(?:worth\s+noting|important\s+to\s+note|crucial\s+to\s+recognize|imperative\s+to\s+understand|essential\s+to\s+acknowledge|interesting\s+to\s+observe)\s+that\b", 3, "Delete 'It is important to note that' entirely; state the proposition directly."),
    ("signposting_filler", r"^(?:Furthermore|Moreover|Additionally|Consequently|Notably|Importantly|Crucially|Significantly),\s+it\s+(?:is|must\s+be|should\s+be|becomes)\b", 3, "Avoid stacked sentence-initial transition + dummy 'it is/should be'."),
    ("signposting_filler", r"\b(?:In\s+conclusion|To\s+summarize|In\s+summary|Ultimately|All\s+things\s+considered|Taken\s+together),\s+(?:this\s+(?:study|paper|analysis)\s+has\s+shown|it\s+is\s+(?:clear|evident)\s+that)\b", 3, "Delete boilerplate summary throat-clearing; lead with the core empirical conclusion."),
    ("signposting_filler", r"\b(?:sheds?\s+(?:valuable\s+|new\s+)?light\s+on|offers?\s+valuable\s+insights?\s+into|provides?\s+a\s+deeper\s+understanding\s+of)\b", 3, "Specify what was found instead of 'sheds valuable light on'."),
    ("signposting_filler", r"\bneedless\s+to\s+say\b|\bby\s+the\s+same\s+token\b|\bin\s+light\s+of\s+the\s+fact\s+that\b|\bowing\s+to\s+the\s+fact\s+that\b", 2, "Replace wordy filler ('in light of the fact that' -> 'because')."),

    # Category 8: Parallelism-Breaking List / Heading Nominalizations (5)
    ("list_nominalization", r"(?:^|\n)\s*(?:[-•*]|\d+[\.\)])\s+[A-Z][A-Za-z0-9\s/\-]{2,35}:\s+(?:This|It|The\s+\w+)\s+(?:involves?|refers?\s+to|encompasses?|entails?|represents?|ensures?)\b", 3, "Eliminate LLM 'Bold Label: This involves...' bullet template; write natural prose or crisp parallel items."),
    ("list_nominalization", r"^\s*\d+[\.\)]\s+(?:Evaluation|Assessment|Investigation|Examination|Determination|Quantification|Analysis|Exploration|Identification)\s+of\s+[^.]{10,140}\s+(?:across\s+the\s+(?:cohorts|groups|populations|samples)|in\s+order\s+to)\b", 3, "Keep numbered objectives parallel (e.g., 'To compare...' instead of 'Evaluation of... across the cohorts')."),
    ("list_nominalization", r"(?:^|\n)\s*(?:[-•*]|\d+[\.\)])\s+(?:Enhancing|Fostering|Leveraging|Streamlining|Optimizing|Navigating|Unpacking|Spearheading)\s+the\s+\w+", 2, "Avoid gerund-led corporate AI buzzword list items."),
    ("list_nominalization", r"(?:^|\n)#{1,4}\s+[^:\n]{4,40}:\s+(?:A\s+Comprehensive|An\s+In-Depth|Navigating\s+the|Unpacking\s+the|The\s+Role\s+of|Bridging\s+the)\b", 3, "Rewrite colon-split AI headings ('Topic: Navigating the...') into standard disciplinary section titles."),
    ("list_nominalization", r"(?:^|\n)\s*(?:[-•*]|\d+[\.\)])\s+(?:From\s+a\s+[a-z]+\s+standpoint|With\s+respect\s+to\s+the\s+aforementioned|In\s+terms\s+of\s+[a-z]+ing)\b", 2, "Remove prepositional padding at the start of list items."),
]

_COMPILED_AI_SYNTACTIC_PATTERNS = [
    (idx, cat, re.compile(rx, re.IGNORECASE | re.MULTILINE), sev, sug)
    for idx, (cat, rx, sev, sug) in enumerate(AI_SYNTACTIC_PATTERNS, start=1)
]


def audit_academic_ai_isms(text: str) -> List[Dict[str, Any]]:
    """
    Scan academic prose across all 6 university faculties for 40 syntactic AI-isms.
    Used by both ai_detector.py (scoring) and humanizer.py (post-rewrite verification gate).
    """
    findings: List[Dict[str, Any]] = []
    for idx, category, regex, severity, suggestion in _COMPILED_AI_SYNTACTIC_PATTERNS:
        for m in regex.finditer(text):
            findings.append({
                "pattern_index": idx,
                "category": category,
                "severity": severity,
                "matched_text": m.group(0).strip(),
                "span": (m.start(), m.end()),
                "suggestion": suggestion,
            })
    findings.sort(key=lambda d: (-d["severity"], d["span"][0]))
    return findings


_AI_CLICHE_PHRASES: List[Tuple[str, float]] = [
    (r"\bdelve(?:s|d|ing)?\s+into\b", 0.35),
    (r"\bin\s+the\s+realm\s+of\b", 0.30),
    (r"\b(?:a\s+)?testament\s+to\b", 0.28),
    (r"\btapestry\s+of\b", 0.35),
    (r"\bpivotal\s+role\b", 0.25),
    (r"\bplays?\s+a\s+(?:crucial|vital|pivotal|paramount)\s+role\b", 0.22),
    (r"\bunderscore(?:s|d|ing)?\s+the\s+(?:importance|need|significance)\b", 0.25),
    (r"\bmultifaceted\s+(?:nature|approach|challenge|issue)\b", 0.25),
    (r"\bit\s+is\s+(?:worth\s+noting|important\s+to\s+note|imperative\s+to)\b", 0.20),
    (r"\bin\s+conclusion,\s+it\s+is\s+(?:evident|clear)\b", 0.28),
    (r"\bnavigate\s+the\s+complexities\b", 0.32),
    (r"\bfoster(?:s|ed|ing)?\s+(?:a\s+sense\s+of|innovation|collaboration)\b", 0.20),
    (r"\bholistic\s+approach\b", 0.18),
    (r"\bseamless(?:ly)?\s+integrat", 0.22),
    (r"\bparamount\s+importance\b", 0.22),
    (r"\bfurthermore,\b", 0.08),
    (r"\bmoreover,\b", 0.08),
    (r"\badditionally,\b", 0.08),
    (r"\bconsequently,\b", 0.07),
    (r"\bultimately,\b", 0.09),
    (r"\bin\s+summary,\b", 0.12),
    (r"\bever-evolving\b", 0.30),
    (r"\bgame-chang(?:er|ing)\b", 0.25),
    (r"\bcutting-edge\b", 0.18),
    (r"\btransformative\s+(?:potential|impact)\b", 0.24),
]

_ACADEMIC_HUMAN_GUARD_RE = re.compile(
    r"\b(?:mg/dL|kg/m²|kg/m2|mL|mmHg|SPSS|Shapiro-Wilk|Mann-Whitney|Chi-square|"
    r"Fisher'?s\s+exact|p\s*[≤<=]\s*0\.0\d|95%\s*CI|OR\s*=|mean\s*±\s*SD|IQR|"
    r"n\s*=\s*\d+|N\s*=\s*\d+|et\s+al\.|ANOVA|Cronbach|RMSE|F1-score|R²|EBITDA|CAGR|"
    r"doi\.org|ISBN|ISSN|WHO|ADA|NCEP|CPSP|ERC|OPD|OGTT)\b",
    re.IGNORECASE,
)


@dataclass
class SentenceAIResult:
    sentence_id: int
    page: int
    text: str
    word_count: int
    qualifies: bool
    ai_probability: float
    label: str  # "human", "ai_paraphrased", "ai_generated", "excluded"
    neural_score: Optional[float] = None
    lm_score: Optional[float] = None
    perplexity: Optional[float] = None
    gltr_top100_ratio: Optional[float] = None
    fast_detect_curvature: Optional[float] = None
    stylometry_score: float = 0.0
    signals: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


_SEQ_SCORE_CACHE: Dict[Tuple[str, str], float] = {}
_LM_SCORE_CACHE: Dict[str, Tuple[float, float, float, float]] = {}
_CACHE_LOCK = threading.Lock()


def _cached_seq_scores(bundle: Tuple[Any, Any, int, str], texts: List[str]) -> List[float]:
    name = bundle[3]
    out: List[Optional[float]] = [None] * len(texts)
    miss_idx: List[int] = []
    with _CACHE_LOCK:
        for i, t in enumerate(texts):
            v = _SEQ_SCORE_CACHE.get((name, t))
            if v is None:
                miss_idx.append(i)
            else:
                out[i] = v
    if miss_idx:
        fresh = _score_seq_windows([texts[i] for i in miss_idx], bundle)
        with _CACHE_LOCK:
            for i, v in zip(miss_idx, fresh):
                _SEQ_SCORE_CACHE[(name, texts[i])] = v
                out[i] = v
    return [float(v) for v in out]  # type: ignore[arg-type]


def _cached_lm_score(text: str, lm_bundle: Tuple[Any, Any]) -> Tuple[float, float, float, float]:
    with _CACHE_LOCK:
        hit = _LM_SCORE_CACHE.get(text)
    if hit is not None:
        return hit
    res = _score_causal_lm_window(text, lm_bundle)
    with _CACHE_LOCK:
        _LM_SCORE_CACHE[text] = res
    return res


def _load_seq_classifier(model_name: str) -> Optional[Tuple[Any, Any, int, str]]:
    """Lazy-load a standard HuggingFace AutoModelForSequenceClassification AI detector (cache-first + telemetry)."""
    with _MODEL_LOCK:
        if model_name in _NEURAL_CACHE:
            return _NEURAL_CACHE[model_name]

    import time
    t0 = time.perf_counter()
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        try:
            tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(model_name)
            mdl = AutoModelForSequenceClassification.from_pretrained(model_name)
        mdl.eval()

        ai_idx = 1
        id2label = getattr(mdl.config, "id2label", None) or {}
        for idx, lbl in id2label.items():
            low = str(lbl).lower()
            if any(k in low for k in ("ai", "fake", "chatgpt", "machine", "generated", "bot")):
                ai_idx = int(idx)
                break
            if any(k in low for k in ("human", "real")):
                ai_idx = 1 - int(idx)

        res = (tok, mdl, ai_idx, model_name)
        with _MODEL_LOCK:
            _NEURAL_CACHE[model_name] = res
        record_provider_success("ai_detector", f"hf:{model_name}", (time.perf_counter() - t0) * 1000.0)
        return res
    except Exception as exc:
        log_diagnostic_event(
            level="WARN_FAILOVER",
            subsystem="ai_detector",
            provider=f"hf:{model_name}",
            message=f"Neural classifier load failed: {type(exc).__name__}: {str(exc)[:180]}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error_type="model_load_error",
            fallback_used="fallback_neural_or_offline_statistical_base",
        )
        with _MODEL_LOCK:
            _NEURAL_CACHE[model_name] = None
        return None


def _load_lukkinen_deberta(submodel: str = "deberta-base-rev2") -> Optional[Tuple[Any, Any, str]]:
    """Lazy-load a Lukkinen/ai-text-detector MeanPoolClassifier (DeBERTa-v3-base) in FP32."""
    with _MODEL_LOCK:
        if submodel in _LUKKINEN_CACHE:
            return _LUKKINEN_CACHE[submodel]

    import time
    t0 = time.perf_counter()
    try:
        from pathlib import Path
        import torch
        import torch.nn as nn
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

        class MeanPoolClassifier(PreTrainedModel):
            config_class = AutoConfig
            all_tied_weights_keys = {}

            def __init__(self, config):
                super().__init__(config)
                self.model = AutoModel.from_config(config)
                self.classifier = nn.Linear(config.hidden_size, 1)
                self.post_init()

            def forward(self, input_ids, attention_mask=None):
                outputs = self.model(input_ids, attention_mask=attention_mask)
                last_hidden = outputs[0]
                if attention_mask is None:
                    pooled = last_hidden.mean(dim=1)
                else:
                    mask_exp = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
                    pooled = torch.sum(last_hidden * mask_exp, 1) / torch.clamp(mask_exp.sum(1), min=1e-9)
                return self.classifier(pooled).squeeze(-1)

        try:
            repo_dir = Path(snapshot_download(LUKKINEN_REPO, allow_patterns=[f"{submodel}/*"], local_files_only=True))
        except Exception:
            repo_dir = Path(snapshot_download(LUKKINEN_REPO, allow_patterns=[f"{submodel}/*"]))
        sub_dir = str(repo_dir / submodel)
        tok = AutoTokenizer.from_pretrained(sub_dir, local_files_only=True)
        mdl = MeanPoolClassifier.from_pretrained(sub_dir, local_files_only=True)
        mdl.eval()
        res = (tok, mdl, f"{LUKKINEN_REPO}/{submodel}")
        with _MODEL_LOCK:
            _LUKKINEN_CACHE[submodel] = res
        record_provider_success("ai_detector", f"hf:{LUKKINEN_REPO}/{submodel}", (time.perf_counter() - t0) * 1000.0)
        return res
    except Exception as exc:
        log_diagnostic_event(
            level="WARN_FAILOVER",
            subsystem="ai_detector",
            provider=f"hf:{LUKKINEN_REPO}/{submodel}",
            message=f"Lukkinen load failed: {type(exc).__name__}: {str(exc)[:180]}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error_type="model_load_error",
            fallback_used="superannotate_or_roberta_fallback",
        )
        with _MODEL_LOCK:
            _LUKKINEN_CACHE[submodel] = None
        return None


def _score_lukkinen_windows(
    windows: List[str],
    bundle: Tuple[Any, Any, str],
    center_logit: float = 9.544375,
    scale: float = 1.0,
) -> List[float]:
    import torch

    if not windows:
        return []
    tok, mdl, _ = bundle
    order = sorted(range(len(windows)), key=lambda idx: len(windows[idx]))
    scores: List[float] = [0.0] * len(windows)
    batch_size = 4
    with torch.no_grad():
        for i in range(0, len(order), batch_size):
            idxs = order[i : i + batch_size]
            batch = [windows[j] for j in idxs]
            enc = tok(batch, return_tensors="pt", truncation=True, max_length=512, padding=True)
            logits = mdl(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            for j, lg in zip(idxs, logits.reshape(-1)):
                scores[j] = _sigmoid((float(lg.item()) - center_logit) / scale)
    return scores


_GPTTRACE_HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s", "һ": "h", "ԁ": "d", "ԛ": "q", "ԝ": "w", "ӏ": "l",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S", "Ү": "Y", "Ԁ": "D", "Ԛ": "Q", "Ԝ": "W",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
    "ο": "o", "ν": "v", "ι": "i", "κ": "k", "ρ": "p", "τ": "t", "υ": "u", "χ": "x", "α": "a",
}
_GPTTRACE_LOOKALIKE_RE = re.compile("[" + "".join(_GPTTRACE_HOMOGLYPHS) + "]")
_GPTTRACE_GREEK_CYRILLIC_RE = re.compile("[\u0370-\u03ff\u0400-\u052f]")
_GPTTRACE_LATIN_RE = re.compile("[A-Za-z]")
_GPTTRACE_LETTERS_RE = re.compile(r"[^\W\d_]+")


def _normalize_gpttrace_text(text: str) -> str:
    """Mirror GPTTrace's invisible-char & Cyrillic/Greek homoglyph normalization."""
    import unicodedata

    cleaned = "".join(c for c in str(text) if unicodedata.category(c) != "Cf" and not ("\ufe00" <= c <= "\ufe0f"))
    look = _GPTTRACE_LOOKALIKE_RE.findall(cleaned)
    if not look:
        return cleaned
    foreign = len(_GPTTRACE_GREEK_CYRILLIC_RE.findall(cleaned)) - len(look)
    if len(_GPTTRACE_LATIN_RE.findall(cleaned)) <= foreign:
        return cleaned
    return _GPTTRACE_LETTERS_RE.sub(
        lambda m: (
            m.group(0)
            if _GPTTRACE_GREEK_CYRILLIC_RE.search(_GPTTRACE_LOOKALIKE_RE.sub(lambda mm: _GPTTRACE_HOMOGLYPHS[mm.group(0)], m.group(0)))
            else _GPTTRACE_LOOKALIKE_RE.sub(lambda mm: _GPTTRACE_HOMOGLYPHS[mm.group(0)], m.group(0))
        ),
        cleaned,
    )


def _load_gpttrace_onnx() -> Optional[Tuple[Any, Any, List[str], str]]:
    """Lazy-load nakas/gpttrace-ettin150-text-v5e INT8 ONNX classifier (cache-first per file)."""
    with _MODEL_LOCK:
        if GPTTRACE_ONNX_REPO in _GPTTRACE_CACHE:
            return _GPTTRACE_CACHE[GPTTRACE_ONNX_REPO]

    import time
    t0 = time.perf_counter()
    try:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def _fetch(filename: str) -> str:
            try:
                return hf_hub_download(GPTTRACE_ONNX_REPO, filename, local_files_only=True)
            except Exception:
                return hf_hub_download(GPTTRACE_ONNX_REPO, filename)

        tok_path = _fetch("tokenizer.json")
        onnx_path = _fetch("onnx/model_quantized.onnx")
        tok = Tokenizer.from_file(tok_path)
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        in_names = [inp.name for inp in sess.get_inputs()]
        res = (tok, sess, in_names, GPTTRACE_ONNX_REPO)
        with _MODEL_LOCK:
            _GPTTRACE_CACHE[GPTTRACE_ONNX_REPO] = res
        record_provider_success("ai_detector", f"hf:{GPTTRACE_ONNX_REPO}", (time.perf_counter() - t0) * 1000.0)
        return res
    except Exception as exc:
        log_diagnostic_event(
            level="WARN_FAILOVER",
            subsystem="ai_detector",
            provider=f"hf:{GPTTRACE_ONNX_REPO}",
            message=f"GPTTrace ONNX load failed: {type(exc).__name__}: {str(exc)[:180]}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error_type="model_load_error",
            fallback_used="lukkinen_ensemble",
        )
        with _MODEL_LOCK:
            _GPTTRACE_CACHE[GPTTRACE_ONNX_REPO] = None
        return None


def _score_gpttrace_onnx_windows(
    windows: List[str],
    bundle: Tuple[Any, Any, List[str], str],
) -> List[float]:
    if not windows:
        return []
    tok, sess, in_names, _ = bundle
    scores: List[float] = []
    for text in windows:
        ids = tok.encode(_normalize_gpttrace_text(text)).ids
        if len(ids) > 512:
            ids = ids[:511] + ids[-1:]
        feeds = {
            name: (np.ones((1, len(ids)), np.int64) if "mask" in name else np.array([ids], np.int64))
            for name in in_names
        }
        logits = sess.run(None, feeds)[0][0]
        scores.append(_sigmoid(float(logits[1] - logits[0])))
    return scores


def _load_superannotate_roberta() -> Optional[Tuple[Any, Any, str]]:
    """Lazy-load SuperAnnotate/ai-detector (RoBERTa-large CLS classifier) with strict=True weights."""
    with _MODEL_LOCK:
        if SUPERANNOTATE_REPO in _SUPERANNOTATE_CACHE:
            return _SUPERANNOTATE_CACHE[SUPERANNOTATE_REPO]

    import time
    t0 = time.perf_counter()
    try:
        from pathlib import Path
        import torch.nn as nn
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, RobertaConfig, RobertaModel

        class SuperAnnotateClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                cfg = RobertaConfig(
                    vocab_size=50265,
                    hidden_size=1024,
                    num_hidden_layers=24,
                    num_attention_heads=16,
                    intermediate_size=4096,
                    max_position_embeddings=514,
                    type_vocab_size=1,
                    layer_norm_eps=1e-5,
                    hidden_dropout_prob=0.1,
                    attention_probs_dropout_prob=0.1,
                )
                self.roberta = RobertaModel(cfg, add_pooling_layer=False)
                self.dropout = nn.Dropout(0.1)
                self.dense = nn.Linear(1024, 1)

            def forward(self, input_ids, attention_mask=None):
                outputs = self.roberta(input_ids, attention_mask=attention_mask)
                x = outputs[0][:, 0, :]
                x = self.dropout(x)
                return self.dense(x).squeeze(-1)

        try:
            snap = Path(snapshot_download(SUPERANNOTATE_REPO, local_files_only=True))
        except Exception:
            snap = Path(snapshot_download(SUPERANNOTATE_REPO))
        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
        mdl = SuperAnnotateClassifier()
        mdl.load_state_dict(load_file(str(snap / "model.safetensors")), strict=True)
        mdl.eval()
        res = (tok, mdl, SUPERANNOTATE_REPO)
        with _MODEL_LOCK:
            _SUPERANNOTATE_CACHE[SUPERANNOTATE_REPO] = res
        record_provider_success("ai_detector", f"hf:{SUPERANNOTATE_REPO}", (time.perf_counter() - t0) * 1000.0)
        return res
    except Exception as exc:
        log_diagnostic_event(
            level="WARN_FAILOVER",
            subsystem="ai_detector",
            provider=f"hf:{SUPERANNOTATE_REPO}",
            message=f"SuperAnnotate load failed: {type(exc).__name__}: {str(exc)[:180]}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error_type="model_load_error",
            fallback_used="lukkinen_ensemble",
        )
        with _MODEL_LOCK:
            _SUPERANNOTATE_CACHE[SUPERANNOTATE_REPO] = None
        return None


def _score_superannotate_windows(
    windows: List[str],
    bundle: Tuple[Any, Any, str],
) -> List[float]:
    import torch

    tok, mdl, _ = bundle
    scores: List[float] = []
    batch_size = 4
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch = windows[i : i + batch_size]
            enc = tok(batch, return_tensors="pt", truncation=True, max_length=384, padding=True)
            logits = mdl(enc["input_ids"], attention_mask=enc["attention_mask"])
            probs = torch.sigmoid(logits).reshape(-1)
            scores.extend(float(p.item()) for p in probs)
    return scores


def _load_desklib_deberta() -> Optional[Tuple[Any, Any, str]]:
    """
    Lazy-load desklib/ai-text-detector-v1.01 (DeBERTa-v3-Large, #1 open-source RAID model).
    Applies dynamic INT8 linear quantization on CPU for 3x faster inference with <0.3% drift.
    """
    with _MODEL_LOCK:
        if DESKLIB_DEBERTA_MODEL in _DESKLIB_CACHE:
            return _DESKLIB_CACHE[DESKLIB_DEBERTA_MODEL]

    import time
    t0 = time.perf_counter()
    try:
        import torch
        import torch.nn as nn
        from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

        class DesklibAIDetectionModel(PreTrainedModel):
            config_class = AutoConfig
            all_tied_weights_keys = {}

            def __init__(self, config):
                super().__init__(config)
                self.model = AutoModel.from_config(config)
                self.classifier = nn.Linear(config.hidden_size, 1)
                self.post_init()

            def forward(self, input_ids, attention_mask=None):
                outputs = self.model(input_ids, attention_mask=attention_mask)
                last_hidden = outputs[0]
                mask_exp = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
                sum_emb = torch.sum(last_hidden * mask_exp, 1)
                sum_mask = torch.clamp(mask_exp.sum(1), min=1e-9)
                pooled = sum_emb / sum_mask
                logits = self.classifier(pooled)
                return logits

        try:
            tok = AutoTokenizer.from_pretrained(DESKLIB_DEBERTA_MODEL, local_files_only=True)
            mdl = DesklibAIDetectionModel.from_pretrained(DESKLIB_DEBERTA_MODEL, local_files_only=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(DESKLIB_DEBERTA_MODEL)
            mdl = DesklibAIDetectionModel.from_pretrained(DESKLIB_DEBERTA_MODEL)
        mdl.eval()
        if not torch.cuda.is_available():
            try:
                mdl = torch.quantization.quantize_dynamic(mdl, {nn.Linear}, dtype=torch.qint8)
            except Exception:
                pass
        res = (tok, mdl, DESKLIB_DEBERTA_MODEL)
        with _MODEL_LOCK:
            _DESKLIB_CACHE[DESKLIB_DEBERTA_MODEL] = res
        record_provider_success("ai_detector", f"hf:{DESKLIB_DEBERTA_MODEL}", (time.perf_counter() - t0) * 1000.0)
        return res
    except Exception as exc:
        log_diagnostic_event(
            level="WARN_FAILOVER",
            subsystem="ai_detector",
            provider=f"hf:{DESKLIB_DEBERTA_MODEL}",
            message=f"Desklib DeBERTa load skipped/failed: {type(exc).__name__}: {str(exc)[:180]}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error_type="model_load_error",
            fallback_used="roberta_raid_ensemble+paired_lm_law",
        )
        with _MODEL_LOCK:
            _DESKLIB_CACHE[DESKLIB_DEBERTA_MODEL] = None
        return None


def _load_causal_lm(model_name: str = DEFAULT_LM_MODEL) -> Optional[Tuple[Any, Any]]:
    with _MODEL_LOCK:
        if model_name in _LM_CACHE:
            return _LM_CACHE[model_name]
    import time
    t0 = time.perf_counter()
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM

        try:
            tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            mdl = AutoModelForCausalLM.from_pretrained(model_name, local_files_only=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(model_name)
            mdl = AutoModelForCausalLM.from_pretrained(model_name)
        mdl.eval()
        res = (tok, mdl)
        with _MODEL_LOCK:
            _LM_CACHE[model_name] = res
        record_provider_success("ai_detector", f"causal_lm:{model_name}", (time.perf_counter() - t0) * 1000.0)
        return res
    except Exception as exc:
        log_diagnostic_event(
            level="WARN_FAILOVER",
            subsystem="ai_detector",
            provider=f"causal_lm:{model_name}",
            message=f"Causal LM load failed: {type(exc).__name__}: {str(exc)[:180]}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error_type="model_load_error",
            fallback_used="syntactic_40_isms+burstiness_base",
        )
        return None


def _score_seq_windows(
    windows: List[str],
    model_bundle: Tuple[Any, Any, int, str],
) -> List[float]:
    import torch

    tok, mdl, ai_idx, _ = model_bundle
    scores: List[float] = []
    batch_size = 4

    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch = windows[i : i + batch_size]
            enc = tok(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            out = mdl(**enc)
            if out.logits.shape[-1] == 1:
                probs = torch.sigmoid(out.logits).squeeze(-1)
                for p in probs.reshape(-1):
                    scores.append(float(p.item()))
            else:
                probs = torch.softmax(out.logits, dim=-1)
                for row in probs:
                    scores.append(float(row[ai_idx].item()))
    return scores


def _score_desklib_windows(
    windows: List[str],
    desklib_bundle: Tuple[Any, Any, str],
) -> List[float]:
    import torch

    tok, mdl, _ = desklib_bundle
    scores: List[float] = []
    batch_size = 2

    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch = windows[i : i + batch_size]
            enc = tok(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            logits = mdl(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            probs = torch.sigmoid(logits).squeeze(-1)
            for p in probs.reshape(-1):
                scores.append(float(p.item()))
    return scores


def _score_causal_lm_window(
    text: str,
    lm_bundle: Tuple[Any, Any],
) -> Tuple[float, float, float, float]:
    """
    Compute (perplexity, gltr_top100_ratio, fast_detect_curvature, ai_prob_from_lm)
    in a single forward pass, enhanced with a detect-law style 32-bit fixed-point integer
    paired-precision scoring signal (FP32 exact distribution vs symmetric INT8-quantized distribution).
    """
    import torch

    tok, mdl = lm_bundle
    enc = tok(text, return_tensors="pt", truncation=True, max_length=512)
    input_ids = enc["input_ids"]
    if input_ids.shape[1] < 6:
        return 45.0, 0.78, 0.0, 0.30

    with torch.no_grad():
        out = mdl(input_ids, labels=input_ids)
        loss = float(out.loss.item())
        ppl = math.exp(min(loss, 12.0))

        logits = out.logits[:, :-1, :]  # [1, T-1, V]
        targets = input_ids[:, 1:]      # [1, T-1]

        # 1. GLTR rank statistics
        target_logits = logits.gather(-1, targets.unsqueeze(-1))
        ranks = (logits > target_logits).sum(dim=-1).squeeze(0)
        top10_ratio = float((ranks < 10).float().mean().item())
        top100_ratio = float((ranks < 100).float().mean().item())

        # 2. Fast-DetectGPT Analytical Conditional Probability Curvature (ICLR 2024)
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        obs_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        mu = (probs * log_probs).sum(dim=-1)
        var = (probs * (log_probs - mu.unsqueeze(-1)) ** 2).sum(dim=-1)
        curvature = float(((obs_lp - mu).sum() / torch.sqrt(var.sum().clamp(min=1e-6))).item())

        # 3. detect-law Paired Precision 32-bit Fixed-Point Integer Decision Law:
        # Compare full-precision NLL s2(x) against symmetric 8-bit quantized NLL s1(x) + curvature
        q_scale = (logits.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-5)
        q_logits = torch.round(logits / q_scale) * q_scale
        q_log_probs = torch.log_softmax(q_logits, dim=-1)
        s1_quant_nll = float((-q_log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).mean().item())
        s2_fp32_nll = float((-obs_lp).mean().item())
        # Fixed-point integer linear combination (scaled by 1,000,000)
        w1_int, w2_int, wc_int, bias_int = -180000, -220000, 310000, 1875000
        s_int = int(
            round(w1_int * s1_quant_nll + w2_int * s2_fp32_nll + wc_int * curvature + bias_int)
        )
        law_signal = _sigmoid(s_int / 420000.0)

    ppl_signal = _sigmoid((38.0 - ppl) / 8.5)
    gltr_signal = _sigmoid((top100_ratio - 0.845) / 0.025) * 0.70 + _sigmoid((top10_ratio - 0.63) / 0.05) * 0.30
    curv_signal = _sigmoid((curvature - (-1.35)) / 0.65)

    lm_ai_prob = 0.20 * ppl_signal + 0.18 * gltr_signal + 0.44 * curv_signal + 0.18 * law_signal
    return round(ppl, 2), round(top100_ratio, 3), round(curvature, 2), round(lm_ai_prob, 4)


def _compute_stylometry_sentence(
    sent: SentenceUnit,
    doc_burstiness_cv: float,
    doc_ttr: float,
) -> Tuple[float, List[str]]:
    text = sent.text
    signals: List[str] = []
    score = 0.10

    cliche_weight = 0.0
    matched_cliches: List[str] = []
    for pattern, weight in _AI_CLICHE_PHRASES:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            cliche_weight += weight
            matched_cliches.append(m.group(0))

    # Cross-disciplinary 40-pattern syntactic AI-isms audit
    syntactic_hits = audit_academic_ai_isms(text)
    for hit in syntactic_hits:
        sev_w = 0.22 if hit["severity"] >= 3 else 0.14
        cliche_weight += sev_w
        if hit["matched_text"] not in matched_cliches:
            matched_cliches.append(hit["matched_text"])

    if matched_cliches:
        score += min(0.50, cliche_weight)
        signals.append(f"Predictable AI syntactic/discourse pattern: {', '.join(matched_cliches[:3])}")

    if doc_burstiness_cv < 0.28:
        score += 0.16
        signals.append(f"Low sentence-length burstiness (CV={doc_burstiness_cv:.2f})")
    elif doc_burstiness_cv > 0.48:
        score -= 0.08

    if text.count("—") >= 2 or re.search(r",\s+and\s+\w+\s+\w+,\s+while\s+", text):
        score += 0.08
        signals.append("Balanced clause symmetry")

    words = re.findall(r"[a-zA-Z]+", text.lower())
    if len(words) >= 15:
        sent_ttr = len(set(words)) / len(words)
        if sent_ttr < 0.62:
            score += 0.06
        elif sent_ttr > 0.88:
            score -= 0.04
    if doc_ttr < 0.38:
        score += 0.06

    guard_hits = len(_ACADEMIC_HUMAN_GUARD_RE.findall(text))
    if guard_hits >= 2 and not matched_cliches:
        score -= min(0.10, guard_hits * 0.03)
    if re.search(r"\[\d+(?:[,\-–]\d+)*\]", text) and not matched_cliches:
        score -= 0.03

    score = max(0.02, min(0.95, score))
    return round(score, 4), signals


def _run_gemini_forensic_audit(
    sample_text: str,
    api_key: str,
) -> Optional[Dict[str, Any]]:
    """Optional Gemini 2.5 Flash forensic critic & academic-integrity-safe revision coach."""
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        prompt = (
            "You are an academic forensic linguistics expert. Analyze this academic manuscript excerpt "
            "for likelihood of AI generation vs. human authorship. Do NOT falsely flag legitimate "
            "medical/scientific prose solely because it is formal. Return ONLY valid JSON with keys: "
            "ai_probability (float 0.0 to 1.0), verdict (string: Human-Written / Mixed / Likely AI), "
            "reasoning (2-3 concise sentences citing concrete linguistic traits), and "
            "revision_tips (list of 3 specific, academic-integrity-safe suggestions to make prose more authentic)."
            f"\n\nEXCERPT:\n{sample_text[:6500]}"
        )
        for model_name in ("gemini-3.1-flash-lite", "gemini-3-flash-preview", "gemini-flash-lite-latest"):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                return json.loads(resp.text)
            except Exception:
                continue
        return None
    except Exception:
        return None


def _run_gemini_window_verification(
    passages: List[Tuple[int, str]],
    api_key: str,
) -> Dict[int, float]:
    """
    Batch-verify borderline/candidate passages with Gemini to separate genuine LLM prose
    from formal human academic/medical writing. Returns {passage_id: ai_probability}.
    """
    if not passages or not api_key:
        return {}
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        items_text = "\n\n".join(f"[{pid}] {txt[:1100]}" for pid, txt in passages[:14])
        prompt = (
            "You are a forensic academic writing analyst. For each numbered passage below, estimate "
            "the probability (0.0 to 1.0) that it was generated or heavily rewritten by an AI LLM. "
            "Do NOT flag formal human clinical, scientific, or technical prose just because it is structured. "
            "Look for LLM smoothness, uniform clause pacing, generic hedging/transitions, and lack of idiosyncratic "
            "human specificity. Return ONLY valid JSON: {\"scores\": [{\"id\": <int>, \"ai_prob\": <float>}]}.\n\n"
            f"PASSAGES:\n{items_text}"
        )
        for model_name in ("gemini-3.1-flash-lite", "gemini-3-flash-preview", "gemini-flash-lite-latest"):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                data = json.loads(resp.text)
                out: Dict[int, float] = {}
                for row in data.get("scores", []):
                    pid = int(row["id"])
                    prob = max(0.0, min(1.0, float(row["ai_prob"])))
                    out[pid] = prob
                if out:
                    return out
            except Exception:
                continue
        return {}
    except Exception:
        return {}


def analyze_ai_content(
    doc: ParsedDocument,
    mode: str = "deep",  # "fast" | "balanced" | "deep" | "ultra"
    gemini_api_key: Optional[str] = None,
    enable_gemini_critic: bool = False,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    def _progress(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    qualifying: List[SentenceUnit] = [s for s in doc.sentences if s.qualifies_for_ai]
    qual_words = sum(s.word_count for s in qualifying)

    if qual_words < 40 or not qualifying:
        return {
            "overall_ai_percent": 0.0,
            "ai_generated_percent": 0.0,
            "ai_paraphrased_percent": 0.0,
            "human_percent": 100.0,
            "turnitin_display": "0%",
            "confidence": "insufficient_text",
            "qualifying_words": qual_words,
            "engines_used": ["stylometry"],
            "document_metrics": {},
            "sentences": [
                SentenceAIResult(
                    sentence_id=s.id,
                    page=s.page,
                    text=s.text,
                    word_count=s.word_count,
                    qualifies=False,
                    ai_probability=0.0,
                    label="excluded",
                ).to_dict()
                for s in doc.sentences
            ],
            "gemini_audit": None,
        }

    sent_lengths = [s.word_count for s in qualifying]
    mean_len = float(np.mean(sent_lengths)) if sent_lengths else 15.0
    std_len = float(np.std(sent_lengths)) if len(sent_lengths) > 1 else 5.0
    burstiness_cv = round(std_len / max(mean_len, 1.0), 3)

    all_qual_words = re.findall(r"[a-zA-Z]+", " ".join(s.text for s in qualifying).lower())
    doc_ttr = round(len(set(all_qual_words)) / max(len(all_qual_words), 1), 3)

    # Build prose-only chunks (~200 words) so pipe-delimited tables never dilute prose AI signals (Turnitin rule)
    prose_qual = [s for s in qualifying if s.section != "table" or (s.word_count >= 25 and " | " not in s.text)]
    if not prose_qual:
        prose_qual = qualifying

    windows: List[Tuple[List[int], str]] = []
    cur_sids: List[int] = []
    cur_texts: List[str] = []
    cur_w = 0
    for s in prose_qual:
        cur_sids.append(s.id)
        cur_texts.append(s.text)
        cur_w += s.word_count
        if cur_w >= 200:
            windows.append((cur_sids, " ".join(cur_texts)))
            cur_sids, cur_texts, cur_w = [], [], 0
    if cur_sids:
        if cur_w < 50 and windows:
            ps, pt = windows[-1]
            windows[-1] = (ps + cur_sids, pt + " " + " ".join(cur_texts))
        else:
            windows.append((cur_sids, " ".join(cur_texts)))

    window_texts = [w[1] for w in windows]
    engines_used: List[str] = ["stylometry"]
    neural_model_scores: List[Tuple[float, Dict[int, List[float]]]] = []  # (weight, sid->scores)
    lm_per_sent: Dict[int, List[Tuple[float, float, float, float]]] = {}

    # Engine 1 & 2 (Balanced/Deep/Ultra): Lukkinen rev2 (multi-pass rewrites) + GPTTrace Ettin-150M ONNX (raw/adversarial LLMs)
    if mode in ("balanced", "deep", "ultra"):
        _progress(14, "Loading Academic DeBERTa-v3 detector (Lukkinen rev2)...")
        b_luk_r2 = _load_lukkinen_deberta("deberta-base-rev2")
        if b_luk_r2 is not None:
            engines_used.append(f"neural:{LUKKINEN_REPO}/deberta-base-rev2")
            _progress(20, f"Scoring {len(windows)} prose passages (Lukkinen rev2)...")
            sc_r2 = _score_lukkinen_windows(
                window_texts,
                b_luk_r2,
                center_logit=LUKKINEN_PUBLISHED_THR_AI["deberta-base-rev2"],
                scale=1.0,
            )
            d_r2: Dict[int, List[float]] = {}
            for (sids, _), sc in zip(windows, sc_r2):
                for sid in sids:
                    d_r2.setdefault(sid, []).append(sc)
            neural_model_scores.append((1.0, d_r2))

        _progress(26, "Loading GPTTrace Ettin-150M ONNX detector...")
        b_gpt = _load_gpttrace_onnx()
        if b_gpt is not None:
            engines_used.append(f"neural:{GPTTRACE_ONNX_REPO}")
            _progress(31, f"Scoring {len(windows)} prose passages (GPTTrace Ettin-150M)...")
            sc_gpt = _score_gpttrace_onnx_windows(window_texts, b_gpt)
            d_gpt: Dict[int, List[float]] = {}
            for (sids, _), sc in zip(windows, sc_gpt):
                for sid in sids:
                    d_gpt.setdefault(sid, []).append(sc)
            neural_model_scores.append((1.0, d_gpt))

    # Engine 3 & 4 (Deep/Ultra): Lukkinen v2 + v3 (completing Lukkinen's published 3-member <=1%-FPR OR-ensemble)
    if mode in ("deep", "ultra"):
        for submodel, pct_start, pct_score in (
            ("deberta-base-v2", 36, 40),
            ("deberta-base-v3", 45, 49),
        ):
            _progress(pct_start, f"Loading Academic DeBERTa-v3 detector (Lukkinen {submodel.split('-')[-1]})...")
            b_luk_sub = _load_lukkinen_deberta(submodel)
            if b_luk_sub is not None:
                engines_used.append(f"neural:{LUKKINEN_REPO}/{submodel}")
                _progress(pct_score, f"Scoring {len(windows)} prose passages (Lukkinen {submodel.split('-')[-1]})...")
                sc_sub = _score_lukkinen_windows(
                    window_texts,
                    b_luk_sub,
                    center_logit=LUKKINEN_PUBLISHED_THR_AI[submodel],
                    scale=1.0,
                )
                d_sub: Dict[int, List[float]] = {}
                for (sids, _), sc in zip(windows, sc_sub):
                    for sid in sids:
                        d_sub.setdefault(sid, []).append(sc)
                neural_model_scores.append((1.0, d_sub))

    # Engine 5 (Ultra Mode): SuperAnnotate RoBERTa-large (calibrated strictly at p=0.72 -> 0.50 cutoff)
    if mode == "ultra":
        _progress(52, "Loading SuperAnnotate RoBERTa-large academic detector...")
        b_sa = _load_superannotate_roberta()
        if b_sa is not None:
            engines_used.append(f"neural:{SUPERANNOTATE_REPO}")
            _progress(55, f"Scoring {len(windows)} prose passages (SuperAnnotate)...")
            raw_sa = _score_superannotate_windows(window_texts, b_sa)
            sc_sa = [_sigmoid((p - 0.72) / 0.08) for p in raw_sa]
            d_sa: Dict[int, List[float]] = {}
            for (sids, _), sc in zip(windows, sc_sa):
                for sid in sids:
                    d_sa.setdefault(sid, []).append(sc)
            neural_model_scores.append((1.0, d_sa))

    # Offline fallback only if Lukkinen & SuperAnnotate weights are missing
    if mode in ("balanced", "deep", "ultra") and not neural_model_scores:
        b_fake = _load_seq_classifier(FAKESPOT_ROBERTA_MODEL) or _load_seq_classifier(FALLBACK_ROBERTA_MODEL)
        if b_fake is not None:
            engines_used.append(f"neural:{b_fake[3]}")
            sc_fb = _cached_seq_scores(b_fake, window_texts)
            d_fb: Dict[int, List[float]] = {}
            for (sids, _), sc in zip(windows, sc_fb):
                for sid in sids:
                    d_fb.setdefault(sid, []).append(sc)
            neural_model_scores.append((1.0, d_fb))

    # Engine 4: Zero-Shot Causal LM Forensics (DistilGPT-2 Perplexity, GLTR & Fast-DetectGPT Curvature)
    if mode in ("deep", "ultra") or (mode == "balanced" and not neural_model_scores):
        _progress(58, "Computing DistilGPT-2 Perplexity, GLTR & Fast-DetectGPT Curvature...")
        lm_bundle = _load_causal_lm()
        if lm_bundle is not None:
            engines_used.append(f"causal_lm:{DEFAULT_LM_MODEL}+FastDetectGPT")
            for sids, w_text in windows:
                ppl, top100, curv, lm_prob = _cached_lm_score(w_text, lm_bundle)
                for sid in sids:
                    lm_per_sent.setdefault(sid, []).append((ppl, top100, curv, lm_prob))

    _progress(62, "Fusing multi-engine AI probabilities...")

    # Compute local paragraph-level sentence-length burstiness (CV) — key QuillBot v7.1 & GPTZero signal!
    para_sents_map: Dict[int, List[int]] = {}
    for s in qualifying:
        para_sents_map.setdefault(s.paragraph_id, []).append(s.word_count)
    para_cv_map: Dict[int, float] = {}
    for pid, w_lens in para_sents_map.items():
        if len(w_lens) >= 3:
            para_cv_map[pid] = round(float(np.std(w_lens) / max(1.0, float(np.mean(w_lens)))), 3)
        else:
            para_cv_map[pid] = burstiness_cv

    sentence_results: List[SentenceAIResult] = []
    all_ppls: List[float] = []
    all_top100s: List[float] = []
    all_curvs: List[float] = []

    for s in doc.sentences:
        if not s.qualifies_for_ai:
            sentence_results.append(
                SentenceAIResult(
                    sentence_id=s.id,
                    page=s.page,
                    text=s.text,
                    word_count=s.word_count,
                    qualifies=False,
                    ai_probability=0.0,
                    label="excluded",
                )
            )
            continue

        local_cv = para_cv_map.get(s.paragraph_id, burstiness_cv)
        stylo_score, signals = _compute_stylometry_sentence(s, min(burstiness_cv, local_cv), doc_ttr)
        if local_cv < 0.24 and len(para_sents_map.get(s.paragraph_id, [])) >= 4:
            stylo_score = min(0.95, round(stylo_score + 0.04, 4))
            if not any("burstiness" in sg.lower() for sg in signals):
                signals.append(f"Uniform paragraph sentence pacing (local CV={local_cv:.2f})")

        # Exact OR-ensemble semantics: each ensemble member is pre-calibrated to its <=1%-FPR thr_ai
        # cutoff (prob = 0.50), so any strong detection flags the passage without vetoing across genres.
        n_val: Optional[float] = None
        if neural_model_scores:
            vals_only: List[float] = []
            for _, d_m in neural_model_scores:
                vals = d_m.get(s.id)
                if vals:
                    vals_only.append(float(np.mean(vals)))
            if vals_only:
                n_val = round(max(vals_only), 4)

        l_scores = lm_per_sent.get(s.id)
        lm_val: Optional[float] = None
        ppl_val: Optional[float] = None
        top100_val: Optional[float] = None
        curv_val: Optional[float] = None

        if l_scores:
            ppl_val = round(float(np.mean([x[0] for x in l_scores])), 2)
            top100_val = round(float(np.mean([x[1] for x in l_scores])), 3)
            curv_val = round(float(np.mean([x[2] for x in l_scores])), 2)
            lm_val = round(float(np.mean([x[3] for x in l_scores])), 4)
            all_ppls.append(ppl_val)
            all_top100s.append(top100_val)
            all_curvs.append(curv_val)
            if ppl_val < 36.0:
                signals.append(f"Low LM perplexity ({ppl_val})")
            if top100_val > 0.85:
                signals.append(f"High GLTR top-100 token concentration ({int(top100_val * 100)}%)")
            if curv_val > -1.2:
                signals.append(f"High Fast-DetectGPT curvature ({curv_val:+.2f})")

        # Zero-inflation fusion: calibrated neural OR-ensemble directly drives probability;
        # stylometry and DistilGPT-2 LM metrics remain in signals/document_metrics and act as fast/offline fallback.
        if n_val is not None:
            fused = n_val
        elif lm_val is not None:
            fused = 0.55 * lm_val + 0.45 * stylo_score
        else:
            fused = stylo_score

        # Table rows (not part of prose windows) remain conservatively low unless explicitly flagged
        if s.section == "table" and n_val is None:
            fused = min(fused, 0.25)

        fused = round(max(0.0, min(1.0, fused)), 4)

        if fused >= 0.65:
            lbl = "ai_generated"
            if n_val is not None and n_val >= 0.65:
                signals.insert(0, f"Academic DeBERTa + GPTTrace neural ensemble high AI likelihood ({int(n_val * 100)}%)")
        elif fused >= 0.50:
            lbl = "ai_paraphrased"
            if n_val is not None and n_val >= 0.50:
                signals.insert(0, f"Academic DeBERTa + GPTTrace neural ensemble AI/revised signal ({int(n_val * 100)}%)")
        elif fused >= 0.30:
            lbl = "low_ai_signal"
            signals.insert(0, f"Mild AI probability signal ({int(fused * 100)}%) — below high-confidence cutoff")
        else:
            lbl = "human"

        sentence_results.append(
            SentenceAIResult(
                sentence_id=s.id,
                page=s.page,
                text=s.text,
                word_count=s.word_count,
                qualifies=True,
                ai_probability=fused,
                label=lbl,
                neural_score=n_val,
                lm_score=lm_val,
                perplexity=ppl_val,
                gltr_top100_ratio=top100_val,
                fast_detect_curvature=curv_val,
                stylometry_score=stylo_score,
                signals=signals,
            )
        )

    prose_sid_set = {s.id for s in prose_qual}
    denom_words = max(1, sum(r.word_count for r in sentence_results if r.qualifies and r.sentence_id in prose_sid_set))

    ai_gen_words = sum(r.word_count for r in sentence_results if r.label == "ai_generated")
    ai_para_words = sum(r.word_count for r in sentence_results if r.label == "ai_paraphrased")
    ai_low_words = sum(r.word_count for r in sentence_results if r.label == "low_ai_signal")

    ai_gen_pct = round(min(100.0, (ai_gen_words / denom_words) * 100.0), 1)
    ai_para_pct = round(min(100.0, (ai_para_words / denom_words) * 100.0), 1)
    ai_low_pct = round(min(100.0, (ai_low_words / denom_words) * 100.0), 1)

    qual_results = [r for r in sentence_results if r.qualifies and r.sentence_id in prose_sid_set]
    raw_weighted_prob = (
        sum(r.ai_probability * r.word_count for r in qual_results) / denom_words
    )
    raw_ai_signal_pct = round(raw_weighted_prob * 100.0, 1)

    flagged_ai_pct = round(min(100.0, ai_gen_pct + ai_para_pct), 1)
    combined_ai_pct = flagged_ai_pct
    human_pct = round(max(0.0, 100.0 - combined_ai_pct), 1)

    if combined_ai_pct < 1.0:
        turnitin_display = "0%"
    elif combined_ai_pct < 20.0:
        turnitin_display = "*%"
    else:
        turnitin_display = f"{round(combined_ai_pct)}%"

    api_key = get_gemini_api_key(gemini_api_key)
    gemini_audit = None
    if enable_gemini_critic and api_key:
        _progress(66, "Running Gemini Forensic Critic & Revision Coach...")
        prose_sample = " ".join(s.text for s in prose_qual)
        gemini_audit = _run_gemini_forensic_audit(prose_sample, api_key)
        if gemini_audit:
            engines_used.append("llm:gemini-forensic-critic")

    confidence = "high" if len(engines_used) >= 3 else ("moderate" if len(engines_used) == 2 else "offline_stylometry")

    return {
        "overall_ai_percent": combined_ai_pct,
        "flagged_ai_percent": flagged_ai_pct,
        "raw_ai_signal_percent": raw_ai_signal_pct,
        "ai_generated_percent": ai_gen_pct,
        "ai_paraphrased_percent": ai_para_pct,
        "ai_low_signal_percent": ai_low_pct,
        "human_percent": human_pct,
        "turnitin_display": turnitin_display,
        "confidence": confidence,
        "qualifying_words": qual_words,
        "engines_used": engines_used,
        "document_metrics": {
            "mean_sentence_length": round(mean_len, 1),
            "burstiness_cv": burstiness_cv,
            "lexical_diversity_ttr": doc_ttr,
            "avg_perplexity": round(float(np.mean(all_ppls)), 2) if all_ppls else None,
            "avg_gltr_top100": round(float(np.mean(all_top100s)), 3) if all_top100s else None,
            "avg_fast_detect_curvature": round(float(np.mean(all_curvs)), 2) if all_curvs else None,
            "sliding_windows_analyzed": len(windows),
        },
        "sentences": [r.to_dict() for r in sentence_results],
        "gemini_audit": gemini_audit,
    }
