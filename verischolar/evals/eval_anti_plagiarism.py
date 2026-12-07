"""
Quantitative Evaluation Suite for VeriScholar Scholarly Anti-Plagiarism Engine.

Tests:
  1. WQU MLA 9th In-Text Citations (1, 2, 3+ authors, organization, no-page).
  2. WQU MLA 9th Reference Formats (Book, Ebook, Journal, Open-Access Journal, YouTube).
  3. Direct Quote & Citation Sandwich integration.
  4. WQU Bell & Blanchflower Closed-Book Paraphrase + <=3-word LCS Gate + Google Test.
  5. Document Originality, Patchwriting, TEAT & Citation Consistency Audit (including false-positive guard).
  6. Cross-Source Literature Synthesis.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.anti_plagiarism import (
    audit_citation_reference_pairing,
    audit_document_originality,
    build_citation_sandwich,
    build_direct_quote_integration,
    check_paraphrase_overlap,
    format_all_citations,
    format_mla_in_text,
    format_mla_reference,
    paraphrase_scholarly_closed_book,
    synthesize_multiple_sources,
)
from app.plagiarism_engine import _IN_TEXT_CITATION_RE


BELL_BLANCHFLOWER_EXCERPT = (
    "Youth unemployment also has particularly adverse social impacts. Higher unemployment is associated with "
    "increases in burglaries, thefts and drug offences. Kahn (2010) has shown that graduating from college "
    "during a recession has large, negative and persistent effects on wages. Lifetime earnings are substantially "
    "lower than they would have been if the graduate had entered the labour market in good times. "
    "Mroz and Savage (2006) find that a six month spell of unemployment at age 22 results in an 8 per cent lower "
    "wage at 23 and even at ages 30 and 31, wages are 2-3 per cent lower than they otherwise would have been."
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    args = parser.parse_args()
    force_offline = (args.mode == "offline")
    failures = 0

    print(f"=== VeriScholar Anti-Plagiarism Eval (mode={args.mode}) ===", flush=True)

    # 1. Exact WQU MLA 9th In-Text Citations
    c1 = format_mla_in_text(authors="Hughes", page="50")
    c2 = format_mla_in_text(authors="Hughes and Throughton", page="102")
    c3 = format_mla_in_text(authors="Hughes, Clayman, and Fridson", page="234")
    c4 = format_mla_in_text(organization="U.S. Department of Labor", page="109")
    c5 = format_mla_in_text(organization="U.S. Department of Labor")
    mla_in_ok = (
        c1 == "(Hughes 50)"
        and c2 == "(Hughes and Throughton 102)"
        and c3 == "(Hughes et al. 234)"
        and c4 == "(U.S. Department of Labor 109)"
        and c5 == "(U.S. Department of Labor)"
    )
    if not mla_in_ok:
        failures += 1
    print(f"[{'PASS' if mla_in_ok else 'FAIL'}] mla_in_text        | {c1} | {c2} | {c3} | {c4} | {c5}", flush=True)

    # 2. MLA Regex False-Positive Guard
    fp_check = not bool(_IN_TEXT_CITATION_RE.search("As shown (Figure 2) and (Table 1) and (Page 3) in the draft."))
    tp_check = bool(_IN_TEXT_CITATION_RE.search("Monetary policy shifts pricing (Hughes 50) and credit risk (Hughes et al. 234)."))
    regex_ok = fp_check and tp_check
    if not regex_ok:
        failures += 1
    print(f"[{'PASS' if regex_ok else 'FAIL'}] mla_regex_guard    | fp_clean={fp_check} tp_detected={tp_check}", flush=True)

    # 3. Exact WQU MLA 9th References (Book, Ebook, Journal, Open-Access Journal, YouTube)
    r_book = format_mla_reference(
        title="Too Big to Fail",
        authors="Sorkin, Andrew Ross",
        publisher="Penguin Books",
        year="2010",
        source_type="book",
    )
    r_ebook = format_mla_reference(
        title="Reinforcement Learning: An Introduction",
        authors="Sutton, Richard S., and Andrew G. Barto",
        publisher="MIT Press",
        year="2018",
        url="http://incompleteideas.net/sutton/book/the-book.html",
        source_type="ebook",
    )
    r_jour = format_mla_reference(
        title="The Flash Crash: A Review",
        authors="Akansu, Ali",
        container="Journal of Capital Market Studies",
        volume="1",
        issue="1",
        year="2017",
        pages="89–100",
        url="https://www.emerald.com/insight/content/doi/10.1108/JCMS-10-2017-001/full/html",
        source_type="journal",
    )
    r_oa = format_mla_reference(
        title="The Use of Critical Thinking to Identify Fake News",
        authors="Hattingh, Marié, et al.",
        container="Responsible Design, Implementation and Use of Information and Communication Technology",
        year="2020",
        pages="235–246",
        url="https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7134234/",
        source_type="journal",
    )
    r_yt = format_mla_reference(
        title="Characteristic Functions Introduction",
        authors="Ben Lambert",
        upload_date="18 June 2013",
        url="https://www.youtube.com/watch?v=mYhca1p26n4",
        source_type="youtube",
    )
    refs_ok = (
        "*Too Big to Fail*. Penguin Books, 2010." in r_book
        and "http://incompleteideas.net/sutton/book/the-book.html." in r_ebook
        and "vol. 1, no. 1, 2017, pp. 89–100" in r_jour
        and "vol." not in r_oa and "no." not in r_oa
        and "*YouTube*, 18 June 2013" in r_yt
    )
    if not refs_ok:
        failures += 1
    print(f"[{'PASS' if refs_ok else 'FAIL'}] mla_references     | book/ebook/journal/open_access/youtube OK", flush=True)

    # 4. Direct Quote & Citation Sandwich
    dq = build_direct_quote_integration(
        "The principles of supply and demand dictate how the injections of money cause the price cost of money to decrease",
        authors="Hughes",
        page="65",
        style="mla",
    )
    sw = build_citation_sandwich(
        "Directors often side with corporate managers instead of shareholders. That perceived bias weakens board oversight.",
        authors="Clayman, Fridson, and Throughton",
        page="10",
        style="mla",
    )
    int_ok = ('According to Hughes, "the principles' in dq and '(65).' in dq and "Clayman et al." in sw and "(Clayman et al. 10)." in sw)
    if not int_ok:
        failures += 1
    print(f"[{'PASS' if int_ok else 'FAIL'}] quote_and_sandwich | dq={dq[:55]}... | sw_tail={sw[-25:]}", flush=True)

    # 5. Overlap Detector Gate Sanity (copy should fail; distinct paraphrase should pass)
    ov_bad = check_paraphrase_overlap(
        "Youth unemployment also has particularly adverse social impacts on urban communities.",
        BELL_BLANCHFLOWER_EXCERPT,
    )
    ov_good = check_paraphrase_overlap(
        "Young people who lose work early in adulthood face lasting wage penalties and social harm.",
        BELL_BLANCHFLOWER_EXCERPT,
    )
    ov_gate_ok = (not ov_bad["passes_wqu_3word_rule"] and ov_bad["max_consecutive_words"] >= 7 and ov_good["passes_wqu_3word_rule"])
    if not ov_gate_ok:
        failures += 1
    print(f"[{'PASS' if ov_gate_ok else 'FAIL'}] lcs_3word_gate     | copy_max={ov_bad['max_consecutive_words']}w (pass={ov_bad['passes_wqu_3word_rule']}) | para_max={ov_good['max_consecutive_words']}w (pass={ov_good['passes_wqu_3word_rule']})", flush=True)

    # 6. Closed-Book Paraphrasing on Bell & Blanchflower
    para_res = paraphrase_scholarly_closed_book(
        source_text=BELL_BLANCHFLOWER_EXCERPT,
        authors="Bell, David N.F., and David G. Blanchflower",
        year="2011",
        page="5",
        source_title="Young People and the Great Recession",
        citation_style="mla",
        use_citation_sandwich=True,
        run_google_test=(not force_offline),
        force_offline=force_offline,
    )
    ov_cb = para_res["overlap_check"]
    cb_ok = (
        len(para_res["atomic_notes"]) >= 2
        and para_res["facts_preserved"]
        and "(Bell and Blanchflower 5)" in para_res["final_text"]
        and (ov_cb["passes_wqu_3word_rule"] if not force_offline else ov_cb["max_consecutive_words"] <= 8)
    )
    if not cb_ok:
        failures += 1
    gt_note = para_res["google_test"]["note"][:60] if para_res.get("google_test") else "skipped"
    print(
        f"[{'PASS' if cb_ok else 'FAIL'}] closed_book_bell   | notes={len(para_res['atomic_notes'])} max_overlap={ov_cb['max_consecutive_words']}w "
        f"3w_pass={ov_cb['passes_wqu_3word_rule']} facts={para_res['facts_preserved']} AI={para_res['ai_percent']}% prov={para_res['provider_used']} | gt={gt_note}",
        flush=True,
    )

    # 7. Document Originality Audit (Mixed styles + Patchwriting + TEAT Evidence-Dump)
    synthetic_job = {
        "document": {
            "full_text": (
                "Youth unemployment has adverse social impacts (Hughes 50). Lifetime earnings are substantially lower [1].\n\n"
                "Lockdowns altered household spending across income tiers (Smith, 2021). This finding suggests policymakers must target direct liquidity relief to lower-income households."
            ),
            "sentences": [
                {"id": 0, "text": "Youth unemployment has adverse social impacts (Hughes 50).", "page": 1, "section": "prose", "paragraph_id": 0, "word_count": 8, "is_quote": False, "qualifies_for_plagiarism": True},
                {"id": 1, "text": "Lifetime earnings are substantially lower [1].", "page": 1, "section": "prose", "paragraph_id": 0, "word_count": 6, "is_quote": False, "qualifies_for_plagiarism": True},
                {"id": 2, "text": "Lockdowns altered household spending across income tiers (Smith, 2021).", "page": 1, "section": "prose", "paragraph_id": 1, "word_count": 9, "is_quote": False, "qualifies_for_plagiarism": True},
                {"id": 3, "text": "This finding suggests policymakers must target direct liquidity relief to lower-income households.", "page": 1, "section": "prose", "paragraph_id": 1, "word_count": 12, "is_quote": False, "qualifies_for_plagiarism": True},
            ],
            "paragraphs": [
                {"id": 0, "page": 1, "section": "prose", "text": "Youth unemployment has adverse social impacts (Hughes 50). Lifetime earnings are substantially lower [1].", "sentence_ids": [0, 1], "word_count": 14},
                {"id": 1, "page": 1, "section": "prose", "text": "Lockdowns altered household spending across income tiers (Smith, 2021). This finding suggests policymakers must target direct liquidity relief to lower-income households.", "sentence_ids": [2, 3], "word_count": 21},
            ],
        },
        "plagiarism_result": {
            "sentence_matches": [
                {"sentence_id": 0, "source_id": "s1", "matched_words": 7, "match_type": "exact", "citation_group": "missing_quotations", "source_excerpt": "Youth unemployment also has particularly adverse social impacts."},
                {"sentence_id": 1, "source_id": "s2", "matched_words": 5, "match_type": "exact", "citation_group": "missing_quotations", "source_excerpt": "Lifetime earnings are substantially lower than they would have been."},
            ],
        },
    }
    aud = audit_document_originality(job=synthetic_job)
    aud_ok = (
        aud["citation_audit"]["mixed_styles_detected"] is True
        and aud["citation_audit"]["has_reference_section"] is False
        and len(aud["overlap_violations"]) >= 1
        and len(aud["prioritized_action_plan"]) >= 2
    )
    if not aud_ok:
        failures += 1
    print(
        f"[{'PASS' if aud_ok else 'FAIL'}] originality_audit  | ratio={aud['source_material_ratio_percent']}% mixed={aud['citation_audit']['mixed_styles_detected']} "
        f"ov_viol={len(aud['overlap_violations'])} teat_warn={len(aud['teat_warnings'])}",
        flush=True,
    )

    # 8. Cross-Source Synthesis
    syn = synthesize_multiple_sources(
        sources=[
            {"text": "College graduates entering recessions earn lower wages for over a decade.", "authors": "Kahn", "year": "2010", "page": "42", "title": "Recession Careers"},
            {"text": "Early adult unemployment lowers future employment odds and creates lasting wage penalties.", "authors": "Mroz and Savage", "year": "2006", "page": "19", "title": "Youth Scarring"},
        ],
        thesis_claim="Entering the labor market during an economic downturn leaves persistent earnings scars on young workers.",
        style="mla",
        force_offline=force_offline,
    )
    syn_ok = bool(syn["synthesized_paragraph"]) and len(syn["references"]) == 2
    if not syn_ok:
        failures += 1
    print(f"[{'PASS' if syn_ok else 'FAIL'}] cross_synthesis    | refs={len(syn['references'])} 3w_pass={syn['all_pass_wqu_3word_rule']} prov={syn['provider_used']}", flush=True)

    # 9. MLA Source Code Citation (auto & explicit)
    r_code = format_mla_reference(
        title="VeriScholar Risk Engine",
        authors="WorldQuant Labs",
        year="2026",
        url="https://github.com/wqu-labs/verischolar-risk",
        version="2.1.0",
        source_type="code",
    )
    c_code = format_all_citations(
        title="VeriScholar Risk Engine",
        authors="WorldQuant Labs",
        year="2026",
        url="https://github.com/wqu-labs/verischolar-risk",
        version="2.1.0",
    )
    code_ok = (
        "*VeriScholar Risk Engine*" in r_code
        and "version 2.1.0" in r_code
        and "*GitHub*" in r_code
        and "https://github.com/wqu-labs/verischolar-risk" in c_code["mla_reference"]
    )
    if not code_ok:
        failures += 1
    print(f"[{'PASS' if code_ok else 'FAIL'}] mla_source_code    | {r_code[:72]}...", flush=True)

    # 10. Two-Part In-Text <-> Works Cited Pairing & Alphabetical Check
    broken_paper = (
        "Inflation shifts purchasing power across households (Hughes 50). "
        "Systemic banking risk rose sharply (Sorkin 14).\n\n"
        "Works Cited\n"
        'Akansu, Ali. "The Flash Crash: A Review." *Journal of Capital Market Studies*, 2017.\n'
        'Hughes, John. *Macro Credit Dynamics*. Academic Press, 2020.'
    )
    clean_paper = (
        'Flash crashes destabilize liquidity (Akansu 89), while rate hikes curb demand (Hughes 50).\n\n'
        "Works Cited\n"
        'Akansu, Ali. "The Flash Crash: A Review." *Journal of Capital Market Studies*, 2017.\n'
        'Hughes, John. *Macro Credit Dynamics*. Academic Press, 2020.'
    )
    p_bad = audit_citation_reference_pairing(broken_paper)
    p_clean = audit_citation_reference_pairing(clean_paper)
    pair_ok = (
        "sorkin" in p_bad["orphan_in_text_citations"]
        and len(p_bad["uncited_references"]) == 1
        and p_bad["alphabetical_order_ok"] is True
        and p_bad["two_part_rule_passed"] is False
        and p_clean["two_part_rule_passed"] is True
        and p_clean["alphabetical_order_ok"] is True
        and p_clean["matched_count"] == 2
    )
    if not pair_ok:
        failures += 1
    print(
        f"[{'PASS' if pair_ok else 'FAIL'}] two_part_pairing   | orphans={p_bad['orphan_in_text_citations']} uncited={len(p_bad['uncited_references'])} clean_ok={p_clean['two_part_rule_passed']}",
        flush=True,
    )

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
