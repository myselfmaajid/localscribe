"""
Quantitative Evaluation Suite for VeriScholar WQU Academic Writing Style Engine.

Tests:
  1. MLA Title Case conversions & preservation of acronyms/mixed-case terms.
  2. Passive Voice detection (actor_unknown vs by-agent vs active vs adjectival exclusions).
  3. Introduction 3-part check, Conclusion mirroring, Headings Rule of 2 & Metadiscourse balance.
  4. Mechanics (UK->US spelling, serial comma, colon incomplete clause, quote+cite period, !/..., double space, acronyms, contractions).
  5. Quote-preserving Auto-Polisher (score jump + untouched direct quote + Works Cited intact).
  6. Full 9-point Academic Writing Audit (sloppy vs WQU graduate-ready essay).
  7. Index.html dedupe check (single openAiPolicyModal & single openWritingAuditModal).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.academic_writing_engine import (
    audit_academic_writing,
    audit_grammar_and_mechanics,
    audit_organization_and_structure,
    detect_passive_voice,
    is_title_case,
    polish_academic_writing,
    to_mla_title_case,
)


def main() -> int:
    failures = 0
    print("=== VeriScholar WQU Academic Writing Eval ===", flush=True)

    # 1. Title Case
    tc1 = to_mla_title_case("the securitization transformation")
    tc2 = to_mla_title_case("practical methods of financial engineering and risk management")
    tc3 = to_mla_title_case("CryptoKitty genome mapping in MBS markets")
    tc_ok = (
        tc1 == "The Securitization Transformation"
        and tc2 == "Practical Methods of Financial Engineering and Risk Management"
        and tc3 == "CryptoKitty Genome Mapping in MBS Markets"
        and is_title_case("The Securitization Transformation") is True
        and is_title_case("The securitization transformation") is False
    )
    if not tc_ok:
        failures += 1
    print(f"[{'PASS' if tc_ok else 'FAIL'}] title_case           | '{tc1}' | '{tc3}'", flush=True)

    # 2. Passive Voice
    pv_text = (
        "The price of goods has been drastically impacted. "
        "Empirical yields were examined by researchers. "
        "Inflation directly reduces consumer purchasing power across households. "
        "Analysts are interested in tail risk and credit spreads."
    )
    pv = detect_passive_voice(pv_text)
    pv_ok = (
        pv["passive_sentence_count"] == 2
        and pv["actor_unknown_count"] == 1
        and pv["instances"][0]["type"] == "actor_unknown"
        and pv["instances"][1]["type"] == "attributed_by_agent"
    )
    if not pv_ok:
        failures += 1
    print(
        f"[{'PASS' if pv_ok else 'FAIL'}] passive_voice        | count={pv['passive_sentence_count']}/{pv['total_prose_sentences']} actor_unknown={pv['actor_unknown_count']}",
        flush=True,
    )

    # 3. Introduction, Conclusion, Headings Rule of 2 & Metadiscourse
    org_text = (
        "Mortgage-backed securities, specifically sub-prime debt securitization, played an integral role in the Global Financial Crisis. "
        "First, I will explain what a mortgage-backed security is and how it works. "
        "Then, I will examine its destabilizing market role. "
        "This research can help illuminate how regulations stabilize the financial system during turbulence.\n\n"
        "# Credit Risk\n"
        "## Capacity\nBorrowers require stable cashflows to service coupon obligations.\n"
        "## Capital\nLenders inspect net equity buffers before extending credit.\n"
        "# Mortgage-Backed Securities\nPooling mortgages transforms illiquid loans into tradable tranches.\n"
        "# Conclusion\n"
        "In this assignment, we first explained credit fundamentals and then examined securitization risk. "
        "Overall, transparent tranche underwriting has major implications for systemic regulatory oversight and market stability."
    )
    org = audit_organization_and_structure(org_text)
    lone_heading_org = audit_organization_and_structure("# Only One Heading\nShort body sentence without conclusion heading.")
    org_ok = (
        org["introduction"]["passes"] is True
        and org["conclusion"]["has_conclusion_heading"] is True
        and org["conclusion"]["mirrors_introduction"] is True
        and len(org["rule_of_2_violations"]) == 0
        and len(lone_heading_org["rule_of_2_violations"]) == 1
    )
    if not org_ok:
        failures += 1
    print(
        f"[{'PASS' if org_ok else 'FAIL'}] intro_conc_headings  | intro_pass={org['introduction']['passes']} conc_head={org['conclusion']['has_conclusion_heading']} rule2_ok={len(lone_heading_org['rule_of_2_violations'])==1}",
        flush=True,
    )

    # 4. Grammar & Mechanics
    bad_mech_txt = (
        "In this forum post covers: economics, finance and mathematics! "
        "We summarise how labour models behave...  Second sentence after double space. "
        "Hughes wrote that \"demand shifts prices.\" (Hughes 54) "
        "It's true that VAR predicts losses well."
    )
    mech = audit_grammar_and_mechanics(bad_mech_txt)
    mech_ok = (
        len(mech["american_spelling_issues"]) >= 2
        and len(mech["serial_comma_misses"]) >= 1
        and len(mech["colon_incomplete_clause"]) >= 1
        and len(mech["quote_citation_punctuation_issues"]) >= 1
        and mech["exclamation_points_count"] >= 1
        and mech["ellipses_count"] >= 1
        and mech["double_spaces_count"] >= 1
        and len(mech["contractions"]) >= 1
        and "VAR" in mech["undefined_acronyms"]
    )
    if not mech_ok:
        failures += 1
    print(
        f"[{'PASS' if mech_ok else 'FAIL'}] mechanics_checks     | total_issues={mech['total_issues']} uk={len(mech['american_spelling_issues'])} undef_ac={mech['undefined_acronyms']}",
        flush=True,
    )

    # 5. Quote-Preserving Auto-Polisher
    dirty_doc = (
        "# the securitization transformation\n\n"
        "First, we summarise labour dynamics using mortgage-backed securities (MBS).  However, credit spreads widen sharply! "
        "As the UK report noted, \"total labour costs rose 5 per cent\" (Hughes 54).  "
        "Hughes also added that \"risk controls matter.\" (Hughes 55) "
        "It's critical to stabilize MBS markets...\n\n"
        "# Conclusion\n\n"
        "In this assignment, we provided an analysis of labour and securitisation impacts on financial stability.\n\n"
        "Works Cited\n"
        "Hughes, John. \"UK Labour Markets.\" Journal of Finance, 2020."
    )
    pol = polish_academic_writing(dirty_doc)
    pol_ok = (
        "# The Securitization Transformation" in pol["polished_text"]
        and '"total labour costs rose 5 per cent"' in pol["polished_text"]  # quote preserved verbatim!
        and "we summarize labor dynamics" in pol["polished_text"]
        and '"risk controls matter" (Hughes 55).' in pol["polished_text"]
        and "It is critical to stabilize" in pol["polished_text"]
        and '"UK Labour Markets."' in pol["polished_text"]  # Works Cited preserved verbatim!
        and "!" not in pol["polished_text"]
        and "  " not in pol["polished_text"].split("Works Cited")[0]
        and pol["after_score"] >= pol["before_score"]
        and pol["changes_count"] >= 5
    )
    if not pol_ok:
        failures += 1
    print(
        f"[{'PASS' if pol_ok else 'FAIL'}] auto_polisher        | score={pol['before_score']}%->{pol['after_score']}% changes={pol['changes_count']}",
        flush=True,
    )

    # 6. Full Audit: Sloppy vs WQU Graduate-Ready
    bad_audit = audit_academic_writing(raw_text=bad_mech_txt + "\n\nScores were updated. Rates were lowered.")
    good_audit = audit_academic_writing(raw_text=org_text)
    aud_ok = (
        bad_audit["writing_score"] < 55.0
        and bad_audit["fail_count"] >= 3
        and good_audit["writing_score"] >= 85.0
        and good_audit["grade_band"] == "GRADUATE_READY"
    )
    if not aud_ok:
        failures += 1
    print(
        f"[{'PASS' if aud_ok else 'FAIL'}] full_audit_compare   | bad={bad_audit['writing_score']}% ({bad_audit['grade_band']}) | good={good_audit['writing_score']}% ({good_audit['grade_band']})",
        flush=True,
    )

    # 7. Index.html dedupe check
    idx_src = (ROOT_DIR / "app" / "static" / "index.html").read_text(encoding="utf-8")
    n_ai_pol = idx_src.count("async function openAiPolicyModal(")
    n_wrt = idx_src.count("async function openWritingAuditModal(")
    idx_ok = (n_ai_pol == 1 and n_wrt == 1)
    if not idx_ok:
        failures += 1
    print(f"[{'PASS' if idx_ok else 'FAIL'}] index_html_dedupe    | openAiPolicyModal={n_ai_pol} openWritingAuditModal={n_wrt}", flush=True)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
