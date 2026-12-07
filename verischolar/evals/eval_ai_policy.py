"""
Quantitative Evaluation Suite for VeriScholar WQU Academic AI Policy & Fact Grounding Engine.

Tests:
  1. Source Authority Tiering (Tier 1 DOI/Peer-Reviewed vs Tier 2 Edu/Gov/Book vs Tier 3 Blogs/AI).
  2. AI Disclosure Formats (ChatGPT + DeepSeek across MLA/APA/Chicago/Vancouver + WQU Advantage Footnote).
  3. Critical-Thinking Depth Analyzer (Passive summary -> Socratic prompts; deep critique/application >= 60).
  4. Verbatim AI Copy-Paste Gate (copied AI draft fails <=3-word gate; fresh draft passes).
  5. Full 8-Point WQU AI Policy Audit (non-compliant risk detection vs compliant report).
  6. Peer-Reviewed Claim Grounder (offline claim extraction; live OpenAlex/CrossRef/Europe PMC verification).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai_policy_engine import (
    analyze_critical_thinking_depth,
    audit_ai_policy_compliance,
    classify_source_authority,
    generate_ai_disclosure_bundle,
    ground_and_verify_claims,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    args = parser.parse_args()
    force_offline = (args.mode == "offline")
    failures = 0

    print(f"=== VeriScholar WQU AI Policy Eval (mode={args.mode}) ===", flush=True)

    # 1. Source Authority Tiering
    t1 = classify_source_authority(url="https://doi.org/10.1093/qje/qjv001", provider="CrossRef Journal", title="Recession Grads")
    t2 = classify_source_authority(url="https://www.imf.org/en/Publications/WEO", title="World Economic Outlook")
    t3 = classify_source_authority(url="https://medium.com/@author/market-note", title="My Investing Blog")
    auth_ok = (
        t1["tier"] == "tier_1_peer_reviewed" and t1["authoritative"] is True
        and t2["tier"] == "tier_2_academic_gov_book" and t2["authoritative"] is True
        and t3["tier"] == "tier_3_unverified_web" and t3["authoritative"] is False
    )
    if not auth_ok:
        failures += 1
    print(f"[{'PASS' if auth_ok else 'FAIL'}] authority_tiers      | T1={t1['tier']} | T2={t2['tier']} | T3={t3['tier']}", flush=True)

    # 2. AI Disclosure Bundle
    disc_gpt = generate_ai_disclosure_bundle(
        tool_name="ChatGPT",
        model_version="GPT-4o",
        prompt_summary="Outline corporate valuation frameworks and compare DCF assumptions",
        advantage_category="info_triage_accuracy",
        citation_style="mla",
    )
    disc_ds = generate_ai_disclosure_bundle(
        tool_name="DeepSeek",
        model_version="DeepSeek-R1",
        prompt_summary="Summarize empirical yield curve studies",
        advantage_category="outline_structuring",
        citation_style="apa",
    )
    disc_ok = (
        "https://chatgpt.com" in disc_gpt["mla_reference"]
        and "AI Use Disclosure (ChatGPT, OpenAI)" in disc_gpt["footnote_text"]
        and "bibliographical" in disc_gpt["footnote_text"].lower()
        and "(DeepSeek," in disc_ds["apa_inline"]
        and "https://chat.deepseek.com" in disc_ds["apa_reference"]
    )
    if not disc_ok:
        failures += 1
    print(f"[{'PASS' if disc_ok else 'FAIL'}] ai_disclosure        | mla={disc_gpt['mla_inline']} | apa={disc_ds['apa_inline']}", flush=True)

    # 3. Critical Thinking Depth Analyzer
    passive_txt = (
        "Inflation is defined as a sustained increase in the general price level across an economy. "
        "Overall, central banks play a pivotal role in maintaining monetary stability. "
        "Furthermore, interest rate adjustments affect aggregate demand and consumer borrowing."
    )
    deep_txt = (
        "However, standard Taylor-rule models suffer from severe real-time output-gap measurement bias and structural assumptions. "
        "This limitation implies that central banks may over-tighten during supply shocks, which underscores why core shelter lags distort headlines. "
        "Upon reflection, this divergence raises the question of balance-sheet signaling; in practice, portfolio managers must apply duration hedging across volatile regimes."
    )
    ct_pas = analyze_critical_thinking_depth(passive_txt)
    ct_deep = analyze_critical_thinking_depth(deep_txt)
    ct_ok = (
        ct_pas["summary_only_count"] >= 1
        and len(ct_pas["paragraphs"][0]["socratic_prompts"]) >= 2
        and ct_deep["critical_thinking_score"] >= 60.0
        and ct_deep["summary_only_count"] == 0
    )
    if not ct_ok:
        failures += 1
    print(
        f"[{'PASS' if ct_ok else 'FAIL'}] critical_thinking    | passive={ct_pas['critical_thinking_score']}% (sum_only={ct_pas['summary_only_count']}) | deep={ct_deep['critical_thinking_score']}%",
        flush=True,
    )

    # 4. Verbatim Copy-Paste Gate
    raw_ai = "Monetary tightening slows credit creation across commercial banks and elevates sovereign borrowing yields significantly."
    copied_report = f"Monetary tightening slows credit creation across commercial banks and elevates sovereign borrowing yields significantly in modern economies."
    fresh_report = "Higher policy rates restrict bank lending capacity and push government bond yields upward across credit cycles."
    aud_copy = audit_ai_policy_compliance(raw_text=copied_report, raw_ai_output=raw_ai, ai_used=False)
    aud_fresh = audit_ai_policy_compliance(raw_text=fresh_report, raw_ai_output=raw_ai, ai_used=False)
    cp_ok = (
        aud_copy["copy_paste_check"]["passes"] is False
        and aud_fresh["copy_paste_check"]["passes"] is True
    )
    if not cp_ok:
        failures += 1
    print(
        f"[{'PASS' if cp_ok else 'FAIL'}] copy_paste_gate      | copied_passes={aud_copy['copy_paste_check']['passes']} ({aud_copy['copy_paste_check']['max_consecutive_words']}w) | fresh_passes={aud_fresh['copy_paste_check']['passes']} ({aud_fresh['copy_paste_check']['max_consecutive_words']}w)",
        flush=True,
    )

    # 5. Full 8-Point WQU Audit (Non-Compliant vs Compliant)
    bad_doc = (
        "Generative models transform financial analysis overall.\n\n"
        "References\n"
        "Doe, Jane. Why Markets Move. Medium, https://medium.com/finance/markets."
    )
    good_doc = (
        "Tighter liquidity standards reduce bank leverage risk, yet small-cap borrowers face disproportionate refinancing stress (OpenAI ChatGPT). "
        "However, empirical regressions must control for endogenous balance-sheet quality, because credit spreads reflect forward default expectations rather than regulation alone. "
        "This limitation implies that capital buffers create nonlinear trade-offs; upon reflection, in practice risk managers should apply stress-testing across sector exposures (Kahn 12).\n\n"
        "[1] AI Use Disclosure (ChatGPT, OpenAI): Generative AI assisted with outline creation and accelerated initial collection/accuracy triage compared with manual bibliographical research, while peer-reviewed studies verified all claims.\n\n"
        "Works Cited\n"
        'Kahn, Lisa B. "The Long-Term Labor Market Consequences of Graduating from College in a Bad Economy." Labour Economics, vol. 17, no. 2, 2010, pp. 303-316, https://doi.org/10.1016/j.labeco.2009.09.002.\n'
        '"Compare capital buffer trade-offs" prompt. ChatGPT, GPT-4o version, OpenAI, 5 Dec. 2026, https://chatgpt.com.'
    )
    bad_res = audit_ai_policy_compliance(raw_text=bad_doc, ai_used=True, min_words=500)
    good_res = audit_ai_policy_compliance(raw_text=good_doc, ai_used=True, min_words=40, max_words=500)
    audit_ok = (
        bad_res["fail_count"] >= 3
        and bad_res["overall_status"] == "HIGH_INTEGRITY_RISK"
        and bad_res["reference_authority"]["tier_3_unverified_web"] >= 1
        and good_res["fail_count"] == 0
        and good_res["compliance_score"] >= 90.0
        and good_res["overall_status"] == "COMPLIANT"
    )
    if not audit_ok:
        failures += 1
    print(
        f"[{'PASS' if audit_ok else 'FAIL'}] wqu_8point_audit     | bad={bad_res['compliance_score']}% (fails={bad_res['fail_count']}) | good={good_res['compliance_score']}% ({good_res['overall_status']})",
        flush=True,
    )

    # 6. Peer-Reviewed Claim Grounding (Offline extraction & Live OpenAlex/CrossRef/EPMC)
    claim_sample = (
        "Graduating from college during a recession has large, negative, and persistent effects on wages and career earnings. "
        "Higher unemployment also correlates with elevated property crime among young workers."
    )
    gr = ground_and_verify_claims(claim_sample, max_claims=2, citation_style="mla", force_offline=force_offline)
    if force_offline:
        gr_ok = (
            gr["executed_live"] is False
            and gr["total_claims"] >= 1
            and gr["claims"][0]["status"] == "UNVERIFIED_OFFLINE"
        )
    else:
        gr_ok = (
            gr["executed_live"] is True
            and gr["total_claims"] >= 1
            and gr["verified_peer_reviewed"] >= 1
            and any(
                s["authority"]["tier"] == "tier_1_peer_reviewed"
                for c in gr["claims"]
                for s in c.get("supporting_sources", [])
            )
        )
    if not gr_ok:
        failures += 1
    first_st = gr["claims"][0]["status"] if gr["claims"] else "none"
    print(
        f"[{'PASS' if gr_ok else 'FAIL'}] claim_grounding      | live={gr['executed_live']} total={gr['total_claims']} verified_t1={gr['verified_peer_reviewed']} first={first_st}",
        flush=True,
    )

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
