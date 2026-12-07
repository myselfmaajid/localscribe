"""
Quantitative Evaluation Suite for VeriScholar Stealth Humanizer Studio.

Tests 6 diverse AI-generated cases (CS Academic, Clinical with citations/stats,
Business Essay, Markdown Article with code/lists/headings, General Blog, and
1,250+ word Unlimited-Length Document) across offline deterministic mode and
live cross-tokenizer cloud mode, including independent holdout detector checks.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai_detector import FALLBACK_ROBERTA_MODEL, _load_seq_classifier, _score_seq_windows
from app.stealth_humanizer import (
    _verify_facts_and_terms,
    detect_markdown_warnings,
    generate_sentence_alternatives,
    run_stealth_humanizer,
    scan_text_ai,
)

BASE_LONG_PARAGRAPHS = [
    (
        "In today's rapidly evolving technological landscape, distributed microservice architectures play a pivotal role "
        "in enhancing enterprise system scalability, thereby facilitating seamless fault isolation across cloud deployments [1,2]. "
        "Moreover, organizations that utilize containerized orchestration frameworks demonstrate a 34.5% improvement in deployment "
        "velocity, underscoring the importance of automated observability pipelines. Consequently, engineering teams must adopt a "
        "holistic approach to telemetry monitoring, which in turn substantially mitigates cascading latency bottlenecks during peak traffic."
    ),
    (
        "Furthermore, modern software engineering literature increasingly recognizes that asynchronous event-driven messaging "
        "bridges the gap between decoupled service boundaries and strict transactional reliability [3,4]. It is worth noting that "
        "implementing idempotent message consumers not only prevents duplicate ledger writes, but it also bolsters system resilience "
        "under intermittent network partitions. In light of the fact that distributed consensus imposes measurable coordination overhead, "
        "architects frequently balance partition tolerance against sub-50ms tail latency budgets."
    ),
    (
        "Additionally, automated static analysis pipelines serve as a vital cornerstone of contemporary DevSecOps workflows, "
        "illuminating subtle dependency vulnerabilities prior to production release. Key underlying mechanisms include deterministic "
        "artifact signing, reproducible container builds, and continuous policy enforcement across multi-region clusters. Ultimately, "
        "it is evident that integrating zero-trust identity verification paves the way for auditable, compliant cloud operations."
    ),
]

TEST_CASES = [
    {
        "id": "cs_academic",
        "style": "academic",
        "protected_terms": ["IEEE 802.11"],
        "text": (
            "Furthermore, distributed edge caching architectures play a pivotal role in enhancing IEEE 802.11 network throughput, "
            "thereby facilitating seamless packet delivery across dense urban deployments [1,2]. Moreover, empirical benchmarks demonstrate "
            "a 28.4% reduction in median tail latency when predictive prefetching is utilized at gateway nodes. Consequently, contemporary "
            "networking literature underscores the necessity for adaptive congestion control, which in turn substantially mitigates bufferbloat "
            "under high-concurrency workloads [3]."
        ),
    },
    {
        "id": "clinical_stats",
        "style": "academic",
        "protected_terms": ["PMOS", "PCOS"],
        "text": (
            "Clinical endocrinology increasingly recognizes polyendocrine metabolic ovarian syndrome (PMOS), formerly known as polycystic "
            "ovary syndrome (PCOS), as a frequent metabolic disorder presenting in approximately 8% to 13% of reproductive-age women "
            "worldwide [1,2]. Furthermore, affected patients frequently exhibit compensatory hyperinsulinemia (p < 0.01), underscoring the "
            "importance of early fasting glycemic screening. It is worth noting that lifestyle intervention not only improves insulin "
            "sensitivity by 22.5%, but it also mitigates long-term cardiometabolic risk."
        ),
    },
    {
        "id": "business_essay",
        "style": "business",
        "protected_terms": [],
        "text": (
            "In today's fast-paced global marketplace, supply chain resilience serves as a crucial determinant of corporate profitability, "
            "highlighting the need for diversified regional procurement strategies. Moreover, enterprises that leverage predictive demand "
            "analytics demonstrate a 19% reduction in inventory holding costs across volatile fiscal quarters. Ultimately, cultivating "
            "transparent supplier partnerships paves the way for sustainable competitive advantage."
        ),
    },
    {
        "id": "markdown_article",
        "style": "article",
        "protected_terms": ["compute_hash()"],
        "is_markdown": True,
        "text": (
            "# Why Deterministic Verification Matters\n\n"
            "In today's digital landscape, cryptographic integrity plays a pivotal role in protecting automated pipelines, "
            "underscoring the importance of reproducible hashing with `compute_hash()`.\n\n"
            "- **Immutable Logs:** Furthermore, append-only audit trails facilitate seamless forensic inspection across distributed nodes.\n"
            "- **Zero-Trust Validation:** Moreover, verifying every payload before persistence substantially reduces silent data corruption.\n\n"
            "Consequently, adopting deterministic checks bridges the gap between rapid iteration and production reliability."
        ),
    },
    {
        "id": "general_blog",
        "style": "general",
        "protected_terms": [],
        "text": (
            "Navigating the complexities of remote team collaboration can be challenging in our ever-evolving digital era. "
            "It is important to note that asynchronous communication tools play a vital role in fostering productivity and trust "
            "among distributed workers. Additionally, establishing clear documentation norms not only reduces unnecessary meetings, "
            "but also empowers employees to focus deeply on meaningful creative work."
        ),
    },
    {
        "id": "long_1250_words",
        "style": "academic",
        "protected_terms": [],
        "text": "\n\n".join(BASE_LONG_PARAGRAPHS * 7),  # > 1,250 words
    },
]


def score_holdout_roberta(text: str) -> float:
    bundle = _load_seq_classifier(FALLBACK_ROBERTA_MODEL)
    if bundle is None:
        return -1.0
    words = text.split()
    chunks = [" ".join(words[i : i + 180]) for i in range(0, len(words), 180) if len(words[i : i + 180]) >= 20]
    if not chunks:
        chunks = [text]
    scores = _score_seq_windows(chunks, bundle)
    return round((sum(scores) / len(scores)) * 100.0, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--tier", choices=["offline", "ghost_mini", "ghost_pro", "ghost_ultra"], default=None)
    parser.add_argument("--level", type=int, default=8)
    args = parser.parse_args()

    model_tier = args.tier or ("offline" if args.mode == "offline" else "ghost_pro")
    detector_ver = "v1" if args.mode == "offline" else "v2"
    failures = 0

    print(f"=== VeriScholar Stealth Humanizer Eval (mode={args.mode}, tier={model_tier}, level={args.level}) ===", flush=True)
    for case in TEST_CASES:
        cid = case["id"]
        orig = case["text"]
        terms = case["protected_terms"]
        t0 = time.perf_counter()

        n_drafts = 2 if (args.mode == "offline" or cid == "long_1250_words") else 3
        res = run_stealth_humanizer(
            text=orig,
            action="humanize",
            level=args.level,
            model_tier=model_tier,
            style=case["style"],
            num_drafts=n_drafts,
            detector_version=detector_ver,
            preserve_formatting=True,
            protected_terms=terms,
            save_to_history=False,
        )
        draft = res["drafts"][0]
        elapsed = round(time.perf_counter() - t0, 2)

        facts_ok, missing = _verify_facts_and_terms(orig, draft["text"], terms)
        md_ok = True
        if case.get("is_markdown"):
            md_after = detect_markdown_warnings(draft["text"])
            md_ok = (
                "# Why Deterministic Verification Matters" in draft["text"]
                and "`compute_hash()`" in draft["text"]
                and md_after["has_markdown"]
            )

        holdout_before = score_holdout_roberta(orig) if args.mode == "live" else -1.0
        holdout_after = score_holdout_roberta(draft["text"]) if args.mode == "live" else -1.0

        passed = (
            facts_ok
            and draft["fluency_ok"]
            and md_ok
            and len(draft["text"].split()) >= 15
        )
        if case["id"] == "long_1250_words" and res["word_count_input"] < 1000:
            passed = False
        if not passed:
            failures += 1

        print(
            f"[{'PASS' if passed else 'FAIL'}] {cid:18s} | words {res['word_count_input']:4d}->{res['word_count_output']:4d} "
            f"| AI {res['before_ai_percent']:5.1f}% -> {res['after_ai_percent']:5.1f}% "
            f"| sim={draft['semantic_sim']:.2f} | ppl={draft['ppl']} | cv={draft['burstiness_cv']} "
            f"| facts={facts_ok} md={md_ok} flu={draft['fluency_ok']} | prov={res['best_provider']} | {elapsed}s"
            + (f" | holdout {holdout_before}%->{holdout_after}%" if holdout_after >= 0 else "")
            + (f" | missing={missing}" if missing else ""),
            flush=True,
        )

    # Also test interactive sentence alternatives on case 1
    alts = generate_sentence_alternatives(
        sentence="Moreover, empirical benchmarks demonstrate a 28.4% reduction in median tail latency when predictive prefetching is utilized at gateway nodes.",
        level=args.level,
        style="academic",
        count=5,
        force_offline=(args.mode == "offline"),
    )
    alt_ok = len(alts.get("alternatives", [])) >= 2
    if not alt_ok:
        failures += 1
    print(f"[{'PASS' if alt_ok else 'FAIL'}] sentence_alts      | generated={len(alts.get('alternatives', []))} alternatives", flush=True)

    # In live mode, also test Ultra Loop + Re-humanize Output on cs_academic
    if args.mode == "live":
        t_u = time.perf_counter()
        u_res = run_stealth_humanizer(
            text=TEST_CASES[0]["text"],
            action="humanize",
            level=9,
            model_tier="ghost_ultra",
            style="academic",
            num_drafts=2,
            detector_version="v2",
            protected_terms=TEST_CASES[0]["protected_terms"],
            target_ai_percent=10.0,
            save_to_history=False,
        )
        u_elapsed = round(time.perf_counter() - t_u, 2)
        u_draft = u_res["drafts"][0]
        u_ok = u_draft["facts_ok"] and u_draft["fluency_ok"]
        if not u_ok:
            failures += 1
        print(
            f"[{'PASS' if u_ok else 'FAIL'}] ultra_loop_cs      | AI {u_res['before_ai_percent']:5.1f}% -> {u_res['after_ai_percent']:5.1f}% "
            f"| trace_steps={len(u_res['trace'])} | prov={u_res['best_provider']} | {u_elapsed}s",
            flush=True,
        )

    # Quick V2 scan sanity check
    v2_scan = scan_text_ai(TEST_CASES[0]["text"], detector_version="v2")
    print(f"[INFO] V2 scan sanity   | ai={v2_scan['overall_ai_percent']}% | engines={v2_scan['engines_used']}", flush=True)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
