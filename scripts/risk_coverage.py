# scripts/risk_coverage.py
"""
Risk-coverage analysis of Figure 2: can its own signals tell which specs are wrong, so the
system answers only the questions it is sure about?

A spec counts as correct when error_report.error_types finds no error (tables, codes, refusal).
Only delivered specs (status "ready") are ranked; refusals are reported apart.
Signals, from most to least trusted:
    flags        number of review_flags (fewer is safer)
    repairs      number of S5 repair rounds that were needed
    min_conf     lowest concept confidence
    confidence   reasoning_confidence_score
Uses saved results only: no LLM call, no patient data.

Usage (from the project root):
    python scripts/risk_coverage.py eval_results/intent_eval_mimic_iii_*_v17_*.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from error_report import error_types  # noqa: E402

SIGNALS = {
    "flags": lambda r: -len(r["result"].get("review_flags") or []),
    "repairs": lambda r: -len(r.get("repair_rounds") or []),
    "min_conf": lambda r: min([c.get("confidence") or 0 for c in r["result"].get("concepts") or []] or [0]),
    "confidence": lambda r: r["result"].get("reasoning_confidence_score") or 0,
}


def auroc(scores: list[float], good: list[bool]) -> float:
    """Chance that a correct spec scores higher than a wrong one (ties count half)."""
    pos = [s for s, g in zip(scores, good) if g]
    neg = [s for s, g in zip(scores, good) if not g]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+")
    args = parser.parse_args()
    records = [json.loads(line) for p in args.results for line in Path(p).read_text().splitlines() if line]
    records = [r for r in records if not r.get("error") and r.get("metrics")]
    delivered = [r for r in records if r["status"] == "ready"]
    good = [not error_types(r) for r in delivered]
    refused = [r for r in records if r["status"] != "ready"]
    right_refusals = sum(1 for r in refused if r["metrics"]["expected_status"] == "unanswerable")
    print(f"{len(records)} results: {len(delivered)} specs delivered, {sum(good)} correct ({sum(good)/len(delivered):.0%}); "
          f"{len(refused)} refused, {right_refusals} of them correctly\n")

    print("How well each signal separates correct from wrong specs (AUROC: 0.5 = no better than chance)")
    for name, fn in SIGNALS.items():
        print(f"  {name:11s} {auroc([fn(r) for r in delivered], good):.2f}")

    # Rank by flags, then repairs, then confidence: answer the top share, withhold the rest.
    key = lambda r: (SIGNALS["flags"](r), SIGNALS["repairs"](r), SIGNALS["confidence"](r))  # noqa: E731
    ranked = sorted(zip(delivered, good), key=lambda x: key(x[0]), reverse=True)
    print("\nRisk-coverage (ranked by flags, then repairs, then confidence)")
    print(f"  {'answer top':>10s} {'specs':>6s} {'correct':>8s} {'error rate':>10s}")
    for share in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        n = round(share * len(ranked))
        ok = sum(g for _, g in ranked[:n])
        print(f"  {share:>10.0%} {n:6d} {ok / n:8.0%} {1 - ok / n:10.0%}")

    print("\nSimple rule: deliver only specs without review flags")
    for flagged in (False, True):
        group = [g for r, g in zip(delivered, good) if bool(r["result"].get("review_flags")) == flagged]
        if group:
            print(f"  {'flagged    ' if flagged else 'not flagged'}: {len(group):3d} specs "
                  f"({len(group)/len(delivered):.0%} of delivered), {1 - sum(group)/len(group):.0%} wrong")
    wrong = len(good) - sum(good)
    caught = sum(1 for r, g in zip(delivered, good) if not g and r["result"].get("review_flags"))
    print(f"  wrong specs that carry a flag: {caught} of {wrong} ({caught / max(1, wrong):.0%})")


if __name__ == "__main__":
    main()
