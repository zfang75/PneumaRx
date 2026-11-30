# scripts/error_report.py
"""
Groups eval_intent.py results by error type, so fixes target recurring kinds of errors rather
than single questions, and checks whether Figure 2's review flags point at the wrong specs.

Error types (a question can have several):
    wrong_refusal     answerable, but refused
    missed_refusal    unanswerable (EHRSQL D, or E: event order MIMIC-III cannot support), but answered
    missing_table     a table the gold SQL needs is absent
    extra_table       a table the gold SQL does not need is present
    codes_missing     some gold codes were not chosen (code recall < 1)
    codes_too_broad   codes outside the gold set were chosen (code precision < 1)
Each error is also marked "definition" when the spec records a definition choice (a definition_
assumption or an unused other source): these may be a different valid definition, not a mistake.

Only metrics, ids and question text are printed: no answer values.

Usage (from the project root):
    python scripts/error_report.py eval_results/intent_eval_mimic_iii_fresh3_v17_*.jsonl
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def error_types(record: dict) -> list[str]:
    m, status, category = record.get("metrics") or {}, record.get("status"), record.get("category") or ""
    expected = m.get("expected_status")
    if record.get("error"):
        return ["run_error"]
    if expected == "unanswerable":
        return [] if status == "unanswerable" else ["missed_refusal" + (f" ({category})" if category else "")]
    if status != "ready":
        return ["wrong_refusal"]
    errors = []
    if m.get("missing_tables"):
        errors.append("missing_table")
    if m.get("table_precision") is not None and m["table_precision"] < 0.999:
        errors.append("extra_table")
    if m.get("code_recall") is not None and m["code_recall"] < 0.999:
        errors.append("codes_missing")
    if m.get("code_precision") is not None and m["code_precision"] < 0.999:
        errors.append("codes_too_broad")
    return errors


def definition_choice(record: dict) -> bool:
    result = record.get("result") or {}
    return any(k.startswith("definition") for k in (result.get("assumptions") or {})) or \
        any(f.startswith("definition_choice") for f in result.get("review_flags") or [])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", help="eval_intent.py results (.jsonl)")
    args = parser.parse_args()
    records = [json.loads(line) for path in args.results for line in Path(path).read_text().splitlines() if line]

    by_type: dict[str, list[dict]] = defaultdict(list)
    flagged_ok = Counter()
    for r in records:
        errors = error_types(r)
        for e in errors:
            by_type[e].append(r)
        flagged = bool((r.get("result") or {}).get("review_flags"))
        flagged_ok[(flagged, not errors)] += 1

    total = len(records)
    wrong = sum(1 for r in records if error_types(r))
    print(f"{total} results, {total - wrong} fully correct ({(total - wrong) / total:.0%}), {wrong} with errors\n")
    print(f"{'error type':28s} {'count':>5s}  {'with a definition choice':>24s}")
    for e, rs in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        print(f"{e:28s} {len(rs):5d}  {sum(definition_choice(r) for r in rs):24d}")

    print("\nReview flags vs. correctness (does Figure 2 flag the specs that turn out wrong?)")
    for flagged in (True, False):
        ok, bad = flagged_ok[(flagged, True)], flagged_ok[(flagged, False)]
        n = ok + bad
        if n:
            print(f"  {'flagged    ' if flagged else 'not flagged'}: {n:3d} specs, {bad} with errors ({bad / n:.0%})")
    if any(k[0] for k in flagged_ok):
        caught = flagged_ok[(True, False)] / max(1, flagged_ok[(True, False)] + flagged_ok[(False, False)])
        print(f"  share of erroneous specs that were flagged: {caught:.0%}")

    print("\nQuestions per error type")
    for e, rs in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        print(f"- {e}:")
        for r in rs[:8]:
            mark = " [definition]" if definition_choice(r) else ""
            print(f"    {r['id']}{mark}: {r.get('query', '')[:90]}")
        if len(rs) > 8:
            print(f"    ... and {len(rs) - 8} more")


if __name__ == "__main__":
    main()
