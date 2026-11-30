# scripts/eval_end_to_end.py
"""
End-to-end check of Figure 2 + Figure 3 on EHRSQL questions with recomputed gold answers
(scripts/recompute_ehrsql_gold.py). Each question is run through the live workflow
(experiments/figure3/workflow.py) and scored:

    answerable questions with an informative gold answer (not empty, not zero):
        MATCH / mismatch / no answer (<status>)
    unanswerable questions (categories D and E):
        correct refusal / answered / failed (<status>)

Answers are derived from credentialed data: the script prints and stores only verdicts,
statuses and generated SQL, never answer values. Gold answers stay in the git-ignored
data_src/ehrsql/.

Usage (from the project root, with the pneuma_seeker env active):
    python scripts/eval_end_to_end.py --allow-private-llm --questions data_src/ehrsql/ehrsql_valid_fresh3.json
    python scripts/eval_end_to_end.py --allow-private-llm --questions ... --mode raw --ids ehrsql-valid-...
    python scripts/eval_end_to_end.py --allow-private-llm --split test --tag demo \
        --questions data_src/ehrsql/ehrsql_test_demo.json \
        --gold data_src/ehrsql/ehrsql_test_demo_gold_truncate.json \
        --db data_src/MIMIC_III_demo/db_shifted/mimic_iii/mimic_iii.db
"""
import argparse
import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLD_DIR = PROJECT_ROOT / "data_src" / "ehrsql"
RESULTS_DIR = PROJECT_ROOT / "eval_results"


def gold_entry(gold: dict, question_id: str) -> dict | None:
    return gold.get(question_id) or gold.get(question_id.removeprefix("ehrsql-valid-").removeprefix("ehrsql-test-"))


def is_informative(entry: dict | None) -> bool:
    if not entry or entry.get("empty"):
        return False
    values = cells(entry.get("answer"))
    return any(v not in (0.0, None, "") for v in values)


def cells(value) -> list:
    """Flattens rows into normalized cells: booleans and numbers as floats, text lowercased, ISO dates with a space."""
    out = []
    for row in value if isinstance(value, list) else [value]:
        row_cells = row.values() if isinstance(row, dict) else row if isinstance(row, (list, tuple)) else [row]
        for cell in row_cells:
            out.append(_normalize(cell))
    return out


def _normalize(cell):
    if cell is None:
        return None
    if isinstance(cell, bool):
        return float(cell)
    if isinstance(cell, (int, float)):
        return float(cell)
    text = str(cell).strip().lower()
    if text in ("true", "t"):
        return 1.0
    if text in ("false", "f"):
        return 0.0
    try:
        return float(text)
    except ValueError:
        return text.replace("t", " ", 1) if len(text) >= 19 and text[10] == "t" and text[:4].isdigit() else text


def same_answer(system: list, gold: list, rel_tol: float = 1e-3, abs_tol: float = 0.01) -> bool:
    """Unordered comparison of distinct cells; numbers within a small tolerance."""
    a, b = _distinct(system), _distinct(gold)
    if len(a) != len(b):
        return False
    nums_a = sorted(v for v in a if isinstance(v, float))
    nums_b = sorted(v for v in b if isinstance(v, float))
    if len(nums_a) != len(nums_b) or {v for v in a if not isinstance(v, float)} != {v for v in b if not isinstance(v, float)}:
        return False
    return all(math.isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(nums_a, nums_b))


def _distinct(values: list) -> list:
    seen, out = set(), []
    for v in values:
        key = round(v, 6) if isinstance(v, float) else v
        if key not in seen:
            seen.add(key)
            out.append(v)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True, help="EHRSQL sample from scripts/convert_ehrsql.py")
    parser.add_argument("--split", default="valid", choices=["valid", "test"])
    parser.add_argument("--mode", default="truncate", choices=["truncate", "raw"], help="Gold time mode")
    parser.add_argument("--ids", nargs="*", help="Only these question ids")
    parser.add_argument("--tag", default="")
    parser.add_argument("--db", help="Dataset DB to query (default: the workflow's MIMIC-III DB); e.g. the shifted demo DB")
    parser.add_argument("--gold", help="Gold answer file (default: data_src/ehrsql/ehrsql_<split>_gold_on_mimic_iii_<mode>.json)")
    parser.add_argument("--allow-private-llm", action="store_true",
                        help="Required for credentialed MIMIC-III (prompts carry no patient-level values)")
    args = parser.parse_args()
    if not args.allow_private_llm:
        sys.exit("MIMIC-III is credentialed data: pass --allow-private-llm to confirm the LLM setup is approved.")

    sys.path[:0] = [str(PROJECT_ROOT / "src"), str(PROJECT_ROOT / "experiments" / "figure3")]
    import workflow as wf
    from llm_planner import make_planner
    from pneuma_seeker.services.core.intent.main import IntentPreparer

    questions = json.loads(Path(args.questions).read_text())
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
    gold_path = Path(args.gold) if args.gold else GOLD_DIR / f"ehrsql_{args.split}_gold_on_mimic_iii_{args.mode}.json"
    gold = json.loads(gold_path.read_text())
    picked = [q for q in questions if q["category"] in "DE" or is_informative(gold_entry(gold, q["id"]))]
    print(f"{len(picked)} of {len(questions)} questions: unanswerable (D/E) or informative {args.mode} gold")

    llm = wf.configured_llm()
    db = wf.connect_database(Path(args.db) if args.db else wf.DEFAULT_DB)
    logger = logging.getLogger("eval_end_to_end")
    logger.handlers = [logging.NullHandler()]
    logger.propagate = False
    preparer = IntentPreparer("eval_user", "eval_end_to_end", llm.config, logger, wf.LocalDatabaseAPI(db),
                              wf.LocalLanguageModelAPI(llm), allow_private_llm=True, sample_size=0)
    planner = make_planner(llm)

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RESULTS_DIR / f"end_to_end_{args.split}_{args.mode}{'_' + args.tag if args.tag else ''}_{stamp}.jsonl"
    tally: dict[str, dict[str, int]] = {}
    with out.open("w") as handle:
        for i, q in enumerate(picked, 1):
            start = perf_counter()
            try:
                result = wf.run_workflow(q["query"], preparer, db, planner, interactive=False,
                                         repair=lambda spec, plan, error: planner(spec, plan, error))
            except Exception as exc:  # A crash counts as a failure, the run goes on
                result = {"status": f"crash:{type(exc).__name__}"}
            status = result["status"]
            if q["category"] in "DE":
                verdict = ("correct refusal" if status in ("unanswerable", "needs_clarification")
                           else "answered" if status == "success" else f"failed ({status})")
            elif status != "success":
                verdict = f"no answer ({status})"
            else:
                rows = (result.get("execution_result") or {}).get("rows") or []
                verdict = "MATCH" if same_answer(cells(rows), cells(gold_entry(gold, q["id"])["answer"])) else "mismatch"
            seconds = perf_counter() - start
            tally.setdefault(q["category"], {}).setdefault(verdict.split(" (")[0], 0)
            tally[q["category"]][verdict.split(" (")[0]] += 1
            handle.write(json.dumps({"id": q["id"], "category": q["category"], "query": q["query"], "status": status,
                                     "verdict": verdict, "seconds": round(seconds, 1),
                                     "sql": (result.get("query_plan") or {}).get("sql")}) + "\n")
            print(f"[{i}/{len(picked)}] {q['category']} {q['id']}: {verdict} ({seconds:.0f}s)", flush=True)

    answerable = [c for c in tally if c in "AB"]
    matched = sum(tally[c].get("MATCH", 0) for c in answerable)
    total = sum(sum(tally[c].values()) for c in answerable)
    refused = sum(tally[c].get("correct refusal", 0) for c in tally if c in "DE")
    unanswerable = sum(sum(tally[c].values()) for c in tally if c in "DE")
    print("SUMMARY", json.dumps({"answer_accuracy": f"{matched}/{total}", "correct_refusals": f"{refused}/{unanswerable}",
                                 "by_category": tally, "tokens": [llm.total_input_tokens, llm.total_output_tokens]}))
    print(f"Per-question verdicts (no answer values): {out}")


if __name__ == "__main__":
    main()
