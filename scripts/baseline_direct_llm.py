# scripts/baseline_direct_llm.py
"""
Direct-LLM baseline for task understanding: the model gets only the question and the
documented schema (the same table and column documentation Figure 2 uses) and answers in
one call, with no dictionary lookup, no validation rules and no repair round. It returns
whether the question is answerable, the tables needed, and the code filters.

The output has the format of eval_intent.py and is scored with its rescore(), so the
baseline and Figure 2 are measured the same way.

Prompts contain no patient-level values: question, table and column descriptions only.

Usage (from the project root, with the pneuma_seeker env active):
    python scripts/baseline_direct_llm.py --allow-private-llm --questions data_src/ehrsql/ehrsql_valid_fresh3.json --tag run1
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "src" / "pneuma_seeker" / "services" / "db" / "datasets" / "mimic_iii" / "mimic_iii.db"
OUTPUT_DIR = PROJECT_ROOT / "eval_results"

SYSTEM = """You translate clinical questions about a MIMIC-III v1.4 database into a query plan.
Decide whether the database can answer the question. If it can, list every table a correct SQL
query would read, and every filter on a coded column with its exact stored values (for example
ICD-9 codes without dots such as '4280', item ids, or text values). SQL LIKE patterns such as
'428%' are allowed. Dates in the data are shifted; "now" is 2105-12-31 23:59:00.

Reply with JSON only:
{"answerable": true or false, "reason": "...", "tables": ["table", ...],
 "filters": [{"table": "...", "column": "...", "values": ["...", ...]}]}"""


def schema_text() -> str:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from pneuma_seeker.services.core.intent.mimic_profile import MIMIC_III
    con = duckdb.connect(str(DB_PATH), read_only=True)
    columns: dict[str, list[str]] = {}
    for table, column in con.execute(
        "SELECT table_name, column_name FROM information_schema.columns ORDER BY table_name, ordinal_position"
    ).fetchall():
        columns.setdefault(table.lower(), []).append(column.lower())
    con.close()
    blocks = []
    for table in sorted(columns):
        description, column_docs = MIMIC_III.table_docs.get(table, ("", {}))
        lines = [f"## {table}: {description}".rstrip(": ")]
        lines += [f"- {c}" + (f": {column_docs[c]}" if column_docs.get(c) else "") for c in columns[table]]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks), set(columns)


# A filter on a dictionary title is resolved to the codes it matches, so it is scored like a code
# filter on the event table (case-insensitive, which favours the baseline)
_TITLE_FILTERS = {("d_icd_diagnoses", "diagnoses_icd"), ("d_icd_procedures", "procedures_icd")}


def resolve_title_filters(concepts: list[dict]) -> list[dict]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    out = []
    for c in concepts:
        pair = next((p for p in _TITLE_FILTERS if p[0] == c["table"]), None)
        if pair and c["column"] in ("short_title", "long_title") and c["filter_values"]:
            where = " OR ".join(f"{c['column']} ILIKE ?" for _ in c["filter_values"])
            codes = [r[0] for r in con.execute(f"SELECT icd9_code FROM {pair[0]} WHERE {where}", c["filter_values"]).fetchall()]
            out.append({**c, "table": pair[1], "column": "icd9_code", "filter_values": codes,
                        "resolved_from": f"{c['table']}.{c['column']}"})
        else:
            out.append(c)
    con.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--allow-private-llm", action="store_true")
    args = parser.parse_args()
    if not args.allow_private_llm:
        sys.exit("MIMIC-III is credentialed data: pass --allow-private-llm to confirm the LLM setup is approved.")

    sys.path[:0] = [str(PROJECT_ROOT / "src"), str(PROJECT_ROOT / "experiments" / "figure3"), str(PROJECT_ROOT / "scripts")]
    from llm_planner import configured_llm
    from eval_intent import rescore
    from pneuma_seeker.shared.parser import parse_json
    from pneuma_seeker.shared.schemas.language_model.message import LLMMessage
    from pneuma_seeker.shared.schemas.language_model.option import LLMOption
    from pneuma_seeker.shared.schemas.language_model.role import Role

    schema, tables = schema_text()
    questions = json.loads(Path(args.questions).read_text())
    llm = configured_llm()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_DIR / f"baseline_direct_llm_{Path(args.questions).stem}{'_' + args.tag if args.tag else ''}_{stamp}.jsonl"
    OUTPUT_DIR.mkdir(exist_ok=True)
    with out.open("w") as handle:
        for i, q in enumerate(questions, 1):
            start = perf_counter()
            tokens_before = (llm.total_input_tokens, llm.total_output_tokens)
            record = {"id": q["id"], "category": q.get("category"), "query": q["query"], "candidates": [], "error": None}
            try:
                messages = [LLMMessage(role=Role.SYSTEM.value, content=SYSTEM),
                            LLMMessage(role=Role.USER.value, content=f"# Schema\n{schema}\n\n# Question\n{q['query']}")]
                reply = parse_json("".join(llm.chat(messages, LLMOption(json_mode=True, stream=False))))
                answerable = bool(reply.get("answerable"))
                record["status"] = "ready" if answerable else "unanswerable"
                record["result"] = {
                    "status": record["status"],
                    "reason": reply.get("reason", ""),
                    "required_tables": [t.lower() for t in reply.get("tables") or [] if str(t).lower() in tables],
                    "concepts": [{"term": f"{f.get('table')}.{f.get('column')}", "table": str(f.get("table", "")).lower(),
                                  "column": str(f.get("column", "")).lower(), "filter_values": [str(v) for v in f.get("values") or []]}
                                 for f in reply.get("filters") or [] if isinstance(f, dict)],
                }
                record["result"]["concepts"] = resolve_title_filters(record["result"]["concepts"])
                # A table used only to look up codes by title is not needed once the codes are known
                if any(c.get("resolved_from") for c in record["result"]["concepts"]):
                    for c in record["result"]["concepts"]:
                        if c.get("resolved_from") and c["table"] not in record["result"]["required_tables"]:
                            record["result"]["required_tables"].append(c["table"])
            except Exception as exc:  # Counted as an error, the run goes on
                record.update(status="error", result={"status": "error"}, error=type(exc).__name__)
            record["seconds"] = round(perf_counter() - start, 1)
            record["input_tokens"] = llm.total_input_tokens - tokens_before[0]
            record["output_tokens"] = llm.total_output_tokens - tokens_before[1]
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(questions)}] {q['id']}: {record['status']}", flush=True)
    rescore(out, questions, "mimic_iii")


if __name__ == "__main__":
    main()
