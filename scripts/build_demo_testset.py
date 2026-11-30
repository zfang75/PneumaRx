# scripts/build_demo_testset.py
"""
Builds an EHRSQL test set on the public MIMIC-III Clinical Database Demo v1.4
(100 patients, ODbL; https://physionet.org/content/mimiciii-demo/1.4/), for runs
where the system may see query results (e.g. the original Pneuma-Seeker).

Why the demo needs preparation:
- EHRSQL re-shifted each patient's dates into 2100-2105 and treats 2105-12-31 23:59
  as "now"; its questions use those years. The demo keeps MIMIC's original shifts
  (2100-2210), so only 3 of its patients have an admission before 2105. Step `shift`
  therefore moves each patient's whole timeline by a whole number of days so that the
  first admission falls in 2100-2105 (intervals within a patient are kept). Systems and
  gold must both use this shifted DB.
- EHRSQL patient questions name full-database subject_ids. Each one is replaced (in the
  question and the reference SQL) by a demo patient for whom the reference SQL returns an
  informative answer (not empty, not 0/false), tried in a fixed random order.
- Population questions are kept as they are; those with an empty answer are dropped.
- Unanswerable questions (D, E) keep their wording; a named patient is swapped for a
  random demo patient.

Steps (from the project root, pneuma_seeker env):
    python scripts/build_demo_testset.py shift      # demo DB -> shifted DB
    python scripts/build_demo_testset.py compat     # EHRSQL-compatible copy of the shifted DB
    python scripts/build_demo_testset.py sample --limit 200

Inputs:  data_src/MIMIC_III_demo/db/mimic_iii/mimic_iii.db (scripts/prepare_mimic3.py load
         --mimic-dir <21 demo CSVs> --db-root data_src/MIMIC_III_demo/db)
Outputs (git-ignored):
    data_src/MIMIC_III_demo/db_shifted/mimic_iii/mimic_iii.db   DB for the systems (--db-root)
    data_src/ehrsql/compat/mimic_iii_demo_ehrsql_compat.duckdb
    data_src/ehrsql/ehrsql_test_demo.json                      questions (convert_ehrsql format)
    data_src/ehrsql/ehrsql_test_demo_gold_truncate.json        reference answers
Only counts are printed.
"""
import argparse
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).parent))
import convert_ehrsql as cv  # noqa: E402
import recompute_ehrsql_gold as rg  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "data_src" / "MIMIC_III_demo"
DEMO_DB = DEMO / "db" / "mimic_iii" / "mimic_iii.db"
SHIFTED_DB = DEMO / "db_shifted" / "mimic_iii" / "mimic_iii.db"
COMPAT = ROOT / "data_src" / "ehrsql" / "compat" / "mimic_iii_demo_ehrsql_compat.duckdb"
OUT_QUESTIONS = ROOT / "data_src" / "ehrsql" / "ehrsql_test_demo.json"
OUT_GOLD = ROOT / "data_src" / "ehrsql" / "ehrsql_test_demo_gold_truncate.json"
CURRENT_TIME = rg.EHRSQL_CURRENT_TIME
_PATIENT = re.compile(r"\b(admissions|patients)\.subject_id = (\d+)")


def shift(seed: int) -> None:
    SHIFTED_DB.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(DEMO_DB, SHIFTED_DB)
    meta = DEMO_DB.parent / "metadata.csv"
    if meta.exists():
        shutil.copy(meta, SHIFTED_DB.parent / "metadata.csv")
    con = duckdb.connect(str(SHIFTED_DB))
    rng = random.Random(seed)
    firsts = con.execute("SELECT subject_id, MIN(admittime)::DATE FROM admissions GROUP BY 1 ORDER BY 1").fetchall()
    offsets = [(sid, ((date(2100, 1, 1) + timedelta(days=rng.randrange(6 * 365))) - first).days)
               for sid, first in firsts]
    con.execute("CREATE TEMP TABLE shift_days (subject_id INTEGER, days INTEGER)")
    con.executemany("INSERT INTO shift_days VALUES (?, ?)", offsets)
    tables = [r[0] for r in con.execute(
        "SELECT DISTINCT table_name FROM information_schema.columns WHERE column_name = 'subject_id' "
        "AND table_schema = 'main'").fetchall()]
    for table in sorted(tables):
        cols = [r[0] for r in con.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = ? AND table_schema = 'main' "
            "AND (data_type LIKE 'TIMESTAMP%' OR data_type = 'DATE')", [table]).fetchall()]
        if cols:
            sets = ", ".join(f'"{c}" = "{c}" + INTERVAL (s.days) DAY' for c in cols)
            con.execute(f'UPDATE "{table}" SET {sets} FROM shift_days s WHERE "{table}".subject_id = s.subject_id')
        print(f"  {table:20s} shifted {len(cols)} time columns")
    n = con.execute(f"SELECT COUNT(DISTINCT subject_id) FROM admissions WHERE admittime <= TIMESTAMP '{CURRENT_TIME}'").fetchone()[0]
    con.close()
    print(f"{len(offsets)} patients shifted; {n} have an admission before {CURRENT_TIME} -> {SHIFTED_DB}")


def compat() -> None:
    rg.DB_PATH, rg.COMPAT_PATH = SHIFTED_DB, COMPAT
    rg.build_compat()


def _run(con, sql: str):
    try:
        rows = rg.run_with_timeout(con, rg.translate(sql, CURRENT_TIME), 30)
    except Exception:
        return None
    return [[None if v is None else str(v) for v in row] for row in rows]


def _informative(values) -> bool:
    if not values or all(all(v is None for v in row) for row in values):
        return False
    return not (len(values) == 1 and len(values[0]) == 1 and values[0][0] in ("0", "0.0", "False", "false"))


def _swap(text: str, old: str, new: int) -> str:
    return re.sub(rf"\b{old}\b", str(new), text)


def sample(limit: int, per_template: int, seed: int) -> None:
    rg.COMPAT_PATH = COMPAT
    gold_con, tables = rg.open_compat("truncate", CURRENT_TIME)
    db = duckdb.connect(str(SHIFTED_DB), read_only=True)
    loaded = {r[0] for r in db.execute("SHOW TABLES").fetchall()}
    patients = [r[0] for r in db.execute(
        f"SELECT DISTINCT subject_id FROM admissions WHERE admittime <= TIMESTAMP '{CURRENT_TIME}' ORDER BY 1").fetchall()]
    records = json.loads((cv.SOURCE_DIR / "test.json").read_text())
    converted = [(r, item) for r in records if (item := cv.convert(r, loaded, db))]

    rng = random.Random(seed)
    by_cat: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for pair in converted:
        by_cat[pair[1]["category"]][pair[1]["ehrsql_template"]].append(pair)
    share = {"A": 0.4, "B": 0.3, "D": 0.2, "E": 0.1}
    stats, questions, gold = Counter(), [], {}
    for cat, templates in sorted(by_cat.items()):
        quota = round(limit * share[cat])
        names = sorted(templates)
        rng.shuffle(names)
        pools = {name: rng.sample(templates[name], len(templates[name])) for name in names}
        got: Counter = Counter()
        taken = 0
        # Round robin over templates: one question per template per round, so templates stay diverse
        for _round in range(per_template):
            for name in names:
                if taken >= quota:
                    break
                while pools[name] and got[name] <= _round:
                    record, item = pools[name].pop()
                    added = _try(record, item, cat, patients, gold_con, tables, rng, stats, questions, gold)
                    got[name] += added
                    taken += added
        stats[f"category {cat}"] = taken
    OUT_QUESTIONS.write_text(json.dumps(questions, ensure_ascii=False, indent=1) + "\n")
    OUT_GOLD.write_text(json.dumps(gold, ensure_ascii=False))
    print(f"{len(questions)} questions ({len(gold)} answerable with gold, {len(questions) - len(gold)} unanswerable), "
          f"{len({q['ehrsql_template'] for q in questions})} templates, "
          f"{sum(q['patient_swapped'] for q in questions)} with a swapped patient")
    for key, n in sorted(stats.items()):
        print(f"  {key}: {n}")
    print(f"-> {OUT_QUESTIONS}\n-> {OUT_GOLD} (answers not printed)")


def _try(record, item, cat, patients, gold_con, tables, rng, stats, questions, gold) -> int:
    """Adds one question (with a demo patient, and gold if answerable); returns 1 if added."""
    sql = " ".join(record["query"].split())
    ids = {m[1] for m in _PATIENT.findall(sql.lower())}
    if cat in "DE":  # unanswerable questions have no usable SQL: take the patient from the wording
        ids |= set(re.findall(r"\bpatient (\d{3,6})\b", item["query"], re.I))
    if len(ids) > 1:
        stats["skipped: several patients"] += 1
        return 0
    old = next(iter(ids), None)
    if cat in "DE":
        if old:
            new = rng.choice(patients)
            item = {**item, "query": _swap(item["query"], old, new)}
            if item.get("gold_sql"):
                item["gold_sql"] = _swap(item["gold_sql"], old, new)
        questions.append({**item, "source": "mimic_iii_demo", "patient_swapped": bool(old)})
        return 1
    if set(re.findall(r"\b(?:from|join)\s+([a-z_]+)", sql.lower())) - tables:
        stats["skipped: table missing in compat"] += 1
        return 0
    if old:
        answer, new = None, None
        for pid in rng.sample(patients, len(patients)):
            values = _run(gold_con, _swap(sql.lower(), old, pid))
            if _informative(values):
                answer, new = values, pid
                break
        if answer is None:
            stats["dropped: no demo patient with an informative answer"] += 1
            return 0
        item = {**item, "query": _swap(item["query"], old, new), "gold_sql": _swap(item["gold_sql"], old, new)}
    else:
        answer = _run(gold_con, sql.lower())
        if not _informative(answer):
            stats["dropped: population answer empty or 0"] += 1
            return 0
    questions.append({**item, "source": "mimic_iii_demo", "patient_swapped": bool(old)})
    gold[item["id"]] = {"answer": answer, "empty": False, "mode": "truncate", "current_time": CURRENT_TIME}
    return 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["shift", "compat", "sample"])
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--per-template", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    {"shift": lambda: shift(args.seed), "compat": compat,
     "sample": lambda: sample(args.limit, args.per_template, args.seed)}[args.step]()


if __name__ == "__main__":
    main()
