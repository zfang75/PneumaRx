# PneumaRx

**Catching silent errors in LLM-generated SQL over electronic health records.**

A healthcare text-to-SQL query can run without errors and still answer a different clinical question. A join that duplicates rows can inflate a cohort, or a loose code list can pull in the wrong condition, and nothing in the query run signals the problem. PneumaRx extends [Pneuma-Seeker](https://github.com/ads-capstone-26/pneumaRX), an LLM agent for data discovery and querying, with three additions aimed at these silent errors:

1. **Task understanding (IntentSpec).** It turns each question into a structured specification: tables, columns, clinical codes, time window, counting unit and assumptions. It retrieves the top five tables with BM25, grounds clinical terms in local MIMIC-III dictionaries (UMLS is optional), validates the spec with one repair round, and then returns an `IntentSpec`, `ClarificationNeeded` or `Unanswerable`.
2. **Query planning and execution.** It turns the IntentSpec into a `QueryPlan` and runs it on a read-only DuckDB database, following 23 query conventions derived from 154 data-quality checks.
3. **Result review.** Deterministic rule checks run first. A separate LLM call then reviews the result against the IntentSpec on seven dimensions, and the result is marked `Passed`, `Error Detected` or `Insufficient Evidence`.

> **This repository contains only the code the PneumaRx team added.** The original Pneuma-Seeker code has been removed, so this repository does not run on its own. The modules keep their original `pneuma_seeker.*` import paths. The full, runnable system is in the team repository: https://github.com/ads-capstone-26/pneumaRX

## Results (MIMIC-III, 21 of 26 tables)

| Evaluation | Result |
|---|---|
| End to end, 40 questions (32 answerable, 8 unanswerable), same LLM for both systems | Both answered 31/32 correctly and refused 8/8. PneumaRx used 64.9% fewer tokens, with 36.3% longer response time (22.2 s → 30.2 s). |
| Table retrieval, 24 questions | BM25 top-5: 91.7% F1 vs 88.7% when all tables are given, with 45.1% fewer input tokens. It also beat embedding and hybrid retrieval. |
| Result review, 80 cases (40 correct, 40 with injected errors) | Hybrid review flagged 40/40 injected errors, rule-only checks flagged 0/40. Neither flagged a correct result as an error; hybrid marked 6 correct results as Insufficient Evidence. |

**Limitations.** The question sets are small and were written by the team. The database is missing lab, chart, note, output and MetaVision input events. Injected errors may differ from naturally occurring ones, and there is no per-component ablation. This is research code and is not intended for clinical use.

## Repository layout

| Path | Contents | Author |
|---|---|---|
| `src/pneuma_seeker/services/core/data_prep/`, `docs/mimic3/`, `scripts/prepare_mimic3.py`, `tests/services/core/data_prep/` | MIMIC-III loading, 154 data-quality checks, schema profile and query conventions | Faith Lucy Kirabo |
| `src/pneuma_seeker/services/core/intent/`, `src/pneuma_seeker/shared/schemas/core/intent_spec.py`, `experiments/figure2/`, `tests/services/core/intent/`, most of `scripts/` | Task understanding, IntentSpec, clinical code grounding, evaluation scripts | Ziming Fang |
| `experiments/figure3/` | Query planning and execution (QueryPlan, ExecutionResult) | Xiaofeng Cai |

Team: Faith Lucy Kirabo, Xiaofeng Cai, Jiaying Zhong, Ziming Fang. Supervisor: Utku Pamuksuz. Partner: The Pneuma Project. Built as an MS in Applied Data Science capstone at the University of Chicago.

## Data

No MIMIC-III data, databases, gold answers or run results are included. MIMIC-III v1.4 requires credentialed access through [PhysioNet](https://physionet.org/content/mimiciii/1.4/). Tests use synthetic fixtures only.

## License

MIT, inherited from Pneuma-Seeker. See [LICENSE](LICENSE).
