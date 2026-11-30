"""
Regression tests for Figure 2 (task understanding). Each test pins a failure we found and fixed,
so a later change cannot silently undo it. No LLM is called.

- Rule tests use synthetic IntentSpecs and run anywhere.
- Lookup tests use the local MIMIC-III database (and UMLS where noted) and are skipped when it is
  not present. They read dictionary entries only, never patient rows.

Run from the project root:
    PYTHONPATH=src python -m pytest -q --noconftest tests/services/core/intent
"""
from pathlib import Path

import pytest

from pneuma_seeker.services.core.intent.code_lookup import _negates_term, _normalize, _phrases
from pneuma_seeker.services.core.intent.mimic_profile import MIMIC_III
from pneuma_seeker.services.core.intent.validator import (
    complete_schema_mapping,
    drop_key_only_tables,
    refusal_rule,
)
from pneuma_seeker.shared.schemas.core.intent_spec import (
    Answerability,
    AnswerabilityStatus,
    ClarificationPolicy,
    ColumnInfo,
    Concept,
    ConceptRole,
    IntentSpec,
    IntentType,
    JoinPath,
    OutputSpec,
    TableInfo,
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DB_PATH = PROJECT_ROOT / "src" / "pneuma_seeker" / "services" / "db" / "datasets" / "mimic_iii" / "mimic_iii.db"
DICTIONARIES = frozenset(s.dictionary for s in MIMIC_III.code_systems.values() if s.dictionary)


# ---------------------------------------------------------------- helpers
def table(name: str, columns=("x",)) -> TableInfo:
    return TableInfo(name=name, path=name, columns=[ColumnInfo(name=c, type="VARCHAR") for c in columns])


def concept(table_name: str, column: str = "x", values=("1",), term: str | None = None) -> Concept:
    return Concept(term=term or f"{table_name}.{column}", role=ConceptRole.FILTER, table=table_name, column=column,
                   filter_values=list(values), confidence=0.9)


def spec(concepts: list[Concept], tables: list[TableInfo], mapping=None, joins=()) -> IntentSpec:
    return IntentSpec(
        question="q", dataset_name="mimic_iii", intent_type=IntentType.AGGREGATION, target_entity="patient",
        aggregation_level="", output_spec=OutputSpec(answer_type="number"),
        answerability=Answerability(status=AnswerabilityStatus.ANSWERABLE), reasoning_confidence_score=0.9,
        clarification_policy=ClarificationPolicy(), required_tables=[t.name for t in tables], tables=tables,
        concepts=concepts, schema_mapping=mapping or {}, join_paths=list(joins),
    )


def refused(question: str, concepts: list[Concept]) -> bool:
    tables = [table(n) for n in sorted({c.table for c in concepts})]
    return refusal_rule(question, spec(concepts, tables), MIMIC_III.untimed_event_tables, True, DICTIONARIES,
                        MIMIC_III.context_tables, MIMIC_III.context_event_columns) is not None


# ---------------------------------------------------------------- refusal rules
ORDER = "Among patients who had A, what happened after during the same hospital visit?"


@pytest.mark.parametrize("concepts, expected", [
    ([concept("procedures_icd"), concept("diagnoses_icd", values=()), concept("d_icd_diagnoses", values=())], True),
    ([concept("procedures_icd"), concept("procedures_icd")], True),
    ([concept("procedures_icd"), concept("procedures_icd"), concept("admissions", "admittime", ())], True),
    ([concept("diagnoses_icd"), concept("prescriptions")], False),                   # drug after a diagnosis: answerable
    ([concept("diagnoses_icd"), concept("admissions", "deathtime", ())], False),     # death after a diagnosis
    ([concept("diagnoses_icd"), concept("patients", "dod", ())], False),
    ([concept("procedures_icd"), concept("microbiologyevents", values=())], False),
])
def test_ordering_within_a_stay(concepts, expected):
    assert refused(ORDER, concepts) is expected


@pytest.mark.parametrize("question, expected", [
    ("When is the earliest of patient 31880's upcoming visits to other departments?", True),
    ("Does patient 433 have a procedure appointment today?", True),
    ("Did patient 1 return to the hospital within 2 months after discharge?", False),
    ("How many patients were diagnosed with sepsis?", False),
])
def test_future_events(question, expected):
    assert refused(question, [concept("diagnoses_icd")]) is expected


# ---------------------------------------------------------------- table rules
def test_patients_dropped_when_only_subject_id_is_used():
    tables = [table("patients", ("subject_id", "gender")), table("diagnoses_icd", ("subject_id", "icd9_code"))]
    s = spec([concept("patients", "subject_id", ()), concept("diagnoses_icd", "icd9_code")], tables,
             mapping={"patients": {"patient": "subject_id"}},
             joins=[JoinPath(left_table="patients", left_column="subject_id", right_table="diagnoses_icd",
                             right_column="subject_id")])
    out = drop_key_only_tables(s, MIMIC_III.key_only_tables)
    assert out.required_tables == ["diagnoses_icd"]
    assert out.join_paths == [] and "patients" not in out.schema_mapping


def test_patients_kept_when_an_attribute_is_used():
    tables = [table("patients", ("subject_id", "gender")), table("diagnoses_icd", ("subject_id", "icd9_code"))]
    s = spec([concept("patients", "gender", ("F",)), concept("diagnoses_icd", "icd9_code")], tables)
    assert drop_key_only_tables(s, MIMIC_III.key_only_tables).required_tables == ["patients", "diagnoses_icd"]


def test_every_required_table_gets_a_schema_mapping():
    tables = [table("procedures_icd", ("hadm_id", "icd9_code")), table("diagnoses_icd", ("hadm_id", "icd9_code"))]
    s = spec([concept("procedures_icd", "icd9_code")], tables, mapping={"procedures_icd": {"code": "icd9_code"}},
             joins=[JoinPath(left_table="procedures_icd", left_column="hadm_id", right_table="diagnoses_icd",
                             right_column="hadm_id")])
    assert complete_schema_mapping(s, MIMIC_III.key_columns).schema_mapping["diagnoses_icd"] == {"join key hadm_id": "hadm_id"}


# ---------------------------------------------------------------- text helpers
@pytest.mark.parametrize("name, term, expected", [
    ("Non-Invasive Mechanical Ventilation", "invasive mechanical ventilation", True),
    ("Uncontrolled type 2 diabetes mellitus", "controlled diabetes", True),
    ("Coronary Artery Bypass Surgery", "coronary artery bypass graft surgery", False),  # must keep: it carries ICD-9 36.1x
    ("Diabetes Mellitus, Non-Insulin-Dependent", "type 2 diabetes", False),
    ("Severe sepsis", "sepsis", False),
    ("Unspecified heart failure", "heart failure", False),
])
def test_umls_negation_filter(name, term, expected):
    assert _negates_term(name, term) is expected


def test_type_numbers_become_roman_numerals():
    assert " type ii " in _normalize("patients with type 2 diabetes")
    assert " type ii " in _phrases("patients with type 2 diabetes")  # two-word phrases


# ---------------------------------------------------------------- lookups on the local database
@pytest.fixture(scope="module")
def lookup():
    if not DB_PATH.exists():
        pytest.skip("local MIMIC-III database not present")
    import duckdb
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from run_intent import build_preparer
    preparer = build_preparer("figure2_regression_tests", allow_private_llm=True)
    code_lookup = preparer.code_lookup
    preparer.db_api.link_dataset_tables(code_lookup.user_id, code_lookup.chat_id, "mimic_iii")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    available = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    con.close()

    def run(term, system, lookup_terms=(), question=""):
        return code_lookup.lookup("mimic_iii", MIMIC_III, [{"term": term, "code_system": system,
                                                            "lookup_terms": list(lookup_terms)}], available, question=question)
    run.code_lookup = code_lookup
    return run


TYPE2 = ["25000", "25002", "25010", "25012", "25020", "25022", "25030", "25032", "25040", "25042",
         "25050", "25052", "25060", "25062", "25070", "25072", "25080", "25082", "25090", "25092"]


def test_type2_pattern_flagged_and_full_list_accepted(lookup):
    cands = [c for c in lookup("type 2 diabetes", "diagnosis", ["type 2 diabetes mellitus"]) if not c.alternative]
    broad = [concept("diagnoses_icd", "icd9_code", ["250%"], term="type 2 diabetes")]
    issues = lookup.code_lookup.pattern_qualifier_issues("mimic_iii", MIMIC_III, "patients with type 2 diabetes", broad)
    assert issues and "type ii" in issues[0]
    exact = [concept("diagnoses_icd", "icd9_code", TYPE2, term="type 2 diabetes")]
    # 25032 is a valid type II code even when the candidate list was cut at its limit
    assert lookup.code_lookup.check_against_candidates(MIMIC_III, exact, cands, "mimic_iii") == []
    unrelated = [concept("diagnoses_icd", "icd9_code", ["4019"], term="type 2 diabetes")]
    assert lookup.code_lookup.check_against_candidates(MIMIC_III, unrelated, cands, "mimic_iii")


def test_icu_item_points_at_the_table_holding_its_codes(lookup):
    cands = lookup("invasive mechanical ventilation", "icu_item", ["mechanical ventilation", "invasive ventilation"])
    primary = next(c for c in cands if not c.alternative)
    assert primary.tables == ["procedureevents_mv"] and 225792 in [m["code"] for m in primary.matches]
    wrong = [concept("inputevents_cv", "itemid", ["225792"], term="invasive mechanical ventilation")]
    right = [concept("procedureevents_mv", "itemid", ["225792"], term="invasive mechanical ventilation")]
    assert lookup.code_lookup.check_against_candidates(MIMIC_III, wrong, cands, "mimic_iii")
    assert lookup.code_lookup.check_against_candidates(MIMIC_III, right, cands, "mimic_iii") == []


def test_related_code_system_is_offered_as_another_source(lookup):
    cands = lookup("invasive mechanical ventilation", "icu_item", ["mechanical ventilation", "invasive ventilation"])
    other = [c for c in cands if c.other_source]
    assert other and other[0].code_system == "procedure"
    assert {"9670", "9671", "9672"} <= {str(m["code"]) for m in other[0].matches}
    only_icu = [concept("procedureevents_mv", "itemid", ["225792"], term="invasive mechanical ventilation")]
    assert lookup.code_lookup.definition_notes(only_icu, cands)


def test_dictionary_only_title_is_found(lookup):
    cands = lookup("screening for diphtheria", "diagnosis", question="What is the full term for screening for diphtheria?")
    hits = [m for c in cands for m in c.matches if str(m["code"]) == "V743"]
    assert hits and hits[0].get("dictionary_only")


def test_cabg_keeps_umls_codes(lookup):
    if not (lookup.code_lookup.umls and lookup.code_lookup.umls.enabled):
        pytest.skip("UMLS not configured")
    cands = lookup("coronary artery bypass graft surgery", "procedure", ["coronary artery bypass graft", "CABG"])
    codes = {str(m["code"]) for c in cands if not c.alternative for m in c.matches}
    assert {"3611", "3612", "3613"} <= codes


def test_scheduled_events_are_future_events():
    assert refused("What procedure is patient 3369 scheduled to have today?", [concept("procedureevents_mv")])


def test_refusals_are_not_pushed_toward_answers():
    """A refused draft must not get code/value repair issues (they told the model to add a filter)."""
    import inspect
    from pneuma_seeker.services.core.intent import main
    source = inspect.getsource(main.IntentPreparer._validation_issues)
    assert 'context.grounding.get("answerable") is not False' in source
