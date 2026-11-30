# scripts/show_rx_result.py
"""
Prints a PneumaRx run (the JSON written by `main.py run --output ...`) in a readable,
demo-friendly layout: question, IntentSpec summary, SQL, review and answer.

Use it only on runs over the public MIMIC-III demo database: it prints the answer.

Usage:
    python scripts/show_rx_result.py runs/demo.json
"""
import json
import sys
import textwrap
import time

RED, GREEN, BOLD, DIM, END = "\033[31m", "\033[32m", "\033[1m", "\033[2m", "\033[0m"


def section(title: str, pause: float) -> None:
    time.sleep(pause)
    print(f"\n{RED}{BOLD}== {title} =={END}")


def main() -> None:
    run = json.load(open(sys.argv[1]))
    pause = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
    spec = run.get("intent_spec") or {}
    print(f"{BOLD}Question:{END} {run.get('question')}")

    section("1. IntentSpec (task understanding)", pause)
    out = spec.get("output_spec") or {}
    print(f"  intent:   {spec.get('intent_type')} -> {out.get('answer_type')} ({out.get('unit')})")
    print(f"  tables:   {', '.join(spec.get('required_tables') or [])}")
    for c in spec.get("concepts") or []:
        if c.get("filter_values"):
            values = [str(v) for v in c["filter_values"]]
            shown = ", ".join(values[:6]) + (f", ... ({len(values)} codes)" if len(values) > 6 else "")
            print(f"  concept:  \"{c['term']}\" -> {c.get('table')}.{c.get('column')} IN ({shown})")
    if spec.get("temporal_constraints"):
        print(f"  time:     {json.dumps(spec['temporal_constraints'])}")
    for key, value in list((spec.get("assumptions") or {}).items())[:3]:
        print(textwrap.fill(f"  assume:   {value}", 100, subsequent_indent="            "))
    print(f"  status:   {(spec.get('answerability') or {}).get('status', spec.get('status'))}")

    section("2. SQL (planning and execution)", pause)
    print(DIM + textwrap.indent((run.get("query_plan") or {}).get("sql", "(none)"), "  ") + END)

    section("3. Result review", pause)
    review = run.get("review") or {}
    colour = GREEN if review.get("status") == "passed" else RED
    print(f"  {colour}{BOLD}{review.get('status', 'not reviewed')}{END}")
    print(textwrap.fill("  " + (review.get("explanation") or ""), 100, subsequent_indent="  "))

    section("Answer", pause)
    result = (run.get("presentation") or {}).get("result") or run.get("execution_result") or {}
    answer = result.get("answer")
    if isinstance(answer, float) and answer.is_integer():
        answer = int(answer)
    print(f"  {BOLD}{answer} {result.get('unit') or ''}{END}")
    for note in (run.get("presentation") or {}).get("limitations", [])[:2]:
        print(textwrap.fill(f"  - {note}", 100, subsequent_indent="    "))
    print(f"\n{DIM}{run.get('elapsed_seconds', 0):.0f} s | model {run.get('model')} | "
          f"tokens in {run.get('usage', {}).get('input_tokens')} / out {run.get('usage', {}).get('output_tokens')}{END}")


if __name__ == "__main__":
    main()
