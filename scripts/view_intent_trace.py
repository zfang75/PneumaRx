# scripts/view_intent_trace.py
"""
Builds a self-contained HTML viewer of Figure 2's steps (S1-S6) from eval_intent.py results:
pick a question and see the interpretation, candidate tables, code lookup, validation issues
and repair, and the final IntentSpec, next to the benchmark's gold tables and SQL.

The records hold no patient data (questions, table names, dictionary codes and LLM outputs),
so the page can be opened locally. It is written to the git-ignored eval_results/.

Usage (from the project root):
    python scripts/view_intent_trace.py eval_results/intent_eval_mimic_iii_own24_v13_*.jsonl \
        --questions data_src/mimic_iii/mimic_iii_tabular.json
    python scripts/view_intent_trace.py RESULTS.jsonl --questions QUESTIONS.json [RESULTS2.jsonl --questions Q2.json]
"""
import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load(results: Path, questions: Path | None) -> list[dict]:
    gold = {q["id"]: q for q in json.loads(questions.read_text())} if questions else {}
    out = []
    for line in results.read_text().splitlines():
        r = json.loads(line)
        g = gold.get(r["id"], {})
        out.append({
            "source": results.name, "id": r["id"], "query": r["query"], "category": r.get("category") or g.get("category"),
            "status": r["status"], "error": r.get("error"), "seconds": r.get("seconds"),
            "tokens": (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0),
            "interpretation": r.get("interpretation") or {}, "candidates": r.get("candidates") or [],
            "code_candidates": r.get("code_candidates") or [], "repair_issues": r.get("repair_issues") or [],
            "repair_rounds": r.get("repair_rounds") or ([r["repair_issues"]] if r.get("repair_issues") else []),
            "drafts": r.get("grounding_drafts") or [],
            "result": r.get("result") or {}, "metrics": r.get("metrics") or {},
            "gold": {"tables": [t.removesuffix(".csv") for t in g.get("data_sources") or []],
                     "sql": g.get("gold_sql"), "answer_type": g.get("answer_type"),
                     "optional": g.get("optional_tables") or []},
        })
    return out


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Figure 2 trace viewer</title>
<style>
:root{--red:#800000;--ink:#222;--muted:#666;--line:#e3e3e3;--soft:#f6f6f6;--llm:#1f5fa8;--rule:#2e7d32;--warn:#b26a00;--bad:#c62828}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,"Helvetica Neue",Arial,sans-serif;color:var(--ink);background:#fff}
header{padding:18px 28px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:center;flex-wrap:wrap}
h1{margin:0;font-size:20px;color:var(--red)}select,input{font:inherit;padding:6px 8px;border:1px solid #ccc;border-radius:6px}
#pick{min-width:420px;max-width:100%}main{padding:20px 28px;max-width:1200px}
.q{font-size:18px;font-weight:600;margin:4px 0 6px}.meta{color:var(--muted);font-size:13px}
.flow{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:18px 0 8px}
.chip{padding:6px 10px;border-radius:16px;font-size:12.5px;font-weight:600;cursor:pointer;border:1px solid transparent;white-space:nowrap}
.chip.llm{background:#e8f0fb;color:var(--llm)}.chip.rule{background:#e9f5ea;color:var(--rule)}.chip.off{background:#f0f0f0;color:#888}
.chip.hit{border-color:var(--warn);background:#fff4e0;color:var(--warn)}.arrow{color:#aaa}
.legend{font-size:12px;color:var(--muted);margin-bottom:16px}.legend span{margin-right:14px}
.card{border:1px solid var(--line);border-radius:10px;margin:14px 0;overflow:hidden}
.card h2{margin:0;padding:10px 14px;font-size:15px;background:var(--soft);display:flex;justify-content:space-between;align-items:center}
.card h2 small{font-weight:400;color:var(--muted)}.body{padding:12px 14px}
.tag{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;margin:2px 4px 2px 0;background:#eee}
.tag.on{background:var(--red);color:#fff}.tag.gold{outline:2px solid var(--rule)}.tag.miss{background:#fde8e8;color:var(--bad)}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12px}code,pre{font-family:Menlo,monospace;font-size:12px}
pre{background:var(--soft);padding:10px;border-radius:6px;white-space:pre-wrap;word-break:break-word;margin:6px 0}
.issue{background:#fff4e0;border-left:3px solid var(--warn);padding:8px 10px;margin:6px 0;border-radius:4px}
.ok{color:var(--rule);font-weight:600}.bad{color:var(--bad);font-weight:600}.muted{color:var(--muted)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:800px){.grid{grid-template-columns:1fr}}
.status{display:inline-block;padding:3px 10px;border-radius:12px;font-weight:700;font-size:13px}
.status.ready{background:#e9f5ea;color:var(--rule)}.status.unanswerable{background:#fde8e8;color:var(--bad)}.status.other{background:#fff4e0;color:var(--warn)}
details summary{cursor:pointer;color:var(--llm);font-size:13px;margin-top:6px}
</style></head><body>
<header><h1>Figure 2 · step-by-step trace</h1>
<input id="filter" placeholder="filter questions…"><select id="pick"></select>
<label class="meta"><input type="checkbox" id="onlyRepair"> only questions with a repair</label></header>
<main id="main"></main>
<script>
const DATA = __DATA__;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const pick = document.getElementById("pick"), filter = document.getElementById("filter"), onlyRepair = document.getElementById("onlyRepair");
function fillPicker(){
  const f = filter.value.toLowerCase(), keep = pick.value;
  pick.innerHTML = DATA.map((r,i)=>[r,i]).filter(([r])=>(!f||(r.id+" "+r.query).toLowerCase().includes(f))&&(!onlyRepair.checked||r.repair_issues.length))
    .map(([r,i])=>`<option value="${i}">${r.metrics.status_correct===false?"✗ ":"✓ "}${esc(r.id)} — ${esc(r.query.slice(0,90))}</option>`).join("");
  if([...pick.options].some(o=>o.value===keep)) pick.value=keep; render();
}
function tablesTags(list, chosen, gold){
  return list.map(t=>`<span class="tag ${chosen.includes(t)?"on":""} ${gold.includes(t)?"gold":""}">${esc(t)}</span>`).join("");
}
function card(id, title, kind, note, body){
  return `<div class="card" id="${id}"><h2><span>${title}</span><small>${kind} · ${note}</small></h2><div class="body">${body}</div></div>`;
}
function render(){
  const r = DATA[+pick.value]; const main = document.getElementById("main");
  if(!r){ main.innerHTML = "<p class='muted'>No question matches.</p>"; return; }
  const I = r.interpretation, R = r.result, M = r.metrics, G = r.gold;
  const chosen = R.required_tables || [], goldT = G.tables || [];
  const repaired = r.repair_issues.length > 0, st = R.status || r.status;
  const flow = [["s1","S1 Memory","off"],["s2","S2 Interpret","llm"],["s3","S3 Tables","rule"],["s3b","S3b Code lookup","rule"],
                ["s4","S4 Ground & judge","llm"],["s5","S5 Validate"+(repaired?" → repair":""),repaired?"hit":"rule"],["s6","S6 Decide","rule"]];
  let h = `<div class="q">${esc(r.query)}</div><div class="meta">${esc(r.id)} · category ${esc(r.category||"–")} · ${r.seconds??"–"} s · ${r.tokens.toLocaleString()} tokens · ${esc(r.source)}</div>`;
  h += `<div class="flow">${flow.map((f,i)=>`<span class="chip ${f[2]}" onclick="document.getElementById('${f[0]}').scrollIntoView({behavior:'smooth'})">${f[1]}</span>${i<flow.length-1?'<span class="arrow">→</span>':""}`).join("")}</div>`;
  h += `<div class="legend"><span style="color:var(--llm)">■ LLM call</span><span style="color:var(--rule)">■ rules / lookup (no LLM)</span><span style="color:var(--warn)">■ problem found, repaired</span></div>`;
  // Score vs gold
  const score = st==="ready" && M.table_recall!==undefined
    ? `tables recall ${(M.table_recall*100).toFixed(0)}% · precision ${(M.table_precision*100).toFixed(0)}%` + (M.code_recall!==undefined?` · codes ${(M.code_recall*100).toFixed(0)}% / ${(M.code_precision*100).toFixed(0)}%`:"")
    : "";
  h += card("score","Result vs. benchmark","","gold from EHRSQL / team SQL",
    `<span class="status ${st==="ready"?"ready":st==="unanswerable"?"unanswerable":"other"}">${esc(st)}</span>
     expected <b>${esc(M.expected_status||"–")}</b> → ${M.status_correct?'<span class="ok">correct</span>':'<span class="bad">wrong</span>'} ${score?"· "+score:""}
     ${(M.missing_tables||[]).length?`<div>missing tables: ${M.missing_tables.map(t=>`<span class="tag miss">${esc(t)}</span>`).join("")}</div>`:""}
     ${G.sql?`<details><summary>gold SQL</summary><pre>${esc(G.sql)}</pre></details>`:""}`);
  // S1
  h += card("s1","S1 · Memory","rules","team knowledge and preferences",`<span class="muted">Memory layer is off in evaluation runs: every question starts from scratch.</span>`);
  // S2
  const concepts = (I.concepts||[]).map(c=>`<tr><td>${esc(c.term)}</td><td>${esc(c.role)}</td><td>${esc(c.code_system||"")}</td><td>${esc((c.lookup_terms||[]).join(", "))}</td></tr>`).join("");
  const amb = (I.ambiguities||[]).map(a=>`<div class="issue">${esc(a.description)}<br><span class="muted">provisional: ${esc(a.provisional_reading||"")}</span></div>`).join("");
  h += card("s2","S2 · Interpret the question","LLM call 1","question + table list → intent and concepts",
    `<div class="grid"><div><b>Task</b><br>intent: <code>${esc(I.intent_type)}</code> · target: <code>${esc(I.target_entity)}</code> · level: <code>${esc(I.aggregation_level)}</code><br>
     output: <code>${esc(JSON.stringify(I.output_spec||{}))}</code><br>time: <code>${esc(JSON.stringify(I.temporal_constraints||{}))}</code></div>
     <div><b>Ambiguities</b>${amb||'<div class="muted">none</div>'}</div></div>
     <table><tr><th>concept</th><th>role</th><th>code system</th><th>lookup terms</th></tr>${concepts}</table>
     <details><summary>raw LLM output</summary><pre>${esc(JSON.stringify(I,null,1))}</pre></details>`);
  // S3
  h += card("s3","S3 · Candidate tables","no LLM","all loaded tables with Figure 1 documentation",
    `${tablesTags(r.candidates, chosen, goldT)}<div class="meta" style="margin-top:6px"><span class="tag on">chosen in final IntentSpec</span> <span class="tag gold">needed by gold SQL</span></div>`);
  // S3b
  const cc = r.code_candidates.map(c=>`<tr><td>${esc(c.term)}</td><td>${esc(c.system)}</td><td>${(c.codes||[]).map(x=>`<code>${esc(x)}</code>`).join(" ")}</td><td>${(c.umls||[]).map(u=>esc(u.cui+" "+u.name)).join("<br>")}</td></tr>`).join("");
  h += card("s3b","S3b · Clinical code lookup","no LLM","MIMIC dictionaries + UMLS → real codes the model may choose from",
    cc?`<table><tr><th>concept</th><th>system</th><th>candidate codes (first shown)</th><th>UMLS</th></tr>${cc}</table>`:'<span class="muted">No coded concept in this question.</span>');
  // S4 + S5
  const draftTable = d => `<table><tr><th>term</th><th>column</th><th>filter values</th></tr>${(d.concepts||[]).map(c=>`<tr><td>${esc(c.term)}</td><td>${c.table?`<code>${esc(c.table)}.${esc(c.column)}</code>`:""}</td><td>${(c.filter_values||[]).slice(0,20).map(v=>`<code>${esc(v)}</code>`).join(" ")}</td></tr>`).join("")}</table>
     answerable: <b>${esc(d.answerable)}</b>${d.unanswerable_reason?` · reason: ${esc(d.unanswerable_reason)}`:""}`;
  const s4body = r.drafts.length ? `<b>First draft</b> (before S5 found problems):` + draftTable(r.drafts[0]) + `<details><summary>raw first draft</summary><pre>${esc(JSON.stringify(r.drafts[0],null,1))}</pre></details>`
    : (repaired ? `<span class="muted">This run predates draft recording; the final mapping after S5 is shown under S6.</span>`
                : `<span class="muted">No problems were found, so this draft is the final mapping shown under S6.</span>`);
  h += card("s4","S4 · Ground and judge answerability","LLM call 2","schema docs + conventions + code candidates → columns, codes, answerable?", s4body);
  const rounds = r.repair_rounds;
  h += card("s5","S5 · Validation rules"+(repaired?` → ${rounds.length} repair round${rounds.length>1?"s":""}`:""),repaired?`rules + ${rounds.length} LLM call${rounds.length>1?"s":""}`:"rules","codes exist? not too broad? refusal justified? tables exist?",
    repaired?rounds.map((iss,k)=>`<b>Round ${k+1}</b>${iss.map(i=>`<div class="issue">${esc(i)}</div>`).join("")}${r.drafts[k+1]?`<details><summary>draft after round ${k+1} (checked again)</summary>${draftTable(r.drafts[k+1])}</details>`:""}`).join("")+`<div class="muted">The final corrected answer is shown under S6.</div>`
            :'<span class="ok">No issues found: no repair needed.</span>');
  // S6
  let s6 = "";
  if(st==="ready"){
    const rows = (R.concepts||[]).map(c=>`<tr><td>${esc(c.term)}</td><td>${esc(c.role)}</td><td>${c.table?`<code>${esc(c.table)}.${esc(c.column)}</code>`:(c.derived_from||[]).length?"derived from "+c.derived_from.map(d=>`<code>${esc(d)}</code>`).join(", "):""}</td>
      <td>${(c.filter_values||[]).slice(0,25).map(v=>`<code>${esc(v)}</code>`).join(" ")}${(c.filter_values||[]).length>25?" …":""}</td><td class="muted">${esc(c.evidence||"")}</td></tr>`).join("");
    const ass = Object.entries(R.assumptions||{}).map(([k,v])=>`<tr><td><code>${esc(k)}</code></td><td>${esc(Array.isArray(v)?v.join(" | "):v)}</td></tr>`).join("");
    s6 = `<b>Required tables</b><br>${chosen.map(t=>`<span class="tag on">${esc(t)}</span>`).join("")}
      <div style="margin-top:6px"><b>Joins</b> ${(R.join_paths||[]).map(p=>`<code>${esc(p.left_table)}.${esc(p.left_column)} = ${esc(p.right_table)}.${esc(p.right_column)}</code>`).join(" · ")||'<span class="muted">none</span>'}</div>
      <h3 style="font-size:14px;margin:12px 0 4px">Concepts</h3><table><tr><th>term</th><th>role</th><th>column</th><th>filter values</th><th>evidence</th></tr>${rows}</table>
      <h3 style="font-size:14px;margin:12px 0 4px">Assumptions (explicit interpretation choices)</h3><table>${ass||'<tr><td class="muted">none</td></tr>'}</table>
      <div style="margin-top:8px"><b>current_time</b> <code>${esc(R.current_time||"–")}</code> · <b>query conventions</b> ${(R.query_conventions||[]).map(c=>`<span class="tag" title="${esc(c.rule)}">${esc(c.id)}</span>`).join("")}</div>
      <details><summary>full IntentSpec JSON</summary><pre>${esc(JSON.stringify(R,null,1))}</pre></details>`;
  } else {
    s6 = `<div class="issue"><b>Refused:</b> ${esc(R.reason||R.clarification_question||"")}</div>${(R.missing_concepts||[]).length?`missing: ${R.missing_concepts.map(t=>`<span class="tag miss">${esc(t)}</span>`).join("")}`:""}
      <details><summary>full result JSON</summary><pre>${esc(JSON.stringify(R,null,1))}</pre></details>`;
  }
  h += card("s6","S6 · Decide → output","rules","clarify / refuse / IntentSpec; refusal rules; drop key-only tables; attach conventions", s6);
  main.innerHTML = h;
}
filter.oninput = fillPicker; onlyRepair.onchange = fillPicker; pick.onchange = render; fillPicker();
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", nargs="+", help="RESULTS.jsonl [--questions FILE] ...")
    parser.add_argument("--questions", action="append", default=[], help="Question file for each results file, in order")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "eval_results" / "figure2_trace_viewer.html"))
    args = parser.parse_intermixed_args()
    records = []
    for i, path in enumerate(args.pairs):
        q = Path(args.questions[i]) if i < len(args.questions) else None
        records += load(Path(path), q)
    data = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace("__DATA__", data))
    print(f"{len(records)} questions -> {out}")


if __name__ == "__main__":
    main()
