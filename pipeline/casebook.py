"""Failure casebook: every dev case a checkpoint gets wrong, one by one, beside a baseline's answer.

Offline: reads eval outputs that already exist (no Tinker calls, no spend) and the dev files for prompts and
references. Categories are recomputed here, the same way for both runs, so run and baseline are comparable.

    python -m pipeline.casebook --run runs/rl1/evals/step150.json --baseline runs/rl1/evals/step0.json --name rl1-150
    python -m pipeline.casebook --run runs/v4/errors --name v4 --sample 10   # error_analysis output also works
    # verdict history over a run's checkpoints (in step order; leave out rejected branches such as step170*):
    python -m pipeline.casebook --run runs/rl1/evals/step150.json --baseline runs/rl1/evals/step0.json \
        --name rl1-150 --sample 5 --history runs/rl1/evals/step{0,20,40,60,80,100,120,128,130,140,150,160}.json

Inputs (--run, --baseline): a ckpt_eval JSON (with "items"), a dev_eval --items_out JSONL, or an error_analysis
errors/ directory. Output in runs/casebook/<name>/: index.html (filters, j/k to move, notes you can export),
cases.md (the same cases as text), cases.jsonl (one row per case, for scripts) and summary.txt (what it prints).

Vault items are left out unless --vault: reading vault failures turns the vault into a second dev set.
"""

import argparse
import html
import json
import random
from collections import Counter
from pathlib import Path

from pipeline import dev_flags, jsonl
from pipeline.config import DATA, RUNS, SEED, STUDENT
from pipeline.rl.equiv import compare
from pipeline.verify import ifeval as vi
from pipeline.verify import math as vm

CAPS = {"math": 4096, "code": 4096, "if": 1024}
DEV_FILES = {"math": ["math_dev.jsonl"], "code": ["code_dev.jsonl"], "if": ["if_dev.jsonl", "if_dev_new.jsonl"]}
FLIP_ORDER = {"broken": 0, "still_failing": 1, "fixed": 2, "new_fail": 3, "new_pass": 4, "still_passing": 5}


# ---------------------------------------------------------------- loading

def load_rows(path: Path) -> dict[tuple[str, str], dict]:
    """(task, id) -> {"correct", "output"} from any of the three eval output formats."""
    if path.is_dir():
        rows = [dict(r, task=t) for t in ("math", "code", "if") if (path / f"{t}.jsonl").exists()
                for r in jsonl.read(path / f"{t}.jsonl")]
    elif path.suffix == ".json":
        rows = json.loads(path.read_text())["items"]
    else:
        rows = list(jsonl.read(path))
    return {(r["task"], r["id"]): {"correct": bool(r["correct"]), "output": r["output"]} for r in rows}


def load_dev(vault: bool) -> tuple[dict[tuple[str, str], dict], int]:
    """(task, id) -> dev item; vault items only with vault=True. Returns the index and how many vault items exist."""
    index, n_vault = {}, 0
    for task, names in DEV_FILES.items():
        for name in names:
            for r in jsonl.read(DATA / name):
                n_vault += bool(r.get("vault"))
                if vault or not r.get("vault"):
                    index[(task, r["id"])] = r
    return index, n_vault


# ---------------------------------------------------------------- categories

def _tokens():
    try:
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        tok = get_tokenizer(STUDENT)
        return lambda s: len(tok.encode(s))
    except Exception:  # no cached tokenizer: cut-offs are reported as missing ANSWER lines
        return None


def classify(task: str, item: dict, output: str, n_tokens) -> dict:
    """Why a case failed: {"category", "detail", "tokens"} plus task fields (code: failed_given/failed_hidden;
    if: failed_constraints)."""
    ntok = n_tokens(output) if n_tokens else None
    cut = ntok is not None and ntok >= CAPS[task] - 2
    out = {"tokens": ntok}
    if task == "math":
        from pipeline.rl.rewards import loop_onset
        if cut:
            return {**out, "category": "cut_off_loop" if loop_onset(output) is not None else "cut_off",
                    "detail": f"{ntok} tokens"}
        ans = vm.answer_of(output)
        if not ans:
            return {**out, "category": "no_answer_line", "detail": ""}
        return {**out, "category": "wrong_answer", "detail": f"answered {ans!r}, target {item['target']!r}"}
    if task == "code":
        from pipeline.error_analysis import code_category
        info = code_category(output, item["tests"], item.get("hidden_tests", []))
        cat = "cut_off" if cut and info["category"] != "pass" else info["category"]
        return {**out, "category": cat, "detail": info.get("detail", ""),
                "failed_given": info.get("failed_given"), "failed_hidden": info.get("failed_hidden")}
    per = vi.check(item["prompt"], item["constraints"], output)
    failed = [c["id"] for c, ok in zip(item["constraints"], per) if not ok]
    out["failed_constraints"] = failed
    if cut:
        return {**out, "category": "cut_off", "detail": f"failed: {', '.join(failed)}"}
    if not failed:  # the stored verdict says fail but the checkers pass now: report it, don't hide it
        return {**out, "category": "verdict_mismatch", "detail": "every constraint passes on recheck"}
    return {**out, "category": "failed:" + failed[0] if len(failed) == 1 else "failed_several",
            "detail": ", ".join(failed)}


def reference(task: str, item: dict) -> str:
    if task == "math":
        return f"target: {item['target']}"
    if task == "code":
        return "visible tests:\n" + "\n".join(item["tests"]) + "\nhidden tests:\n" + "\n".join(item.get("hidden_tests", []))
    return "constraints:\n" + "\n".join(f"{c['id']} {json.dumps(c.get('kwargs') or {})}" for c in item["constraints"])


def prompt_of(task: str, item: dict) -> str:
    return item["problem"] if task == "math" else item["text"] if task == "code" else item["prompt"]


def add_reach(cases: list[dict], rows: list[dict]) -> None:
    """Attach pipeline.rl.reach results ({"k", "correct"}) to the matching cases."""
    by = {(r["task"], r["id"]): {"k": r["k"], "correct": r["correct"]} for r in rows}
    for c in cases:
        if (c["task"], c["id"]) in by:
            c["reach"] = by[(c["task"], c["id"])]


def history_of(key, history: list[dict] | None) -> str | None:
    """Verdicts at each --history checkpoint, in the order given: 1 right, 0 wrong, . not evaluated."""
    if not history:
        return None
    return "".join("." if key not in h else "1" if h[key]["correct"] else "0" for h in history)


def stability(h: str | None) -> str:
    """persistent (never right), flipping (right at some checkpoints), or empty without history."""
    if not h:
        return ""
    seen = h.replace(".", "")
    return "never_right" if "1" not in seen else "always_right" if "0" not in seen else "flipping"


def flip(run_ok: bool, base_ok) -> str:
    if base_ok is None:
        return "new_pass" if run_ok else "new_fail"
    return {(False, True): "broken", (False, False): "still_failing", (True, False): "fixed",
            (True, True): "still_passing"}[(run_ok, base_ok)]


# ---------------------------------------------------------------- build

def build(run: dict, base: dict | None, dev: dict, keep_passes: bool = False, n_tokens=None,
          history: list[dict] | None = None) -> list[dict]:
    """One case per dev item the run failed (and, with keep_passes, the rest); fixed cases are always kept."""
    cases = []
    for key, r in run.items():
        if key not in dev:
            continue  # vault (left out) or not a dev item
        task, cid = key
        b = base.get(key) if base else None
        f = flip(r["correct"], b["correct"] if b else None)
        if r["correct"] and f != "fixed" and not keep_passes:
            continue
        item = dev[key]
        why = {"category": "pass", "detail": ""} if r["correct"] else classify(task, item, r["output"], n_tokens)
        flagged = dev_flags.flag(task, item)
        if flagged and not r["correct"]:  # not the model's failure: keep the case, label it as what it is
            why = {**why, "category": "flagged_item", "detail": f"{flagged} ({why['detail']})"}
        bwhy = None if b is None else {"category": "pass", "detail": ""} if b["correct"] else \
            classify(task, item, b["output"], n_tokens)
        cases.append({**why, "task": task, "id": cid, "flip": f,
                      "kind": item.get("kind") or item.get("subject") or item.get("category", ""),
                      "level": item.get("level", ""), "prompt": prompt_of(task, item),
                      "reference": reference(task, item), "output": r["output"],
                      "baseline_output": b["output"] if b else None,
                      "baseline_category": bwhy and bwhy["category"], "baseline_detail": bwhy and bwhy["detail"],
                      "history": history_of(key, history)})
    cases.sort(key=lambda c: (FLIP_ORDER[c["flip"]], c["task"], c["category"], c["id"]))
    return cases


def summary(cases: list[dict], run: dict, dev: dict, base: dict | None = None) -> list[str]:
    """Failure counts and categories per task; with a baseline, the paired accuracy delta (McNemar, paired SE);
    with history, how many failures were never right at any checkpoint; for IF, a table by constraint type."""
    lines = []
    for task in ("math", "code", "if"):
        n = sum(1 for k in run if k[0] == task and k in dev)
        fails = [c for c in cases if c["task"] == task and c["category"] != "pass"]
        flips = Counter(c["flip"] for c in cases if c["task"] == task)
        cats = Counter(c["category"] for c in fails)
        line = f"{task}: {len(fails)}/{n} failed; broken {flips['broken']}, fixed {flips['fixed']}, " \
               f"still failing {flips['still_failing']}"
        keys = [k for k in run if k[0] == task and k in dev and k in (base or {})]
        if keys:
            r = compare({k[1]: base[k]["correct"] for k in keys}, {k[1]: run[k]["correct"] for k in keys})
            line += f"; paired delta {100 * r['diff']:+.1f} ± {100 * r['se']:.1f} (n {r['n']}, " \
                    f"McNemar p {r['p_mcnemar']:.3f})"
        lines.append(line)
        reach = [c["reach"] for c in fails if c.get("reach")]
        if reach:
            k = reach[0]["k"]
            lines.append(f"  sampled k={k} at T=1 on {len(reach)} failures: solved by at least one "
                         f"{sum(r['correct'] > 0 for r in reach)}, by at least half "
                         f"{sum(r['correct'] >= k / 2 for r in reach)}, never {sum(r['correct'] == 0 for r in reach)}")
        stab = Counter(stability(c.get("history")) for c in fails)
        if stab - Counter({"": stab[""]}):
            lines.append(f"  over the history checkpoints: never right {stab['never_right']}, "
                         f"flipping {stab['flipping']}")
        if task == "if":
            lines += if_table([dev[k] for k in run if k[0] == "if" and k in dev], fails)
        else:
            lines += [f"  {cat}: {k}" for cat, k in cats.most_common()]
    return lines


def if_table(items: list[dict], fails: list[dict]) -> list[str]:
    """Per constraint type: prompts using it, prompts failing it, and failing it alone (the only failed one)."""
    n = Counter(c["id"] for it in items for c in it["constraints"])
    bad = Counter(t for c in fails for t in set(c.get("failed_constraints") or []))
    alone = Counter(c["failed_constraints"][0] for c in fails if len(c.get("failed_constraints") or []) == 1)
    other = Counter(c["category"] for c in fails if not c.get("failed_constraints"))
    rows = [f"  {'constraint type':42} {'n':>4} {'fail':>5} {'alone':>6}"]
    rows += [f"  {t:42} {n[t]:>4} {bad[t]:>5} {alone[t]:>6}" for t in sorted(n, key=lambda t: (-bad[t], t))]
    rows += [f"  ({cat}: {k})" for cat, k in other.items()]
    return rows


# ---------------------------------------------------------------- output

def trim(text: str | None, limit: int) -> str | None:
    """Keep the start and the end (where answers and failures usually are), with an explicit cut marker."""
    if text is None or limit <= 0 or len(text) <= limit:
        return text
    lines_cut = text[limit // 2:len(text) - limit // 2].count("\n")
    return f"{text[:limit // 2]}\n[... {len(text) - limit} chars, {lines_cut} lines cut ...]\n{text[-limit // 2:]}"


def write_md(cases: list[dict], head: list[str], path: Path, max_chars: int = 4000) -> None:
    out = ["# Casebook", "", *[f"    {h}" for h in head], ""]
    for i, c in enumerate(cases, 1):
        hist = f" | history {c['history']}" if c.get("history") else ""
        out += [f"## {i}. {c['task']} {c['id']} | {c['flip']} | {c['category']}{hist}", "",
                f"{c['detail']}" if c["detail"] else "", "", "**Prompt**", "", "```", c["prompt"], "```", "",
                "**Reference**", "", "```", c["reference"], "```", "", "**Output**", "", "````", trim(c["output"], max_chars), "````", ""]
        if c["baseline_output"] is not None:
            out += [f"**Baseline output** ({c.get('baseline_category')})", "", "````",
                    trim(c["baseline_output"], max_chars), "````", ""]
    path.write_text("\n".join(out))


_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Casebook: {title}</title><style>
body{{font:14px/1.45 -apple-system,system-ui,sans-serif;margin:0;color:#1d1d1f;background:#fafafa}}
header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:1}}
select,button{{font:inherit;margin-right:6px}} main{{max-width:1100px;margin:0 auto;padding:16px}}
.case{{display:none;background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px}} .case.on{{display:block}}
pre{{white-space:pre-wrap;word-break:break-word;background:#f4f4f6;padding:10px;border-radius:6px;max-height:520px;overflow:auto}}
.tag{{display:inline-block;padding:1px 8px;border-radius:10px;background:#eee;margin-right:6px}}
.broken{{background:#fde2e1}} .fixed{{background:#dff5e3}} .cols{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
textarea{{width:100%;min-height:60px;font:inherit}} #sum{{white-space:pre;font:12px monospace;color:#555}}
</style></head><body><header><b>Casebook: {title}</b> &nbsp;
<select id="task"><option value="">all tasks</option></select><select id="flip"><option value="">all flips</option></select>
<select id="cat"><option value="">all categories</option></select>
<button onclick="go(-1)">&larr; prev (k)</button><button onclick="go(1)">next (j) &rarr;</button>
<button onclick="shuffle()">random order</button><button onclick="exportNotes()">export notes</button>
<span id="pos"></span><details><summary>summary</summary><div id="sum">{summary}</div></details></header>
<main id="cases"></main><script>
const CASES={data}; const KEY="casebook:{title}"; let notes={{}};
try{{notes=JSON.parse(localStorage.getItem(KEY)||"{{}}")}}catch(e){{}}
const esc=s=>String(s).replace(/[&<>]/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;"}}[c]));
const main=document.getElementById("cases");
CASES.forEach((c,i)=>{{const d=document.createElement("div");d.className="case";d.dataset.i=i;
 const id=c.task+"/"+c.id;
 d.innerHTML=`<div><span class="tag">${{c.task}}</span><span class="tag ${{c.flip}}">${{c.flip}}</span>
 <span class="tag">${{esc(c.category)}}</span><span class="tag">${{esc(c.kind)}} ${{esc(c.level)}}</span><b>${{esc(c.id)}}</b>${{c.history?` <span class="tag">history ${{c.history}}</span>`:""}}</div>
 <p>${{esc(c.detail)}}</p><h4>Prompt</h4><pre>${{esc(c.prompt)}}</pre><h4>Reference</h4><pre>${{esc(c.reference)}}</pre>
 <div class="cols"><div><h4>Output</h4><pre>${{esc(c.output)}}</pre></div>
 ${{c.baseline_output===null?"":`<div><h4>Baseline output (${{esc(c.baseline_category||"")}})</h4><pre>${{esc(c.baseline_output)}}</pre></div>`}}</div>
 <h4>Your notes</h4><textarea data-id="${{id}}">${{esc(notes[id]||"")}}</textarea>`;
 main.appendChild(d)}});
main.addEventListener("input",e=>{{if(e.target.dataset.id){{notes[e.target.dataset.id]=e.target.value;
 try{{localStorage.setItem(KEY,JSON.stringify(notes))}}catch(x){{}}}}}});
for(const [k,f] of [["task","task"],["flip","flip"],["cat","category"]]){{const s=document.getElementById(k);
 [...new Set(CASES.map(c=>c[f]))].sort().forEach(v=>s.add(new Option(v,v)));s.onchange=()=>{{cur=0;show()}}}}
let order=CASES.map((_,i)=>i),cur=0;
const visible=()=>order.filter(i=>{{const c=CASES[i];return ["task","flip","cat"].every(k=>{{const v=document.getElementById(k).value;
 return !v||c[k==="cat"?"category":k]===v}})}});
function show(){{const v=visible();document.querySelectorAll(".case").forEach(d=>d.classList.remove("on"));
 if(!v.length){{document.getElementById("pos").textContent="no cases";return}} cur=Math.max(0,Math.min(cur,v.length-1));
 document.querySelector(`.case[data-i="${{v[cur]}}"]`).classList.add("on");
 document.getElementById("pos").textContent=`${{cur+1}} / ${{v.length}}`;window.scrollTo(0,0)}}
function go(d){{cur+=d;show()}}
function shuffle(){{for(let i=order.length-1;i>0;i--){{const j=Math.floor(Math.random()*(i+1));[order[i],order[j]]=[order[j],order[i]]}}cur=0;show()}}
function exportNotes(){{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(notes,null,1)],
 {{type:"application/json"}}));a.download="notes_{title}.json";a.click()}}
document.addEventListener("keydown",e=>{{if(e.target.tagName==="TEXTAREA")return;if(e.key==="j")go(1);if(e.key==="k")go(-1)}});
show();</script></body></html>"""


def write_html(cases: list[dict], head: list[str], title: str, path: Path) -> None:
    data = json.dumps(cases).replace("</", "<\\/")
    path.write_text(_PAGE.format(title=html.escape(title), summary=html.escape("\n".join(head)), data=data))


def sample(cases: list[dict], k: int, seed: int = SEED) -> list[dict]:
    """A seeded random sample of k failures per task, to read beside the per-category view (guards against
    cherry-picking). Order within a task is the reading order ("the first two" means the first two here)."""
    out = []
    for task in ("math", "code", "if"):
        fails = [c for c in cases if c["task"] == task and c["category"] != "pass"]
        out += random.Random(seed).sample(fails, min(k, len(fails)))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--baseline", type=Path, default=None)
    p.add_argument("--name", required=True)
    p.add_argument("--all", action="store_true", help="also keep passing cases")
    p.add_argument("--vault", action="store_true", help="include vault items (only for a frozen final candidate)")
    p.add_argument("--sample", type=int, default=0, help="also print a seeded random sample of N failures per task")
    p.add_argument("--history", type=Path, nargs="+", default=None,
                   help="evals of earlier checkpoints, in step order; each case gets a verdict string like 0011")
    p.add_argument("--max_chars", type=int, default=4000, help="trim outputs in cases.md (0 = no trim)")
    p.add_argument("--reach", type=Path, default=None,
                   help="pipeline.rl.reach output: adds how many of k samples solve each failure")
    a = p.parse_args()
    dev, n_vault = load_dev(a.vault)
    run = load_rows(a.run)
    base = load_rows(a.baseline) if a.baseline else None
    history = [load_rows(h) for h in a.history] if a.history else None
    cases = build(run, base, dev, keep_passes=a.all, n_tokens=_tokens(), history=history)
    if a.reach:
        add_reach(cases, jsonl.read(a.reach))
    dropped = sum(1 for k in run if k not in dev)
    head = [f"run: {a.run}", f"baseline: {a.baseline or 'none'}",
            *([f"history: {' '.join(h.stem for h in a.history)}"] if a.history else []),
            f"left out: {dropped} items not in the dev split" + ("" if a.vault else " (vault excluded)"),
            *summary(cases, run, dev, base)]
    out = RUNS / "casebook" / a.name
    out.mkdir(parents=True, exist_ok=True)
    jsonl.write(out / "cases.jsonl", cases)
    write_md(cases, head, out / "cases.md", a.max_chars)
    write_html(cases, head, a.name, out / "index.html")
    lines = [*head, "", f"{len(cases)} cases -> {out}/index.html (cases.md, cases.jsonl)"]
    if a.sample:
        lines += ["", f"random sample of {a.sample} failures per task (seed {SEED}):"]
        lines += [f"  {c['task']} {c['id']} | {c['flip']} | {c['category']}"
                  + (f" | {c['history']}" if c.get("history") else "") for c in sample(cases, a.sample)]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
