"""Reachability: k samples at T=1 on every failing case of a casebook, to tell failures the model sometimes solves
(reachable by RL or selection) from ones it never does (need new data). Paid; every token goes to the ledger.

    python -m pipeline.rl.reach --checkpoint_path tinker://.../sampler_weights/rl1-step0150 \\
        --cases runs/casebook/rl1-150/cases.jsonl --out runs/rl1/reach/step150.jsonl

Output: one row per case {task, id, k, correct}. `pipeline.casebook --reach <out>` adds it to the cases.
"""

import argparse
import asyncio
import json
from pathlib import Path

from pipeline import jsonl
from pipeline.casebook import load_dev
from pipeline.config import STUDENT
from pipeline.rl.ckpt_eval import K, _tok, sample_k
from pipeline.rl.ledger import Ledger, cost

# Rough tokens per sample, from rl1 step 150 failures (failing math is long: median ~860, cut-offs 4,096).
EST_TOKENS = {"math": 1300, "code": 400, "if": 350}
PROMPT_TOKENS = 300


def estimate_usd(counts: dict[str, int], k: int = K) -> float:
    gen = sum(EST_TOKENS[t] * n * k for t, n in counts.items())
    return cost("sample", gen) + cost("prefill", PROMPT_TOKENS * k * sum(counts.values()))


def failing(cases_path: Path, dev: dict) -> list[tuple[str, dict]]:
    """(task, dev item) for every failing case that is a dev item; flagged items are skipped (nothing to learn)."""
    out = []
    for c in jsonl.read(cases_path):
        if c["category"] in ("pass", "flagged_item"):
            continue
        key = (c["task"], c["id"])
        if key in dev:
            out.append((c["task"], dev[key]))
    return out


async def run(checkpoint_path: str, todo: list[tuple[str, dict]], k: int, out: Path, note: str) -> list[dict]:
    from pipeline.student import Sampler

    sampler = Sampler(STUDENT, checkpoint_path)
    sem = asyncio.Semaphore(16)
    led = Ledger()

    async def one(task, item):
        async with sem:
            p, texts, oks = await sample_k(sampler, task, item, k)
        # Record as we go, so an interrupted scan still leaves an honest ledger.
        led.record("eval", "sample", _tok(sampler, texts), note=note)
        led.record("eval", "prefill", _tok(sampler, [p]) * k, note=note)
        row = {"task": task, "id": item["id"], "k": k, "correct": sum(oks)}
        jsonl.append(out, row)
        return row

    return await asyncio.gather(*(one(t, i) for t, i in todo))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_path", required=True)
    p.add_argument("--cases", required=True, type=Path, help="a casebook's cases.jsonl")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--k", type=int, default=K)
    p.add_argument("--dry_run", action="store_true", help="print counts and the cost estimate; spend nothing")
    a = p.parse_args()
    dev, _ = load_dev(vault=False)
    todo = failing(a.cases, dev)
    done = {(r["task"], r["id"]) for r in jsonl.read(a.out)} if a.out.exists() else set()
    todo = [(t, i) for t, i in todo if (t, i["id"]) not in done]  # resumable
    counts = {t: sum(1 for x, _ in todo if x == t) for t in ("math", "code", "if")}
    usd = estimate_usd(counts, a.k)
    print(f"{len(todo)} cases to sample ({counts}), k={a.k}, estimate ${usd:.2f}; {len(done)} already done")
    if a.dry_run or not todo:
        return
    Ledger().reserve(usd, f"reach {a.cases.parent.name} k={a.k}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = asyncio.run(run(a.checkpoint_path, todo, a.k, a.out, f"reach {a.cases.parent.name}"))
    for task in ("math", "code", "if"):
        got = [r["correct"] for r in rows if r["task"] == task]
        if got:
            print(f"{task}: {len(got)} failures; solved by at least one of {a.k}: {sum(c > 0 for c in got)}; "
                  f"by at least half: {sum(c >= a.k / 2 for c in got)}")


if __name__ == "__main__":
    main()
