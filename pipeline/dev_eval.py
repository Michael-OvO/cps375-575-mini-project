"""Score a checkpoint on the private dev sets with the same prompts and scorers as the public eval.

Usage:
    python -m pipeline.dev_eval --out runs/base/dev.json
    python -m pipeline.dev_eval --checkpoint_path tinker://... --out runs/v1/dev.json
"""

import argparse
import asyncio
import json
from pathlib import Path

from pipeline import dev_flags, formats, jsonl
from pipeline.config import DATA, STUDENT
from pipeline.verify import code as vc
from pipeline.verify import ifeval as vi
from pipeline.verify import math as vm

CONCURRENCY = 64
CODE_TIMEOUT = 30  # the public MBPP scorer's timeout, in seconds


def if_metric(scores: list[dict]) -> float:
    if not scores:
        return 0.0
    n_inst = sum(s["n"] for s in scores)
    parts = [
        sum(s["prompt_strict"] for s in scores) / len(scores),
        sum(s["prompt_loose"] for s in scores) / len(scores),
        sum(s["inst_strict"] for s in scores) / n_inst,
        sum(s["inst_loose"] for s in scores) / n_inst,
    ]
    return sum(parts) / 4


async def score_items(sampler, math: list[dict], code: list[dict], ifd: list[dict],
                      items: list | None = None) -> dict:
    """Aggregate dev metrics; when `items` is a list, one row per scored item is appended to it."""
    sem = asyncio.Semaphore(CONCURRENCY)

    async def ask(prompt: str, max_tokens: int) -> str:
        async with sem:
            return (await sampler.answer(prompt, max_tokens=max_tokens))[0]

    def keep(row: dict) -> None:
        if items is not None:
            items.append(row)

    async def one_math(item):
        out = await ask(formats.math_prompt(item["problem"]), 4096)
        ok = await vm.equivalent(vm.answer_of(out), item["target"])
        keep({"task": "math", "id": item["id"], "correct": ok, "output": out})
        return ok

    async def one_code(item):
        out = await ask(formats.code_prompt(item["text"], item["tests"]), 4096)
        tests = item["tests"] + item.get("hidden_tests", [])
        ok = await asyncio.to_thread(vc.run_tests, vc.extract_code(out), tests, timeout=CODE_TIMEOUT)
        keep({"task": "code", "id": item["id"], "correct": ok, "output": out})
        return ok

    async def one_if(item):
        out = await ask(item["prompt"], 1024)
        s = vi.score(item["prompt"], item["constraints"], out)
        keep({"task": "if", "id": item["id"], "correct": s["prompt_strict"], "score": s, "kind": item["kind"],
              "output": out})
        return item["kind"], s

    math_ok = await asyncio.gather(*(one_math(i) for i in math))
    code_ok = await asyncio.gather(*(one_code(i) for i in code))
    if_scores = await asyncio.gather(*(one_if(i) for i in ifd))
    seen = [s for kind, s in if_scores if kind == "seen"]
    unseen = [s for kind, s in if_scores if kind == "unseen"]
    unseen_new = [s for kind, s in if_scores if kind == "unseen_new"]
    result = {
        "math": sum(math_ok) / max(len(math_ok), 1),
        "code": sum(code_ok) / max(len(code_ok), 1),
        "ifeval_seen": if_metric(seen),
        "ifeval_unseen": if_metric(unseen),
        "counts": {"math": len(math), "code": len(code),
                   "ifeval_seen": len(seen), "ifeval_unseen": len(unseen)},
    }
    if unseen_new:  # data/if_dev_new.jsonl: first constraint is one of the 6 v2 held-out types
        result["ifeval_unseen_new"] = if_metric(unseen_new)
        result["counts"]["ifeval_unseen_new"] = len(unseen_new)
    result["feasible"] = feasible_metrics(math, math_ok, ifd, if_scores)
    return result


def feasible_metrics(math: list[dict], math_ok: list, ifd: list[dict], if_scores: list) -> dict:
    """The same metrics without the items in pipeline.dev_flags (impossible IF prompts, known grader mismatches).
    Reported beside the full metrics; the full ones stay the selection metric for past runs."""
    m = [ok for i, ok in zip(math, math_ok) if not dev_flags.flag("math", i)]
    keep = [(kind, s) for i, (kind, s) in zip(ifd, if_scores) if not dev_flags.flag("if", i)]
    out = {"math": sum(m) / max(len(m), 1)}
    for kind, key in (("seen", "ifeval_seen"), ("unseen", "ifeval_unseen"), ("unseen_new", "ifeval_unseen_new")):
        scores = [s for k, s in keep if k == kind]
        if scores:
            out[key] = if_metric(scores)
    out["excluded"] = sorted(i["id"] for t, items in (("math", math), ("if", ifd)) for i in items
                             if dev_flags.flag(t, i))
    return out


def _load(name: str, split: str, limit: int | None) -> list[dict]:
    """Items of one dev file for the split. A missing file or zero items is an error, never a 0.0 score."""
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"dev file missing: {path}. Build the dev sets first.")
    rows = [r for r in jsonl.read(path) if r["vault"] == (split == "vault")][:limit]
    if not rows:
        raise ValueError(f"{path} has no items for split {split!r} (limit={limit}).")
    return rows


def load_split(split: str = "dev", limit: int | None = None) -> tuple[list, list, list]:
    """(math, code, instruction following) dev items; raises on a missing or empty file."""
    ifd = _load("if_dev.jsonl", split, limit)
    if (DATA / "if_dev_new.jsonl").exists():  # optional v2 held-out set; absent for older runs
        ifd = ifd + _load("if_dev_new.jsonl", split, limit)
    return (_load("math_dev.jsonl", split, limit), _load("code_dev.jsonl", split, limit), ifd)


async def evaluate(sampler, split: str = "dev", limit: int | None = None) -> dict:
    return await score_items(sampler, *load_split(split, limit))


def main() -> None:
    from pipeline.student import Sampler

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_path", default=None)
    p.add_argument("--split", choices=["dev", "vault"], default="dev")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--items_out", default=None, help="optional JSONL of per-item results")
    args = p.parse_args()
    items = load_split(args.split, args.limit)  # validate the dev files before any Tinker client exists
    collected: list[dict] = []
    result = asyncio.run(score_items(Sampler(STUDENT, args.checkpoint_path), *items, items=collected))
    result["checkpoint_path"] = args.checkpoint_path
    result["split"] = args.split
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    if args.items_out:
        jsonl.write(args.items_out, collected)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
