---
name: model-lab
description: Research harness for this repo's SFT + RL work on Qwen3.5-9B-Base (Tinker). Scans a checkpoint's outputs, builds a failure casebook the researcher can walk case by case, proposes hypotheses and cheap probes with bars written before running, runs the SFT/RL mechanics within the approved budget, and verifies results with paired statistics. Use it whenever the user asks how a checkpoint or run is doing, wants to see or go through failures ("show me the code failures", "why does it miss these", "walk me through cases"), asks what to try next, wants to design, run or check a probe, SFT mixture or RL round, compares two checkpoints, or asks whether a change helped, even if they never say "casebook" or "probe".
---

# Model lab

A working loop for improving the model with a human researcher. You do the mechanics and the bookkeeping;
the researcher makes the calls. The loop:

**Orient → Scan → Look at cases → Propose → (researcher decides) → Run → Verify → Record**

The researcher can enter at any step ("just show me failures", "run this probe I designed", "did v5 help?").
Start where they are; don't force the whole loop. For a thorough pass over every failure, with one analyst per
area in parallel, follow `references/analysis.md`.

## Who decides what

| You do alone | You ask first |
|---|---|
| Read files, evals, logs, EXPERIMENTS.md | Anything paid beyond the pre-approved probe envelope (see below) |
| Build casebooks, summaries, paired comparisons (offline, free) | Starting a training run (SFT or RL), even a probe, unless the user already approved that probe |
| Draft hypotheses, probe cards, configs | Choosing between hypotheses or methods: offer options, recommend one, the researcher picks |
| Run a probe the researcher approved, end to end, within its card | Changing a pass/kill bar after seeing results (normally: don't) |
| Reuse existing eval outputs instead of paying for new ones | Using the vault, public evals, or proxies on anything but a frozen final candidate |
| Commit code, cards and logs; push the branch | Changing the submission; uploading to Gradescope is the user's, never yours |

Pre-approved envelope (from `docs/superpowers/specs/2026-11-24-final-round-design.md`): each probe under $10,
all probes together under $60, every paid call reserved in the ledger first. Anything bigger needs the user's
explicit OK in chat. If the spec has been superseded, the newest spec in `docs/superpowers/specs/` governs.

## Hard rules (a violation can zero the whole project)

- Never train on IFEval, MATH-500, MATH test, MBPP or HumanEval items, dev or vault items, HELD_OUT/DEV_ONLY
  constraint types, IFBench test prompts, or trap prompts. Training data goes through `pipeline.select` (which drops
  dev items) and `pipeline.preflight` (leakage check). Never hand-assemble a training file around them.
- Public results never choose prompts, weights, hyperparameters or checkpoints. Choose on dev; confirm once.
- Never print, log or commit a key or token (Tinker, OpenAI, HF). See `references/mechanics.md` for how keys load.
- Never run `evaluation/run_eval.sh` (it overwrites the submission); use `eval_all --output_path`.

## 1. Orient (always, briefly)

Before proposing anything, read: the tail of `EXPERIMENTS.md`, the newest spec in `docs/superpowers/specs/`
(its timeline gives the deadlines; count days from today's date), `runs/README.md`, and the spend so far
(`.venv/bin/python -m pipeline.rl.ledger total`, offline). State in two or three lines: current submission, the
run's frozen choice (`runs/<run>/selection.json`; dev alone may favour a neighbour, so say which you mean), money
left, days left. If any of these is unclear from the files, say so rather than guessing.

Budget caveat: the ledger cap in `runs/rl1/budget.json` is still rl1's $135, while the final-round spec approves
$250 more. Until the cap is raised, reservations past $135 are refused. Before the first final-round paid call,
ask the user to approve raising `cap_usd` by the approved amount, and log the change in EXPERIMENTS.md.

## 2. Scan

Prefer outputs that already exist: `runs/<run>/evals/step*.json` (ckpt_eval), `runs/<run>/*items*.jsonl`
(dev_eval `--items_out`), `runs/<run>/errors/` (error_analysis). Only when none covers the checkpoint, run a
paid scan (dev_eval or ckpt_eval, about $1 per checkpoint; commands in `references/mechanics.md`), and reserve it
in the ledger first.

Then build the casebook against a baseline, and name it in the reply. The baseline is the run's starting
checkpoint when the question is "what did this run change", and the current submission when it is "is this better
than what we hand in". For rl1 these differ: step 0 is v4r, not the published v4, so deltas against step 0 are
smaller than the EXPERIMENTS.md deltas against v4.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m pipeline.casebook --run <eval of new ckpt> --baseline <eval of baseline> \
    --name <run>-<step> --sample 5 [--history <the run's evals in step order>]
```

`--history` gives every case a verdict string across checkpoints (`000010000001`) and counts never-right vs
flipping failures; use it whenever a run has several checkpoint evals (leave out rejected branches such as
`step170*`).

It is offline and free, but slow when the machine is busy (20 s idle, several minutes under load, because
it reruns code tests): run it in the background and read `summary.txt` afterwards instead of piping the output
through `head`/`tail`. If `runs/casebook/<name>/` already exists from the same inputs, reuse it.

It writes `runs/casebook/<name>/index.html` (filter by task, flip, category; j/k to move; per-case notes the
researcher can export), `cases.md`, `cases.jsonl` and `summary.txt`. The summary has, per task: failures, the
category breakdown, broken/fixed counts, and the paired delta ± SE with McNemar p. Each case also carries the
baseline's category (`baseline_category`). Vault items are excluded unless `--vault`; keep it that way unless
the candidate is frozen.

Report the summary as is, naming the split and the baseline, then point the researcher at the HTML page (send it
with SendUserFile, display "render"; a subagent without that tool gives the path). Do not re-summarize categories
into a story yet.

## 3. Look at cases (the honest part)

The researcher looks at failures one at a time; your job is to make that fast and to not steer it.

- **Start from the random sample** (`--sample N` draws N per task), not from cases you picked. Hand-picked examples confirm whatever
  hypothesis you already had. Show the category view beside it, never instead of it.
- **One case per message when walking in chat,** unless the researcher asks for several at once ("the first
  two"); then show that many, each in full. "First" means the order of the seeded random sample. For each case:
  task, id, flip (broken / still failing / fixed), category and detail, the baseline's category, then the prompt,
  the reference, the model output and the baseline output, trimmed only with an explicit `[... N lines cut ...]`
  marker. Read the case from `cases.jsonl`, never from memory.
- **Separate what you see from what you think.** "Output stops at 4,096 tokens mid-derivation" is observed.
  "It rambles because SFT data had long traces" is a guess; label it as one.
- **Say when the grader may be wrong.** A `verdict_mismatch`, an answer that looks equivalent to the target, or a
  test that looks broken is a grader question, not a model failure. Flag it; don't count it as evidence either way.
- **Count before generalizing.** "3 of the 10 sampled code failures misread the function signature" with ids,
  not "it often misreads signatures". If a pattern matters, check it over the whole category with a script and
  report the count and how you counted.
- Let the researcher drive the order, filters and depth. If they want to tag cases, they can use the notes in the
  HTML page; read the exported JSON when they share it.

## 4. Propose (collaborate, don't decide)

When the researcher asks what to do next, offer 2–3 hypotheses, each with:

- **Evidence:** case ids and counts from the casebook (and the paired deltas), not impressions.
- **Mechanism:** why the change should fix those cases, in one or two sentences.
- **Cheapest test:** the smallest probe that could kill the idea (often an eval-only check or a tiny SFT/RL run on
  the existing pipeline), with its cost estimate.
- **Pass and kill bars,** decided now: which metric, on which split, what delta counts (see
  `references/decisions.md` for the defaults and the statistics).
- **What it could break,** and how the check covers that.

Recommend one and say why, then let the researcher choose, edit, or bring their own method. A researcher's own
design gets the same treatment: help sharpen the mechanism and bars, estimate cost, point out what existing tooling
already does it. Prefer the biggest expected gain over novelty; one best guess plus one improvement round, no sweeps.

Once chosen, write the probe card at `runs/probes/<id>/card.md` from the template in `references/decisions.md`
**before** anything runs, and commit it. The card is the contract: bars do not move after results are in. If the
researcher hasn't picked yet, a draft card in the reply is enough; write and commit it once they choose.

## 5. Run

Execute the card with the existing pipeline; the full command sequences, costs and guardrails are in
`references/mechanics.md` (SFT: select → preflight → train_sft → dev_eval; RL: pools → calibrate → schedule →
train_rl → ckpt_eval; data: self_distill, data_release). Rules while running:

- Reserve spend in the ledger before each paid step; stop if a reservation is refused.
- Long runs: AC power and `caffeinate -dims`; run in the background and check logs, don't poll in a tight loop.
- If something deviates from the card (a crash, a guard trips, cost overruns by more than 25%), stop and tell the
  researcher what happened and the options; don't improvise a different experiment.
- Commit code changes in small commits as you go.

## 6. Verify

Compare the result to its baseline on dev, paired, with the casebook:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m pipeline.casebook --run <probe eval> --baseline <baseline eval> --name <probe-id> --sample 10
```

Then apply the card's bars literally and report: per-area paired delta ± SE, McNemar p, broken vs fixed counts,
whether the targeted category shrank, and what got broken (open the broken cases; regressions are where surprises
hide). Verdict is one of pass / kill / inconclusive, by the card's rule. Inconclusive is a fine answer; say what
would resolve it and what it costs.

Selection between checkpoints of one run uses the best 3-checkpoint moving average of dev sum. Vault and public
are for a single confirmation of a frozen choice and never switch between candidates.

## 7. Record

- Fill in the card's Result and Decision sections.
- One entry in `EXPERIMENTS.md` (what, numbers with SEs, decision, cost), a row in `runs/README.md` for any new
  model, the data tag if a run trained on new data (`pipeline.data_release`, rules in `docs/data/VERSIONING.md`).
- Commit and push the branch.

## Reporting style

Every number gets its n and SE (or says why it has none) and names its split and baseline ("dev, vs step 0").
Say what you did not check. Distinguish a measured
result from an estimate. When a result is bad news for the researcher's idea, say so plainly with the numbers.

## References

- `references/mechanics.md`: commands, flags, costs, keys, file locations, guardrails for each pipeline step.
  Read before running anything paid.
- `references/decisions.md`: probe card template, default bars, paired statistics, selection and confirmation
  rules. Read when proposing or verifying.
- `references/analysis.md`: full error analysis with parallel per-area analysts, the batch reading protocol for
  them, and how to synthesize. Read when the researcher wants every failure analysed.
