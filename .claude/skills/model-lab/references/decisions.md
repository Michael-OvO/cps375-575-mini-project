# Decisions: probe cards, bars, statistics

## Probe card template

Write this to `runs/probes/<id>/card.md` and commit it before anything paid runs. `<id>` is short and dated,
e.g. `2026-11-29-shortest-correct`. Results and logs go in the same directory.

```markdown
# Probe: <one-line name>

Status: planned | running | done | stopped
Owner: <researcher>   Approved by: <user, date, or "pre-approved envelope">

## Hypothesis
<What changes, and what it should fix. One or two sentences.>

## Evidence
<Casebook name, categories and counts, case ids. Paired deltas if relevant. What the random sample showed.>

## Mechanism
<Why the change should move those cases. Mark guesses as guesses.>

## Method
- Start checkpoint: <tinker path / run+step>
- Data: <source, rows, how it was filtered; select/preflight runs; HF tag if new data>
- Training: <SFT rows/steps/lr, or RL steps/schedule>; code changes: <files>
- Eval: <dev_eval or ckpt_eval; split dev>; baseline eval: <file>

## Cost
Estimate: $<x> (<how computed>). Ledger reservation: <line>. Stop if actual exceeds $<1.25x>.

## Bars (fixed before running)
- Primary metric: <e.g. math dev paired delta vs start checkpoint>
- Pass: <e.g. +2 points or more AND targeted category shrinks by >= 30%>
- Kill: <e.g. delta < +1, or any area more than 2 SE below baseline>
- Otherwise: inconclusive; next step would be <...>
- Guard: <what must not break, e.g. no area > 2 SE below baseline; cut-offs not up>

## Result
<Filled after. Paired deltas ± SE per area, McNemar p, broken/fixed counts, targeted category before/after,
casebook name, actual cost.>

## Decision
<pass / kill / inconclusive, by the bars above; what happens next; who decided.>
```

## Default bars

When the spec states bars for a probe, those win. Otherwise use these (they match the final-round spec's style):

- **Guard (always):** no area (math, code, IF) more than 1 paired SE below the baseline on dev for a probe;
  more than 2 SE for an accepted submission (see confirmation below).
- **Pass:** primary area up by more than 1 paired SE (about +2 points on math/code dev with n ≈ 330, +2 on IF
  prompt-level with n ≈ 460) and the targeted category shrinks (counted, not eyeballed).
- **Kill:** primary delta at or below 0, or the guard fails.
- **Inconclusive:** in between. Say what a decisive test would cost (more items, pass@k, a second seed) and let the
  researcher decide whether it's worth it.

A probe that is a stepping stone to a big run (e.g. a recipe change for rl2) only needs to show direction and no
damage; say so in the card.

## Statistics

- **Paired comparison** on the same items: `pipeline.rl.equiv.compare(base, new)` (id → bool). Gives diff,
  paired SE = sqrt(b + c − (c − b)²/n)/n, and the exact McNemar p from the discordant counts b (broken) and c
  (fixed). The casebook prints it per task. Always paired when both runs share items; unpaired SEs are about 2×
  too wide and hide real effects.
- **IF metric:** the course reports final_acc (mean of prompt- and instruction-level, strict and loose). The
  casebook's paired delta is per prompt (strict pass/fail as recorded by the eval). Say which one you quote.
- **Many looks:** comparing many checkpoints or probes and taking the best inflates it. Expected inflation for the
  best of ~10 smoothed checkpoints was 1–2 points of dev sum; mention it when choosing.
- **Small n:** a category with 6 cases moving to 3 is not evidence alone. Report counts with the total.
- **Nondeterminism:** a rerun of the same checkpoint can flip an item or two. Treat |c − b| ≤ 2 as noise.

## Selection and confirmation

1. Choose on dev only. Within one run: the checkpoint at the center of the best 3-checkpoint moving average of
   dev sum (math + code + pooled IF final_acc). Between runs: paired dev deltas against the current submission.
2. Freeze: write the choice and one fallback to `runs/<run>/selection.json`, commit, before any confirmation.
3. Confirm once on vault, public (`eval_all --output_path`) and proxies (MATH rest, HumanEval), paired against
   the current submission.
4. Acceptance: no area more than 2 SE below the reference, and at least one area above it, on both vault and
   public. Fail → the current submission stays.
5. Confirmation never switches between candidates of the same run, and public numbers never choose.
6. Changing the submission is the user's decision.

## Choosing what to try

- Rank ideas by (expected gain on the held-out ranking) ÷ (cost in money and days). The ranking is relative and
  hidden; dev gains on all three areas matter more than a big gain on one.
- Prefer ideas that act on a large, well-understood category (e.g. 69 math wrong answers, 67 code given-test
  failures) over a small vivid one.
- pass@k tells you what is reachable: a large pass@1 → pass@8 gap means selection/RL can still help; failures
  that never pass at k = 8 need new data or knowledge, not more RL.
- One best guess plus one improvement round, no sweeps. Write down ideas you are not running and why.
