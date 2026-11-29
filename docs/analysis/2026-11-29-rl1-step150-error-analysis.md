# rl1 step 150: error analysis and next-iteration proposal (2026-11-29)

Three parallel analysts (math, code, IF) each read every dev failure of the current submission (rl1 step 150),
offline, with the `model-lab` skill. Full reports, per-case labels and scripts are in
`runs/casebook/rl1-150/analysis/{math,code,if}.md` (gitignored, since they quote dev items). This file holds
counts and ids only. Baseline: step 0 = v4r (the RL start), not published v4. Split: dev, vault excluded.
Spend: $0.

## 1. What the failures are

| | Failures | Never right in 12 checkpoints | Paired delta vs step 0 | pass@1 → pass@8 (100-item subset) | Greedy on that subset |
|---|---|---|---|---|---|
| Math | 78/325 | 37 | +2.2 ± 1.8 | 76 → 92 | 84 |
| Code | 77/337 | 59 | +5.6 ± 2.1 | 68 → 90 | 80 |
| IF | 211/461 (strict, prompt-level) | 148 | +16.1 ± 2.2 | 48 → 74 | — |

**Math** (classes by reading, one per case):

| Class | Cases |
|---|---|
| Arithmetic or algebra slip, method right | 27 |
| Wrong method or false lemma | 22 |
| Cut off at 4,096 tokens (no ANSWER line; 6 verbatim loops, 3 runaways) | 9 |
| Misread an `[asy]` diagram | 8 |
| Misread the text | 4 |
| Missed a case | 4 |
| Talked out of a right answer | 3 |
| Grader wrong (mt-3122: multiple-choice target holds option text) | 1 |

- 18 of 78 have a self-check that is false or that the model ignores. In 5 the right answer appears and is then
  abandoned.
- **Diagram problems fail 16 of 26 (62%) vs 21% for the rest** (verified). They are 3% of v4 SFT math against 8% of
  dev, and 40% of them gave no RL signal (all 8 samples wrong in calibration).
- By subject: Precalculus 44% and Geometry 41% fail; level 5 fails 43%.
- Failing outputs have a median of 858 tokens vs 157 for passing ones; past 2,048 tokens only 3 of 19 outputs are right.

**Code** (classes by reading and rerunning each failure):

| Class | Cases |
|---|---|
| Misread or ignored the prose | 21 |
| Wrong algorithm | 18 |
| Convention the prose leaves open but a shown assert settles | 13 |
| Slip (syntax error, missing import, undefined name) | 12 |
| Edge case | 7 |
| Input format | 6 |

- 71 of 77 fail an assert **shown in the prompt**, yet no answer contains a comment or plan.
- 41 of 77 pass after a 1–2 line edit.
- The four algorithmic categories (dynamic programming, sliding windows, two pointers, stacks and queues) fail
  19 of 34 (56%) vs 19% elsewhere (verified). rl1 scheduled only 120 of its 3,150 code prompts there, and regex
  and heap tasks have 0 rows in the RL pool.
- No test or reference is wrong (all 77 references pass).
- Greedy has been flat at 257–260/337 since step 120 (verified).

**IF:**

- **12 dev prompts are impossible by construction** (4 nth_paragraph, plus pairs such as all-caps title with
  all-lowercase, or a single CSV line that must also have 7 sentences). All 12 fail; 6 more are in the vault.
- 26 more failures are on the checker or prompt side: wrapper or heading lines counted as sentences, plurals,
  "I" counted as an all-caps word (as in official IFEval), and constraint pairs that trap each other.
- Model-side failures:
  - **Ignoring an unfamiliar element: 44**, of which 42 are on unseen or unseen-new types. Semicolons and em dashes
    are simply absent, and neither moved in 160 RL steps.
  - **Unit confusion: 18**, all on unseen types. Asked for lines, the model applies the rule per sentence; asked
    for sentence k, it uses paragraph or line k.
  - Miscounting: 55, mostly on trained types (exact_words fails 9/9 despite 320 training examples).
- 170 of 207 feasible failures miss exactly one constraint. Failure rises with the number of constraints
  (31/99 for one, 31/48 for four).
- RL shortened IF answers (median 254 → 186 words), which hurts minimum-length constraints.
- Unseen-new did gain on dev (final_acc 41 → 56). The flat figure was vault vs v4 (n = 70), which is noise or
  selection.

## 2. What it means

1. **RL sharpened; it did not widen.** pass@8 barely moved in any area (math 91 → 92 on the subset, code
   87 → 90), and greedy has been flat since step 120. Another rl1-style round would mostly turn what is reachable by
   sampling into greedy wins: about half of the greedy failures in the pass@8 subsets.
2. **The rest of the failures sit in specific holes in coverage, not spread evenly.** Diagram math, algorithmic
   code, and IF instructions that ask for unfamiliar elements or a different unit account for a large share of the
   never-right failures. These need data the model has not seen: SFT data, or RL prompts it can sometimes pass.
3. **Measurement noise is worth removing first, for free.** 12 impossible IF prompts, about 26 checker-strictness
   cases and 1 math grader case. Many of the 14/15/20 broken cases also pass again at a neighbouring checkpoint.

## 3. Proposal for the next iteration

Ranked by expected gain on the held-out ranking ÷ cost. Each needs the researcher's pick. Bars follow the
spec's probe style (pass > +1 paired SE in the target area, no area down more than 1 SE).

| # | What | Cost | Feeds | Bars / decision |
|---|---|---|---|---|
| 0 | **Per-item pass@8 on all 366 dev failures** (sorts every class into reachable or not; ckpt_eval now saves per-item pass@8 for future runs) | ~$1.5 | all below | Descriptive. Decides how much of #3 is RL vs data |
| 1 | **Shortest-correct distillation probe** (spec §4.1, pre-approved), plus three filters from this analysis: drop math samples whose self-check contradicts the answer and impossibility verdicts; measure code "shortest" in code tokens so assert-check comments survive; exclude impossible IF prompts | ~$8 | v5 source | Spec bars. Also track the 78/77 failure ids |
| 2 | **Code: check shown asserts in comments**, eval-only first (tracing instruction vs a control instruction of the same length), run together with the prompt-robustness check (spec §4.2). Both need a `--prompt_variant` option in dev_eval | ~$1 + ~$3 | v5 / rl2 format | Pass: ≥ +2.1 code (1 SE) and the 26 failures a shown assert reveals drop ≥ 30%. Kill: ≤ 0 |
| 3 | **rl2 recipe changes** (cost inside rl2): (a) weight strata toward prompts that pass 1–6 of 8 samples; (b) more code prompts in the four algorithmic categories, plus regex and heap rows; (c) new **legal** IF families: "use an element you don't naturally use, n times" (not `;` or `—`, which are unseen dev types) and rules stated per line, item or paragraph; (d) up-weight minimum-length constraints; (e) restore `caps.math` to 4096. Check first with a calibrate run on the new IF families | ~$1.5 check; rl2 ~$90 (needs OK) | rl2 | Check passes if ≥ 60% of the new prompts have a pass rate strictly between 0 and 1 over 8 samples; killed if more than half are all-zero |
| 4 | **Diagram-math SFT data for v5** (teacher-generated `[asy]` problems with agreed answers; MATH train is nearly used up: 560 of its 660 diagram problems are already in SFT) | ~$8–12 (needs OK above $10) | v5 (Dec 2 gate) | Through the v5 gate; diagram dev failures as the target metric |
| 5 | **Measurement fixes** (free): mark the 12 impossible IF dev prompts and report dev IF both with and without them; normalize multiple-choice math targets (mt-3122); add the missing incompatibilities to the constraint sampler so no new impossible prompts are drawn | $0 | all | Report old and new numbers side by side; never re-select past checkpoints on the new metric |

Not proposed: more rl1-style steps on the same pools (greedy has been flat since step 120), sweeps, and anything
that trains on dev, vault or held-out types.

**Suggested order:** #5 and #0 now (about $1.5). Then #2 and #1 (about $12, within the pre-approved probe limits).
#4 goes to the teammate for v5. #3 is designed this week, and its calibrate check runs once the new IF families are
coded. The ledger cap ($135, $25.07 left) covers #0–#2; #4 and rl2 need the cap raised.

## 4. Reachability scan (proposal #0, done 2026-11-29, $1.17)

The scan drew 8 samples at T=1 from step 150 for every failing dev case, skipping the 13 flagged items
(`pipeline.rl.reach`; rows in `runs/rl1/reach/step150.jsonl`).

| | Failures | Solved by ≥ 1 of 8 | By ≥ 4 of 8 | Never |
|---|---|---|---|---|
| Math | 77 | 51 | 15 | 26 |
| Code | 77 | 50 | 16 | 27 |
| IF | 199 | 119 | 37 | 80 |
| **All** | **353** | **220 (62%)** | **68 (19%)** | **133 (38%)** |

By the analysts' classes (any of 8 / never):

- **Reachable, so RL or distillation should fix them:**
  - math arithmetic slips 23/27 (13 at ≥ 4 of 8)
  - code logic 16/18, code slips 11/12, the four algorithmic code categories 15/19
  - IF undershoot 17/18, overshoot 14/19
- **Mostly unreachable, so they need new data or a format change:**
  - math conceptual 8/19 never and none at ≥ 4 of 8; math text misreads 4/4 never
  - diagram math 8 of 15 never, against 18 of 62 for the rest
  - code conventions an assert settles: 9/13 never
  - IF unit confusion 14/20 never; IF alphabetical order 5/5 never; IF constraint interactions 4/4 never
  - IF unseen-new 41/77 never, against 15/45 for seen
- **Greedy history understates reachability.** Of the failures never right at any of the 12 greedy checkpoints,
  some sample still solves 20/37 in math, 32/59 in code and 61/137 in IF.

**What changes in the proposal:**
- **#3 (rl2) gets stronger.** 62% of failures are reachable, and weighting rl2 toward prompts that pass 1–6 of 8
  samples is the direct lever.
- **Algorithmic code moves from "data" to "RL weighting".** It is reachable (15/19), so it needs more rl2 prompts,
  not new SFT data.
- **#2 (check the asserts in comments) is still right.** It targets exactly the class sampling can't reach: code
  conventions, 9/13 never.
- **#4 (diagram math data) is confirmed.** Diagrams are about twice as often never solved.
- **IF:** the new legal families should target unit confusion and ordering, which are unreachable, ahead of
  ignored elements (26/45 reachable, but only 5 at ≥ 4 of 8).
