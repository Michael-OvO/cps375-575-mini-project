# Full error analysis: one analyst per area, in parallel

Use this when the researcher wants a thorough pass ("analyse every failure", "deep dive per area") rather than
walking cases in chat. It is offline and free when evals already exist. One run (2026-11-29, rl1 step 150) took
about 15 minutes with three analysts in parallel; its synthesis is
`docs/analysis/2026-11-29-rl1-step150-error-analysis.md`, a good model for the output.

## 1. Prepare (you, before dispatching)

Build one casebook with history so every analyst starts from the same table:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m pipeline.casebook --run <eval> --baseline <eval> --name <label> --sample 5 \
    --history <evals of the run's checkpoints, in step order, rejected branches left out>
```

Each case then has `history` (e.g. `000010000001`), the structured fields (`failed_constraints` for IF,
`failed_given`/`failed_hidden` for code, `tokens`), and `baseline_category`/`baseline_detail`. The summary
already counts never-right vs flipping failures and has the IF table by constraint type.

## 2. Dispatch three analysts (math, code, IF) in one message

Use the Agent tool, running in the background, with one brief per area. Each brief should contain:

- The project in one line, and which public benchmark the area is graded on.
- The instruction: "Read `.claude/skills/model-lab/SKILL.md` and `references/analysis.md`; follow the batch reading
  protocol below."
- Inputs: the casebook dir, `runs/<run>/evals/`, the dev file(s), and the training-side files for coverage questions
  only (`runs/<run>/pools/<task>.jsonl`, `runs/<sft>/train.jsonl`, the schedule).
- Hard constraints: no Tinker, OpenAI or network calls, no spend, no git; write only inside
  `runs/casebook/<label>/analysis/`; no vault outputs; never propose training on dev, vault or eval items or on
  held-out types.
- Area-specific questions (below).
- Output: `analysis/<area>.md` with a 10-line executive summary first, then a final "Skill friction" section. The
  final message is the summary plus the friction list.

Area questions that worked:

- **Math:** a taxonomy by reading every failure; subject and level rates against the base rate; length and loops
  near the cap; diagram (`[asy]`) and multiple-choice items; reachability from pass@k; coverage in the SFT data and
  RL pool.
- **Code:** rerun every failure against its shown and hidden tests to get the actual error and values; a taxonomy;
  shown vs hidden-only failures; whether answers engage with the asserts; coverage by `category` (the `ct-<n>`
  prefix maps to the `category` field in `data/code_dev.jsonl`; RL strata are named `ct|<category>`).
- **IF:** failure rate by constraint type and split (seen, unseen, unseen-new); constraints that fail alone vs
  together; a failure-mode taxonomy from reading at least 60 cases; **impossible or contradictory prompts and
  checker strictness**; unseen-new generalization; legal families for new training constraints.

## 3. Batch reading protocol (for the analysts)

- Count with scripts and read with your own eyes; both are needed. Read every failure when there are fewer than
  about 100, otherwise a stratified sample (several per category, including all broken cases) and say which.
- Record one label per case as you read, in `analysis/notes_<area>.tsv` (`id<TAB>class<TAB>note`). Build the
  taxonomy table from that file, not from memory.
- Put helper scripts in `analysis/`. Run them with
  `PYTHONPATH=. HF_HUB_OFFLINE=1 .venv/bin/python analysis/<script>.py` from the repo root.
- Name the split and baseline on every number ("dev, vs step 0 (v4r)"). Different baselines change conclusions.
- Use `history` to separate never-right failures (need new data or knowledge), flipping ones (noise, or reachable
  by RL) and broken ones (check whether they pass again at a neighbouring checkpoint before calling them damage).
- Reachability: ckpt_eval stores `passk[task]["correct_of_8"]` per item for evals run after 2026-11-29; older evals
  only have aggregates on a seeded 100-item subset (rebuild it with `random.Random(SEED).sample` as in
  `ckpt_eval.passk`).
- Flag grader, checker and prompt bugs separately from model failures, with ids. They are cheap to fix and change
  what the dev numbers mean.

## 4. Synthesize (you)

When all three are back:

1. **Verify** two or three load-bearing claims per area with your own short script (a rate, a count, a plateau).
   Agents' reports are claims, not evidence.
2. **Write the synthesis** to `docs/analysis/<date>-<run>-error-analysis.md`: a table per area, then "what it
   means" (themes that cut across areas), then a ranked proposal table (what, cost, what it feeds, bars). Use
   counts and ids only; quote no dev text, since `docs/` is committed and the analysis dir is not.
3. **Fold skill friction back in:** fix the tool or the skill for anything two or more analysts hit, and note the
   rest.
4. Present it to the researcher: the cross-area themes first, then the ranked proposals with one recommended
   order. The researcher picks.
