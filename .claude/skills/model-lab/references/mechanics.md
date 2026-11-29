# Mechanics: commands, costs, guardrails

All commands run from the repo root with `.venv/bin/python`. Anything that calls Tinker needs `TINKER_API_KEY`
in the environment; teacher calls need `OPENAI_API_KEY`. Never echo, log or commit either.

- On Michael's machine the Tinker key is read per command by a scratchpad helper (memory note
  `tinker-key-helper`): `TINKER_API_KEY="$(.venv/bin/python <scratchpad>/clipkey.py key.textClipping)" <command>`.
  `key.textClipping` never goes into git or any ZIP.
- Anyone else: export the key in your own shell; Claude should not ask you to paste it into chat.

Paths: dev files and data in `data/` (`config.DATA`), runs in `runs/<name>/` (`config.RUNS`), student model
`config.STUDENT`.

## Contents

1. Spend and the ledger
2. Scanning a checkpoint
3. Casebook
4. SFT round
5. RL round
6. Data: self-distillation and releases
7. Confirmation and submission
8. Known traps

## 1. Spend and the ledger

Prices (USD per 1M tokens): train 1.46, sample 0.81, prefill 0.30, teacher prefill 1.65 (`pipeline/rl/ledger.py`).

```bash
.venv/bin/python -m pipeline.rl.ledger reserve 3.0 "robustness check: dev_eval on step150 paraphrases"
.venv/bin/python -m pipeline.rl.ledger sync     # Tinker billing API, a second source; it lags
```

The ledger (`runs/rl1/ledger.jsonl`, cap in `runs/rl1/budget.json`) is the binding figure; billing sync lags and
undercounts. Eval tools do not record their own cost, so reserve an estimate before each one. `train_sft --ledger`
and `train_rl` record their own. A refused reservation means stop and ask.

`.venv/bin/python -m pipeline.rl.ledger total` prints the spend so far (offline; billing_sync rows are
excluded from the local sum).

Typical costs: dev eval of one checkpoint about $1, ckpt_eval about $1.6 (it adds pass@8 and traps); public `eval_all` plus proxies about $5 per model;
a small SFT probe (a few thousand rows) $3–8; an RL step about $0.5–0.7 (measure it on the first steps).

## 2. Scanning a checkpoint

Reuse first: `runs/<run>/evals/step*.json` (RL checkpoints), `runs/<run>/dev.json` plus any `*items*.jsonl`
(SFT runs; older runs have only aggregates, so use `errors/`), `runs/<run>/errors/` (error_analysis). Only scan when nothing covers the checkpoint.

```bash
# Dev split, per-item outputs (works for any checkpoint):
.venv/bin/python -m pipeline.dev_eval --checkpoint_path tinker://... --out runs/<run>/dev_<tag>.json --items_out runs/<run>/dev_<tag>_items.jsonl
# RL checkpoint, includes trap hack rate and token stats; needs the step-0 eval as baseline:
.venv/bin/python -m pipeline.rl.ckpt_eval --checkpoint_path tinker://... --step 150 --out runs/rl1/evals/step150.json
# Error categories with code test reruns (older format; casebook also reads it):
.venv/bin/python -m pipeline.error_analysis collect --name <run> --checkpoint_path tinker://...
```

All are greedy, 4,096 max tokens for math and code. `--split vault` exists on dev_eval: only for a frozen final
candidate, and log each use in EXPERIMENTS.md.

Reachability of every failure (pass@8 per failing case, about $1.5 per checkpoint; resumable, `--dry_run` prints
the estimate):

```bash
.venv/bin/python -m pipeline.rl.reach --checkpoint_path tinker://... --cases runs/casebook/<label>/cases.jsonl --out runs/<run>/reach/step<N>.jsonl
HF_HUB_OFFLINE=1 .venv/bin/python -m pipeline.casebook ... --reach runs/<run>/reach/step<N>.jsonl   # adds it per case
```

Flagged dev items (`pipeline/dev_flags.py`: IF prompts impossible by construction, via
`constraints/feasibility.py`, plus known grader mismatches) are labelled `flagged_item` in the casebook, skipped by
reach, and left out of the `feasible` block that dev_eval and ckpt_eval now add beside the full metrics. Full
metrics stay the selection metric for past runs; quote both when they differ. RL pool building drops impossible
prompts (`drops["impossible"]`).

pass@k on the seeded subset (to tell "never solves" from "solves sometimes"): ckpt_eval records pass@1 and pass@8 at T=1 on 100
seeded dev items per task (`passk` in its JSON; rl1 step 150, pass@1 → pass@8: math 76 → 92, code 68 → 90, IF 48 → 74; pass@1 here is
sampled at T=1, not greedy, and greedy on the same subset is higher: math 84, code 80). It covers 100 items, not
the whole split; say so when quoting it. Evals run after 2026-11-29 also store `correct_of_8` per item. For other ids, sample with `student.Sampler.answer(n=8,
temperature=1.0)` and reserve the cost first.

## 3. Casebook

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m pipeline.casebook --run <new eval> --baseline <old eval> --name <label> --sample 10 [--all] [--vault]
```

Offline; 20 s idle, minutes when the machine is busy (code tests rerun), so run it in the background and read
`summary.txt`. Output in `runs/casebook/<label>/` (gitignored: it holds dev items). `--all` keeps passes too;
`--sample N` prints a seeded random sample of N per task; `--history <evals>` adds per-case verdict strings;
`--max_chars` trims outputs in cases.md (default 4,000, with a cut marker). Fields per case beyond category and
detail: `tokens`, `failed_constraints` (IF), `failed_given`/`failed_hidden` (code), `baseline_category`,
`baseline_detail`, `history`. Categories:

- math: `wrong_answer` (detail: answered X, target Y), `no_answer_line`, `cut_off` / `cut_off_loop` (hit the token
  cap; loop = repeated chunk detected).
- code: `fails_given_tests`, `fails_hidden_only`, `wrong_function_name` (a name the tests call is undefined),
  `missing_name` (another undefined name, usually a missing import), `syntax_error`, `import_or_toplevel_error`,
  `no_code_block`, `timeout`, `timeout_on_import`, `cut_off` (`error_analysis.code_category`).
- if: `failed:<constraint id>`, `failed_several`, `cut_off`, `verdict_mismatch` (eval said fail, recheck finds no
  failing constraint: look at the grader before trusting it).

Flips: `broken` (baseline right, run wrong), `fixed`, `still_failing`, `new_fail`/`new_pass` (no baseline row).

## 4. SFT round

```bash
.venv/bin/python -m pipeline.select --name v5 --v4 --math ... --ifeval ... --code ...   # drops dev items, writes runs/v5/train.jsonl + manifest
.venv/bin/python -m pipeline.preflight --name v5 --baseline v4    # format + leakage gate; train_sft refuses without a pass
.venv/bin/python -m pipeline.train_sft --name v5 --ledger runs/rl1/ledger.jsonl    # one epoch, LoRA rank 32
.venv/bin/python -m pipeline.dev_eval --checkpoint_path <published sampler path> --out runs/v5/dev.json --items_out runs/v5/dev_items.jsonl
```

- Small probe on top of a checkpoint: `--resume_state <tinker weights path>` plus `--rows_from <probe dir>`.
- `--no_publish` for smoke tests; `--skip_preflight` only for smoke, never for a real run.
- `preflight --ack feature="reason"` acknowledges an intended style shift; write the reason in the card.
- A new pool or source needs a `select.py` flag (as `--v2`..`--v4` were added), so the dev filter still applies.

## 5. RL round

Phases (spec `docs/superpowers/specs/2026-11-16-rl-design.md`, plan `docs/superpowers/plans/2026-11-16-rl1-rlvr.md`):

```bash
ALLOW_TEST_OVERLAP_CHECK=1 .venv/bin/python -m pipeline.rl.pools   # candidate pools, every exclusion applied
.venv/bin/python -m pipeline.rl.calibrate                 # G=8 pass rates per stratum on the start checkpoint
.venv/bin/python -m pipeline.rl.schedule --budget 90      # stratum/task weights, whole schedule drawn up front
.venv/bin/python -m pipeline.rl.train_rl --smoke          # smoke first, always
caffeinate -dims .venv/bin/python -m pipeline.rl.train_rl --until_step 40    # pilot, then continue
.venv/bin/python -m pipeline.rl.schedule --extend 60 --usd_per_step 0.6      # more steps on a started run
.venv/bin/python -m pipeline.rl.ckpt_eval --checkpoint_path ... --step N --out runs/rl1/evals/stepN.json
```

- `train_rl` exit codes: 0 done, 3 paused (reasons in `runs/rl1/PAUSED*`), 4 spend cap. A pause is a finding:
  read the reasons and tell the researcher before resuming.
- Checkpoints every 10 steps; resume JSON beside them.
- `train_rl` and `calibrate` are hardwired to `runs/rl1/` and its `config.json`. An rl2 needs either a run-name
  parameter or a copy of the run dir; decide with the researcher, don't overwrite rl1.
- `runs/rl1/config.json` still has `caps.math` 3584 from branch b; restore 4096 before any further RL.
- Run long jobs in the background with AC power, `caffeinate -dims`, lid open; a sleeping Mac stalls them.

## 6. Data: self-distillation and releases

```bash
.venv/bin/python -m pipeline.self_distill math --checkpoint_path tinker://... --limit 300 --n 8 --out data/sd_math_<tag>.jsonl
.venv/bin/python -m pipeline.data_release plan        # what would change on the private HF repo
.venv/bin/python -m pipeline.data_release push -m "add <what>"
.venv/bin/python -m pipeline.data_release tag <run name> -m "trained <run> on this"
```

Repo `cps375-team/cps375-data` (set `HF_DATA_REPO`). Rules in `docs/data/VERSIONING.md`: one push per change plus
a CHANGELOG line, tag only what a training run used, never edit a released mixture, never train on `eval/`.
The `hf` CLI prints a harmless `click.exceptions.Exit: 0` traceback and exits non-zero on success.

## 7. Confirmation and submission

```bash
.venv/bin/python -m evaluation.eval_all --checkpoint_path tinker://... --output_path runs/<run>/confirm/public.json --log_dir runs/<run>/confirm/logs_public
.venv/bin/python -m pipeline.proxy_eval --checkpoint_path tinker://... --out runs/<run>/confirm/proxy.json
.venv/bin/python -m pipeline.dev_eval --split vault --checkpoint_path tinker://... --out runs/<run>/confirm/vault.json --items_out runs/<run>/confirm/vault_items.jsonl
```

Only on a frozen choice (written to `runs/<run>/selection.json` and committed first). Never `run_eval.sh`.
Changing `evaluation/submission.json` is the user's decision; Gradescope upload is theirs alone.

## 8. Known traps

- Ad-hoc scripts run by path need `PYTHONPATH=.` (or use `python -m`).
- Files holding vault outputs sit beside ordinary ones (`runs/*/confirm/vault*`); don't open them before a
  frozen confirmation.
- Where definitions live: HELD_OUT IF types in `pipeline/generate/if_rlvr.py`; DEV_ONLY project types are
  `extra.REGISTRY[id].dev_only`; RL strata and pools in `runs/rl1/pools/`, schedule in `runs/rl1/schedule.json`.
- Rejected RL branches (rl1 `step170`, `step170b`) are not part of the main line; leave them out of histories and
  moving averages.
- Code: RL rewards and preflight give 0 to answers with top-level imports the tests don't use
  (`preflight.top_level_unsafe`). This shapes code style (imports inside functions or none), plausibly causes
  missing-import slips, and matters for any format probe.
- Math multiple-choice dev targets are inconsistent (option letter vs option text); no single answer format passes
  all of them.
- IF dev has impossible prompts by construction (12 outside the vault, 6 in it, e.g. all-caps title together
  with all-lowercase); `dev_flags` marks them. Their failures are not model failures. `detectable_format:constrained_response` passes if the
  phrase appears anywhere.
- The loop detector (`rewards.loop_onset`) works on words: it misses runaway number lists and loops in scripts
  without spaces, so `cut_off` without `_loop` can still be degenerate.
- Teacher-generated data cost: estimate tokens × the teacher prefill/sample prices; there is no measured
  per-problem figure yet.
- The course math scorer reads the LAST `ANSWER:` line anywhere in the text; our RL grader anchors at the end.
  A trailing restatement can change the graded answer.
- A score of 0.0 from a missing file is a bug, not a result; dev_eval raises instead. Check n on every number.
- Same-checkpoint evals are deterministic only up to sampler nondeterminism; a 1-item flip between reruns is noise.
- Mid-run code edits change what later checkpoints mean; note the step where code changed in EXPERIMENTS.md.
