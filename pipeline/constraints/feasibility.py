"""Constraint sets no response can pass, decided from the constraints alone (no model output needed).

Found in the 2026-11-29 error analysis: 12 of 461 dev IF prompts (6 more in the vault) were impossible because the
sampler's groups don't block every contradictory pair, and because a repeat_prompt text can already break another
rule that also applies to it. Only strict impossibilities are listed; pairs that are merely hard are not.
"""

from pipeline.constraints import extra
from pipeline.verify.ifeval import check

# Upper bounds or bans: if the text that must be repeated verbatim already fails one, no response can pass.
MONOTONE = {"keywords:forbidden_words", "punctuation:no_comma", "x:no_digits", "x:ban_char", "x:lipogram",
            "x:max_word_len", "x:max_sentence_words", "x:line_max_words"}
UPPER = {"keywords:letter_frequency": lambda k: k.get("let_relation") == "less than",
         "change_case:capital_word_frequency": lambda k: k.get("capital_relation") == "less than"}
# Rules about the first sentence, which a repeated prompt at the start decides.
FIRST_SENTENCE = {"x:keyword_first_sentence", "x:open_question"}


def _repeat_text(cons: list[dict]) -> str | None:
    for c in cons:
        if c["id"] == "combination:repeat_prompt":
            return (c.get("kwargs") or {}).get("prompt_to_repeat", "")
    return None


def impossible(cons: list[dict]) -> list[str]:
    """Reasons this constraint set cannot be satisfied; empty when it can (as far as these rules know)."""
    ids = {c["id"] for c in cons}
    kw = {c["id"]: c.get("kwargs") or {} for c in cons}
    why = []
    k = kw.get("length_constraints:nth_paragraph_first_word")
    if k and (k.get("nth_paragraph") or 0) > (k.get("num_paragraphs") or 10 ** 9):
        why.append("nth_paragraph > num_paragraphs")
    if {"x:headings", "x:no_markdown"} <= ids:
        why.append("markdown headings vs no_markdown")
    if {"x:caps_title", "change_case:english_lowercase"} <= ids:
        why.append("all-caps title vs all lowercase")
    if "combination:two_responses" in ids:
        why += [f"two_responses vs whole-response {c}" for c in ("x:numbered_list", "x:table_rows") if c in ids]
    if "x:csv_line" in ids and (kw.get("x:exact_sentences", {}).get("n") or 0) > 1:
        why.append("single csv line vs more than one sentence")
    rep = _repeat_text(cons)
    if rep:
        for c in cons:
            cid, k = c["id"], c.get("kwargs") or {}
            if cid == "combination:repeat_prompt":
                continue
            if (cid in MONOTONE or (cid in UPPER and UPPER[cid](k))) and not check(rep, [c], rep)[0]:
                why.append(f"repeated text already violates {cid}")
            if cid in FIRST_SENTENCE and not check(rep, [c], rep + "\n\nfiller.")[0]:
                why.append(f"repeated text decides {cid}")
            if cid == "x:nth_sentence_start":
                sents = extra.sentences(rep)
                if len(sents) >= k["n"] and extra._first_word(sents[k["n"] - 1]) != k["word"]:
                    why.append("repeated text decides x:nth_sentence_start")
    return why
