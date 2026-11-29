from pipeline import dev_eval, dev_flags
from pipeline.constraints.feasibility import impossible


def test_impossible_rules():
    nth = {"id": "length_constraints:nth_paragraph_first_word",
           "kwargs": {"num_paragraphs": 1, "nth_paragraph": 2, "first_word": "delay"}}
    assert impossible([nth]) and not impossible([{**nth, "kwargs": {**nth["kwargs"], "nth_paragraph": 1}}])
    assert impossible([{"id": "x:caps_title", "kwargs": {}}, {"id": "change_case:english_lowercase", "kwargs": {}}])
    assert impossible([{"id": "x:csv_line", "kwargs": {"n": 5}}, {"id": "x:exact_sentences", "kwargs": {"n": 7}}])
    assert not impossible([{"id": "x:csv_line", "kwargs": {"n": 5}}, {"id": "x:exact_sentences", "kwargs": {"n": 1}}])
    rep = {"id": "combination:repeat_prompt", "kwargs": {"prompt_to_repeat": "Write a script about cats."}}
    ban = {"id": "keywords:forbidden_words", "kwargs": {"forbidden_words": ["script"]}}
    assert impossible([rep, ban]) and not impossible([rep, {**ban, "kwargs": {"forbidden_words": ["dog"]}}])


def test_flag_and_feasible_metrics():
    ok_if = {"id": "a", "kind": "seen", "constraints": [{"id": "punctuation:no_comma", "kwargs": {}}]}
    bad_if = {"id": "b", "kind": "seen", "constraints": [{"id": "x:headings", "kwargs": {"n": 2}},
                                                         {"id": "x:no_markdown", "kwargs": {}}]}
    assert dev_flags.flag("if", bad_if).startswith("impossible") and dev_flags.flag("if", ok_if) is None
    assert dev_flags.flag("math", {"id": "mt-3122"}) and dev_flags.flag("code", {"id": "x"}) is None
    s = {"n": 1, "inst_strict": 1, "inst_loose": 1, "prompt_strict": True, "prompt_loose": True}
    f = {"n": 2, "inst_strict": 0, "inst_loose": 0, "prompt_strict": False, "prompt_loose": False}
    out = dev_eval.feasible_metrics([{"id": "mt-1"}, {"id": "mt-3122"}], [True, False],
                                    [ok_if, bad_if], [("seen", s), ("seen", f)])
    assert out["math"] == 1.0 and out["ifeval_seen"] == 1.0 and out["excluded"] == ["b", "mt-3122"]
